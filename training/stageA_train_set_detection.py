"""
Stage A: trains the full SeqDFModel (3-stream backbone + fusion + multi-label
set detection head) END-TO-END from the start, predicting WHICH 3 of 5 methods
were used anywhere in the video (order-agnostic).

This replaces the old per-position staged training (stage1_rgb -> stage2_srm ->
stage3_dct -> stage4_joint) from the sequence-prediction version of this
pipeline. The staging rationale there was specific to ordered prediction
(easiest target first, freeze, build up); set detection doesn't have the same
positional difficulty gradient (every stream can usefully learn "is method X
present" from epoch 1), so joint training from the start is both simpler and
appropriate here.

Changes vs. the previous version:
  - differential learning rates, one per component (rgb/srm/dct/fusion/head)
    instead of a single backbone/head split - see train_config.yaml's
    stage_a_set_detection.{rgb_lr,srm_lr,dct_lr,fusion_lr,head_lr}.
  - linear warmup -> cosine decay schedule (warmup_epochs was already in the
    config but wasn't actually wired up before - training went straight to
    CosineAnnealingLR from epoch 0).
  - gradient norm clipping before every optimizer step.
  - optional backbone freeze warmup: freeze_backbone_epochs lets the head
    train alone for the first N epochs before backbone gradients start
    flowing, so a randomly-initialized head doesn't immediately corrupt
    pretrained backbone features with noisy gradients.
  - checkpointing now respects train_config.checkpoint.keep_best_only.
"""
import math
import os
import sys

import torch
from torch.amp import autocast, GradScaler
import yaml
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.seqdf_model import SeqDFModel
from data.video_dataset import build_dataloaders
from training.losses import set_detection_loss
from utils.seed import set_seed
from utils.checkpoint import save_checkpoint
from utils.logger import TrainingLogger
from utils.metrics import compute_set_detection_metrics, average_metrics


def load_configs():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfgs = {}
    for name in ["paths", "data_config", "model_config", "train_config"]:
        with open(os.path.join(base, "configs", f"{name}.yaml")) as f:
            cfgs[name] = yaml.safe_load(f)
    return cfgs


def compute_pos_weight(train_loader, num_methods: int, device) -> torch.Tensor:
    """
    Computes BCEWithLogitsLoss pos_weight from the actual training split's
    per-method positive rate, so rare method/position combinations don't get
    systematically under-predicted. With exactly 3-of-5 positive per video this
    is already fairly balanced (60% positive rate per method on average if
    methods are evenly distributed), but real generation runs are rarely
    perfectly uniform, so computing this from data is safer than assuming.
    """
    print("Computing pos_weight for BCE loss from training split class balance...")
    pos_counts = torch.zeros(num_methods)
    total = 0
    for batch in train_loader:
        set_targets = batch["labels"]["set_vector"]  # (B, 5)
        pos_counts += set_targets.sum(dim=0)
        total += set_targets.shape[0]

    pos_rate = pos_counts / total
    neg_rate = 1 - pos_rate
    # standard pos_weight formula: neg_count / pos_count, clamped to avoid
    # extreme weights if a method is very rare in this particular split
    pos_weight = (neg_rate / (pos_rate + 1e-8)).clamp(0.2, 5.0)
    print(f"  Per-method positive rate: {pos_rate.tolist()}")
    print(f"  Computed pos_weight: {pos_weight.tolist()}")
    return pos_weight.to(device)


def build_optimizer_and_scheduler(model: SeqDFModel, stage_cfg: dict):
    """Per-component differential-LR AdamW (rgb/srm/dct backbones each get
    their own lr, fusion and head get their own lr) plus a linear-warmup ->
    cosine-decay LR schedule."""
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.rgb_backbone.parameters(),
                "lr": stage_cfg["rgb_lr"],
                "name": "rgb",
            },
            {
                "params": model.srm_backbone.parameters(),
                "lr": stage_cfg["srm_lr"],
                "name": "srm",
            },
            {
                "params": model.dct_backbone.parameters(),
                "lr": stage_cfg["dct_lr"],
                "name": "dct",
            },
            {
                "params": model.fusion.parameters(),
                "lr": stage_cfg["fusion_lr"],
                "name": "fusion",
            },
            {
                "params": model.set_head.parameters(),
                "lr": stage_cfg["head_lr"],
                "name": "head",
            },
        ],
        weight_decay=stage_cfg["weight_decay"],
    )

    epochs = stage_cfg["epochs"]
    warmup_epochs = stage_cfg.get("warmup_epochs", 0)

    def lr_lambda(epoch):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        # cosine decay over the remaining epochs, down to ~1% of peak LR
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        min_ratio = 0.01
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_ratio + (1 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def run_stage_a(cfgs: dict):
    set_seed(cfgs["data_config"]["split"]["random_seed"])
    device = torch.device(cfgs["train_config"]["device"] if torch.cuda.is_available() else "cpu")
    amp_enabled = cfgs["train_config"]["amp_enabled"] and device.type == "cuda"

    loaders = build_dataloaders(cfgs["paths"], cfgs["data_config"])
    train_loader, val_loader = loaders["train"], loaders["val"]

    model = SeqDFModel(cfgs["model_config"]).to(device)

    stage_cfg = cfgs["train_config"]["stage_a_set_detection"]
    grad_clip_norm = stage_cfg.get("grad_clip_norm", None)
    freeze_backbone_epochs = stage_cfg.get("freeze_backbone_epochs", 0)

    optimizer, scheduler = build_optimizer_and_scheduler(model, stage_cfg)
    scaler = GradScaler("cuda", enabled=amp_enabled)

    logger = TrainingLogger(cfgs["paths"]["log_dir"], run_name="stage_a_set_detection")
    label_smoothing = cfgs["model_config"]["label_smoothing"]["set_detection"]
    num_methods = cfgs["data_config"]["num_methods"]
    top_k = cfgs["model_config"]["set_head"]["top_k"]

    pos_weight = None
    if stage_cfg.get("pos_weight_balancing", False):
        pos_weight = compute_pos_weight(train_loader, num_methods, device)

    best_exact_match = 0.0
    patience_counter = 0
    early_stop_cfg = cfgs["train_config"]["early_stopping"]
    checkpoint_cfg = cfgs["train_config"]["checkpoint"]

    if freeze_backbone_epochs > 0:
        model.freeze_backbones()
        logger.log_text(f"Backbones frozen for the first {freeze_backbone_epochs} epoch(s) "
                         f"(head-only warmup).")

    for epoch in range(stage_cfg["epochs"]):
        model.train()
        # model.train() re-enables train-mode (dropout/BN) on every submodule,
        # including frozen backbones - if we're still inside the freeze window,
        # put the backbones back in eval mode so their BN running stats stay
        # frozen too (requires_grad=False alone doesn't stop BN from updating
        # its running mean/var in train mode).
        backbones_frozen_this_epoch = freeze_backbone_epochs > 0 and epoch < freeze_backbone_epochs
        if backbones_frozen_this_epoch:
            for backbone in (model.rgb_backbone, model.srm_backbone, model.dct_backbone):
                backbone.eval()
        elif freeze_backbone_epochs > 0 and epoch == freeze_backbone_epochs:
            model.unfreeze_backbones()
            logger.log_text(f"Backbones unfrozen at epoch {epoch} - training all 3 streams jointly now.")

        train_losses = []
        for batch in tqdm(train_loader, desc=f"StageA epoch {epoch}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            srm = batch["srm"].to(device, non_blocking=True)
            dct = batch["dct"].to(device, non_blocking=True)
            set_targets = batch["labels"]["set_vector"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=amp_enabled):
                outputs = model(rgb, srm, dct)
                loss = set_detection_loss(
                    outputs["set_logits"], set_targets,
                    label_smoothing=label_smoothing, pos_weight=pos_weight,
                )

            scaler.scale(loss).backward()

            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip_norm,
                )

            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())

        scheduler.step()

        # --- validation ---
        model.eval()
        val_metrics_list = []
        with torch.no_grad():
            for batch in val_loader:
                rgb = batch["rgb"].to(device, non_blocking=True)
                srm = batch["srm"].to(device, non_blocking=True)
                dct = batch["dct"].to(device, non_blocking=True)
                set_targets = batch["labels"]["set_vector"].to(device, non_blocking=True)

                with autocast("cuda", enabled=amp_enabled):
                    outputs = model(rgb, srm, dct)

                val_metrics_list.append(compute_set_detection_metrics(outputs["set_logits"], set_targets, top_k=top_k))

        avg_train_loss = sum(train_losses) / len(train_losses)
        avg_val_metrics = average_metrics(val_metrics_list)
        current_lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}

        logger.log_text(
            f"[StageA][Epoch {epoch}] "
            f"train_loss={avg_train_loss:.4f} | "
            f"rgb_lr={current_lrs['rgb']:.2e} "
            f"srm_lr={current_lrs['srm']:.2e} "
            f"dct_lr={current_lrs['dct']:.2e} "
            f"fusion_lr={current_lrs['fusion']:.2e} "
            f"head_lr={current_lrs['head']:.2e} | "
            f"val_per_method_acc={avg_val_metrics['per_method_acc']:.4f} "
            f"val_per_method_f1={avg_val_metrics['per_method_f1']:.4f} "
            f"val_exact_set_match={avg_val_metrics['exact_set_match_acc']:.4f}"
        )
        logger.log_scalar("stageA/train_loss", avg_train_loss, epoch)
        logger.log_metrics(avg_val_metrics, epoch, prefix="stageA/val_")

        if not checkpoint_cfg.get("keep_best_only", False):
            save_checkpoint(model, optimizer, epoch, avg_val_metrics,
                             cfgs["paths"]["checkpoint_dir"], tag="stageA_set_detection")

        if avg_val_metrics["exact_set_match_acc"] > best_exact_match:
            best_exact_match = avg_val_metrics["exact_set_match_acc"]
            patience_counter = 0
            best_path = os.path.join(cfgs["paths"]["checkpoint_dir"], "stageA_best.pt")
            torch.save(model.state_dict(), best_path)
            logger.log_text(f"  New best val_exact_set_match={best_exact_match:.4f} -> saved to {best_path}")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_cfg["patience"]:
                logger.log_text(f"Early stopping at epoch {epoch}")
                break

    logger.close()
    print(f"\nStage A complete. Best val_exact_set_match_acc={best_exact_match:.4f}")
    print("Reference range from chat discussion: expect ~35-55% exact set match "
          "(vs ~0.84% random chance for choosing 3-of-5), and ~75-88% per-method accuracy.")
    if best_exact_match > 0.65:
        print("NOTE: exact_set_match is notably above the expected range. Before "
              "celebrating, double check train/val splits are correctly isolated by "
              "source video id (see data/dataset_builder.py) and that no filename/"
              "metadata is leaking into the model inputs.")


if __name__ == "__main__":
    cfgs = load_configs()
    run_stage_a(cfgs)