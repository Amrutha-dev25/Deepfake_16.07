"""
evaluate_single_edit_vs_sequential.py

STANDALONE evaluation script. Does NOT modify any existing project file.
Reuses your existing code AS-IS, via import only:
  - training.stageA_train_set_detection.load_configs
  - models.seqdf_model.SeqDFModel
  - data.video_dataset.SeqDeepFakeDataset
  - models.fusion.set_detection_head.predict_set_top_k
  - utils.metrics.{per_method_accuracy, per_method_f1,
                   exact_set_match_accuracy, average_metrics}

WHAT THIS DOES
--------------
1. Builds a manifest CSV for your single-edit FF++ videos
   (ffpp_dataset/{Deepfakes,Face2Face,FaceShifter,FaceSwap,NeuralTextures,original})
   in the EXACT schema SeqDeepFakeDataset already expects — so the same
   Dataset class / preprocessing pipeline used for training is reused
   completely unchanged.
2. Loads stageA_best.pt into SeqDFModel and runs inference on:
     a) the single-edit manifest just built
     b) your existing data/splits/val.csv (sequential set)
   Inference is done ONCE per video, caching raw logits + targets per batch
   to disk (outputs/single_vs_sequential_eval/logit_cache/). If the script
   crashes or is interrupted, rerunning it picks up from the last completed
   batch instead of starting over.
3. Decision rules (top-3 forced / top-1 / threshold@0.5) are applied AFTER
   inference, from the cached logits — so trying a different rule never
   requires re-running the (slow) forward passes.
4. Reports THREE decision rules on the single-edit set:
     - top-3 forced   : SAME rule your training used, directly comparable
                        to your training-log numbers, but methodologically
                        WRONG here — it forces exactly 3 "present" methods
                        onto a video that has only 1 (or 0) true methods,
                        guaranteeing false positives. Included ONLY so you
                        can see how misleading a naive same-metric
                        comparison would look.
     - top-1          : correct rule for single-edit videos — pick the
                        single most likely method, compare to the one truth.
     - threshold@0.5  : correct general rule; also handles 'original'
                        (0 true methods) videos properly.
   ...and the standard top-3 rule on the sequential set (matches your
   training log's val_exact_set_match exactly).
5. Saves per-method confusion matrices + a metrics comparison table/chart to
   outputs/single_vs_sequential_eval/.

CRITICAL CAVEAT — READ BEFORE TRUSTING THE NUMBERS
---------------------------------------------------
Your sequential train/val/test split is done by SOURCE video id
(data_config.yaml -> split.strategy: "by_source_id") specifically to prevent
identity leakage. The single-edit ffpp_dataset videos were almost certainly
generated from the SAME ~93 FF++ source identities used to build your
generated_videos set. If a single-edit video here shares a source identity
with a video in your TRAIN split, this is NOT a clean held-out test — the
model may have already seen that identity's face (in sequentially-edited
form) during training, which can inflate the single-edit numbers relative
to a truly novel-identity test.

This script does NOT filter by source id (it doesn't have access to your
dataset_builder.py's split assignment logic). If you can expose a
source-id -> split lookup (e.g. a column in train.csv/val.csv/test.csv, or
a function in data/dataset_builder.py), tell me and I'll add filtering so
only single-edit videos from TEST source identities are used. Until then,
treat any single-edit number that looks *better* than the sequential number
with suspicion — leakage is a likely explanation.

WHY IT MAY RUN SLOWLY / GPU shows low utilization
--------------------------------------------------
ffpp_dataset videos have no precomputed feature cache (unlike
generated_videos, which 02_precompute_cache.py already caches). So every
single-edit video goes through live frame decode + SRM + DCT extraction on
CPU before the GPU ever sees a tensor — the GPU legitimately sits idle
between batches while the CPU catches up. This is a data-pipeline
bottleneck, not a bug in this script or your model.

USAGE
-----
    cd seqdf_project/seqdf
    python scripts/evaluate_single_edit_vs_sequential.py

Rerunning after an interruption resumes automatically from cached batches.
To force a full recompute, delete outputs/single_vs_sequential_eval/logit_cache/.

Edit the CONFIG block below if your ffpp_dataset path or folder names differ.
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from sklearn.metrics import multilabel_confusion_matrix
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- reuse existing project code, unmodified ---
from training.stageA_train_set_detection import load_configs
from models.seqdf_model import SeqDFModel
from models.fusion.set_detection_head import predict_set_top_k
from data.video_dataset import SeqDeepFakeDataset
from utils.metrics import (
    per_method_accuracy,
    per_method_f1,
    exact_set_match_accuracy,
    average_metrics,
)

# --------------------------------------------------------------------------
# CONFIG — edit if paths differ on your machine
# --------------------------------------------------------------------------

cfgs = load_configs()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../seqdf
SEQDF_PARENT = os.path.dirname(PROJECT_ROOT)                                # .../seqdf_project

# TODO: confirm this matches your actual ffpp_dataset location
FFPP_ROOT = os.path.join(SEQDF_PARENT, "ffpp_dataset")

# Maps ffpp_dataset folder names -> the method codes used in data_config.yaml
FOLDER_TO_METHOD_CODE = {
    "Deepfakes": "DF",
    "Face2Face": "F2F",
    "FaceShifter": "FSh",
    "FaceSwap": "FS",
    "NeuralTextures": "NT",
}
ORIGINAL_FOLDER = "original"

METHOD_CODES = cfgs["data_config"]["methods"]  # e.g. ["DF","F2F","FSh","FS","NT"] — authoritative order
NUM_METHODS = cfgs["data_config"]["num_methods"]
assert list(FOLDER_TO_METHOD_CODE.values()) == [m for m in METHOD_CODES], (
    f"FOLDER_TO_METHOD_CODE order {list(FOLDER_TO_METHOD_CODE.values())} does not match "
    f"data_config.yaml methods order {METHOD_CODES} — fix the mapping above before trusting results."
)

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "single_vs_sequential_eval")
CACHE_DIR = os.path.join(OUT_DIR, "logit_cache")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
SINGLE_EDIT_MANIFEST_PATH = os.path.join(cfgs["paths"]["splits_dir"], "single_edit_manifest.csv")

VIDEO_EXTS = (".mp4", ".avi", ".mov")


# --------------------------------------------------------------------------
# 1. Build single-edit manifest in the schema SeqDeepFakeDataset expects
# --------------------------------------------------------------------------

def build_single_edit_manifest(ffpp_root: str) -> pd.DataFrame:
    rows = []

    for folder, code in FOLDER_TO_METHOD_CODE.items():
        folder_path = os.path.join(ffpp_root, folder)
        if not os.path.isdir(folder_path):
            print(f"WARNING: {folder_path} not found — skipping method {code}")
            continue
        method_idx = METHOD_CODES.index(code)
        for fname in sorted(os.listdir(folder_path)):
            if not fname.lower().endswith(VIDEO_EXTS):
                continue
            set_vector = [0] * NUM_METHODS
            set_vector[method_idx] = 1
            rows.append({
                "filename": fname,
                "filepath": os.path.join(folder_path, fname),
                "set_vector": ",".join(str(v) for v in set_vector),
                "m1_idx": method_idx,
                "m2_idx": -1,
                "m3_idx": -1,
                "sequence_class": -1,
                "ordering_within_set": -1,
                "video_id": os.path.splitext(fname)[0],
                "set_sorted": code,
                "true_method": code,  # extra column, harmless — SeqDeepFakeDataset ignores unknown columns
            })

    orig_path = os.path.join(ffpp_root, ORIGINAL_FOLDER)
    if os.path.isdir(orig_path):
        for fname in sorted(os.listdir(orig_path)):
            if not fname.lower().endswith(VIDEO_EXTS):
                continue
            rows.append({
                "filename": fname,
                "filepath": os.path.join(orig_path, fname),
                "set_vector": ",".join(["0"] * NUM_METHODS),
                "m1_idx": -1,
                "m2_idx": -1,
                "m3_idx": -1,
                "sequence_class": -1,
                "ordering_within_set": -1,
                "video_id": os.path.splitext(fname)[0],
                "set_sorted": "",
                "true_method": "original",
            })
    else:
        print(f"WARNING: {orig_path} not found — 'original' (0-method) videos will be excluded")

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError(f"No videos found under {ffpp_root} — check FFPP_ROOT / folder names.")
    print(f"Built single-edit manifest: {len(df)} videos "
          f"({df['true_method'].value_counts().to_dict()})")
    return df


# --------------------------------------------------------------------------
# 2. Resumable inference: cache raw logits per batch, decision-rule-agnostic
# --------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_logits(model, loader, device, amp_enabled, cache_subdir: str):
    """
    Runs inference batch-by-batch. Each batch's (logits, targets) is cached to
    its own .npz file under CACHE_DIR/cache_subdir/. On rerun, batches that
    already have a cache file are loaded from disk instead of recomputed —
    so a crash partway through only costs you the batches after the last
    completed one, not the whole run.

    Returns:
        all_logits:  (N, NUM_METHODS) float32 numpy array
        all_targets: (N, NUM_METHODS) int numpy array
    """
    batch_cache_dir = os.path.join(CACHE_DIR, cache_subdir)
    os.makedirs(batch_cache_dir, exist_ok=True)

    n_batches = len(loader)
    all_logits, all_targets = [], []

    model.eval()
    pbar = tqdm(enumerate(loader), total=n_batches, desc=f"Inference [{cache_subdir}]")
    for batch_idx, batch in pbar:
        batch_cache_path = os.path.join(batch_cache_dir, f"batch_{batch_idx:05d}.npz")

        if os.path.exists(batch_cache_path):
            cached = np.load(batch_cache_path)
            logits_np, targets_np = cached["logits"], cached["targets"]
        else:
            rgb = batch["rgb"].to(device, non_blocking=True)
            srm = batch["srm"].to(device, non_blocking=True)
            dct = batch["dct"].to(device, non_blocking=True)
            set_targets = batch["labels"]["set_vector"].to(device, non_blocking=True)

            with autocast("cuda", enabled=amp_enabled):
                outputs = model(rgb, srm, dct)
            logits = outputs["set_logits"]

            logits_np = logits.float().cpu().numpy()
            targets_np = set_targets.int().cpu().numpy()
            # cache atomically: write to temp then rename, so a crash mid-write
            # never leaves a corrupt cache file that a resume would trust
            tmp_path = batch_cache_path + ".tmp.npz"

            np.savez(tmp_path,
                    logits=logits_np,
                    targets=targets_np)

            os.replace(tmp_path, batch_cache_path)

        all_logits.append(logits_np)
        all_targets.append(targets_np)

    return np.concatenate(all_logits), np.concatenate(all_targets)


def apply_decision_rule(logits: np.ndarray, rule_name: str) -> np.ndarray:
    """Applies a named decision rule to cached logits (pure numpy/torch, no GPU forward pass needed)."""
    logits_t = torch.from_numpy(logits)
    if rule_name == "top3_forced":
        pred = predict_set_top_k(logits_t, k=3)
    elif rule_name == "top1":
        pred = predict_set_top_k(logits_t, k=1)
    elif rule_name == "threshold_0.5":
        pred = (torch.sigmoid(logits_t) > 0.5).float()
    else:
        raise ValueError(f"Unknown decision rule: {rule_name}")
    return pred.numpy().astype(int)


def compute_metrics_for_rule(preds: np.ndarray, targets: np.ndarray) -> dict:
    preds_t = torch.from_numpy(preds).float()
    targets_t = torch.from_numpy(targets).float()
    return {
        "per_method_acc": per_method_accuracy(preds_t, targets_t),
        "per_method_f1": per_method_f1(preds_t, targets_t),
        "exact_set_match_acc": exact_set_match_accuracy(preds_t, targets_t),
    }


# --------------------------------------------------------------------------
# 3. Confusion matrices + comparison plots
# --------------------------------------------------------------------------

def plot_confusion_matrices(preds, labels, title_prefix, save_path):
    cms = multilabel_confusion_matrix(labels, preds)  # (NUM_METHODS, 2, 2)
    n_cols = 3
    n_rows = int(np.ceil(NUM_METHODS / n_cols))
    fig = plt.figure(figsize=(4 * n_cols, 4 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols)

    for i, code in enumerate(METHOD_CODES):
        ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
        cm = cms[i]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{title_prefix}: {code}")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Absent", "Present"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Absent", "Present"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                         color="white" if cm[r, c] > cm.max() / 2 else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrices -> {save_path}")


def plot_metric_comparison(all_metrics: dict, save_path):
    """all_metrics: {label: metrics_dict} — one bar group per label."""
    metric_keys = ["per_method_acc", "per_method_f1", "exact_set_match_acc"]
    labels = list(all_metrics.keys())
    x = np.arange(len(metric_keys))
    width = 0.8 / len(labels)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, label in enumerate(labels):
        vals = [all_metrics[label][k] for k in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                     ha="center", fontsize=7, rotation=90)

    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(metric_keys)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Single-edit vs Sequential — Stage A performance by decision rule")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved metric comparison chart -> {save_path}")


# --------------------------------------------------------------------------
# 4. MAIN
# --------------------------------------------------------------------------

def main():
    device = torch.device(cfgs["train_config"]["device"] if torch.cuda.is_available() else "cpu")
    amp_enabled = cfgs["train_config"]["amp_enabled"] and device.type == "cuda"

    print("Loading model + checkpoint...")
    model = SeqDFModel(cfgs["model_config"]).to(device)
    ckpt_path = os.path.join(cfgs["paths"]["checkpoint_dir"], "stageA_best.pt")
    # weights_only=True: avoids the pickle-based arbitrary-code-execution surface
    # of full unpickling, and silences the FutureWarning about the upcoming
    # default change. Safe here since save_checkpoint() only ever saves a
    # plain state_dict (see torch.save(model.state_dict(), best_path) in
    # stageA_train_set_detection.py) — no custom objects to unpickle.
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded {ckpt_path}")

    dl_cfg = cfgs["data_config"]["dataloader"]

    # ---------------- single-edit set ----------------
    print("\n=== Building single-edit manifest ===")
    df_single = build_single_edit_manifest(FFPP_ROOT)
    os.makedirs(os.path.dirname(SINGLE_EDIT_MANIFEST_PATH), exist_ok=True)
    df_single.to_csv(SINGLE_EDIT_MANIFEST_PATH, index=False)
    print(f"Saved manifest -> {SINGLE_EDIT_MANIFEST_PATH}")

    single_dataset = SeqDeepFakeDataset(
        SINGLE_EDIT_MANIFEST_PATH, cfgs["paths"], cfgs["data_config"], is_train=False,
    )
    single_loader = DataLoader(
        single_dataset, batch_size=dl_cfg["batch_size"], shuffle=False,
        num_workers=dl_cfg["num_workers"], pin_memory=dl_cfg["pin_memory"], drop_last=False,
    )

    print("\n=== Running inference: SINGLE-EDIT set ===")
    print("(this is the slow part if ffpp_dataset has no feature cache — see docstring)")
    single_logits, single_targets = compute_or_load_logits(model, single_loader, device, amp_enabled, "single_edit")

    single_metrics, single_preds = {}, {}
    for rule_name in ("top3_forced", "top1", "threshold_0.5"):
        preds = apply_decision_rule(single_logits, rule_name)
        single_preds[rule_name] = preds
        single_metrics[rule_name] = compute_metrics_for_rule(preds, single_targets)
        print(f"[single-edit | {rule_name}] {json.dumps(single_metrics[rule_name], indent=2)}")
        plot_confusion_matrices(
            preds, single_targets,
            title_prefix=f"Single-edit ({rule_name})",
            save_path=os.path.join(OUT_DIR, f"confusion_single_edit_{rule_name}.png"),
        )

    # ---------------- sequential set (matches training log) ----------------
    print("\n=== Running inference: SEQUENTIAL val set ===")
    seq_csv = os.path.join(cfgs["paths"]["splits_dir"], "val.csv")
    seq_dataset = SeqDeepFakeDataset(seq_csv, cfgs["paths"], cfgs["data_config"], is_train=False)
    seq_loader = DataLoader(
        seq_dataset, batch_size=dl_cfg["batch_size"], shuffle=False,
        num_workers=dl_cfg["num_workers"], pin_memory=dl_cfg["pin_memory"], drop_last=False,
    )

    seq_logits, seq_targets = compute_or_load_logits(model, seq_loader, device, amp_enabled, "sequential")
    seq_preds = apply_decision_rule(seq_logits, "top3_forced")  # correct rule — always exactly 3 true methods
    seq_metrics = compute_metrics_for_rule(seq_preds, seq_targets)
    print(f"[sequential | top3_forced] {json.dumps(seq_metrics, indent=2)}")
    print("(this number should match your training log's final val_exact_set_match, "
          "modulo any checkpoint/data drift since training)")
    plot_confusion_matrices(
        seq_preds, seq_targets,
        title_prefix="Sequential (top3_forced)",
        save_path=os.path.join(OUT_DIR, "confusion_sequential_top3_forced.png"),
    )

    # ---------------- comparison ----------------
    comparison = {
        "single_edit_top3_forced (WRONG rule — see caveat)": single_metrics["top3_forced"],
        "single_edit_top1 (correct)": single_metrics["top1"],
        "single_edit_threshold_0.5 (correct)": single_metrics["threshold_0.5"],
        "sequential_top3_forced (correct, matches training)": seq_metrics,
    }
    comparison_df = pd.DataFrame(comparison).T
    print("\n=== COMPARISON TABLE ===")
    print(comparison_df)
    comparison_df.to_csv(os.path.join(OUT_DIR, "metrics_comparison.csv"))
    plot_metric_comparison(comparison, os.path.join(OUT_DIR, "metric_comparison.png"))

    # ---------------- bias diagnostic ----------------
    avg_pred_count = single_preds["threshold_0.5"].sum(axis=1).mean()
    print(f"\nAvg # methods predicted per single-edit video (threshold@0.5): "
          f"{avg_pred_count:.2f} (should be ~1.0 if the model isn't biased toward "
          f"always predicting multiple methods)")

    print(f"\nAll outputs saved under: {OUT_DIR}")
    print(f"Cached raw logits (safe to keep for re-analysis with different rules): {CACHE_DIR}")


if __name__ == "__main__":
    main()