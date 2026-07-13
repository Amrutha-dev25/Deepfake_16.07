"""
probe_gradient_flow.py

Fast, definitive test: does gradient actually reach rgb_backbone / srm_backbone
at all, on a completely FRESH model, using one synthetic batch?

Why this test matters: check_backbone_learning.py already showed that after a
full 30-epoch run, rgb_backbone is bit-identical to its random init and
srm_backbone barely moved, while dct_backbone/fusion/set_head trained
normally. That's consistent with either (a) a training-dynamics issue specific
to those two backbones (unlikely, since freeze/unfreeze and LR setup treat all
three identically), or (b) a structural wiring bug — most likely in
FusionMLP.forward() — that never actually routes rgb_emb/srm_emb into the
computation graph that produces the loss.

This script tells them apart in seconds: it builds a brand-new (untrained)
model, does ONE forward + backward pass on random tensors of the correct
shape, and checks each component's gradient norm directly. Training dynamics
(LR, freeze schedule, data, epochs) play no role here at all — if gradient is
already zero/missing on a fresh model after one backward pass, the cause is
structural, in the forward-pass wiring, not anything that happened over 30
epochs of training.

Does NOT modify any existing project file. Does NOT need real video data or
a trained checkpoint.

Usage:
    cd seqdf_project/seqdf
    python scripts/probe_gradient_flow.py
"""
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.stageA_train_set_detection import load_configs
from models.seqdf_model import SeqDFModel

cfgs = load_configs()
device = torch.device("cpu")  # structural test only, no need for GPU

COMPONENT_NAMES = ["rgb_backbone", "srm_backbone", "dct_backbone", "fusion", "set_head"]


def grad_norm_for_component(model, component_name):
    component = getattr(model, component_name)
    grads = [p.grad for p in component.parameters() if p.grad is not None]
    n_params_total = sum(1 for _ in component.parameters())
    n_params_with_grad = len(grads)
    if not grads:
        return None, n_params_with_grad, n_params_total
    flat = torch.cat([g.flatten() for g in grads])
    return flat.norm().item(), n_params_with_grad, n_params_total


def main():
    print("Building a FRESH model (random init, untrained)...")
    model = SeqDFModel(cfgs["model_config"]).to(device)
    model.train()
    # explicitly ensure nothing is frozen for this test, regardless of any
    # freeze/unfreeze call order elsewhere - we want a clean structural read
    for p in model.parameters():
        p.requires_grad = True

    # build a synthetic batch matching the shapes SeqDeepFakeDataset produces:
    # (B, T, 3, H, W), see data/video_dataset.py
    frame_cfg = cfgs["data_config"]["frame_sampling"]
    T = frame_cfg["num_frames"]
    H, W = frame_cfg["resize_to"]
    B = 2

    torch.manual_seed(0)
    rgb = torch.randn(B, T, 3, H, W, device=device)
    srm = torch.randn(B, T, 3, H, W, device=device)
    dct = torch.randn(B, T, 3, H, W, device=device)

    print(f"Running one forward + backward pass on synthetic input "
          f"(B={B}, T={T}, H={H}, W={W})...")
    outputs = model(rgb, srm, dct)
    loss = outputs["set_logits"].sum()
    loss.backward()

    print("\n" + "=" * 78)
    print(f"{'Component':<16}{'GradNorm':>14}{'Params w/ grad':>18}{'Total params':>16}   Verdict")
    print("=" * 78)

    for comp in COMPONENT_NAMES:
        norm, n_with_grad, n_total = grad_norm_for_component(model, comp)
        if norm is None:
            verdict = "<-- NO GRADIENT AT ALL (structural bug, not a training-dynamics issue)"
            norm_str = "None"
        elif norm < 1e-8:
            verdict = "<-- ZERO gradient (structural bug, not a training-dynamics issue)"
            norm_str = f"{norm:.2e}"
        else:
            verdict = "OK (gradient reaches this component)"
            norm_str = f"{norm:.4f}"
        print(f"{comp:<16}{norm_str:>14}{n_with_grad:>18}{n_total:>16}   {verdict}")

    print("=" * 78)
    print("\nInterpretation:")
    print("  - If rgb_backbone / srm_backbone show 'NO GRADIENT' or 'ZERO gradient' HERE")
    print("    (on a fresh, untrained model, one single backward pass), that proves the")
    print("    problem is structural — almost certainly in FusionMLP.forward() not")
    print("    actually using rgb_emb/srm_emb in the computation that reaches the loss.")
    print("    This is NOT a learning-rate, freeze-schedule, or data issue.")
    print("  - If all components show 'OK' here, but check_backbone_learning.py still")
    print("    showed rgb/srm frozen after real training, the bug is more likely")
    print("    dynamics-related (e.g. gradient vanishing specifically under AMP/fp16,")
    print("    or a subtlety in how the real data batches interact with these backbones)")
    print("    rather than a simple wiring bug — share configs/train_config.yaml's")
    print("    amp_enabled behavior and we'll dig further.")


if __name__ == "__main__":
    main()