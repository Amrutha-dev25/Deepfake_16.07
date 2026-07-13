"""
check_backbone_learning.py

Tests whether each model component (rgb_backbone, srm_backbone, dct_backbone,
fusion, set_head) actually moved away from its random initialization during
training, or whether it's still effectively at (or near) its starting point.

Rationale: the diagnostic script just run showed that your trained model's
output logits are near-constant across ~6800 videos from two different
sources (single-edit AND your own held-out sequential val set). A model
whose backbones never received meaningful gradient updates (e.g. due to a
freeze/unfreeze bug, or backbone learning rates configured too low) will
learn only to fit its output head's bias to the label marginal distribution,
producing exactly this symptom: plausible-looking but content-independent
predictions.

This script does NOT need training to be re-run. It just diffs the trained
checkpoint's state_dict against a freshly re-initialized model of the same
architecture, per component, and reports what fraction of each component's
weight magnitude is unchanged from initialization.

Does NOT modify any existing project file.

Usage:
    cd seqdf_project/seqdf
    python scripts/check_backbone_learning.py
"""
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.stageA_train_set_detection import load_configs
from models.seqdf_model import SeqDFModel

cfgs = load_configs()
device = torch.device("cpu")  # comparison is just arithmetic on weights, CPU is fine and avoids GPU contention

CHECKPOINT_PATH = os.path.join(cfgs["paths"]["checkpoint_dir"], "stageA_best.pt")

# Components we expect on the model — matches build_optimizer_and_scheduler()
# in stageA_train_set_detection.py (rgb/srm/dct backbones, fusion, set_head)
COMPONENT_NAMES = ["rgb_backbone", "srm_backbone", "dct_backbone", "fusion", "set_head"]


def component_param_stats(model, component_name):
    """Returns {param_name: tensor} for all parameters under model.<component_name>."""
    component = getattr(model, component_name)
    return {f"{component_name}.{n}": p.detach().clone() for n, p in component.named_parameters()}


def main():
    print("Building a FRESHLY INITIALIZED model (random weights, same architecture)...")
    fresh_model = SeqDFModel(cfgs["model_config"]).to(device)
    fresh_model.eval()

    print(f"Loading TRAINED checkpoint: {CHECKPOINT_PATH}")
    trained_model = SeqDFModel(cfgs["model_config"]).to(device)
    trained_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    trained_model.eval()

    print("\n" + "=" * 78)
    print(f"{'Component':<16}{'FreshNorm':>14}{'TrainedNorm':>14}{'DiffNorm':>14}{'DiffRatio':>14}   Verdict")
    print("=" * 78)

    for comp in COMPONENT_NAMES:
        fresh_params = component_param_stats(fresh_model, comp)
        trained_params = component_param_stats(trained_model, comp)

        fresh_flat = torch.cat([p.flatten() for p in fresh_params.values()])
        trained_flat = torch.cat([p.flatten() for p in trained_params.values()])

        fresh_norm = fresh_flat.norm().item()
        trained_norm = trained_flat.norm().item()
        diff_norm = (trained_flat - fresh_flat).norm().item()
        # ratio of how much the weights moved, relative to their random-init scale
        # ~0    -> barely moved from initialization (suspicious: didn't train)
        # ~1+   -> moved by roughly its own scale or more (plausible real training)
        diff_ratio = diff_norm / (fresh_norm + 1e-8)

        if diff_ratio < 0.05:
            verdict = "<-- BARELY MOVED (likely frozen / dead LR / not training)"
        elif diff_ratio < 0.3:
            verdict = "<-- moved a little (weak learning signal)"
        else:
            verdict = "OK (moved substantially)"

        print(f"{comp:<16}{fresh_norm:>14.4f}{trained_norm:>14.4f}{diff_norm:>14.4f}{diff_ratio:>14.4f}   {verdict}")

    print("=" * 78)
    print("\nInterpretation:")
    print("  - If rgb_backbone / srm_backbone / dct_backbone show 'BARELY MOVED' while")
    print("    set_head shows 'OK', that confirms the backbones never learned features —")
    print("    the head is fitting the label marginal distribution using near-random")
    print("    backbone features, which produces exactly the near-constant-logit symptom")
    print("    seen in the previous diagnostic. Likely cause: a freeze/unfreeze bug, or")
    print("    rgb_lr/srm_lr/dct_lr set too low in configs/train_config.yaml.")
    print("  - If ALL components show 'BARELY MOVED', something more fundamental is off")
    print("    (e.g. gradients not reaching the optimizer at all, or the wrong checkpoint")
    print("    was loaded/saved).")
    print("  - If all components show 'OK' but logits still collapsed, the issue is more")
    print("    likely architectural (e.g. a wiring bug where backbone outputs don't")
    print("    actually reach the fusion/head correctly) rather than an LR/freeze issue —")
    print("    in that case, please share models/seqdf_model.py so we can check the wiring.")


if __name__ == "__main__":
    main()