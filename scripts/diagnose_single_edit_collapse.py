"""
diagnose_single_edit_collapse.py

Diagnoses WHY the single-edit predictions collapsed to a near-constant
output (see evaluate_single_edit_vs_sequential.py results: model predicts
the same method for ~every video regardless of true label).

Does NOT modify any existing project file. Does NOT re-run the slow
inference — reuses the logit cache already written by
evaluate_single_edit_vs_sequential.py.

Checks, in order:
  1. LOGIT COLLAPSE CHECK (fast, uses cached logits)
     Computes per-method mean/std of raw logits ACROSS ALL VIDEOS for both
     the single-edit and sequential sets. If single-edit logits have ~0
     std per method (i.e. nearly identical for every video), that's
     definitive confirmation of collapse, independent of any content
     differences — the model literally isn't reacting to the input.

  2. VISUAL / TENSOR-STATS CHECK (slower, only a handful of videos)
     Loads a few videos from ffpp_dataset and a few from generated_videos
     through the SAME SeqDeepFakeDataset pipeline used for training/eval,
     then:
       - saves a sample RGB frame from each source as a PNG so you can
         visually compare face framing/crop/scale
       - prints min/max/mean/std for rgb/srm/dct tensors from each source,
         so you can spot extreme values, near-constant tensors, or NaNs
         that would indicate a live-extraction bug rather than a framing
         mismatch

Usage:
    cd seqdf_project/seqdf
    python scripts/diagnose_single_edit_collapse.py
"""
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.stageA_train_set_detection import load_configs
from data.video_dataset import SeqDeepFakeDataset

cfgs = load_configs()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "single_vs_sequential_eval")
CACHE_DIR = os.path.join(OUT_DIR, "logit_cache")
METHOD_CODES = cfgs["data_config"]["methods"]

DIAG_OUT_DIR = os.path.join(OUT_DIR, "diagnostics")
os.makedirs(DIAG_OUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# 1. Logit collapse check (uses existing cache, no re-inference needed)
# --------------------------------------------------------------------------

def load_cached_logits(cache_subdir: str):
    batch_dir = os.path.join(CACHE_DIR, cache_subdir)
    if not os.path.isdir(batch_dir):
        print(f"  No cache found at {batch_dir} — run evaluate_single_edit_vs_sequential.py first.")
        return None
    files = sorted(f for f in os.listdir(batch_dir) if f.endswith(".npz"))
    if not files:
        print(f"  Cache dir {batch_dir} exists but is empty.")
        return None
    all_logits = []
    for f in files:
        data = np.load(os.path.join(batch_dir, f))
        all_logits.append(data["logits"])
    return np.concatenate(all_logits)


def check_logit_collapse():
    print("=" * 70)
    print("STEP 1: Logit collapse check (from cached inference results)")
    print("=" * 70)

    single_logits = load_cached_logits("single_edit")
    seq_logits = load_cached_logits("sequential")

    for name, logits in [("single-edit", single_logits), ("sequential", seq_logits)]:
        if logits is None:
            continue
        print(f"\n[{name}] {logits.shape[0]} videos, logits shape {logits.shape}")
        means = logits.mean(axis=0)
        stds = logits.std(axis=0)
        for i, code in enumerate(METHOD_CODES):
            flag = "  <-- NEAR-CONSTANT (collapsed)" if stds[i] < 0.05 else ""
            print(f"  {code:5s}  mean={means[i]:+.4f}  std={stds[i]:.4f}{flag}")

    if single_logits is not None:
        avg_std = single_logits.std(axis=0).mean()
        print(f"\nAverage per-method logit std across single-edit videos: {avg_std:.4f}")
        if avg_std < 0.05:
            print(">>> CONFIRMED: logits barely change across single-edit videos.")
            print(">>> The model is not reacting to per-video content on this data source.")
            print(">>> This points to a preprocessing/distribution-shift issue, not just weak accuracy.")
        else:
            print(">>> Logits DO vary across videos — collapse is less likely; the low accuracy")
            print(">>> may be genuine generalization failure rather than a pipeline artifact.")


# --------------------------------------------------------------------------
# 2. Visual + tensor-stats check
# --------------------------------------------------------------------------

def describe_tensor(name: str, t: torch.Tensor):
    t = t.float()
    print(f"    {name:5s} shape={tuple(t.shape)}  "
          f"min={t.min().item():+.4f}  max={t.max().item():+.4f}  "
          f"mean={t.mean().item():+.4f}  std={t.std().item():.4f}  "
          f"has_nan={torch.isnan(t).any().item()}  has_inf={torch.isinf(t).any().item()}")


def save_sample_frame(rgb_clip: torch.Tensor, save_path: str, title: str):
    """rgb_clip: (T, 3, H, W) float in [0,1]. Saves frame 0 as a PNG."""
    frame = rgb_clip[0].permute(1, 2, 0).clamp(0, 1).numpy()  # (H, W, 3)
    plt.figure(figsize=(5, 5))
    plt.imshow(frame)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"    Saved sample frame -> {save_path}")


def inspect_samples(manifest_csv: str, source_label: str, n_samples: int = 3):
    print(f"\n--- Inspecting {n_samples} sample(s) from: {source_label} ---")
    print(f"    manifest: {manifest_csv}")

    if not os.path.exists(manifest_csv):
        print(f"    Manifest not found, skipping.")
        return

    dataset = SeqDeepFakeDataset(manifest_csv, cfgs["paths"], cfgs["data_config"], is_train=False)
    n = min(n_samples, len(dataset))
    for i in range(n):
        item = dataset[i]
        print(f"  Video: {item.get('filename', '?')}")
        describe_tensor("rgb", item["rgb"])
        describe_tensor("srm", item["srm"])
        describe_tensor("dct", item["dct"])

        safe_source = source_label.replace(" ", "_").lower()
        save_sample_frame(
            item["rgb"],
            os.path.join(DIAG_OUT_DIR, f"sample_frame_{safe_source}_{i}.png"),
            title=f"{source_label} — {item.get('filename', '')}",
        )


def visual_and_stats_check():
    print("\n" + "=" * 70)
    print("STEP 2: Visual + tensor-stats check (a few videos per source)")
    print("=" * 70)
    print("Look at the saved PNGs side by side — check whether the face fills")
    print("a similar portion of the frame in both, or whether single-edit")
    print("frames show a small face in a large background the model never")
    print("trained on. Also compare the rgb/srm/dct stat ranges below —")
    print("wildly different ranges (or NaN/Inf) point to a live-extraction bug")
    print("rather than a framing mismatch.\n")

    single_edit_manifest = os.path.join(cfgs["paths"]["splits_dir"], "single_edit_manifest.csv")
    seq_val_manifest = os.path.join(cfgs["paths"]["splits_dir"], "val.csv")

    inspect_samples(single_edit_manifest, "single-edit (ffpp_dataset)", n_samples=3)
    inspect_samples(seq_val_manifest, "sequential (generated_videos)", n_samples=3)


if __name__ == "__main__":
    check_logit_collapse()
    visual_and_stats_check()
    print(f"\nAll diagnostic PNGs saved under: {DIAG_OUT_DIR}")
    print("Please share those PNGs (or describe what you see) so we can confirm the root cause.")