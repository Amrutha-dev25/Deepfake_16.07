"""
ieee_multistream_visualization.py

Generates an IEEE publication-quality figure visualizing the full 16-frame
multi-stream input (RGB face crop, SRM residual map, DCT energy map).

Frames are split into two parallel panels (Frames 1-8 and Frames 9-16) to ensure
sufficient spatial resolution for inspection of micro-texture artifacts.
"""
import os
from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

# ============================================================
# Configuration
# ============================================================

CACHE_FILE: str = r"C:\Users\Student\Desktop\seqdf_project\seqdf_cache\000_DF_F2F_FS.pt"

REQUIRED_KEYS: Tuple[str, ...] = ("rgb", "srm", "dct", "label")
EXPECTED_SHAPE: Tuple[int, int, int, int] = (16, 224, 224, 3)
NUM_FRAMES: int = 16

OUTPUT_600DPI: str = "publication_multistream_600dpi.png"
OUTPUT_1200DPI: str = "publication_multistream_1200dpi.png"

FACE_MASK_THRESHOLD: int = 8  
PERCENTILE_LOW: float = 1.0
PERCENTILE_HIGH: float = 99.0


# ============================================================
# Validation helpers
# ============================================================

def verify_cache_file(path: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cache file not found: {path}")


def verify_keys(data: dict, required_keys: Tuple[str, ...]) -> None:
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise KeyError(f"Cache file is missing required key(s): {missing}")


def verify_shape(tensor: torch.Tensor, expected_shape: Tuple[int, ...], name: str) -> None:
    actual_shape = tuple(tensor.shape)
    if actual_shape != expected_shape:
        raise ValueError(f"Tensor '{name}' has shape {actual_shape}, expected {expected_shape}.")


# ============================================================
# Image processing helpers
# ============================================================

def compute_face_bbox(rgb_frame: np.ndarray, threshold: int = FACE_MASK_THRESHOLD) -> Tuple[int, int, int, int]:
    height, width = rgb_frame.shape[:2]
    
    if rgb_frame.ndim == 2 or (rgb_frame.ndim == 3 and rgb_frame.shape[2] == 1):
        gray = rgb_frame.squeeze()
    else:
        if rgb_frame.shape[2] > 3:
            rgb_frame = rgb_frame[:, :, :3]
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    nonzero_points = cv2.findNonZero(mask)
    if nonzero_points is None:
        return 0, 0, width, height

    x, y, w, h = cv2.boundingRect(nonzero_points)
    return x, y, x + w, y + h


def crop_to_bbox(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]


def normalize_percentile(image: np.ndarray, low: float = PERCENTILE_LOW, high: float = PERCENTILE_HIGH) -> np.ndarray:
    image = image.astype(np.float32)
    low_val = np.percentile(image, low)
    high_val = np.percentile(image, high)

    if high_val <= low_val:
        return np.zeros_like(image)

    clipped = np.clip(image, low_val, high_val)
    return (clipped - low_val) / (high_val - low_val)


def prepare_rgb_for_display(frame: np.ndarray) -> np.ndarray:
    frame = frame.astype(np.float32)
    if frame.max() > 1.5:
        return np.clip(frame, 0, 255).astype(np.uint8)
    return np.clip(frame, 0.0, 1.0)


def compute_dct_energy(dct_frame: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(dct_frame), axis=2)


def compute_srm_gray(srm_frame: np.ndarray) -> np.ndarray:
    if srm_frame.ndim == 3:
        return srm_frame.mean(axis=2)
    return srm_frame


# ============================================================
# Figure construction
# ============================================================

def build_figure(rgb: np.ndarray, srm: np.ndarray, dct: np.ndarray) -> Figure:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 11,
    })

    fig = plt.figure(figsize=(7.1, 8.8))
    outer_gs = fig.add_gridspec(2, 1, hspace=0.55, right=0.88, left=0.22, top=0.92, bottom=0.05)
    
    # FIX: Slice index 0 here so a single frame is sent for bbox extraction
    bbox = compute_face_bbox(rgb[0].astype(np.uint8))
    dct_energy_im = None  

    for panel_idx in range(2):
        frame_offset = panel_idx * 8  
        inner_gs = outer_gs[panel_idx].subgridspec(3, 8, wspace=0.06, hspace=0.06)
        
        for local_col in range(8):
            frame_idx = frame_offset + local_col
            
            rgb_frame = crop_to_bbox(rgb[frame_idx], bbox)
            srm_frame = crop_to_bbox(srm[frame_idx], bbox)
            dct_frame = crop_to_bbox(dct[frame_idx], bbox)

            rgb_display = prepare_rgb_for_display(rgb_frame)
            srm_gray = compute_srm_gray(srm_frame)
            dct_display = normalize_percentile(compute_dct_energy(dct_frame))

            ax_rgb = fig.add_subplot(inner_gs[0, local_col])
            ax_srm = fig.add_subplot(inner_gs[1, local_col])
            ax_dct = fig.add_subplot(inner_gs[2, local_col])

            ax_rgb.imshow(rgb_display, interpolation='nearest')
            
            srm_vmax = np.percentile(np.abs(srm_gray), 99)
            if srm_vmax <= 0:
                srm_vmax = 1e-5
            ax_srm.imshow(srm_gray, cmap="gray", vmin=-srm_vmax, vmax=srm_vmax, interpolation='nearest')
            
            dct_energy_im = ax_dct.imshow(dct_display, cmap="inferno", vmin=0, vmax=1, interpolation='nearest')

            for ax in (ax_rgb, ax_srm, ax_dct):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("black")
                    spine.set_linewidth(0.5)

            if panel_idx == 0:
                ax_rgb.set_title(f"Frame {frame_idx + 1}", fontsize=9, pad=5)
            else:
                ax_dct.set_xlabel(f"Frame {frame_idx + 1}", fontsize=9, labelpad=4)

            if local_col == 0:
                ax_rgb.set_ylabel("(a) RGB Face Crop", fontsize=15, fontweight="bold", rotation=0, ha="right", va="center", labelpad=12)
                ax_srm.set_ylabel("(b) SRM Residual Map", fontsize=15, fontweight="bold", rotation=0, ha="right", va="center", labelpad=12)
                ax_dct.set_ylabel("(c) DCT Energy Map", fontsize=15, fontweight="bold", rotation=0, ha="right", va="center", labelpad=12)

    cbar_ax = fig.add_axes([0.91, 0.12, 0.02, 0.70])
    cbar = fig.colorbar(dct_energy_im, cax=cbar_ax)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label("Normalized DCT Energy", fontsize=11, labelpad=6)

    fig.suptitle(
        "Representative Multi-stream Inputs Used for Sequential Deepfake Detection",
        fontsize=16,
        fontweight="bold",
        y=0.97,
    )
    
    return fig


# ============================================================
# Main runner execution block
# ============================================================

if __name__ == "__main__":
    try:
        print("[1/4] Verifying cache source file...")
        verify_cache_file(CACHE_FILE)
        
        print("[2/4] Loading Torch tensor dict package safely...")
        checkpoint = torch.load(CACHE_FILE, map_location="cpu", weights_only=True)
        verify_keys(checkpoint, REQUIRED_KEYS)
        
        rgb_data = checkpoint["rgb"].numpy()
        srm_data = checkpoint["srm"].numpy()
        dct_data = checkpoint["dct"].numpy()
        
        print("[3/4] Constructing optimized grid visualization figure canvas...")
        generated_figure = build_figure(rgb_data, srm_data, dct_data)
        
        print("[4/4] Writing output rendering targets to disk...")
        generated_figure.savefig(OUTPUT_600DPI, dpi=600, bbox_inches="tight")
        print(f"  -> Saved 600 DPI master: {OUTPUT_600DPI}")
        
        generated_figure.savefig(OUTPUT_1200DPI, dpi=1200, bbox_inches="tight")
        print(f"  -> Saved 1200 DPI archival master: {OUTPUT_1200DPI}")
        
        plt.close(generated_figure)
        print("Pipeline sequence executed successfully. Ready for submission.")
        
    except Exception as error_context:
        print(f"\n[Execution Failure Error]: {str(error_context)}")