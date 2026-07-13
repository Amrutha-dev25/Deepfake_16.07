"""
PyTorch Dataset serving (RGB clip, SRM clip, DCT clip, labels) tuples.

Uses the precomputed disk cache (data/preprocessing/cache_features.py) when available
and configured on in configs/paths.yaml; otherwise extracts everything live from the
raw .mp4 on each call (much slower - fine for quick testing, not for real training).
"""
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import yaml
import torchvision.transforms.functional as TF

from data.frame_sampler import sample_frame_indices, extract_frames_at_indices
from data.preprocessing.srm_filters import extract_srm_residual_batch
from data.preprocessing.dct_features import extract_dct_energy_map_batch


class VideoClipAugmentor:
    """
    Train-only augmentation applied per-clip (same random parameters shared across
    all T frames of a clip, so temporal consistency is preserved - flickering
    per-frame-random augmentation would itself become a spurious cue for the model).

    Geometric transforms (horizontal flip, resized crop) are applied to RGB, SRM,
    and DCT alike, since all 3 streams are spatially aligned per frame and must
    stay aligned after augmentation.

    Color jitter and Gaussian blur are RGB-ONLY: SRM residuals and DCT energy maps
    are not natural images - they encode noise/frequency statistics that color
    jitter or blur would corrupt, destroying exactly the forensic signal those
    two streams exist to capture.
    """

    def __init__(self, resize_to, hflip_p: float = 0.5, crop_scale=(0.8, 1.0),
                 color_jitter_p: float = 0.5, blur_p: float = 0.2):
        self.resize_to = resize_to
        self.hflip_p = hflip_p
        self.crop_scale = crop_scale
        self.color_jitter_p = color_jitter_p
        self.blur_p = blur_p

    def __call__(self, rgb: torch.Tensor, srm: torch.Tensor, dct: torch.Tensor):
        """
        Args:
            rgb, srm, dct: each (T, 3, H, W) float tensors
        Returns:
            augmented (rgb, srm, dct), same shapes
        """
        T, C, H, W = rgb.shape
        do_flip = random.random() < self.hflip_p

        i, j, crop_h, crop_w = self._sample_crop_params(H, W)
        do_jitter = random.random() < self.color_jitter_p
        do_blur = random.random() < self.blur_p
        brightness, contrast, saturation, hue = self._sample_jitter_params()

        rgb_frames, srm_frames, dct_frames = [], [], []
        for t in range(T):
            r, s, d = rgb[t], srm[t], dct[t]

            # --- geometric: applied identically to all 3 streams ---
            r = TF.resized_crop(r, i, j, crop_h, crop_w, list(self.resize_to), antialias=True)
            s = TF.resized_crop(s, i, j, crop_h, crop_w, list(self.resize_to), antialias=True)
            d = TF.resized_crop(d, i, j, crop_h, crop_w, list(self.resize_to), antialias=True)
            if do_flip:
                r = TF.hflip(r)
                s = TF.hflip(s)
                d = TF.hflip(d)

            # --- photometric: RGB only ---
            if do_jitter:
                r = TF.adjust_brightness(r, brightness)
                r = TF.adjust_contrast(r, contrast)
                r = TF.adjust_saturation(r, saturation)
                r = TF.adjust_hue(r, hue)
            if do_blur:
                r = TF.gaussian_blur(r, kernel_size=[3, 3], sigma=[0.1, 1.5])

            rgb_frames.append(r)
            srm_frames.append(s)
            dct_frames.append(d)

        return torch.stack(rgb_frames), torch.stack(srm_frames), torch.stack(dct_frames)

    def _sample_crop_params(self, H, W):
        scale = random.uniform(*self.crop_scale)
        crop_h = max(1, int(round(H * (scale ** 0.5))))
        crop_w = max(1, int(round(W * (scale ** 0.5))))
        crop_h, crop_w = min(crop_h, H), min(crop_w, W)
        i = random.randint(0, H - crop_h)
        j = random.randint(0, W - crop_w)
        return i, j, crop_h, crop_w

    def _sample_jitter_params(self):
        brightness = random.uniform(0.8, 1.2)
        contrast = random.uniform(0.8, 1.2)
        saturation = random.uniform(0.8, 1.2)
        hue = random.uniform(-0.05, 0.05)
        return brightness, contrast, saturation, hue


class SeqDeepFakeDataset(Dataset):
    def __init__(self, split_csv_path: str, paths_cfg: dict, data_cfg: dict, is_train: bool = False):
        """
        Args:
            split_csv_path: path to train.csv / val.csv / test.csv (from dataset_builder.py)
            paths_cfg: loaded configs/paths.yaml dict
            data_cfg: loaded configs/data_config.yaml dict
            is_train: if True, applies the train-only augmentation pipeline below.
                      val/test always pass is_train=False and are left unchanged,
                      so validation numbers stay a clean measure of real performance.
        """
        self.df = pd.read_csv(split_csv_path)
        self.paths_cfg = paths_cfg
        self.data_cfg = data_cfg
        self.use_cache = paths_cfg.get("use_feature_cache", True)
        self.cache_dir = paths_cfg.get("feature_cache_dir", None)
        self.resize_to = tuple(data_cfg["frame_sampling"]["resize_to"])
        self.num_frames = data_cfg["frame_sampling"]["num_frames"]
        self.sample_method = data_cfg["frame_sampling"]["method"]

        self.is_train = is_train
        aug_cfg = data_cfg.get("augmentation", {})
        self.augmentor = VideoClipAugmentor(
            resize_to=self.resize_to,
            hflip_p=aug_cfg.get("hflip_p", 0.5),
            crop_scale=tuple(aug_cfg.get("crop_scale", (0.8, 1.0))),
            color_jitter_p=aug_cfg.get("color_jitter_p", 0.5),
            blur_p=aug_cfg.get("blur_p", 0.2),
        ) if is_train else None

    def __len__(self):
        return len(self.df)

    def _load_from_cache(self, row) -> dict:
        cache_path = os.path.join(self.cache_dir, row["filename"].replace(".mp4", ".pt"))
        return torch.load(cache_path, weights_only=False)

    def _load_live(self, row) -> dict:
        indices = sample_frame_indices(row["filepath"], num_frames=self.num_frames, method=self.sample_method)
        rgb_frames = extract_frames_at_indices(row["filepath"], indices, resize_to=self.resize_to)
        srm_frames = extract_srm_residual_batch(rgb_frames)
        dct_frames = extract_dct_energy_map_batch(rgb_frames, output_size=self.resize_to)
        return {
            "rgb": torch.from_numpy(rgb_frames),
            "srm": torch.from_numpy(srm_frames),
            "dct": torch.from_numpy(dct_frames),
        }

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        cache_path = None
        if self.use_cache and self.cache_dir:
            cache_path = os.path.join(self.cache_dir, row["filename"].replace(".mp4", ".pt"))

        if cache_path and os.path.exists(cache_path):
            data = self._load_from_cache(row)
            rgb, srm, dct = data["rgb"], data["srm"], data["dct"]
        else:
            data = self._load_live(row)
            rgb, srm, dct = data["rgb"], data["srm"], data["dct"]

        # RGB comes in as uint8 (T,H,W,3) -> normalize to [0,1] float, channel-first (T,3,H,W)
        rgb = rgb.float() / 255.0
        rgb = rgb.permute(0, 3, 1, 2)  # (T, 3, H, W)

        # SRM and DCT are already float32, normalized at extraction time
        srm = srm.permute(0, 3, 1, 2) if srm.dim() == 4 else srm  # (T, 3, H, W)
        dct = dct.permute(0, 3, 1, 2) if dct.dim() == 4 else dct  # (T, 3, H, W)

        if self.is_train and self.augmentor is not None:
            rgb, srm, dct = self.augmentor(rgb, srm, dct)

        set_vector = torch.tensor(
            [int(v) for v in str(row["set_vector"]).split(",")], dtype=torch.float32
        )  # (5,) multi-hot, e.g. [1,1,0,1,0] - PRIMARY label for Stage A

        labels = {
            "m1_idx": torch.tensor(row["m1_idx"], dtype=torch.long),
            "m2_idx": torch.tensor(row["m2_idx"], dtype=torch.long),
            "m3_idx": torch.tensor(row["m3_idx"], dtype=torch.long),
            "sequence_class": torch.tensor(row["sequence_class"], dtype=torch.long),
            "set_vector": set_vector,
            "ordering_within_set": torch.tensor(row["ordering_within_set"], dtype=torch.long),  # used by Stage B only
        }

        return {
            "rgb": rgb, "srm": srm, "dct": dct,
            "labels": labels,
            "video_id": row["video_id"],
            "filename": row["filename"],
            "set_sorted": row["set_sorted"],
        }


def build_dataloaders(paths_cfg: dict, data_cfg: dict):
    """Convenience function: builds train/val/test DataLoaders from the split CSVs."""
    from torch.utils.data import DataLoader

    loaders = {}
    for split in ["train", "val", "test"]:
        csv_path = os.path.join(paths_cfg["splits_dir"], f"{split}.csv")
        dataset = SeqDeepFakeDataset(csv_path, paths_cfg, data_cfg, is_train=(split == "train"))
        loaders[split] = DataLoader(
            dataset,
            batch_size=data_cfg["dataloader"]["batch_size"],
            shuffle=(split == "train"),
            num_workers=data_cfg["dataloader"]["num_workers"],
            pin_memory=data_cfg["dataloader"]["pin_memory"],
            drop_last=(split == "train"),
        )
    return loaders


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, "configs", "paths.yaml")) as f:
        paths_cfg = yaml.safe_load(f)
    with open(os.path.join(base, "configs", "data_config.yaml")) as f:
        data_cfg = yaml.safe_load(f)

    loaders = build_dataloaders(paths_cfg, data_cfg)
    batch = next(iter(loaders["train"]))
    print("RGB shape:", batch["rgb"].shape)
    print("SRM shape:", batch["srm"].shape)
    print("DCT shape:", batch["dct"].shape)
    print("Labels:", {k: v.shape for k, v in batch["labels"].items()})