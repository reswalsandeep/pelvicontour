"""
Inference utilities for PelviContour.

Given a path to a CT scan (NIfTI, .nii or .nii.gz), this module
preprocesses it exactly like the training pipeline and returns
per-voxel predicted class (0=background, 1=bladder, 2=bowel).
"""

import numpy as np
import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, EnsureTyped,
)
from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference

from .model import SPATIAL_SIZE, PIXDIM, INTENSITY_RANGE


def build_inference_transforms():
    """Same preprocessing used for validation during training."""
    return Compose([
        LoadImaged(keys=["image"], image_only=True),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=PIXDIM, mode="trilinear"),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=INTENSITY_RANGE[0], a_max=INTENSITY_RANGE[1],
            b_min=0.0, b_max=1.0, clip=True,
        ),
        EnsureTyped(keys=["image"]),
    ])


def run_inference(model, image_path: str, device: torch.device):
    """
    Runs the model on a single CT volume.

    Returns:
        pred_volume: np.ndarray of shape (H, W, D), values in {0, 1, 2}
        image_volume: np.ndarray of shape (H, W, D), the preprocessed CT
                       (0-1 scaled) used for display
    """
    transforms = build_inference_transforms()
    ds = Dataset(data=[{"image": image_path}], transform=transforms)
    loader = DataLoader(ds, batch_size=1)

    batch = next(iter(loader))
    inputs = batch["image"].to(device)

    with torch.no_grad():
        output = sliding_window_inference(inputs, SPATIAL_SIZE, 4, model)
        pred = torch.argmax(output, dim=1, keepdim=True)

    pred_volume = pred[0, 0].cpu().numpy().astype(np.uint8)
    image_volume = inputs[0, 0].cpu().numpy()

    return pred_volume, image_volume


def voxel_counts(pred_volume: np.ndarray) -> dict:
    """Returns voxel counts per class, handy for sanity-checking a prediction."""
    values, counts = np.unique(pred_volume, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))
