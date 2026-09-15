"""
Model definition for PelviContour.

This is the SAME architecture used in the training notebook
(notebooks/PelviContour_Training.ipynb). Keeping it in one shared
place means the app and the training code can never drift apart.
"""

import torch
from monai.networks.nets import UNet
from monai.networks.layers import Norm

# Class map used everywhere in this project
BACKGROUND, BLADDER, BOWEL = 0, 1, 2
CLASS_NAMES = {BACKGROUND: "Background", BLADDER: "Bladder", BOWEL: "Bowel"}

# These must match what the model was trained with
SPATIAL_SIZE = (64, 64, 64)          # sliding-window patch size
PIXDIM = (1.5, 1.5, 2.0)             # voxel spacing used in preprocessing
INTENSITY_RANGE = (-200, 300)        # HU window used in preprocessing


def build_model(device: torch.device) -> UNet:
    """Builds the 3D U-Net with the exact same config used for training."""
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,  # background, bladder, bowel
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    ).to(device)
    return model


def load_trained_model(checkpoint_path: str, device: torch.device) -> UNet:
    """Loads trained weights into a fresh model and sets it to eval mode."""
    model = build_model(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model
