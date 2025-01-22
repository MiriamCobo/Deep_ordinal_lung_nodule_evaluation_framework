import os
import nrrd
import numpy as np
import pandas as pd
from tqdm import trange
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityRanged,
    CropForegroundd,
    BoundingRectd,
    SpatialCropd,
    Rotate90d,
    Flipd,
    Resized,
)
from monai.data import Dataset, GridPatchDataset, PatchIterd, DataLoader
from monai.utils import set_determinism
import torch

def load_lungAmbition(df_merged, batch_size, spatial_size=[48, 48, 48], padding=[1, 1, 1], shuffle=False):
    """
    Load and preprocess nrrd data and corresponding masks from folders using MONAI.
    
    Parameters:
    - df_merged: DataFrame containing paths to images and masks.
    - spatial_size: Tuple (height, width, depth) to resize in 3D.
    - padding: Number of pixels for bounding box padding.
    - pad_depth: Boolean flag to decide padding along depth (z-axis).
    
    Returns:
    - processed_data: Dictionary with resized images, masks, and IDs.
    """
    data_list = []

    for _, row in df_merged.iterrows():
        if len(row['SEG_Files']) > 0:
            img_path = row['NRRD_File'].replace('tenerife/', '')
            for seg_file in row['SEG_Files']:
                seg_path = seg_file.replace('tenerife/', '')
                data_list.append({
                    "image": img_path,
                    "seg": seg_path,
                    "mal": row["Malignancy"],
                    "id": row["ID_proteinData"],
                    "seg_path": seg_path
                })
    # Define MONAI transforms
    transforms = [
        LoadImaged(keys=["image", "seg"]),
        EnsureChannelFirstd(keys=["image", "seg"]),
        Rotate90d(keys=["image", "seg"], k=3, spatial_axes=(0, 1)),
        Flipd(keys=["image", "seg"], spatial_axis=1),
        CropForegroundd(keys=["image", "seg"], source_key="seg", k_divisible=1, margin=padding),
        ScaleIntensityRanged(keys=["image"], a_min=-1400, a_max=400, b_min=0.0, b_max=1.0, clip=True),
        Resized(keys=["image", "seg"], spatial_size=spatial_size)
    ]

    # Create a dataset and loader for 3D preprocessing
    # dataset = Dataset(data=data_list, transform=transforms)
    # loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # for 3D preprocessing
    ds = Dataset(data=data_list, transform=transforms)

    loader = DataLoader(
        ds,
        batch_size=batch_size, 
        num_workers=2,  # Number of worker threads
        pin_memory=torch.cuda.is_available(),
        shuffle=shuffle
    )
    
    return loader