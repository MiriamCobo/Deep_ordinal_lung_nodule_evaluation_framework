import os
import nrrd
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import zoom
import torch
from torch.utils.data import Dataset, DataLoader

def calculate_centroid(mask):
    """
    Calculate the centroid of a 2D binary mask.
    
    Args:
        mask (numpy.ndarray): 2D binary mask (height, width).
    
    Returns:
        tuple: (y, x) centroid coordinates, or None if no lesion is found.
    """
    coords = np.argwhere(mask > 0)  # Get coordinates of lesion pixels
    if len(coords) == 0:
        return None  # No lesion detected
    centroid = coords.mean(axis=0)  # Compute mean position
    return tuple(centroid.astype(int))  # Convert to integer pixel coordinates

def scale_intensity_range(image, a_min, a_max, b_min, b_max, clip=True):
    image = (image - a_min) / (a_max - a_min) * (b_max - b_min) + b_min
    if clip:
        image = np.clip(image, b_min, b_max)
    return image

def crop_to_nodule(image, mask, centroid, cropout_size=32, margin_too_big_size=2):
    """
    Crops a square region around the centroid of the lesion.

    Parameters:
        image (np.ndarray): 2D slice image.
        mask (np.ndarray): 2D binary mask.
        centroid (tuple): (y, x) coordinates of lesion center.
        crop_size (int): Size of the square crop.
        margin_too_big_size (int): Margin to add to the bounding box when the nodule is too large. Default is 2.

    Returns:
        cropped_img (np.ndarray): Cropped image.
        cropped_mask (np.ndarray): Cropped binary mask.
    """
    cropout_half = cropout_size // 2  # Half crop size

    # Ensure the mask is not empty
    if np.sum(mask) == 0:
        raise ValueError("The mask is empty. Cannot calculate centroid for an empty mask.")

    # Compute lesion (nodule) size
    nodule_mask_dims = np.array(mask.nonzero()).ptp(axis=1) + 1  # (height, width)

    # If the lesion is too big, expand bounding box
    if np.any(nodule_mask_dims > cropout_size):
        print(f"Nodule too large ({nodule_mask_dims}), adding margin.")

        # Get bounding box of lesion
        mask_coords = np.array(np.where(mask > 0))
        min_coords = mask_coords.min(axis=1) - margin_too_big_size  # Expand min bounds
        max_coords = mask_coords.max(axis=1) + 1 + margin_too_big_size  # Expand max bounds

        # Ensure cropping stays inside image
        min_coords = np.maximum(min_coords, 0)
        max_coords = np.minimum(max_coords, np.array(image.shape))

        # Crop image and mask
        cropped_img = image[min_coords[0]:max_coords[0], min_coords[1]:max_coords[1]]
        cropped_mask = mask[min_coords[0]:max_coords[0], min_coords[1]:max_coords[1]]

    else:
        # Default square crop around the centroid
        h, w = image.shape
        y, x = centroid

        y_min = max(y - cropout_half, 0)
        y_max = min(y + cropout_half, h)
        x_min = max(x - cropout_half, 0)
        x_max = min(x + cropout_half, w)

        cropped_img = image[y_min:y_max, x_min:x_max]
        cropped_mask = mask[y_min:y_max, x_min:x_max]

    # Resize cropped image and mask to cropout_size
    zoom_factors = (
        cropout_size / cropped_img.shape[0],
        cropout_size / cropped_img.shape[1]
    )
    cropped_img = zoom(cropped_img, zoom_factors, order=3)  # Cubic interpolation for image
    cropped_mask = zoom(cropped_mask, zoom_factors, order=0)  # Nearest-neighbor for mask

    return cropped_img, cropped_mask

class LungAmbition2DDataset(Dataset):
    """
    PyTorch Dataset for 2D LungAmbition dataset.
    
    - Extracts 2D slices from 3D medical images.
    - Computes lesion centroid.
    - Crops around the centroid (with margin for large lesions).
    - Resizes to (32, 32).
    - Normalizes intensity values.
    """
    def __init__(self, data_list, crop_size=32, margin_too_big_size=2):
        self.data_list = data_list
        self.crop_size = crop_size  # Size for cropping centered on lesion
        self.margin_too_big_size = margin_too_big_size  # Margin for large lesions
        self.slices = self._extract_slices()

    def _extract_slices(self):
        """
        Extracts 2D slices from 3D volumes and stores them in a list.
        """
        slice_list = []
        for row in self.data_list:
            img_path = row['image']
            seg_path = row['seg']

            # Load Image and Mask
            img = sitk.ReadImage(img_path)
            seg = sitk.ReadImage(seg_path)

            img_np = sitk.GetArrayFromImage(img)  # (depth, height, width)
            seg_np = sitk.GetArrayFromImage(seg)

            # Change order from (z, y, x) to (x, y, z)
            img_np = np.transpose(img_np, (2, 1, 0))
            seg_np = np.transpose(seg_np, (2, 1, 0))

            # Rotate and flip
            img_np = np.rot90(img_np, k=-1, axes=(0, 1))
            seg_np = np.rot90(seg_np, k=-1, axes=(0, 1))
            img_np = np.flip(img_np, axis=1)
            seg_np = np.flip(seg_np, axis=1)

            # Iterate through depth dimension (slice by slice)
            for z in range(img_np.shape[0]):  
                slice_list.append({
                    "image": img_np[z],
                    "mask": seg_np[z],
                    "id": row["id"],
                    "malignancy": row["mal"]
                })

        return slice_list

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        sample = self.slices[idx]
        img_np = sample["image"]
        mask_np = sample["mask"]

        # Find centroid
        centroid = calculate_centroid(mask_np)

        # Crop around centroid
        cropped_img, cropped_mask = crop_to_nodule(image=img_np, mask=mask_np, centroid=centroid, 
                                                   cropout_size=self.crop_size, margin_too_big_size=self.margin_too_big_size)

        # Normalize intensity [-1000, 400] → [0, 1]
        cropped_img = scale_intensity_range(cropped_img, -1000, 400, 0, 1, clip=True)

        # Convert to PyTorch tensors
        img_tensor = torch.tensor(cropped_img, dtype=torch.float32).unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.tensor(cropped_mask, dtype=torch.float32).unsqueeze(0)

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "id": sample["id"],
            "malignancy": sample["malignancy"]
        }

def load_lungAmbition_2D(df_merged, batch_size=16, target_size=(32, 32), crop_size=24, shuffle=False):
    """
    Load and preprocess 2D slices from LungAmbition dataset.
    
    - df_merged: DataFrame with image/mask paths.
    - batch_size: Number of samples per batch.
    - target_size: (H, W) for final resized slices.
    - crop_size: Size of initial crop around nodule.
    - shuffle: Whether to shuffle.

    Returns:
    - DataLoader with 2D slices.
    """
    dataset = LungAmbition2DDataset(df_merged, target_size=target_size, crop_size=crop_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
