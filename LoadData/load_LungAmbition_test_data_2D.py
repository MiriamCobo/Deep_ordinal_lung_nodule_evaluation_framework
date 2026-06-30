"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""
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
    Calculate the centroid of a 3D binary mask.

    Args:
        mask (numpy.ndarray): 3D binary mask array (z, y, x).

    Returns:
        tuple: Centroid coordinates (z, y, x).
    """
    coords = np.argwhere(mask > 0)
    centroid = coords.mean(axis=0)
    return tuple(centroid.astype(int))

def scale_intensity_range(image, a_min, a_max, b_min, b_max, clip=True):
    """Normalize intensity values to a target range."""
    image = (image - a_min) / (a_max - a_min) * (b_max - b_min) + b_min
    if clip:
        image = np.clip(image, b_min, b_max)
    return image

def compute_bounding_box(mask, margin=0):
    """
    Compute the bounding box around the segmentation mask with an optional margin.

    Parameters:
    - mask (np.ndarray): 3D binary mask.
    - margin (int): Extra space to add to the bounding box.

    Returns:
    - min_coords (np.ndarray): Minimum bounding box coordinates.
    - max_coords (np.ndarray): Maximum bounding box coordinates.
    """
    mask_coords = np.array(np.where(mask > 0))  # Get coordinates of the mask
    min_coords = mask_coords.min(axis=1) - margin  # Expand the box
    max_coords = mask_coords.max(axis=1) + 1 + margin  # Include max voxel

    # Ensure bounds stay within image limits
    min_coords = np.maximum(min_coords, 0)
    max_coords = np.minimum(max_coords, np.array(mask.shape))

    return min_coords, max_coords

def compute_cube_size(mask, margin_too_big_size=0):
    """
    Computes the full bounding box dimensions of a 3D mask and ensures the cube includes the full nodule
    by adding the margin_too_big_size.

    Parameters:
    - mask (np.ndarray): 3D binary mask.
    - margin_too_big_size (int): Margin to expand the bounding box.

    Returns:
    - cube_size (np.ndarray): Bounding box size along (Z, Y, X).
    - min_coords (np.ndarray): Minimum coordinates of the bounding box.
    - max_coords (np.ndarray): Maximum coordinates of the bounding box.
    """
    mask_coords = np.array(mask.nonzero())  # Get all nonzero voxel coordinates

    if mask_coords.shape[1] == 0:  # If the mask is empty
        raise ValueError("The mask is empty. Cannot compute bounding box size.")

    # Compute bounding box min/max
    min_coords = mask_coords.min(axis=1) - margin_too_big_size
    max_coords = mask_coords.max(axis=1) + 1 + margin_too_big_size  # +1 to include the last voxel

    # Ensure bounds stay within image limits
    min_coords = np.maximum(min_coords, 0)
    max_coords = np.minimum(max_coords, np.array(mask.shape))

    # Compute final cube size
    cube_size = max_coords - min_coords

    return cube_size, min_coords, max_coords

def crop_to_nodule(image, mask, centroid, cropout_cube_size=48, margin_too_big_size=0):
    """
    Crops a region around the nodule from the given image and mask.
    The Z-dimension is preserved while cropping in Y and X.

    Parameters:
    - image (np.ndarray): 3D volume of the scan.
    - mask (np.ndarray): 3D binary mask of the nodule.
    - centroid (tuple/list/np.ndarray): Center of the nodule.
    - cropout_cube_size (int): Size of the cubic crop in Y and X. Default is 48.
    - margin_too_big_size (int): Margin to add to the bounding box when the nodule is too large.

    Returns:
    - new_img (np.ndarray): Cropped image volume.
    - new_mask (np.ndarray): Cropped binary mask.
    """
    cropout_cube_size_half = cropout_cube_size // 2

    # Ensure mask is not empty
    if np.sum(mask) == 0:
        raise ValueError("The mask is empty. Cannot calculate centroid for an empty mask.")

    # Compute the size of the bounding box including the whole mask
    cube_size, min_coords, max_coords = compute_cube_size(mask, margin_too_big_size)

    # **Keep the full Z-dimension intact**
    z_min, z_max = min_coords[0], max_coords[0]

    # **Check if the nodule is too big in Y or X**
    if np.any(cube_size[1:] > cropout_cube_size):  # Only check Y and X
        print(f"The nodule is too large for the crop size. Nodule size: {cube_size}")

        # Crop the image and mask using the bounding box
        cropped_img = image[z_min:z_max, min_coords[1]:max_coords[1], min_coords[2]:max_coords[2]]
        cropped_mask = mask[z_min:z_max, min_coords[1]:max_coords[1], min_coords[2]:max_coords[2]]

        # Compute zoom factors **only for Y and X**
        crop_shape = cropped_img.shape
        zoom_factors = [1, cropout_cube_size / crop_shape[1], cropout_cube_size / crop_shape[2]]  # Keep Z=1
        print("zoom_factors", zoom_factors)

        # Resize image and mask (keep Z intact)
        new_img = zoom(cropped_img, zoom_factors, order=3)  # Cubic interpolation for image
        new_mask = zoom(cropped_mask, zoom_factors, order=0)  # Nearest-neighbor interpolation for mask

    else:
        # **Crop in Y and X using centroid, keep Z intact**
        cropout_border = np.zeros((3, 2), dtype=int)

        for d in range(1, 3):  # Only process Y (1) and X (2), keep Z intact
            lower_bound = int(centroid[d] - cropout_cube_size_half)
            upper_bound = int(centroid[d] + cropout_cube_size_half)

            # Ensure crop stays within image bounds
            if lower_bound < 0:
                cropout_border[d, 0] = 0
                cropout_border[d, 1] = cropout_cube_size
            elif upper_bound > image.shape[d]:
                cropout_border[d, 1] = image.shape[d]
                cropout_border[d, 0] = image.shape[d] - cropout_cube_size
            else:
                cropout_border[d, 0] = lower_bound
                cropout_border[d, 1] = upper_bound

        # **Keep the full Z-range**
        cropout_border[0, 0] = z_min
        cropout_border[0, 1] = z_max

        # Crop the image and mask
        new_img = image[cropout_border[0, 0]:cropout_border[0, 1],
                        cropout_border[1, 0]:cropout_border[1, 1],
                        cropout_border[2, 0]:cropout_border[2, 1]]

        new_mask = mask[cropout_border[0, 0]:cropout_border[0, 1],
                        cropout_border[1, 0]:cropout_border[1, 1],
                        cropout_border[2, 0]:cropout_border[2, 1]]

    # Ensure the cropped mask is not empty
    if new_mask.sum() == 0:
        raise ValueError("The mask is empty. Check!")

    # Check that the output sizes match expectations
    assert new_img.shape[1:] == (cropout_cube_size, cropout_cube_size), \
        f"Image shape is {new_img.shape}, expected (_, {cropout_cube_size}, {cropout_cube_size})"

    return new_img, new_mask

class LungAmbitionDataset2D(Dataset):
    """
    PyTorch Dataset for 2D LungAmbition data with depth-preserving cropping.

    Parameters:
    - data_list: List of dictionaries with 'image', 'seg', 'mal', 'id', and 'seg_path'.
    - crop_size: Crop size for y, x dimensions.
    """
    def __init__(self, data_list, crop_size, margin_too_big_size):
        self.data_list = data_list
        self.crop_size = crop_size
        self.margin_too_big_size = margin_too_big_size
        self.slices = self._extract_slices() # Store all slices as separate samples

    def __len__(self):
        return len(self.slices)

    def _extract_slices(self):
        """
        Extracts 2D slices from pre-cropped 3D volumes and stores them in a list.
        """
        slice_list = []
        for row in self.data_list:
            img_path = row['image']
            seg_path = row['seg']
            identificator = row['id']

            # Read image and segmentation
            img = sitk.ReadImage(img_path)
            seg = sitk.ReadImage(seg_path)

            # Convert to NumPy arrays
            img_np = sitk.GetArrayFromImage(img)  # (z, y, x)
            seg_np = sitk.GetArrayFromImage(seg)  # (z, y, x)

            # Compute lesion size and check crop
            seg_dim = np.array(seg_np.nonzero()).ptp(axis=1) + 1
            if np.any(seg_dim > self.crop_size):
                print(f"The nodule with id {identificator} is too large for the crop size. Nodule size: {seg_dim}. This nodule will be downsampled")

            # Calculate centroid
            centroid = np.array(calculate_centroid(seg_np)).astype(int)
            # Normalize intensity
            img_np = scale_intensity_range(img_np, -1000, 400, 0, 1, clip=True)
            # print(f"Processing nodule {identificator} with centroid {centroid} and size {seg_dim}")
            # print(f"Original shape image {img_np.shape} and mask {seg_np.shape}")
            # Crop nodule while preserving depth
            cropped_img, cropped_mask = crop_to_nodule_2D(img_np, seg_np, centroid, cropout_square_size=self.crop_size, margin_too_big_size=self.margin_too_big_size)

            # Iterate through depth (z-axis) and save each 2D slice
            for z in range(cropped_img.shape[-1]):  
                # print(f"Processing slice {z}, with image shape {cropped_img[:, :, z].shape} and mask shape {cropped_mask[:, :, z].shape}")
                slice_list.append({
                    "image": cropped_img[:, :, z],  # Single 2D slice
                    "mask": cropped_mask[:, :, z],  # Corresponding 2D mask
                    "id": identificator,
                    "malignancy": row["mal"],
                    "seg_path": row["seg_path"],
                    "slice_idx": z  # Keep track of slice position
                })
        return slice_list
    
    def __getitem__(self, idx):
        """
        Returns a single 2D slice as a PyTorch tensor.
        """
        sample = self.slices[idx]
        img_np = sample["image"]
        mask_np = sample["mask"]

        # Convert to PyTorch tensors
        img_tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.tensor(mask_np, dtype=torch.float32).unsqueeze(0)  # (1, H, W)

        return {
            "image": img_tensor,
            "seg": mask_tensor,
            "id": sample["id"],
            "mal": sample["malignancy"],
            "seg_path": sample["seg_path"],
            "slice_idx": sample["slice_idx"]  # Slice index within the 3D volume
        }

def load_lungAmbition_2D(df_merged, batch_size=16, crop_size=32, margin_too_big_size=2, shuffle=False):
    """
    Load and preprocess 2D slices from LungAmbition dataset.
    
    - df_merged: DataFrame with image/mask paths.
    - batch_size: Number of samples per batch.
    - crop_size: Size of initial crop around nodule.
    - shuffle: Whether to shuffle.

    Returns:
    - DataLoader with 2D slices.
    """
    data_list = [] # List of dictionaries with image/mask paths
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
    dataset = LungAmbitionDataset2D(data_list, crop_size=crop_size, margin_too_big_size=margin_too_big_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
