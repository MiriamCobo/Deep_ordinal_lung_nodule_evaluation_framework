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

def crop_to_nodule_2D(image, mask, centroid, cropout_square_size=32, margin_too_big_size=2):
    """
    Crops a 3D region around the nodule, ensuring all slices with mask.sum() > 0 are included.

    Parameters:
    - image (np.ndarray): 3D volume of the scan (z, y, x).
    - mask (np.ndarray): 3D binary mask of the nodule (z, y, x).
    - cropout_square_size (int): Size of the square crop for y, x. Depth is determined automatically.
    - margin_too_big_size (int): Margin for large nodules.

    Returns:
    - new_img (np.ndarray): Cropped 3D image.
    - new_mask (np.ndarray): Cropped binary mask.
    """
    if np.sum(mask) == 0:
        raise ValueError("The mask is empty. Cannot crop.")
    cropout_square_size_half = cropout_square_size / 2
    # (x, y, z)
    print(f"Original image mean: {image.mean()}, original mask max: {mask.max()}, original mask min: {mask.min()}")

    # Find depth range (z-min to z-max where mask is nonzero)
    z_indices = np.where(mask.sum(axis=(1, 2)) > 0)[0]  # Get all non-empty slices
    z_min, z_max = z_indices[0], z_indices[-1] + 1  # Ensure we include the last slice

    # Compute nodule mask size
    nodule_mask_dims = np.array(mask.nonzero()).ptp(axis=1) + 1  # Dimensions of the nodule's mask
    # ptp (peak-to-peak) calculates the range (max - min) along each dimension (x, y, z), representing the size of the nodule in each dimension.
    # Check if the crop size is large enough
    print(f"Before cropping: mask sum = {mask.sum()}")
    if np.any(nodule_mask_dims[:2] > cropout_square_size):
        print(f"The nodule is too large for the crop size. Nodule size: {nodule_mask_dims}")
        mask_coords = np.array(np.where(mask > 0))  # Coordinates of non-zero elements
        min_coords = mask_coords.min(axis=1) - margin_too_big_size  # Minimum coordinates along each dimension
        max_coords = mask_coords.max(axis=1) + 1 + margin_too_big_size # Maximum coordinates along each dimension, +1 to include en index

        # Ensure the bounding box stays within image limits
        min_coords = np.maximum(min_coords, 0)  # Clip to ensure >= 0
        max_coords = np.minimum(max_coords, np.array(image.shape))  # Clip to ensure <= image.shape

        # Crop the image and mask to the bounding box
        cropped_img = image[min_coords[0]:max_coords[0], min_coords[1]:max_coords[1], z_min:z_max]
        cropped_mask = mask[min_coords[0]:max_coords[0], min_coords[1]:max_coords[1], z_min:z_max]
        print(f"Mask after cropping before resizing: {cropped_mask.sum()}")
        # Calculate the scaling factors to resize to the target size
        crop_shape = cropped_img.shape
        zoom_factors = (
            cropout_square_size / crop_shape[0],
            cropout_square_size / crop_shape[1],
            1 # Depth is preserved
        )
        print("zoom_factors", zoom_factors)
        # Resize the cropped image and mask
        new_img = zoom(cropped_img, zoom_factors, order=3)  # Cubic interpolation for image
        new_mask = zoom(cropped_mask, zoom_factors, order=0)  # Nearest-neighbor interpolation for mask
        print(f"Mask after resizing: {new_mask.sum()}")
    else:
        print(f"Nodule is small enough for the crop size. Nodule size: {nodule_mask_dims}")
        # Define cropout borders
        cropout_border = [
            [0, image.shape[0]],  # Y
            [0, image.shape[1]],  # X
            [z_min, z_max]        # Z (depth remains unchanged)
        ]

        # **Step 3: Adjust cropping for (x, y)**
        for d in range(2):  # Apply cropping only to (x, y)
            lower_bound = int(centroid[d] - cropout_square_size_half)
            upper_bound = int(centroid[d] + cropout_square_size_half)

            # Ensure the crop is within image limits
            cropout_border[d][0] = max(0, lower_bound)
            cropout_border[d][1] = min(image.shape[d], upper_bound)

            # Adjust if the crop size is too small
            if cropout_border[d][1] - cropout_border[d][0] < cropout_square_size:
                if cropout_border[d][0] == 0:
                    cropout_border[d][1] = min(image.shape[d], cropout_border[d][0] + cropout_square_size)
                else:
                    cropout_border[d][0] = max(0, cropout_border[d][1] - cropout_square_size)

        # **Step 4: Perform Cropping**
        new_img = image[cropout_border[0][0]:cropout_border[0][1],
                        cropout_border[1][0]:cropout_border[1][1],
                        cropout_border[2][0]:cropout_border[2][1]]

        new_mask = mask[cropout_border[0][0]:cropout_border[0][1],
                        cropout_border[1][0]:cropout_border[1][1],
                        cropout_border[2][0]:cropout_border[2][1]]
        print(f"After redefining cropout borders: mask sum = {new_mask.sum()}")
    # print(f"New shape image {new_img.shape} and mask {new_mask.shape}")
    print(f"New image mean: {new_img.mean()}, new mask max: {new_mask.max()}, new mask min: {new_mask.min()}")
    return new_img, new_mask

class LungAmbitionDataset2D(Dataset):
    """
    PyTorch Dataset for 3D LungAmbition data with depth-preserving cropping.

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
