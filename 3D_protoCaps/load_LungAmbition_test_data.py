import os
import nrrd
import numpy as np
import pandas as pd
from tqdm import trange
import SimpleITK as sitk
import h5py
from scipy.ndimage import zoom
from torch.utils.data import Dataset, DataLoader
import torch

def calculate_centroid(mask):
    """
    Calculate the centroid of a 3D binary mask.

    Args:
        mask (numpy.ndarray): 3D binary mask array (z, y, x).

    Returns:
        tuple: Centroid coordinates (z, y, x).
    """
    # Get indices of non-zero elements
    coords = np.argwhere(mask > 0)
    
    # Calculate the mean of each dimension
    centroid = coords.mean(axis=0)
    
    return tuple(centroid)

def scale_intensity_range(image, a_min, a_max, b_min, b_max, clip=True):
    image = (image - a_min) / (a_max - a_min) * (b_max - b_min) + b_min
    if clip:
        image = np.clip(image, b_min, b_max)
    return image

def crop_to_nodule(image, mask, centroid, cropout_cube_size=48, margin_too_big_size=2):
    """
    Crops a cube around the nodule from the given image and mask.

    Parameters:
    - image (np.ndarray): 3D volume of the scan.
    - mask (np.ndarray): 3D binary mask of the nodule.
    - cropout_cube_size (int): Size of the cubic crop. Default is 48.
    - margin_too_big_size (int): Margin to add to the bounding box when the nodule is too large. Default is 2.

    Returns:
    - new_img (np.ndarray): Cropped image volume.
    - new_mask (np.ndarray): Cropped binary mask.
    """
    cropout_cube_size_half = cropout_cube_size / 2

    # Calculate centroid from the mask
    if np.sum(mask) == 0:
        raise ValueError("The mask is empty. Cannot calculate centroid for an empty mask.")

    # Compute nodule mask size
    nodule_mask_dims = np.array(mask.nonzero()).ptp(axis=1) + 1  # Dimensions of the nodule's mask
    # ptp (peak-to-peak) calculates the range (max - min) along each dimension (x, y, z), representing the size of the nodule in each dimension.
    # Check if the crop size is large enough
    if np.any(nodule_mask_dims > cropout_cube_size):
        print(f"The nodule is too large for the crop size. Nodule size: {nodule_mask_dims}")
        mask_coords = np.array(np.where(mask > 0))  # Coordinates of non-zero elements
        min_coords = mask_coords.min(axis=1) - margin_too_big_size  # Minimum coordinates along each dimension
        max_coords = mask_coords.max(axis=1) + 1 + margin_too_big_size # Maximum coordinates along each dimension, +1 to include en index

        # Ensure the bounding box stays within image limits
        min_coords = np.maximum(min_coords, 0)  # Clip to ensure >= 0
        max_coords = np.minimum(max_coords, np.array(image.shape))  # Clip to ensure <= image.shape


        # Crop the image and mask to the bounding box
        cropped_img = image[min_coords[0]:max_coords[0], min_coords[1]:max_coords[1], min_coords[2]:max_coords[2]]
        cropped_mask = mask[min_coords[0]:max_coords[0], min_coords[1]:max_coords[1], min_coords[2]:max_coords[2]]

        # Calculate the scaling factors to resize to the target size
        crop_shape = cropped_img.shape
        zoom_factors = (
            cropout_cube_size / crop_shape[0],
            cropout_cube_size / crop_shape[1],
            cropout_cube_size / crop_shape[2],
        )
        print("zoom_factors", zoom_factors)
        # Resize the cropped image and mask
        new_img = zoom(cropped_img, zoom_factors, order=3)  # Cubic interpolation for image
        new_mask = zoom(cropped_mask, zoom_factors, order=0)  # Nearest-neighbor interpolation for mask
    else:
        # Define cropout borders
        cropout_border = np.array(
            [[0, image.shape[0]], [0, image.shape[1]], [0, image.shape[2]]]
        )
        for d in range(3):
            if int(centroid[d] - cropout_cube_size_half) < 0 or int(
                    centroid[d] + cropout_cube_size_half) > image.shape[d]:
                # check in case it is out of the limits of the image
                if int(centroid[d] - cropout_cube_size_half) < 0:
                    cropout_border[d, 1] = cropout_cube_size
                else:
                    cropout_border[d, 0] = image.shape[d] - cropout_cube_size
            else:
                cropout_border[d, 0] = int(centroid[d] - cropout_cube_size_half)
                cropout_border[d, 1] = int(centroid[d] + cropout_cube_size_half)

        # Crop out the volume and mask
        new_img = image[cropout_border[0, 0]:cropout_border[0, 1],
                        cropout_border[1, 0]:cropout_border[1, 1],
                        cropout_border[2, 0]:cropout_border[2, 1]]
        new_mask = mask[cropout_border[0, 0]:cropout_border[0, 1],
                        cropout_border[1, 0]:cropout_border[1, 1],
                        cropout_border[2, 0]:cropout_border[2, 1]]

    return new_img, new_mask

class LungAmbitionDataset(Dataset):
    """
    PyTorch Dataset for the LungAmbition project.

    Parameters:
    - data_list: List of dictionaries with 'image', 'seg', 'mal', 'id', and 'seg_path'.
    - crop_size: Size of the cropped cube.
    """
    def __init__(self, data_list, crop_size):
        self.data_list = data_list
        self.crop_size = crop_size

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        row = self.data_list[idx]
        img_path = row['image']
        seg_path = row['seg']
        identificator = row['id']

        # Read the image and segmentation
        img = sitk.ReadImage(img_path)
        seg = sitk.ReadImage(seg_path)

        # Convert to NumPy arrays and preprocess
        img_np = sitk.GetArrayFromImage(img)
        seg_np = sitk.GetArrayFromImage(seg)

        # Change order from (z, y, x) to (x, y, z)
        img_np = np.transpose(img_np, (2, 1, 0))
        seg_np = np.transpose(seg_np, (2, 1, 0))

        # Rotate and flip
        img_np = np.rot90(img_np, k=-1, axes=(0, 1))
        seg_np = np.rot90(seg_np, k=-1, axes=(0, 1))
        img_np = np.flip(img_np, axis=1)
        seg_np = np.flip(seg_np, axis=1)

        # Check nodule size and handle cropping/downsampling
        seg_dim = np.array(seg_np.nonzero()).ptp(axis=1) + 1
        if np.any(seg_dim > self.crop_size):
            print(f"The nodule with id {identificator} is too large for the crop size. Nodule size: {seg_dim}. This nodule will be downsampled")

        # Calculate centroid and preprocess
        centroid = np.array(calculate_centroid(seg_np)).astype(int)
        vol = scale_intensity_range(img_np, -1000, 400, 0, 1, clip=True)
        new_img, new_mask = crop_to_nodule(vol, seg_np, centroid, self.crop_size)

        # Convert to PyTorch tensors
        new_img = torch.tensor(new_img, dtype=torch.float32).unsqueeze(0)  # Add channel dimension
        new_mask = torch.tensor(new_mask, dtype=torch.float32).unsqueeze(0)  # Add channel dimension

        return {
            "image": new_img,
            "seg": new_mask,
            "id": identificator,
            "mal": row["mal"],
            "seg_path": row["seg_path"]
        }

def load_lungAmbition(df_merged, batch_size, spatial_size=[48, 48, 48], shuffle=False):
    """
    Load and preprocess data into a PyTorch DataLoader.

    Parameters:
    - df_merged: DataFrame containing metadata about images and segmentations.
    - batch_size: Batch size for the DataLoader.
    - spatial_size: Desired spatial size of the cropped cubes (default is [48, 48, 48]).
    - shuffle: Whether to shuffle the data (default is False).

    Returns:
    - DataLoader: PyTorch DataLoader with preprocessed data.
    """
    data_list = []
    assert spatial_size[0] == spatial_size[1] == spatial_size[2], "Spatial size must be cubic."
    crop_size = spatial_size[0]

    # Prepare the dataset metadata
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

    # Create the Dataset and DataLoader
    dataset = LungAmbitionDataset(data_list, crop_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    return loader