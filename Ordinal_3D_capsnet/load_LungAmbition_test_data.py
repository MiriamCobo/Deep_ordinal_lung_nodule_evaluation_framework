import os
import nrrd
import numpy as np
import pandas as pd
from tqdm import trange
import SimpleITK as sitk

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

def crop_to_nodule(image, mask, centroid, cropout_cube_size=48):
    """
    Crops a cube around the nodule from the given image and mask.

    Parameters:
    - image (np.ndarray): 3D volume of the scan.
    - mask (np.ndarray): 3D binary mask of the nodule.
    - cropout_cube_size (int): Size of the cubic crop. Default is 48.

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
        raise ValueError(f"The nodule is too large for the crop size. Nodule size: {nodule_mask_dims}")
        
    # Define cropout borders
    cropout_border = np.array(
        [[0, image.shape[0]], [0, image.shape[1]], [0, image.shape[2]]]
    )
    for d in range(3):
        if int(centroid[d] - cropout_cube_size_half) < 0 or int(
                centroid[d] + cropout_cube_size_half) > image.shape[d]:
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

    df = pd.DataFrame(data_list)
    for index, row in df.iterrows():
        # read image and segmentation
        img = sitk.ReadImage(row['image'])
        seg = sitk.ReadImage(row['seg'])
        identificator = row['id']
        # get numpy arrays
        img_np = sitk.GetArrayFromImage(img)
        seg_np = sitk.GetArrayFromImage(seg)
        # sitk permutes order from x,y,z to z,y,x. We are going to change it again to the correct order
        img_np = np.transpose(img_np, (2, 1, 0)) 
        seg_np = np.transpose(seg_np, (2, 1, 0))
        # Rotate 90 degrees to the right (clockwise) in the x-y plane
        img_np = np.rot90(img_np, k=-1, axes=(0, 1))
        seg_np = np.rot90(seg_np, k=-1, axes=(0, 1))
        # Flip along a specific y axis
        img_np = np.flip(img_np, axis=1)
        seg_np = np.flip(seg_np, axis=1)
        # calculate the centroid of the mask
        centroid= np.array(calculate_centroid(seg_np)).astype(int)
        vol = scale_intensity_range(img_np, -1000, 400, 0, 1, clip=True)
        new_img, new_mask = crop_to_nodule(vol, seg_np, centroid, crop_size)
    # Define MONAI transforms
    # transforms = [
    #     LoadImaged(keys=["image", "seg"]),
    #     EnsureChannelFirstd(keys=["image", "seg"]),
    #     Rotate90d(keys=["image", "seg"], k=3, spatial_axes=(0, 1)),
    #     Flipd(keys=["image", "seg"], spatial_axis=1),
    #     # CropForegroundd(keys=["image", "seg"], source_key="seg", k_divisible=1, margin=padding),
    #     ScaleIntensityRanged(keys=["image"], a_min=-1400, a_max=400, b_min=0.0, b_max=1.0, clip=True),
    #     Resized(keys=["image", "seg"], spatial_size=spatial_size)
    # ]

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