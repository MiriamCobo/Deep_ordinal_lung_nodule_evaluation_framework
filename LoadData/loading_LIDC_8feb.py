"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
# import pylidc as pl
from sklearn.model_selection import train_test_split, StratifiedKFold
import h5py
import os
# from scipy.ndimage import zoom
import torch
import gc
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

def train_test_val_split_data():
    # dataframes to store data
    all_annotations_columns = [
        "global_id", "global_id_0",
        "scan_id", "nodule_id", "annotation_id",
        "subtlety", "internalStructure", "calcification", "sphericity",
        "margin", "lobulation", "spiculation", "texture", "malignancy"
    ]
    all_annotations_df = pd.DataFrame(columns=all_annotations_columns)
    average_annotations_columns = [
        "global_id_0",
        "scan_id", "nodule_id",
        "n_annotations",
        "mean_subtlety", "std_subtlety",
        "mean_internalStructure", "std_internalStructure",
        "mean_calcification", "std_calcification",
        "mean_sphericity", "std_sphericity",
        "mean_margin", "std_margin",
        "mean_lobulation", "std_lobulation",
        "mean_spiculation", "std_spiculation",
        "mean_texture", "std_texture",
        "mean_malignancy", "std_malignancy"
    ]
    average_annotations_df = pd.DataFrame(columns=average_annotations_columns)  # Dataframe to store aggregated data

    # Load LIDC-IDRI data
    scan = pl.query(pl.Scan).all()
    totalnod = 0
    for scan_id, sc in enumerate(scan):
        nodules = sc.cluster_annotations()
        print(f"This scan {scan_id} has {len(nodules)} nodules.")
        for nodule_id, nod in enumerate(nodules):
            if 3 <= len(nod) <= 4:  # Filter nodules with 3-4 annotations
                totalnod += 1
                attributes = {
                    "subtlety": [],
                    "internalStructure": [],
                    "calcification": [],
                    "sphericity": [],
                    "margin": [],
                    "lobulation": [],
                    "spiculation": [],
                    "texture": [],
                    "malignancy": []
                }

                # Collect attribute values for all annotations in the nodule
                for annotation_id, annotation in enumerate(nod):
                    for key in attributes:
                        attributes[key].append(getattr(annotation, key))

                    # create global_id = (scan_id*1000) + (nodule_id*10) + annotation_id
                    global_id = (scan_id * 1000) + (nodule_id * 10) + annotation_id

                    global_id_0 = (scan_id*1000) + (nodule_id*10)

                    # Concatenate individual annotation data into all_annotations_df
                    all_annotations_df = pd.concat([all_annotations_df if not all_annotations_df.empty else None, pd.DataFrame([{
                        "global_id": global_id,
                        "global_id_0": global_id_0,
                        "scan_id": scan_id,
                        "nodule_id": nodule_id,
                        "annotation_id": annotation_id,
                        **{key: getattr(annotation, key) for key in attributes}
                    }])], ignore_index=True)

                    # we are going to use all the existing annotations per radiologist in train, and only one in test
                    mask = nod[annotation_id].boolean_mask()
                    bbox = nod[annotation_id].bbox()
                    vol = nod[annotation_id].scan.to_volume()
                    centroid = nod[annotation_id].centroid.astype(int)
                    entire_mask = np.zeros_like(vol)
                    entire_mask[bbox] = mask

                # Compute means and standard deviations for each attribute
                means_stds = {f"mean_{key}": np.mean(values) for key, values in attributes.items()}
                means_stds.update({f"std_{key}": np.std(values) for key, values in attributes.items()})

                global_id_0 = (scan_id*1000) + (nodule_id*10)

                # count number of annotations for that nodule
                n_annotations = len(nod)

                # Concatenate nodule-level aggregated data into average_annotations_df
                average_annotations_df = pd.concat([average_annotations_df if not average_annotations_df.empty else None, pd.DataFrame([{
                    "global_id_0": global_id_0,
                    "scan_id": scan_id,
                    "nodule_id": nodule_id,
                    "n_annotations": n_annotations,
                    **means_stds
                }])], ignore_index=True)
    # create a new column ordinal_malignancy_3classes in average_annotations_df, such that
    # ordinal_malignancy_3classes = 0 if mean_malignancy < 2.5
    # ordinal_malignancy_3classes = 1 if 2.5 <= mean_malignancy <= 3.5
    # ordinal_malignancy_3classes = 2 if mean_malignancy > 3.5
    average_annotations_df["ordinal_malignancy_3classes"] = average_annotations_df["mean_malignancy"].apply(
        lambda x: 0 if x < 2.5 else 1 if 2.5 <= x <= 3.5 else 2)
    average_annotations_df["ordinal_malignancy_4classes"] = average_annotations_df["mean_malignancy"].apply(
        lambda x: 0 if x < 2.5 else 1 if 2.5 <= x < 3 else 2 if 3 <= x <= 3.5 else 3)
    # create 5 fold cross validation based on ordinal_malignancy_3classes for stratification
    # Initialize StratifiedKFold for 5-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=False)
    # Create columns for splits
    for fold, (train_idx, test_idx) in enumerate(
        skf.split(average_annotations_df, average_annotations_df["ordinal_malignancy_3classes"])
    ):
        split_column_name = f"split_{fold + 1}"
        average_annotations_df[split_column_name] = "none"  # Default to none
        average_annotations_df.loc[test_idx, split_column_name] = "test"  # Mark test samples

        # Split the training data further into train and validation
        train_data = average_annotations_df.iloc[train_idx]
        train_data_idx, val_data_idx = train_test_split(
            train_data.index,
            test_size=0.1,  # 10% validation set
            stratify=train_data["ordinal_malignancy_3classes"],
            random_state=1
        )

        # Assign "train" and "val" labels to the corresponding indices
        average_annotations_df.loc[train_data_idx, split_column_name] = "train"
        average_annotations_df.loc[val_data_idx, split_column_name] = "val"

        # same for all_annotations_df, create a new column split_{fold} and assign the corresponding split
        all_annotations_df[split_column_name] = all_annotations_df["global_id_0"].map(
            average_annotations_df.set_index("global_id_0")[split_column_name]
        )

    # Return or save the resulting DataFrame
    return all_annotations_df, average_annotations_df

def scale_intensity_range(image, a_min, a_max, b_min, b_max, clip=True):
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

    return cube_size

def crop_to_nodule(image, mask, centroid, cropout_cube_size=32, margin_too_big_size=0):
    """
    Crops a cube around the nodule from the given image and mask.

    Parameters:
    - image (np.ndarray): 3D volume of the scan.
    - mask (np.ndarray): 3D binary mask of the nodule.
    - centroid (tuple/list/np.ndarray): Center of the nodule.
    - cropout_cube_size (int): Size of the cubic crop. Default is 48.
    - margin_too_big_size (int): Margin to add to the bounding box when the nodule is too large.

    Returns:
    - new_img (np.ndarray): Cropped image volume.
    - new_mask (np.ndarray): Cropped binary mask.
    """
    cropout_cube_size_half = cropout_cube_size // 2

    # Ensure mask is not empty
    if np.sum(mask) == 0:
        raise ValueError("The mask is empty. Cannot calculate centroid for an empty mask.")

    # Compute the size of the cube including the whole mask (not only the nodule!)
    nodule_mask_dims = compute_cube_size(mask)

    if np.any(nodule_mask_dims > cropout_cube_size):
        # **Nodule is too large in at least one dimension → Apply selective zoom**
        print(f"The nodule is too large for the crop size. Mask volume size: {nodule_mask_dims}")

        min_coords, max_coords = compute_bounding_box(mask, margin_too_big_size)

        # **Step 1: Crop a `cropout_cube_size` region normally in valid dimensions**
        cropout_border = np.zeros((3, 2), dtype=int)

        for d in range(3):
            if nodule_mask_dims[d] > cropout_cube_size:
                # If dimension is too large, take full bounding box
                cropout_border[d, 0] = min_coords[d]
                cropout_border[d, 1] = max_coords[d]
            else:
                # Crop a fixed `cropout_cube_size` around the centroid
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

        # **Step 2: Crop the image and mask**
        cropped_img = image[cropout_border[0, 0]:cropout_border[0, 1],
                            cropout_border[1, 0]:cropout_border[1, 1],
                            cropout_border[2, 0]:cropout_border[2, 1]]

        cropped_mask = mask[cropout_border[0, 0]:cropout_border[0, 1],
                            cropout_border[1, 0]:cropout_border[1, 1],
                            cropout_border[2, 0]:cropout_border[2, 1]]

        # **Step 3: Resize only dimensions that exceed cropout_cube_size**
        crop_shape = np.array(cropped_img.shape)
        zoom_factors = np.ones(3)  # Default: no zoom in any axis
        for d in range(3):
            if crop_shape[d] > cropout_cube_size:
                zoom_factors[d] = cropout_cube_size / crop_shape[d]  # Scale down only this axis

        print(f"Selective zoom factors: {zoom_factors}")

        # **Resize image and mask**
        new_img = zoom(cropped_img, zoom_factors, order=3)  # Cubic interpolation for image
        new_mask = zoom(cropped_mask, zoom_factors, order=0)  # Nearest-neighbor interpolation for mask

    else:
        # Define cropout borders using centroid
        cropout_border = np.zeros((3, 2), dtype=int)

        for d in range(3):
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
    # check output sizes are cropout_cube_size, cropout_cube_size, cropout_cube_size
    assert new_img.shape == (cropout_cube_size, cropout_cube_size, cropout_cube_size), f"Image shape is {new_img.shape}"

    return new_img, new_mask

def save_to_h5(data, filename, label_names, mode="w"):
    """
    Save data to an HDF5 file with label names.

    Parameters:
    - data (list of dict): List containing dictionaries with "image", "mask", and "label" keys.
    - filename (str): Path to the HDF5 file.
    - label_names (list of str): List of names corresponding to each label.
    - mode (str): File mode, "w" to create a new file, "a" to append.
    """
    first_item = data[0]
    img_shape = first_item["image"].shape
    mask_shape = first_item["mask"].shape
    label_shape = len(first_item["label"])

    # Check if the file needs to be created
    if not os.path.isfile(filename):
        with h5py.File(filename, mode) as h5f:
            # Create datasets with flexible dimensions
            h5f.create_dataset("img", shape=(0, *img_shape), maxshape=(None, *img_shape),
                                chunks=(1, *img_shape), dtype=np.float64)
            h5f.create_dataset("mask", shape=(0, *mask_shape), maxshape=(None, *mask_shape),
                                chunks=(1, *mask_shape), dtype=np.uint16)
            h5f.create_dataset("label", shape=(0, label_shape), maxshape=(None, label_shape),
                                chunks=(1, label_shape), dtype=np.float32)
            h5f.create_dataset("ordinal_malignancy", shape=(0,1), chunks=True, maxshape=(None,1), dtype=np.int32)
            h5f.create_dataset("id", shape=(0,1), chunks=True, maxshape=(None,1), dtype=np.int64)
            # Save label names as an attribute
            h5f.attrs["label_names"] = np.array(label_names, dtype="S")
    # Append data to the HDF5 file
    with h5py.File(filename, "a") as h5f:
        # allocate as numpy arrays
        img_data = np.stack([item["image"] for item in data])
        mask_data = np.stack([item["mask"] for item in data])
        label_data = np.stack([item["label"] for item in data])
        ordinal_malignancy_data = np.stack([item["ordinal_malignancy"] for item in data]).reshape(-1, 1) # reshape to (n,1)
        id_data = np.stack([item["id"] for item in data]).reshape(-1, 1) # reshape to (n,1)
        # Resize datasets to accommodate new data
        h5f["img"].resize(h5f["img"].shape[0] + img_data.shape[0], axis=0)
        h5f["img"][-img_data.shape[0]:] = img_data

        h5f["mask"].resize(h5f["mask"].shape[0] + mask_data.shape[0], axis=0)
        h5f["mask"][-mask_data.shape[0]:] = mask_data

        h5f["label"].resize(h5f["label"].shape[0] + label_data.shape[0], axis=0)
        h5f["label"][-label_data.shape[0]:] = label_data

        h5f["ordinal_malignancy"].resize(h5f["ordinal_malignancy"].shape[0] + ordinal_malignancy_data.shape[0], axis=0)
        h5f["ordinal_malignancy"][-ordinal_malignancy_data.shape[0]:] = ordinal_malignancy_data

        h5f["id"].resize(h5f["id"].shape[0] + id_data.shape[0], axis=0)
        h5f["id"][-id_data.shape[0]:] = id_data

def generate_dataset_train_test_val(path_to_save_files, splitnumber, crop_size, margin_too_big_size, number_ord_classes):
    # read splits and save to csv if they do not exist
    if not os.path.exists(os.path.join(path_to_save_files, "all_annotations_LIDC-IDRI.csv")) and not os.path.exists(os.path.join(path_to_save_files, "average_annotations_LIDC-IDRI.csv")):
        print("Generate train, val, test splits")
        os.makedirs(path_to_save_files, exist_ok=True)
        all_annotations_df, average_annotations_df = train_test_val_split_data()
        print("Saving to", os.path.join(path_to_save_files, "all_annotations_LIDC-IDRI.csv"))
        all_annotations_df.to_csv(os.path.join(path_to_save_files, "all_annotations_LIDC-IDRI.csv"), index=False)
        average_annotations_df.to_csv(os.path.join(path_to_save_files, "average_annotations_LIDC-IDRI.csv"), index=False)
    else:
        print("Load train, val, test splits")
        all_annotations_df = pd.read_csv(os.path.join(path_to_save_files, "all_annotations_LIDC-IDRI.csv"))
        average_annotations_df = pd.read_csv(os.path.join(path_to_save_files, "average_annotations_LIDC-IDRI.csv"))
    # assert splitnumber is between 1-5
    assert 1 <= splitnumber <= 5, "splitnumber must be between 1 and 5"
    print("Create hdf5 files for split", splitnumber)
    # create lists to store images before saving to hdf5
    train_data = []
    val_data = []
    test_data = []
    # Initialize batches to save dinamically the data
    train_batch_index = 0
    test_batch_index = 0
    val_batch_index = 0
    list_keys= ["subtlety", "internalStructure", "calcification", "sphericity",
                "margin", "lobulation", "spiculation", "texture", "malignancy"]
    list_average_keys=["mean_subtlety", "std_subtlety", "mean_internalStructure", "std_internalStructure",
                    "mean_calcification", "std_calcification", "mean_sphericity", "std_sphericity",
                    "mean_margin", "std_margin", "mean_lobulation", "std_lobulation",
                    "mean_spiculation", "std_spiculation", "mean_texture", "std_texture",
                    "mean_malignancy", "std_malignancy"]
    label_names_list = list_keys + list_average_keys

    # Load LIDC-IDRI data and save in the corresponding train, val, test hdf5 files
    scan = pl.query(pl.Scan).all()
    for scan_id, sc in enumerate(scan):
        nodules = sc.cluster_annotations()
        print(f"This scan {scan_id} has {len(nodules)} nodules.")
        for nodule_id, nod in enumerate(nodules):
            if 3 <= len(nod) <= 4:  # Filter nodules with 3-4 annotations
                global_id_0 = (scan_id*1000) + (nodule_id*10)
                # first check if there is only one row that corresponds to the global_id_0
                assert len(average_annotations_df[average_annotations_df["global_id_0"] == global_id_0]) == 1, f"There should be only one row for global_id_0 {global_id_0} in average_annotations_df"
                # Get the row corresponding to the global_id_0
                row = average_annotations_df[average_annotations_df["global_id_0"] == global_id_0]
                # get in average_annotations_df the split_{splitnumber} 
                split = row[f"split_{splitnumber}"].values[0]
                print(f"Reading scan ID corresponding to nodule 0 (global_id_0): {global_id_0}, corresponding to split: {split}")
                if split == "train":
                    for annotation_id, annotation in enumerate(nod):
                        # save global_id
                        global_id = (scan_id * 1000) + (nodule_id * 10) + annotation_id
                        # save all annotations in train
                        mask = nod[annotation_id].boolean_mask()
                        bbox = nod[annotation_id].bbox()
                        vol = nod[annotation_id].scan.to_volume()
                        centroid = nod[annotation_id].centroid.astype(int)
                        entire_mask = np.zeros_like(vol)
                        entire_mask[bbox] = mask
                        seg_dim = np.array(entire_mask.nonzero()).ptp(axis=1) + 1
                        if np.any(seg_dim > crop_size):
                            print(f"The nodule with global_id {global_id} is too large for the crop size. Nodule size: {seg_dim}. This nodule will be downsampled")
                        vol = scale_intensity_range(vol, -1000, 400, 0, 1, clip=True)
                        # crop volume to the nodule
                        new_img, new_mask = crop_to_nodule(vol, entire_mask, centroid, crop_size, margin_too_big_size)

                        # Prepare label data
                        labels = [getattr(annotation, key) for key in list_keys]    
                        labels.extend(row[list_average_keys].values[0].tolist())
                        # convert labels to numpy array
                        labels = np.array(labels)
                        ordinal_malignancy_value = row[f"ordinal_malignancy_{number_ord_classes}classes"].values[0]
                        train_data.append({"image": new_img, "mask": new_mask, "label": labels, 
                                      "ordinal_malignancy":np.array(ordinal_malignancy_value), "id": np.array(global_id_0)})
                        if len(train_data) >= 10:
                            train_batch_index += 1
                            save_to_h5(train_data, f"{path_to_save_files}/train_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{crop_size}crop.h5", label_names_list)
                            train_data.clear()
                            gc.collect()
                else:
                    # Find the first valid annotation
                    # for annotation_id, annotation in enumerate(nod):
                    # global_id = (scan_id * 1000) + (nodule_id * 10) + annotation_id
                    annotation_id = 0
                    annotation = nod[annotation_id]
                    mask= nod[annotation_id].boolean_mask()
                    bbox = nod[annotation_id].bbox()
                    vol = nod[annotation_id].scan.to_volume()
                    centroid = nod[annotation_id].centroid.astype(int)
                    entire_mask = np.zeros_like(vol)
                    entire_mask[bbox] = mask
                    seg_dim = np.array(entire_mask.nonzero()).ptp(axis=1) + 1
                    if np.any(seg_dim > crop_size):
                        print(f"The nodule with global_id_0 {global_id_0} is too large for the crop size. Nodule size: {seg_dim}. This nodule will be downsampled")
                    vol = scale_intensity_range(vol, -1000, 400, 0, 1, clip=True)
                    # crop volume to the nodule
                    new_img, new_mask = crop_to_nodule(vol, entire_mask, centroid, crop_size)
                    # print(f"Succesfully cropped nodule with global_id_0 {global_id_0}")
                    if split=="val":
                        # save in val
                        labels = [getattr(annotation, key) for key in list_keys]    
                        labels.extend(row[list_average_keys].values[0].tolist())
                        # convert labels to numpy array
                        labels = np.array(labels)
                        ordinal_malignancy_value = row[f"ordinal_malignancy_{number_ord_classes}classes"].values[0]
                        val_data.append({"image": new_img, "mask": new_mask, "label": labels, 
                                    "ordinal_malignancy":np.array(ordinal_malignancy_value), "id": np.array(global_id_0)})
                        if len(val_data) >= 10:
                            val_batch_index += 1
                            save_to_h5(val_data, f"{path_to_save_files}/val_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{crop_size}crop.h5", label_names_list)
                            val_data.clear()
                            gc.collect()
                    else:
                        # save in test
                        labels = [getattr(annotation, key) for key in list_keys]    
                        labels.extend(row[list_average_keys].values[0].tolist())
                        # convert labels to numpy array
                        labels = np.array(labels)
                        ordinal_malignancy_value = row[f"ordinal_malignancy_{number_ord_classes}classes"].values[0]
                        test_data.append({"image": new_img, "mask": new_mask, "label": labels, 
                                        "ordinal_malignancy":np.array(ordinal_malignancy_value), "id": np.array(global_id_0)})
                            # print(f"Saved nodule with global_id_0 {global_id_0} in test_data")
                        if len(test_data) >= 10:
                            test_batch_index += 1
                            save_to_h5(test_data, f"{path_to_save_files}/test_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{crop_size}crop.h5", label_names_list)
                            test_data.clear()
                            gc.collect()
                        
    # save to hdf5
    if train_data:
        save_to_h5(train_data, f"{path_to_save_files}/train_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{crop_size}crop.h5", label_names_list)
    if val_data:
        save_to_h5(val_data, f"{path_to_save_files}/val_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{crop_size}crop.h5", label_names_list)
    if test_data:
        save_to_h5(test_data, f"{path_to_save_files}/test_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{crop_size}crop.h5", label_names_list)

def normalize_attribute_labels(labels):
    """
    Normalize attribute labels to the range [0, 1].
    
    Args:
        labels (np.ndarray): Array of raw labels for a single sample.
        
    Returns:
        np.ndarray: Normalized attribute labels.
    """
    return np.asarray([
        (labels[9] - 1) / 4.0,
        (labels[11] - 1) / 3.0,
        (labels[13] - 1) / 5.0,
        (labels[15] - 1) / 4.0,
        (labels[17] - 1) / 4.0,
        (labels[19] - 1) / 4.0,
        (labels[21] - 1) / 4.0,
        (labels[23] - 1) / 4.0
    ])
    ### Index 0-8: Individual ratings for attributes such as subtlety, internal structure,
    ###  calcification, sphericity, margin, lobulation, spiculation, texture, and malignancy
    ###  from a single annotator. Stored in raw, as individual values provided by each annotator
    ### Agregated statistics in scalar values: mean and SD:
    ### Index 9-24: Mean and standard deviation of the above attributes across all annotators.
    ### Index 25: Mean malignancy rating (np.mean(nod_mal)).
    ### Index 26: Standard deviation of malignancy ratings (np.std(nod_mal)).

class HDF5Dataset(Dataset):
    def __init__(self, filepath, normalize_labels_func):
        self.filepath = filepath
        self.normalize_labels_func = normalize_labels_func

        # Open HDF5 file only to extract metadata
        with h5py.File(filepath, "r") as h5f:
            self.length = h5f["img"].shape[0]  # Get total samples
            self.attr_label_names = [name.decode("utf-8") for name in h5f.attrs["label_names"]]  # Keep attr_label_names in original handling

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Open HDF5 file only when accessing a sample (efficient access)
        with h5py.File(self.filepath, "r") as h5f:
            img = np.array(h5f["img"][idx], copy=False)
            mask = np.array(h5f["mask"][idx], copy=False)
            attr_labels = np.array(h5f["label"][idx], copy=False)
            mal_label = np.array(h5f["ordinal_malignancy"][idx], copy=False)
            id_list = np.array(h5f["id"][idx], copy=False)

        # Ensure img_data has a channel dimension
        if len(img.shape) == 3:  # If img is [D, H, W]
            img = np.expand_dims(img, axis=0)  # Convert to [1, D, H, W]
        if len(mask.shape) == 3:  # If mask is [D, H, W]
            mask = np.expand_dims(mask, axis=0)  # Convert to [1, D, H, W]

        return (
            torch.tensor(img, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(self.normalize_labels_func(attr_labels), dtype=torch.float32),
            torch.tensor(mal_label, dtype=torch.float32),
            id_list
        )

class HDF5Dataset2D(Dataset):
    def __init__(self, filepath, normalize_labels_func):
        self.filepath = filepath
        self.normalize_labels_func = normalize_labels_func
        self.slice_index_map = []  # List of (volume_idx, slice_idx)
        # Open HDF5 file only to extract metadata
        with h5py.File(filepath, "r") as h5f:
            self.attr_label_names = [name.decode("utf-8") for name in h5f.attrs["label_names"]]
            num_volumes = h5f["mask"].shape[0]

            for volume_idx in range(num_volumes):
                # Load full mask volume once: shape [X, Y, Z]
                mask_volume = h5f["mask"][volume_idx]  # HDF5 dataset object

                # Use numpy slicing only once
                mask_np = np.array(mask_volume, copy=False)  # [X, Y, Z]

                # Check each axial slice (along Z)
                # count = 0
                for z in range(mask_np.shape[2]):
                    slice_mask = mask_np[:, :, z]  # [X, Y]
                    if np.any(slice_mask > 0):  # If any non-zero value in slice
                        self.slice_index_map.append((volume_idx, z))
                        # count += 1
                        # print(f"Found {count} slices for volume index {volume_idx} with shape {mask_np.shape}")

    def __len__(self):
        return len(self.slice_index_map)

    def __getitem__(self, idx):
        volume_idx, z_idx = self.slice_index_map[idx]

        with h5py.File(self.filepath, "r") as h5f:
            img_volume = np.array(h5f["img"][volume_idx], copy=False) # Shape: [X, Y, Z]
            mask_volume = np.array(h5f["mask"][volume_idx], copy=False) # Shape: [X, Y, Z]

            img_slice = img_volume[:, :, z_idx]     # [X, Y]
            mask_slice = mask_volume[:, :, z_idx]   # [X, Y]

            # These labels are shared across all slices of this volume
            attr_labels = np.array(h5f["label"][volume_idx], copy=False)
            mal_label = np.array(h5f["ordinal_malignancy"][volume_idx], copy=False)
            volume_id = np.array(h5f["id"][volume_idx], copy=False)

        # Add channel dim: [1, Y, X]
        img_slice = np.expand_dims(img_slice, axis=0)
        mask_slice = np.expand_dims(mask_slice, axis=0)

        return (
            torch.tensor(img_slice, dtype=torch.float32),
            torch.tensor(mask_slice, dtype=torch.float32),
            torch.tensor(self.normalize_labels_func(attr_labels), dtype=torch.float32),
            torch.tensor(mal_label, dtype=torch.float32),
            volume_id#,  # same for all slices from this volume
            # z_idx  # slice index
        )

# Function to load HDF5 Data Efficiently (with original attr_label_names handling)
def load_h5_data(filepath, normalize_labels_func, threeD=True):
    """
    Load metadata from HDF5 without loading all data into memory.

    Args:
    - filepath (str): Path to the HDF5 file.
    - normalize_labels_func (callable): Function to normalize attribute labels.

    Returns:
    - HDF5Dataset instance and attr_label_names (handled exactly as in original code).
    """
    if threeD:
        dataset = HDF5Dataset(filepath, normalize_labels_func)
    else:
        dataset = HDF5Dataset2D(filepath, normalize_labels_func)
    return dataset, dataset.attr_label_names

# Load LIDC-IDRI Datasets
def load_lidc(path_to_save_files, batch_size, resize_shape, splitnumber, margin_too_big_size, number_ord_classes, rank=None, num_replicas=1, threeD=True):
    # Check if H5 files exist
    train_path = f"{path_to_save_files}/train_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{resize_shape}crop.h5"
    val_path = f"{path_to_save_files}/val_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{resize_shape}crop.h5"
    test_path = f"{path_to_save_files}/test_LIDC-IDRI_split{splitnumber}_{number_ord_classes}classes_{resize_shape}crop.h5"

    if not (os.path.isfile(train_path) and os.path.isfile(val_path) and os.path.isfile(test_path)):
        print("Generating dataset...")
        generate_dataset_train_test_val(path_to_save_files, splitnumber, resize_shape, margin_too_big_size, number_ord_classes)
        print("Dataset generated.")

    # Load datasets and extract attr_label_names from train set (original code logic)
    train_dataset, attr_label_names = load_h5_data(train_path, normalize_attribute_labels, threeD)
    val_dataset, _ = load_h5_data(val_path, normalize_attribute_labels, threeD)
    test_dataset, _ = load_h5_data(test_path, normalize_attribute_labels, threeD)

    # train_sampler = DistributedSampler(train_dataset)#, num_replicas=num_replicas, rank=rank)
    # val_sampler = DistributedSampler(val_dataset)#, num_replicas=num_replicas, rank=rank)
    # test_sampler = DistributedSampler(test_dataset)#, num_replicas=num_replicas, rank=rank)

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size//num_replicas, shuffle=True, pin_memory=True, num_workers=1)#, prefetch_factor=1, sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size//num_replicas, shuffle=False, pin_memory=True, num_workers=1)#, prefetch_factor=1, sampler=val_sampler)
    test_loader = DataLoader(test_dataset, batch_size=batch_size//num_replicas, shuffle=False, pin_memory=True, num_workers=1)#, prefetch_factor=1, sampler=test_sample)

    return train_loader, val_loader, test_loader, attr_label_names
