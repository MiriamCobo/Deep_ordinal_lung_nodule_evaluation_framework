"""
Load LIDC-IDRI data in Monai for training CapsNet in 3D with ordinal labels
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pylidc as pl
from sklearn.model_selection import train_test_split, StratifiedKFold
import h5py
from PIL import Image
from tqdm import trange
from scipy.ndimage import zoom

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
                    all_annotations_df = pd.concat([all_annotations_df, pd.DataFrame([{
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
                average_annotations_df = pd.concat([average_annotations_df, pd.DataFrame([{
                    "global_id_0": global_id_0,
                    "scan_id": scan_id,
                    "nodule_id": nodule_id,
                    "n_annotations": n_annotations,
                    **means_stds
                }])], ignore_index=True)
    # create a new column ordinal_malignancy in average_annotations_df, such that
    # ordinal_malignancy = 0 if mean_malignancy < 2.5
    # ordinal_malignancy = 1 if 2.5 <= mean_malignancy <= 3.5
    # ordinal_malignancy = 2 if mean_malignancy > 3.5
    average_annotations_df["ordinal_malignancy"] = average_annotations_df["mean_malignancy"].apply(
        lambda x: 0 if x < 2.5 else 1 if 2.5 <= x <= 3.5 else 2)
    # create 5 fold cross validation based on ordinal_malignancy for stratification
    # Initialize StratifiedKFold for 5-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=False, random_state=1)
    # Create columns for splits
    for fold, (train_idx, test_idx) in enumerate(
        skf.split(average_annotations_df, average_annotations_df["ordinal_malignancy"])
    ):
        split_column_name = f"split_{fold + 1}"
        average_annotations_df[split_column_name] = "none"  # Default to none
        average_annotations_df.loc[test_idx, split_column_name] = "test"  # Mark test samples

        # Split the training data further into train and validation
        train_data = average_annotations_df.iloc[train_idx]
        train_data_idx, val_data_idx = train_test_split(
            train_data.index,
            test_size=0.1,  # 10% validation set
            stratify=train_data["ordinal_malignancy"],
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

    # Check if the crop size is large enough
    if np.any(nodule_mask_dims > cropout_cube_size):
        raise ValueError("The nodule is too large for the crop size.")
        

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

def load_lidc(path_to_save_csvs, splitnumber, batch_size, resize_shape):
    # read splits and save to csv
    all_annotations_df, average_annotations_df = train_test_val_split_data()
    all_annotations_df.to_csv(f"{path_to_save_csvs}/all_annotations_LIDC-IDRI.csv", index=False)
    average_annotations_df.to_csv(f"{path_to_save_csvs}/average_annotations_LIDC-IDRI.csv", index=False)
    # assert splitnumber is between 1-5
    assert 1 <= splitnumber <= 5, "splitnumber must be between 1 and 5"
    # Load LIDC-IDRI data and save in the corresponding train, val, test hdf5 files
    scan = pl.query(pl.Scan).all()
    for scan_id, sc in enumerate(scan):
        nodules = sc.cluster_annotations()
        print(f"This scan {scan_id} has {len(nodules)} nodules.")
        for nodule_id, nod in enumerate(nodules):
            if 3 <= len(nod) <= 4:  # Filter nodules with 3-4 annotations
                global_id_0 = (scan_id*1000) + (nodule_id*10)
                # get in average_annotations_df the split_{splitnumber} 
                split = average_annotations_df[average_annotations_df["global_id_0"] == global_id_0][f"split_{splitnumber}"].values[0]
                if split == "train":
                    for annotation_id, annotation in enumerate(nod):
                        # save all annotations in train
                        mask = nod[annotation_id].boolean_mask()
                        bbox = nod[annotation_id].bbox()
                        vol = nod[annotation_id].scan.to_volume()
                        centroid = nod[annotation_id].centroid.astype(int)
                        entire_mask = np.zeros_like(vol)
                        entire_mask[bbox] = mask
                else:
                    # save only annotation_id = 0
                    mask= nod[0].boolean_mask()
