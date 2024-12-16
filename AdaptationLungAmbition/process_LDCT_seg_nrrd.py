import torch
import numpy as np
import pandas as pd
import os
import nrrd
from PIL import Image
from tqdm import trange
import matplotlib.pyplot as plt
import matplotlib
from mpl_toolkits.mplot3d import Axes3D

def resize_data(imgs, masks, out_dims):
    """
    Resize images and masks to the specified dimensions.
    """
    img_list, mask_list = [], []
    for i in trange(len(imgs)):
        for j in range(imgs[i].shape[2]):
            img = Image.fromarray(imgs[i][:, :, j])
            mask = Image.fromarray(masks[i][:, :, j])
            img_list.append(np.asarray(img.resize(out_dims), dtype=np.int16))
            mask_list.append(np.asarray(mask.resize(out_dims), dtype=np.uint8))
    return np.asarray(img_list), np.asarray(mask_list)


def extract_bounding_box(mask, padding):
    """
    Extract a bounding box around the non-zero region of the mask, with additional padding.

    Parameters:
    - mask: The binary mask of the nodule.
    - padding: Number of pixels to expand the bounding box in each direction.

    Returns:
    - cropped_mask: The cropped mask with padding.
    - bounding_box: The coordinates of the bounding box.
    """
    coords = np.array(np.nonzero(mask))
    min_coords = coords.min(axis=1) - padding
    max_coords = coords.max(axis=1) + padding

    # Ensure the bounding box is within the mask dimensions
    min_coords = np.maximum(min_coords, 0)
    max_coords = np.minimum(max_coords, np.array(mask.shape) - 1)

    # Crop the mask and return bounding box coordinates
    cropped_mask = mask[min_coords[0]:max_coords[0]+1, min_coords[1]:max_coords[1]+1, min_coords[2]:max_coords[2]+1]
    return cropped_mask, (min_coords, max_coords)

# lo mas facil hubiera sido leer todo de aqui!!! /home/ubuntu/data/LungAmbition/LDCT_data/LDCT_FilePathsPerPatientGroup23oct2024.csv
def load_nrrd_data(data_path, resize_shape, padding=10):
    """
    Load and preprocess nrrd data and corresponding masks from folders.
    """
    img_list, mask_list = [], []
    labels = []  # Placeholder for additional labels if needed
    df_data = pd.DataFrame(columns=['img_path', 'mask_path', 'label'])
    for root, _, files in os.walk(data_path):
        file_set = set(files)
        for file_name in files:
            if file_name.endswith('.nrrd'):
                if '_SE' in file_name or '_seg' in file_name or "_Seg" in file_name:
                    # first assert that the number of "_" in the file name is 1
                    full_path = os.path.join(root, file_name)
                    assert file_name.count("_") == 1, f"File name should contain only one underscore! Found in file: {full_path}"
                    # Load mask and corresponding SEG file
                    nrrd_name = file_name.split("_")[0]
                    seg_name= file_name.split(".nr")[0]
                    # print(nrrd_name, seg_name)
                    img_path = os.path.join(root, nrrd_name + ".nrrd")
                    seg_path = os.path.join(root, seg_name + ".nrrd")

                    # Read image and segmentation mask
                    img, _ = nrrd.read(img_path)
                    seg, _ = nrrd.read(seg_path)

                    # Ensure image and mask dimensions match
                    assert img.shape == seg.shape, "Image and mask dimensions do not match!"

                    # Extract bounding box with padding
                    _, bounding_box = extract_bounding_box(seg, padding)
                    cropped_img = img[
                        bounding_box[0][0]:bounding_box[1][0]+1,
                        bounding_box[0][1]:bounding_box[1][1]+1,
                        bounding_box[0][2]:bounding_box[1][2]+1
                    ]

                    # Append the cropped image and original mask
                    img_list.append(cropped_img)
                    mask_list.append(seg)  # Keep the original mask

    # Resize images and masks
    resized_imgs, resized_masks = resize_data(img_list, mask_list, resize_shape)
    return resized_imgs, resized_masks, labels

def plot_3d_image_and_mask(image, mask):
    """
    Plot 3D representations of the resized image and mask in two separate plots.
    """
    fig = plt.figure(figsize=(12, 6))

    # Plot the 3D image
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.voxels(image > 0, facecolors='blue', edgecolors='k', alpha=0.7)
    ax1.set_title("3D Image")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    # Plot the 3D mask
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.voxels(mask > 0, facecolors='red', edgecolors='k', alpha=0.7)
    ax2.set_title("3D Mask")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    plt.tight_layout()
    plt.show()

def prepare_dataloader(imgs, masks, batch_size, test_size=0.2, val_size=0.1):
    """
    Prepare DataLoader for train, validation, and test splits.
    """
    # Split data into train, validation, and test sets
    ### revise!
    # train_idx, test_idx = train_test_split(np.arange(len(imgs)), test_size=test_size, stratify=None)
    # train_idx, val_idx = train_test_split(train_idx, test_size=val_size, stratify=None)

    datasets = {}
    for split, idx in zip(["train", "val", "test"], [train_idx, val_idx, test_idx]):
        split_imgs = imgs[idx]
        split_masks = masks[idx]
        datasets[split] = [
            [np.expand_dims(split_imgs[i], axis=0), np.expand_dims(split_masks[i], axis=0)]
            for i in range(len(split_imgs))
        ]

    dataloaders = {
        split: torch.utils.data.DataLoader(datasets[split], batch_size=batch_size, shuffle=(split == "train"))
        for split in ["train", "val", "test"]
    }

    return dataloaders

if __name__ == "__main__":
    # read the csv file
    df_merged = pd.read_csv('/home/ubuntu/data/LungAmbition/Excels_merged/LungAmbitionMergedAll7nov2024.csv')
    df_merged = df_merged[['ID_proteinData', 'Group', 'Stage_category', 'NRRD_File', 'SEG_Files']]
    resize_shape = (32, 32)  # following miccai 2023 paper
    batch_size = 128

    all_images, all_masks = [], []
    # Load and preprocess data
    for path in data_paths:
        imgs, masks, labels = load_nrrd_data(path, resize_shape)
        all_images.append(imgs)
        all_masks.append(masks)

    example_image = all_images[0]
    example_mask = all_masks[0]
    print(matplotlib.get_backend())
    # Plot the 3D image and mask
    plot_3d_image_and_mask(example_image, example_mask)

    # Prepare DataLoader
    # dataloaders = prepare_dataloader(imgs, masks, batch_size)

    # print("DataLoader prepared:")
    # for split, loader in dataloaders.items():
    #     print(f"{split}: {len(loader)} batches")
