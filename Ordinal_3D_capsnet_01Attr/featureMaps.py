"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""
import sys
import torch
import datetime
import numpy as np
import umap.umap_ as umap
from sklearn.preprocessing import StandardScaler
from model.models_M import SimplerThreeDCapsNet
from model.train_M import train_model
from model.test_M import val_lidc, test_lidc, test_lungAmbition
import pandas as pd
from sklearn.utils import class_weight
import logging
from model.plots import plot_training_metrics
sys.path.append('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/LoadData')
from loading_LIDC_8feb import load_lidc
# for paralelization
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

torch.cuda.empty_cache()
# print umap feature maps

# Define a function to extract features from the Flatten layer
def extract_features(model, data_loader, device):
    model.eval()
    features = []
    labels = []
    attribute_labels = []
    if hasattr(model, "module") and hasattr(model.module, "module"):
        model_ref = model.module.module
    elif hasattr(model, "module"):
        model_ref = model.module
    else:
        model_ref = model  # No DDP wrapping
    
    with torch.no_grad():
        for x, _, y_attributes, y_mal, _ in data_loader:  # Only extracting malignancy labels
            x = x.to(device, dtype=torch.float)
            y_mal = y_mal.to(device)

            # Forward pass up to the Flatten layer
            with torch.no_grad():
                conv_out = model_ref.conv1(x)  # Apply first conv layers
                primary_caps = model_ref.primarycaps(conv_out)  # Apply primary capsules
                digit_caps = model_ref.digitcaps(primary_caps)  # Apply dense capsule layer
                
                # Extract from Flatten layer inside predOutLayers
                flat_features = model_ref.predOutLayers[0](digit_caps)

            features.append(flat_features.cpu().numpy())  # Move to CPU and store
            labels.append(y_mal.cpu().numpy())  # Store labels
            attribute_labels.append(y_attributes)  # Store attribute labels

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    attribute_labels = np.concatenate(attribute_labels, axis=0)
    
    print(f"Extracted Features Shape: {features.shape}")  # Should be (num_samples, 128)
    print(f"Extracted Attribute Labels Shape: {attribute_labels.shape}")  # (num_samples, num_attributes)
    return features, labels, attribute_labels

def visualize_umap(features_train, features_val, labels_train, labels_val, attribute_labels_train, attribute_labels_val, attr_label_names, path_to_save_outputs_umap, n_components=2):
    print("Standardizing UMAP features using training set...")

    # Fit StandardScaler ONLY on training data
    scaler = StandardScaler()
    scaler.fit(features_train)

    # Transform both training and validation data using the SAME scaler
    features_train_scaled = scaler.transform(features_train)
    features_val_scaled = scaler.transform(features_val)

    # Apply UMAP (fit on train, transform on val)
    reducer = umap.UMAP(
        n_neighbors=80,      # Balance local/global structure
        min_dist=0.1,        # Spread clusters slightly
        metric="euclidean",     # Use cosine distance (better for embeddings)
        n_components=n_components,      # Project to 2D for visualization
        random_state=1      # Reproducibility
    )
    
    reducer.fit(features_train_scaled)  # Train UMAP on train set
    embedding_val = reducer.transform(features_val_scaled)  # Transform val set

    print(f"UMAP Computation Done. Shape: {embedding_val.shape}")

    # Define class labels and colors
    labels_val = labels_val.squeeze()
    unique_classes = np.unique(labels_val)  # Get unique classes [0, 1, 2]
    print("Shape labels_val", labels_val.shape)
    colors = ["blue", "green", "red"]  # Define colors for each class
    class_labels = ["Benign (0)", "Indeterminate (1)", "Malignant (2)"]  # Label names

    # Create the plot
    plt.figure(figsize=(8, 6))
    
    # Plot each class separately
    for i, cls in enumerate(unique_classes):
        plt.scatter(
            embedding_val[labels_val == cls, 0], 
            embedding_val[labels_val == cls, 1], 
            color=colors[i], 
            label=class_labels[i], 
            alpha=0.7
        )

    # Add legend instead of colorbar
    plt.legend(title="Malignancy Class", loc="best")

    plt.title("UMAP Projection of Flattened Features (Validation Set)")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")

    # Save the plot
    save_path = f"{path_to_save_outputs_umap}/UMAP_malignancy.png"
    plt.savefig(save_path)
    print(f"UMAP plot saved at {save_path}")

    reducer_tsne = TSNE(
        n_components=n_components, 
        perplexity=20,  # Controls neighborhood size (consider tuning)
        learning_rate=500,  # Recommended for high-dimensional data
        random_state=1
    )

    reducer_tsne.fit(features_train_scaled)  # Train t-SNE on training data
    embedding_tsne_val = reducer_tsne.fit_transform(features_val_scaled)  # Transform validation data
    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(unique_classes):
        plt.scatter(
            embedding_tsne_val[labels_val == cls, 0], 
            embedding_tsne_val[labels_val == cls, 1], 
            color=colors[i], 
            label=class_labels[i], 
            alpha=0.7
        )
    plt.legend(title="Malignancy Class", loc="best")
    plt.title("t-SNE Projection of Flattened Features (Validation Set)")
    plt.xlabel("t-SNE-1")
    plt.ylabel("t-SNE-2")
    save_path_tsne = f"{path_to_save_outputs_umap}/tSNE_malignancy.png"
    plt.savefig(save_path_tsne)
    print(f"t-SNE plot saved at {save_path_tsne}")

    num_attributes = attribute_labels_val.shape[1]
    num_cols = 4  # Arrange attributes in 4 columns
    num_rows = (num_attributes + num_cols - 1) // num_cols  # Compute number of rows

    fig_umap, axes_umap = plt.subplots(num_rows, num_cols, figsize=(20, 10))
    fig_tsne, axes_tsne = plt.subplots(num_rows, num_cols, figsize=(20, 10))

    axes_umap = axes_umap.flatten()
    axes_tsne = axes_tsne.flatten()

    for attr_idx in range(num_attributes):
        attr_name = attr_label_names[attr_idx]
        attr_values = attribute_labels_val[:, attr_idx]  # Use raw attribute values
        
        # UMAP for Attribute
        scatter_umap = axes_umap[attr_idx].scatter(
            embedding_val[:, 0], 
            embedding_val[:, 1], 
            c=attr_values,  # Use raw values directly
            cmap="viridis", 
            alpha=0.7
        )
        fig_umap.colorbar(scatter_umap, ax=axes_umap[attr_idx])
        axes_umap[attr_idx].set_title(f"{attr_name}")
        axes_umap[attr_idx].set_xlabel("UMAP-1")
        axes_umap[attr_idx].set_ylabel("UMAP-2")

        # t-SNE for Attribute
        scatter_tsne = axes_tsne[attr_idx].scatter(
            embedding_tsne_val[:, 0], 
            embedding_tsne_val[:, 1], 
            c=attr_values,  
            cmap="viridis",  
            alpha=0.7
        )
        fig_tsne.colorbar(scatter_tsne, ax=axes_tsne[attr_idx])
        axes_tsne[attr_idx].set_title(f"{attr_name}")
        axes_tsne[attr_idx].set_xlabel("t-SNE-1")
        axes_tsne[attr_idx].set_ylabel("t-SNE-2")

    # Remove empty subplots (if any)
    for i in range(num_attributes, len(axes_umap)):
        fig_umap.delaxes(axes_umap[i])
        fig_tsne.delaxes(axes_tsne[i])

    # Save combined UMAP and t-SNE figures
    fig_umap.suptitle("UMAP Projection of Flattened Features (All Attributes)", fontsize=16)
    fig_umap.tight_layout()
    fig_umap.savefig(f"{path_to_save_outputs_umap}/UMAP_All_Attributes.png")
    print(f"UMAP plot for all attributes saved.")

    fig_tsne.suptitle("t-SNE Projection of Flattened Features (All Attributes)", fontsize=16)
    fig_tsne.tight_layout()
    fig_tsne.savefig(f"{path_to_save_outputs_umap}/tSNE_All_Attributes.png")
    print(f"t-SNE plot for all attributes saved.")

    plt.close(fig_umap)
    plt.close(fig_tsne)
    return embedding_val


if __name__ == "__main__":
    import argparse
    import os
    import json
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description="ThreeDCaps")
    parser.add_argument('--config', type=str, default="config_umap.json", help="Path to JSON config file")
    # Parse the arguments
    args = parser.parse_args()
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            config_args = SimpleNamespace(**config_dict)
    else:
        raise FileNotFoundError(f"Config file not found at {args.config}")

    if (not config_args.train and not config_args.test) or (config_args.train and config_args.test):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")
    
    # create from config_args.path_to_save_outputs subpaths to save data and results
    for path in [
        f"{config_args.path_to_save_outputs_umap}",
    ]:
        os.makedirs(path, exist_ok=True)
    print(config_args)# save prints in a txt file
    
    dist.init_process_group(backend='nccl')
    # Set up device
    # rank = dist.get_rank()
    # torch.cuda.set_device(rank)
    # device = torch.device(f"cuda:{rank}")
    # Get the number of GPUs available
    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        device = torch.device("cpu")
        print("Warning: No GPUs found. Running on CPU.")
    else:
        device = torch.device("cuda:0")  # Default to the first GPU
        print(f"Using GPU {device}")
    seed = 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    resize_shape=(config_args.crop_size, config_args.crop_size, config_args.crop_size)
    model = torch.load(config_args.path_to_save_model, map_location=device)
    model.to(device)
    # b = torch.zeros(x.size(0), self.out_num_caps, self.in_num_caps, device=self.device) ## change to x.device for umap!!
    # model = DDP(model, device_ids=[rank])
    # for name, layer in model.named_modules():
    #     print(name, "->", layer)
    train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                      resize_shape=config_args.crop_size,
                                                      splitnumber=config_args.splitnumber,
                                                      path_to_save_files=config_args.path_to_save_dataset,
                                                      margin_too_big_size=config_args.margin_too_big_size, 
                                                      number_ord_classes=config_args.number_ord_classes)
    print(f"Loaded LIDC data for fold {config_args.splitnumber}")
    first_item = next(iter(train_loader))
    numattributes=first_item[2].shape[1]
    attr_label_names_privileged_info = ['subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
    features_val, labels_val, attr_labels_val = extract_features(model, test_loader, device)
    features_train, labels_train, attr_labels_train = extract_features(model, train_loader, device)
    umap_embedding = visualize_umap(features_train, features_val, labels_train, labels_val, attr_labels_train, attr_labels_val, attr_label_names_privileged_info, path_to_save_outputs_umap=config_args.path_to_save_outputs_umap)
    dist.destroy_process_group()