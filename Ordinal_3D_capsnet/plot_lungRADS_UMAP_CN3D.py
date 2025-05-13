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
import ast
from load_LungAmbition3D_test_data import load_lungAmbition
from matplotlib.lines import Line2D
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
import seaborn as sns
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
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

def extract_features_test_lidc(model, data_loader, device):
    model.eval()
    features = []
    labels = []
    attribute_labels = []
    pred_attr = []
    pred_mal = []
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
            
            out_mal, out_attr = model_ref(x)
            out_mal = out_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(out_mal.cpu().detach().numpy(), axis=1)
            pred_mal.append(pred_mal_ord)  # Store labels
            y_attributes[:, [0, 3, 4, 5, 6, 7]] *= 4
            y_attributes[:, 1] *= 3
            y_attributes[:, 2] *= 5
            y_attributes += 1
            out_attr[:, [0, 3, 4, 5, 6, 7]] *= 4
            out_attr[:, 1] *= 3
            out_attr[:, 2] *= 5
            out_attr += 1
            attribute_labels.append(y_attributes)  # Store attribute labels
            pred_attr.append(out_attr.cpu().detach().numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    attribute_labels = np.concatenate(attribute_labels, axis=0)
    pred_mal = np.concatenate(pred_mal, axis=0)
    
    print(f"Extracted Features Shape: {features.shape}")  # Should be (num_samples, 128)
    print(f"Extracted Attribute Labels Shape: {attribute_labels.shape}")  # (num_samples, num_attributes)
    return features, labels, attribute_labels, pred_mal, pred_attr

def extract_features_lungAmb(model, data_loader, device):
    model.eval()
    features = []
    labels = []
    pred_mal = []
    list_ids = []
    attribute_labels = []
    if hasattr(model, "module") and hasattr(model.module, "module"):
        model_ref = model.module.module
    elif hasattr(model, "module"):
        model_ref = model.module
    else:
        model_ref = model  # No DDP wrapping
    
    with torch.no_grad():
        for batch in data_loader:
            x = batch["image"].to(device, dtype=torch.float)
            # y_mask = batch["seg"].to(device, dtype=torch.float)
            y_mal=batch["mal"].to(device, dtype=torch.float)
            sampleID=batch["id"]

            # Forward pass up to the Flatten layer
            with torch.no_grad():
                conv_out = model_ref.conv1(x)  # Apply first conv layers
                primary_caps = model_ref.primarycaps(conv_out)  # Apply primary capsules
                digit_caps = model_ref.digitcaps(primary_caps)  # Apply dense capsule layer
                
                # Extract from Flatten layer inside predOutLayers
                flat_features = model_ref.predOutLayers[0](digit_caps)

            features.append(flat_features.cpu().numpy())  # Move to CPU and store
            labels.append(y_mal.cpu().numpy())  # Store labels
            list_ids.extend(sampleID)  # Store sample IDs
            print("Computed features for sample ID:", sampleID)
            # run full prediction of the model
            out_mal, out_attr = model_ref(x)
            out_mal = out_mal.squeeze(dim=-1)
            pred_mal_ord = np.argmax(out_mal.cpu().detach().numpy(), axis=1)
            pred_mal.append(pred_mal_ord)  # Store labels
            print(f"Sample ID: {sampleID}, Predicted Malignancy: {pred_mal_ord}, True Malignancy: {y_mal.cpu().numpy()}")

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    pred_mal = np.concatenate(pred_mal, axis=0)
    
    print(f"Extracted Features Shape: {features.shape}")  # Should be (num_samples, 128)
    return features, labels, pred_mal, list_ids

def get_aligned_umap_clusters(embedding_umap, n_clusters=2, align_by_axis=0):
    """
    Clusters UMAP embeddings using KMeans and ensures cluster 0 is the one
    on the lower end of the specified axis (e.g., leftmost if align_by_axis=0).
    
    Parameters:
        embedding_umap (np.ndarray): UMAP embedding, shape (N, 2 or 3)
        n_clusters (int): Number of clusters to extract (default = 2)
        align_by_axis (int): Axis to align by (0=UMAP-1/x, 1=UMAP-2/y)
    
    Returns:
        np.ndarray: Cluster labels (0 or 1), aligned for visual consistency
    """
    # Perform KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    cluster_labels = kmeans.fit_predict(embedding_umap)

    # Compute mean position on the selected axis for each cluster
    means = [np.mean(embedding_umap[cluster_labels == i, align_by_axis]) for i in range(n_clusters)]

    # Ensure cluster 0 is always the leftmost (or bottommost if align_by_axis=1)
    if means[0] > means[1]:
        cluster_labels = 1 - cluster_labels  # Flip 0s and 1s

    return cluster_labels

def plot_attribute_distributions(attributes_val, cluster_labels, attr_label_names, path_to_save, prefix="UMAP"):
    """
    Creates a 4x4 grid plot showing the distribution of each attribute across the clusters.
    
    Parameters:
        attributes_val (np.ndarray): Array of shape (N, 8) with attribute values
        cluster_labels (np.ndarray): Cluster assignment for each point (length N)
        attr_label_names (List[str]): Names of the attributes
        path_to_save (str): Directory to save the output figure
        prefix (str): Prefix for the saved filename
    """
    df = pd.DataFrame(attributes_val, columns=attr_label_names)
    df["Cluster"] = pd.Categorical(cluster_labels, categories=[0, 1])

    cluster_palette = {0: 'red', 1: 'green'}

    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.flatten()

    for i, attr_name in enumerate(attr_label_names):
        ax = axes[i]
        sns.boxplot(data=df, x="Cluster", y=attr_name, hue="Cluster", palette=cluster_palette, ax=ax, legend=False)
        ax.set_title(f"{attr_name} by Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel(attr_name)

    for j in range(len(attr_label_names), 16):
        fig.delaxes(axes[j])

    # Add single shared legend for cluster colors
    red_patch = mpatches.Patch(color='red', label='Cluster 0 (Left/Lower UMAP-1)')
    green_patch = mpatches.Patch(color='green', label='Cluster 1 (Right/Higher UMAP-1)')
    fig.legend(handles=[red_patch, green_patch], title="Cluster Assignment", loc='upper center', ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave space for the legend
    save_path = f"{path_to_save}/{prefix}_all_attributes_distribution_by_cluster.png"
    plt.savefig(save_path)
    plt.close()
    return save_path

def plot_attribute_distributions_violin(attributes_val, cluster_labels, attr_label_names, path_to_save, prefix="UMAP"):
    """
    Creates a 4x4 grid plot using violin plots to show the distribution of each attribute across the clusters.

    Parameters:
        attributes_val (np.ndarray): Array of shape (N, 8) with attribute values
        cluster_labels (np.ndarray): Cluster assignment for each point (length N)
        attr_label_names (List[str]): Names of the attributes
        path_to_save (str): Directory to save the output figure
        prefix (str): Prefix for the saved filename
    """
    df = pd.DataFrame(attributes_val, columns=attr_label_names)
    df["Cluster"] = pd.Categorical(cluster_labels, categories=[0, 1])

    cluster_palette = {0: 'red', 1: 'green'}

    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.flatten()

    for i, attr_name in enumerate(attr_label_names):
        ax = axes[i]
        sns.violinplot(data=df, x="Cluster", y=attr_name, hue="Cluster", palette=cluster_palette, ax=ax, legend=False, cut=0)
        ax.set_title(f"{attr_name} by Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel(attr_name)

    for j in range(len(attr_label_names), 16):
        fig.delaxes(axes[j])

    red_patch = mpatches.Patch(color='red', label='Cluster 0 (Left/Lower UMAP-1)')
    green_patch = mpatches.Patch(color='green', label='Cluster 1 (Right/Higher UMAP-1)')
    fig.legend(handles=[red_patch, green_patch], title="Cluster Assignment", loc='upper center', ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = f"{path_to_save}/{prefix}_all_attributes_violin_by_cluster.png"
    plt.savefig(save_path)
    plt.close()
    return save_path

def plot_attribute_distributions_violin_by_cluster_and_group(attributes_val, cluster_labels, group_labels, attr_label_names, path_to_save, prefix="UMAP"):
    """
    Creates a grid of violin plots per attribute.
    Each violin represents a Group (0, 1, 2), split by Cluster (0 and 1),
    and colored based on the Cluster: green (0) and red (1).
    """

    # Prepare DataFrame
    df = pd.DataFrame(attributes_val, columns=attr_label_names)
    df["Cluster"] = pd.Categorical(np.array(cluster_labels).astype(int), categories=[0, 1])
    df["Group"] = pd.Categorical(np.squeeze(group_labels).astype(int), categories=np.unique(group_labels).astype(int))

    # Color palette for clusters
    cluster_palette = {
        0: '#2ca02c',  # green (Cluster 0)
        1: '#d62728',  # red   (Cluster 1)
    }

    sns.set_context("paper", font_scale=1.2)
    sns.set_style("whitegrid")

    n_attr = len(attr_label_names)
    n_cols = 4
    n_rows = int(np.ceil(n_attr / n_cols))

    fig = plt.figure(figsize=(20, 5 + 3 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, wspace=0.3, hspace=0.5)

    for i, attr_name in enumerate(attr_label_names):
        row, col = divmod(i, n_cols)
        ax = fig.add_subplot(gs[row, col])
        sns.violinplot(
            data=df,
            x="Group",
            y=attr_name,
            hue="Cluster",
            palette=cluster_palette,
            ax=ax,
            split=True,
            inner="quartile",
            cut=0,
            linewidth=1
        )
        ax.set_title(attr_name, fontsize=13, weight='bold')
        ax.set_xlabel("Group", fontsize=11)
        ax.set_ylabel("Value", fontsize=11)
        ax.tick_params(axis='x', labelsize=12)
        ax.tick_params(axis='y', labelsize=12)
        sns.despine(ax=ax)
        ax.legend_.remove()  # remove subplot legend

    # Remove unused subplots
    for j in range(n_attr, n_cols * n_rows):
        fig.add_subplot(gs[j // n_cols, j % n_cols]).set_visible(False)

    # Add shared legend
    legend_elements = [
        mpatches.Patch(facecolor=cluster_palette[0], label='Cluster 0'),
        mpatches.Patch(facecolor=cluster_palette[1], label='Cluster 1'),
    ]

    fig.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=2,
        frameon=False,
        fontsize=12,
        title="Cluster",
        title_fontsize=13,
        bbox_to_anchor=(0.5, -0.02)
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    save_path = f"{path_to_save}/{prefix}_violin_by_cluster_and_group_split.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path


def visualize_umap(features_train, features_val, labels_train, labels_val, pred_mal_val, ids_val,
                   label_lungRADS_ordered, path_to_save_outputs_umap, n_components=3):

    print("Standardizing features using training set...")

    # Standardize
    scaler = StandardScaler()
    scaler.fit(features_train)
    features_train_scaled = scaler.transform(features_train)
    features_val_scaled = scaler.transform(features_val)

    pred_mal_val = pred_mal_val.squeeze()
    labels_val = labels_val.squeeze()
    lungRADS_str = label_lungRADS_ordered.astype(str)

    # Lung-RADS color map (high contrast)
    lung_rads_labels = ['1', '2', '3', '4A', '4B']
    lung_rads_colors = {
        '1': '#006400',   # dark green
        '2': '#556B2F',   # olive green (better contrast than lime)
        '3': '#FFC000',   # deep yellow-orange
        '4A': '#FF4500',  # vivid orange-red
        '4B': '#B22222'   # firebrick red
    }

    # Marker shapes for predicted class
    markers = ["o", "s", "X"]
    pred_labels = ["Benign (0)", "Indeterminate (1)", "Malignant (2)"]

    # Marker sizes for true label (benign vs malignant)
    label_sizes = {
        0: 20,
        2: 70
    }

    # ---------- UMAP ----------
    print("Computing UMAP...")
    reducer_umap = umap.UMAP(
        n_neighbors=80,
        min_dist=0.1,
        metric="euclidean",
        n_components=n_components,
        random_state=1
    )
    reducer_umap.fit(features_train_scaled)
    embedding_umap = reducer_umap.transform(features_val_scaled)
    print(f"UMAP done. Shape: {embedding_umap.shape}")

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.set_context("paper")

    for rad in lung_rads_labels:
        for pred_cls in [0, 1, 2]:
            idx = (lungRADS_str == rad) & (pred_mal_val == pred_cls)
            if np.any(idx):
                sizes = [label_sizes.get(int(lbl), 40) for lbl in labels_val[idx]]
                ax.scatter(
                    embedding_umap[idx, 0],
                    embedding_umap[idx, 1],
                    c=lung_rads_colors[rad],
                    marker=markers[pred_cls],
                    s=sizes,
                    alpha=0.75,
                    edgecolor='k',
                    linewidth=0.4
                )

    # Legends
    color_legend = [
        Line2D([0], [0], marker='o', color='w', label=f"Lung-RADS {rad}",
               markerfacecolor=lung_rads_colors[rad], markersize=10)
        for rad in lung_rads_labels
    ]
    shape_legend = [
        Line2D([0], [0], marker=markers[i], color='k',
               label=f"Prediction: {pred_labels[i]}",
               markerfacecolor='white', markersize=10)
        for i in range(3)
    ]
    size_legend = [
        Line2D([0], [0], marker='o', color='k', label="True: Benign (0)",
               markerfacecolor='gray', markersize=6),
        Line2D([0], [0], marker='o', color='k', label="True: Malignant (2)",
               markerfacecolor='gray', markersize=11)
    ]

    fig.legend(handles=color_legend,
               loc='upper center',
               bbox_to_anchor=(0.22, 1.10),
               frameon=False,
               fontsize=13,
               title="Lung-RADS", title_fontsize=14)

    fig.legend(handles=shape_legend,
               loc='upper center',
               bbox_to_anchor=(0.5, 1.10),
               frameon=False,
               fontsize=13,
               title="Prediction", title_fontsize=14)

    fig.legend(handles=size_legend,
               loc='upper center',
               bbox_to_anchor=(0.78, 1.10),
               frameon=False,
               fontsize=13,
               title="True Label", title_fontsize=14)

    ax.tick_params(axis='both', which='major', labelsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    save_path_umap = f"{path_to_save_outputs_umap}/UMAP_LungRADS_PredShape_noIndet.png"
    plt.savefig(save_path_umap, dpi=300)
    plt.close()
    print(f"UMAP plot saved at {save_path_umap}")

    # ---------- t-SNE ----------
    print("Computing t-SNE...")
    reducer_tsne = TSNE(
        n_components=n_components,
        perplexity=20,
        learning_rate=500,
        random_state=1
    )
    embedding_tsne = reducer_tsne.fit_transform(features_val_scaled)
    print(f"t-SNE done. Shape: {embedding_tsne.shape}")

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.set_context("paper")

    for rad in lung_rads_labels:
        for pred_cls in [0, 1, 2]:
            idx = (lungRADS_str == rad) & (pred_mal_val == pred_cls)
            if np.any(idx):
                sizes = [label_sizes.get(int(lbl), 40) for lbl in labels_val[idx]]
                ax.scatter(
                    embedding_tsne[idx, 0],
                    embedding_tsne[idx, 1],
                    c=lung_rads_colors[rad],
                    marker=markers[pred_cls],
                    s=sizes,
                    alpha=0.75,
                    edgecolor='k',
                    linewidth=0.4
                )

    fig.legend(handles=color_legend,
               loc='upper center',
               bbox_to_anchor=(0.22, 1.10),
               frameon=False,
               fontsize=13,
               title="Lung-RADS", title_fontsize=14)

    fig.legend(handles=shape_legend,
               loc='upper center',
               bbox_to_anchor=(0.5, 1.10),
               frameon=False,
               fontsize=13,
               title="Prediction", title_fontsize=14)

    fig.legend(handles=size_legend,
               loc='upper center',
               bbox_to_anchor=(0.78, 1.10),
               frameon=False,
               fontsize=13,
               title="True Label", title_fontsize=14)

    ax.tick_params(axis='both', which='major', labelsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    save_path_tsne = f"{path_to_save_outputs_umap}/tSNE_LungRADS_PredShape_noIndet.png"
    plt.savefig(save_path_tsne, dpi=300)
    plt.close()
    print(f"t-SNE plot saved at {save_path_tsne}")

    return embedding_umap, embedding_tsne


def visualize_umap_original(features_train, features_val, labels_train, labels_val, pred_mal_val, path_to_save_outputs_umap, n_components=3):
    print("Standardizing UMAP features using training set...")

    # Fit StandardScaler ONLY on training data
    scaler = StandardScaler()
    scaler.fit(features_train)
    features_train_scaled = scaler.transform(features_train)
    features_val_scaled = scaler.transform(features_val)

    # Setup
    labels_val = labels_val.squeeze()
    pred_mal_val = pred_mal_val.squeeze()
    unique_classes = np.unique(labels_val)
    colors = ["green", "orange", "red"]
    class_labels = ["Benign (0)", "Indeterminate (1)", "Malignant (2)"]
    markers = ["o", "s", "X"]  # For pred 0, 1, 2

    # ---------- UMAP ----------
    print("Computing UMAP...")
    reducer_umap = umap.UMAP(
        n_neighbors=80,
        min_dist=0.1,
        metric="euclidean",
        n_components=n_components,
        random_state=1
    )
    reducer_umap.fit(features_train_scaled)
    embedding_umap = reducer_umap.transform(features_val_scaled)
    print(f"UMAP done. Shape: {embedding_umap.shape}")

    plt.figure(figsize=(8, 6))
    for true_cls in unique_classes:
        for pred_cls in unique_classes:
            idx = (labels_val == true_cls) & (pred_mal_val == pred_cls)
            plt.scatter(
                embedding_umap[idx, 0],
                embedding_umap[idx, 1],
                c=colors[int(true_cls)],
                marker=markers[int(pred_cls)],
                alpha=0.7,
                edgecolor='k',
                linewidth=0.2
            )

    # Legend
    legend_elements = []
    for i, cls_label in enumerate(class_labels):
        legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                      label=f"True: {cls_label}",
                                      markerfacecolor=colors[i], markersize=8))
    for i, shape in enumerate(markers):
        legend_elements.append(Line2D([0], [0], marker=shape, color='k',
                                      label=f"Pred: Class {i}",
                                      markerfacecolor='white', markersize=8))
    plt.legend(handles=legend_elements, loc="best", title="Legend")
    plt.title("UMAP - Color: True Label, Shape: Prediction")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    save_path_umap = f"{path_to_save_outputs_umap}/UMAP_LIDC_3n_components_LabelstrueColor_predShape.png"
    plt.savefig(save_path_umap)
    plt.close()
    print(f"UMAP plot saved at {save_path_umap}")

    # ---------- t-SNE ----------
    print("Computing t-SNE...")
    reducer_tsne = TSNE(
        n_components=n_components,
        perplexity=20,
        learning_rate=500,
        random_state=1
    )
    embedding_tsne = reducer_tsne.fit_transform(features_val_scaled)
    print(f"t-SNE done. Shape: {embedding_tsne.shape}")

    plt.figure(figsize=(8, 6))
    for true_cls in unique_classes:
        for pred_cls in unique_classes:
            idx = (labels_val == true_cls) & (pred_mal_val == pred_cls)
            plt.scatter(
                embedding_tsne[idx, 0],
                embedding_tsne[idx, 1],
                c=colors[int(true_cls)],
                marker=markers[int(pred_cls)],
                alpha=0.7,
                edgecolor='k',
                linewidth=0.2
            )

    plt.legend(handles=legend_elements, loc="best", title="Legend")
    plt.title("t-SNE - Color: True Label, Shape: Prediction")
    plt.xlabel("t-SNE-1")
    plt.ylabel("t-SNE-2")
    save_path_tsne = f"{path_to_save_outputs_umap}/tSNE_LIDC_3n_components_LabelstrueColor_predShape.png"
    plt.savefig(save_path_tsne)
    plt.close()
    print(f"t-SNE plot saved at {save_path_tsne}")

    return embedding_umap, embedding_tsne


def plot_and_save_interactive_projection(embedding, labels, preds, ids, save_path_html, method_name="UMAP"):
    # Mappings
    color_map = {0: "green", 1: "orange", 2: "red"}
    class_labels = {0: "Benign (0)", 1: "Indeterminate (1)", 2: "Malignant (2)"}
    symbol_map = {0: "circle", 1: "square", 2: "x"}

    # DataFrame
    df = pd.DataFrame({
        f"{method_name}_1": embedding[:, 0],
        f"{method_name}_2": embedding[:, 1],
        "True Label": labels,
        "Predicted Label": preds,
        "ID": ids
    })

    df["Correct"] = df["True Label"] == df["Predicted Label"]
    df["True Class"] = df["True Label"].map(class_labels)
    df["Color"] = df["True Label"].map(color_map)
    df["Symbol"] = df["Predicted Label"].map(symbol_map)

    # Base figure
    fig = go.Figure()

    # Plot real points
    for true_label in sorted(df["True Label"].unique()):
        for pred_label in sorted(df["Predicted Label"].unique()):
            sub_df = df[(df["True Label"] == true_label) & (df["Predicted Label"] == pred_label)]
            if sub_df.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub_df[f"{method_name}_1"],
                y=sub_df[f"{method_name}_2"],
                mode='markers',
                name=f"True: {class_labels[true_label]}<br>Pred: Class {pred_label}",
                marker=dict(
                    color=color_map[true_label],
                    symbol=symbol_map[pred_label],
                    size=6,
                    line=dict(width=0.5, color="black")
                ),
                hovertemplate=(
                    "<b>ID:</b> %{customdata[0]}<br>"
                    f"<b>True:</b> {class_labels[true_label]}<br>"
                    f"<b>Pred:</b> Class {pred_label}<br>"
                    "<extra></extra>"
                ),
                customdata=sub_df[["ID"]],
                showlegend=True
            ))

    fig.update_layout(
        title=f"{method_name} Projection - Color: True Label, Shape: Prediction",
        xaxis_title=f"{method_name}-1",
        yaxis_title=f"{method_name}-2",
        width=850,
        height=750,
        legend_title="True ↔ Pred",
        legend=dict(itemsizing="constant")
    )

    fig.write_html(save_path_html)
    print(f"Saved interactive {method_name} plot to: {save_path_html}")


if __name__ == "__main__":
    import argparse
    import os
    import json
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description="ThreeDCaps")
    parser.add_argument('--config', type=str, default="config_umap_whenLIDCmaxSD1.json", help="Path to JSON config file")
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
    train_loader, val_loader, test_loader_lidc, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                      resize_shape=config_args.crop_size,
                                                      splitnumber=config_args.splitnumber,
                                                      path_to_save_files=config_args.path_to_save_dataset,
                                                      margin_too_big_size=config_args.margin_too_big_size, 
                                                      number_ord_classes=config_args.number_ord_classes)
    print(f"Loaded LIDC data for fold {config_args.splitnumber}")
    first_item = next(iter(train_loader))
    numattributes=first_item[2].shape[1]
    attr_label_names_privileged_info = ['Subtlety', 'Internal structure', 'Calcification', 'Sphericity', 'Margin', 'Lobulation', 'Spiculation', 'Texture']
    ### LOAD test data from lungAmbition!
    df_merged = pd.read_csv('/gpfs/projects/computacion/cobom/data/LungAmbition/Excels_merged/LungAmbitionMergedAll7nov2024.csv')
    df_merged = df_merged[['ID_proteinData', 'Stage_category', 'NRRD_File', 'SEG_Files']]
    df_merged['SEG_Files'] = df_merged['SEG_Files'].apply(ast.literal_eval)
    # read pandas csv
    df_folds = pd.read_csv('/gpfs/projects/computacion/cobom/data/LungAmbition/folds-prov/id2splitfold_0.csv')
    # merge df_merged with df_folds on ID_proteinData
    df_merged = df_merged.merge(df_folds, on='ID_proteinData', how='left')
    # columns ['ID_proteinData', 'Stage_category', 'NRRD_File', 'SEG_Files',
    #    'ID_imagingData', 'Group', 'Cancer_Status', 'TimeYears_blood',
    #    'TimeMonths_blood', 'TimeYears_CT_blood', 'TimeMonths_CT_blood',
    #    'split']
    # select only columns
    df_merged = df_merged[['ID_proteinData', 'Group', 'Stage_category', 'NRRD_File', 'SEG_Files', 'Cancer_Status', 'TimeYears_CT_blood']]
    # filter patients where Group is False_Positive
    df_merged = df_merged[df_merged['Group'] != 'False_Positive']
    # if Cancer_Status is 1, then filer only if TimeYears_CT_blood is 0
    keep_indeterminates=False # we consider indeterminates those diagnosed 1-3 years after the CT/blood collection
    if keep_indeterminates:
        df_merged = df_merged[
            (df_merged['Cancer_Status'] == 0) |
            ((df_merged['Cancer_Status'] == 1) & (df_merged['TimeYears_CT_blood'].isin([0, 1, 2, 3])))
        ]
        # Skip patients where SEG_Files is an empty list
        df_merged = df_merged[df_merged['SEG_Files'].apply(lambda x: len(x) > 0)]
        # Define the malignancy column based on refined conditions
        df_merged['Malignancy'] = df_merged.apply(
            lambda row: 0 if row['Cancer_Status'] == 0 
            else 1 if row['TimeYears_CT_blood'] in [1, 2, 3] 
            else 2,
            axis=1
        )
        # Print stats
        print("Total number of malignancy labels:", df_merged.Malignancy.value_counts())
        print(f"Total number of patients per Group to analyze: {df_merged[['Group', 'TimeYears_CT_blood']].value_counts()}")
    else:
        df_merged = df_merged[(df_merged['Cancer_Status'] == 0) | ((df_merged['Cancer_Status'] == 1) & (df_merged['TimeYears_CT_blood'] == 0))]
        # skip patients where SEG_Files is an empty listMalignancy
        df_merged = df_merged[df_merged['SEG_Files'].apply(lambda x: len(x) > 0)]
        # define a new malignancy column, if Cancer_Status is 0, then malignancy is 0, else 2 according to proposed method
        df_merged['Malignancy'] = df_merged['Cancer_Status'].apply(lambda x: 0 if x == 0 else 2)
        print("Total number of malignancy labels:", df_merged.Malignancy.value_counts())
        print(f"Total number of patients per Group to analyze: {df_merged.Group.value_counts()}")
    test_loader = load_lungAmbition(df_merged, batch_size=config_args.batch_size, spatial_size=[32, 32, 32], shuffle=False, type_processing = None)

    features_train, labels_train, attr_labels_train = extract_features(model, train_loader, device)
    features_test_lidc, labels_test_lidc, attr_labels_test_lidc, pred_mal_test_lidc, pred_attr_labels_test_lidc = extract_features_test_lidc(model, test_loader_lidc, device)
    

    features_val, labels_val, pred_mal_val, ids_val = extract_features_lungAmb(model, test_loader, device)
    df_lungRADS = pd.read_excel('/gpfs/projects/computacion/cobom/data/LungAmbition/Excel/ExcelLungRADs/LungAmbition_12may25_LungRADS.xlsx', sheet_name='LungAmbition')
    df_lungRADS = df_lungRADS[['ID_proteinData', 'Lung_RADS']]
    # get LungRADS ordered by ids_val
    df_lungRADS_filtered = df_lungRADS.set_index('ID_proteinData').loc[ids_val]
    # Extract only the LungRADS column
    label_lungRADS_ordered = df_lungRADS_filtered['Lung_RADS'].reset_index(drop=True)
    umap_embedding, tsne_embedding = visualize_umap(features_train, features_val, labels_train, labels_val, pred_mal_val, ids_val, label_lungRADS_ordered, path_to_save_outputs_umap=config_args.path_to_save_outputs_umap)
    # # Save interactive UMAP
    # plot_and_save_interactive_projection(
    #     umap_embedding,
    #     labels_val,
    #     pred_mal_val,
    #     ids_val,
    #     save_path_html=f"{config_args.path_to_save_outputs_umap}/UMAP_interactive.html",
    #     method_name="UMAP"
    # )

    # # Save interactive t-SNE
    # plot_and_save_interactive_projection(
    #     tsne_embedding,
    #     labels_val,
    #     pred_mal_val,
    #     ids_val,
    #     save_path_html=f"{config_args.path_to_save_outputs_umap}/tSNE_interactive.html",
    #     method_name="t-SNE"
    # )

    umap_embedding_lidc, tsne_embedding_lidc = visualize_umap_original(features_train, features_test_lidc, labels_train, labels_test_lidc, pred_mal_test_lidc, path_to_save_outputs_umap=config_args.path_to_save_outputs_umap)
    
    # plot attributes distribution
    cluster_labels = get_aligned_umap_clusters(umap_embedding_lidc, align_by_axis=0)

    _ = plot_attribute_distributions_violin_by_cluster_and_group(
        attributes_val=attr_labels_test_lidc,
        cluster_labels=cluster_labels,
        group_labels=labels_test_lidc,
        attr_label_names=attr_label_names_privileged_info,
        path_to_save=config_args.path_to_save_outputs_umap,
        prefix="UMAP"
    )

    # plot_path = plot_attribute_distributions(
    #     attr_labels_test_lidc,
    #     cluster_labels,
    #     attr_label_names_privileged_info,
    #     path_to_save=config_args.path_to_save_outputs_umap,
    #     prefix="UMAP"
    # )
    # _ = plot_attribute_distributions_violin(
    #     attr_labels_test_lidc,
    #     cluster_labels,
    #     attr_label_names_privileged_info,
    #     path_to_save=config_args.path_to_save_outputs_umap,
    #     prefix="UMAP"
    # )
    # visual check
    cluster_colors = np.where(cluster_labels == 0, 'red', 'green')  # 0 = red (left), 1 = green (right)

    plt.figure(figsize=(8, 6))
    plt.scatter(
        umap_embedding_lidc[:, 0],
        umap_embedding_lidc[:, 1],
        c=cluster_colors,
        alpha=0.7,
        edgecolor='k',
        label=None
    )

    # Create a manual legend
    red_patch = mpatches.Patch(color='red', label='Cluster 0 (Left/Lower UMAP-1)')
    green_patch = mpatches.Patch(color='green', label='Cluster 1 (Right/Higher UMAP-1)')
    plt.legend(handles=[red_patch, green_patch], title="Cluster Assignment", loc="best")

    plt.title("UMAP Clusters (Visually Aligned)\nCluster 0 = Red (Left), Cluster 1 = Green (Right)")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    save_cluster_vis = f"{config_args.path_to_save_outputs_umap}/UMAP_clustersLIDC_visual_check_KMeans.png"
    plt.savefig(save_cluster_vis)
    plt.close()
    print(f"UMAP cluster visualization saved at {save_cluster_vis}")

    dist.destroy_process_group()