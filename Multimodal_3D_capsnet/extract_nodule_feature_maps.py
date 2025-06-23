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

torch.cuda.empty_cache()
# print umap feature maps

# Define a function to extract features from the Flatten layer
def extract_features_lungAmb(model, data_loader, device, save_path=None):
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
    patient_ids = np.array(list_ids)
    
    print(f"Extracted Features Shape: {features.shape}")
    print(f"Total Patient IDs: {len(patient_ids)}")

    # Save to .npz
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez_compressed(
            save_path,
            features=features,
            labels=labels,
            predictions=pred_mal,
            patient_ids=patient_ids
        )
        print(f"Saved features to {save_path}")

     # Save CSV with metadata
    csv_path = os.path.splitext(save_path)[0] + ".csv"
    df = pd.DataFrame({
        "patient_id": patient_ids,
        "label": labels,
        "prediction": pred_mal
    })
    df.to_csv(csv_path, index=False)
    print(f"Saved metadata to {csv_path}")

    return features, labels, pred_mal, list_ids 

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
        f"{config_args.path_to_save_image_embedding}",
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
    attr_label_names_privileged_info = ['subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
    ### LOAD test data from lungAmbition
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
    # df_merged = df_merged[df_merged['Group'] != 'False_Positive']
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
    features_val, labels_val, pred_mal_val, ids_val = extract_features_lungAmb(model, test_loader, device, save_path=os.path.join(config_args.path_to_save_image_embedding, "lungAmbition_embeddings.npz"))
    print(f"Extracted features for LungAmbition validation set: {features_val.shape}")

    # destroy the process group
    dist.destroy_process_group()