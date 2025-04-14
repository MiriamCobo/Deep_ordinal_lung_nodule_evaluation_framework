"""
Pytorch implementation of 3DCaps in paper
    Interpretable Medical Image Classification using Prototype Learning and Privileged Information .

Author: 
"""

import sys
import torch
import datetime
import numpy as np
from model.train_M import train_model
from model.test_M import val_lidc, test_lidc, test_lungAmbition
import pandas as pd
from sklearn.utils import class_weight
import logging
from model.plots import plot_training_metrics
sys.path.append('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/LoadData')
from loading_LIDC_8feb import load_lidc
from load_LungAmbition3D_test_data import load_lungAmbition
# for paralelization
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import matplotlib.pyplot as plt
import psutil
import ast
torch.cuda.empty_cache()

class EfficientNetB0Regularized(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.backbone = EfficientNetBNFeatures(
            model_name="efficientnet-b0",
            spatial_dims=3,
            in_channels=1,
            num_classes=1,  # Not used by this class
            pretrained=False,
            norm=("group", {"num_groups": 8, "eps": 1e-5, "affine": True})
        )
        self.backbone.extract_stacks = (7,)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(320, 3)  # 1280 is fixed for efficientnet-b0

    def forward(self, x):
        x = self.backbone(x)[0]
        # print("Shape after backbone:", x.shape)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

if __name__ == "__main__":
    import argparse
    import os
    import json
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description="ThreeDCaps")
    parser.add_argument('--config', type=str, default="config_test.json", help="Path to JSON config file")
    # Parse the arguments
    args = parser.parse_args()
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            config_args = SimpleNamespace(**config_dict)
    else:
        raise FileNotFoundError(f"Config file not found at {args.config}")

    if (not config_args.train and not config_args.test and not config_args.test_ext):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")
    
    # create from config_args.path_to_save_outputs subpaths to save data and results
    for path in [
        config_args.path_to_save_outputs,
        f"{config_args.path_to_save_outputs}/Model",
        f"{config_args.path_to_save_outputs}/Results",
        f"{config_args.path_to_save_outputs}/Figures",
        f"{config_args.path_to_save_outputs}/Test",
        config_args.path_to_save_dataset,
    ]:
        os.makedirs(path, exist_ok=True)
    # save output files in sys file
    sys.stdout = open(os.path.join(config_args.path_to_save_outputs, config_args.name_output_file), mode='w')
    original_stdout = sys.stdout
    print(config_args)# save prints in a txt file
    # Confirm the selected mode
    if getattr(config_args, "train", True):
        print("Running in training mode...")
    elif getattr(config_args, "test", True):
        print("Running in testing mode...")
    # monitor_system()
    
    if config_args.test:
        if config_args.model_name == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_name=\"name_model\"")
        dist.init_process_group(backend='nccl')
        # rank = dist.get_rank()
        # torch.cuda.set_device(rank)
        # device = torch.device(f"cuda:{rank}")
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
        path_model = config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt"
        checkpoint = torch.load(path_model, map_location=device)
        if isinstance(checkpoint, torch.nn.Module):
            print("Checkpoint contains a full model. Removing DDP wrapper if needed.")
            model = checkpoint
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model = model.module  # Remove DDP wrapper
        else:
            print("Checkpoint contains only state_dict. Initializing model first.")
            model = EfficientNetB0Regularized(dropout_rate=0.3)
            model.load_state_dict(checkpoint)

        model.to(device)
        # model = DDP(model, device_ids=[rank])
        train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                        resize_shape=config_args.crop_size,
                                                        splitnumber=config_args.splitnumber,
                                                        path_to_save_files=config_args.path_to_save_dataset,
                                                        margin_too_big_size=config_args.margin_too_big_size, 
                                                        number_ord_classes=config_args.number_ord_classes)
        print(f"Loaded LIDC data for fold {config_args.splitnumber}")
        first_item = next(iter(train_loader))
        numattributes=first_item[2].shape[1]
        # train_loader contains x, y_mask, y_attributes, y_mal, sampleID
        image_shape = first_item[0].shape
        mask_shape = first_item[1].shape
        print(f"Image shape: {image_shape}, Mask shape: {mask_shape}")
        print(f"y_mal shape{first_item[3].shape}, sampleID shape: {first_item[4].shape}")
        print(f"Attributes shape: {first_item[2].shape}")
        # monitor_system()
        print("Training samples: " + str(len(train_loader.dataset)))
        print("Val samples: " + str(len(val_loader.dataset)))
        print("Test samples: " + str(len(test_loader.dataset)))
        average_annotations_df = pd.read_csv(os.path.join(config_args.path_to_save_dataset, "average_annotations_LIDC-IDRI.csv"))
        # get ordinal_malignancy from average_annotations_df filtering by split_{splitnumber} == train
        ordinal_malignancy_label_train = average_annotations_df[average_annotations_df["split_" + str(config_args.splitnumber)] == "train"][f"ordinal_malignancy_{config_args.number_ord_classes}classes"]
        classes_array = np.array([int(c) for c in ordinal_malignancy_label_train])
        class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(classes_array), y=classes_array)
        print(f"{class_weights=}")
        class_weights = (
            torch.from_numpy(class_weights).float().to(device)
        )  # Transform to Tensor
        path_to_save_figs = config_args.path_to_save_outputs + "/Test/" + "ConfMatrix_TestLIDC_" + config_args.model_name
        path_to_save_csvs = config_args.path_to_save_outputs + "/Test/" + "TestResultsLIDC_" + config_args.model_name
        test_loss_all, test_usual_metrics_mal, results_1, results_c_a, results_a_a = test_lidc(testmodel=model.to(device), 
                                            data_loader=test_loader,
                                            arguments=config_args, class_weights=class_weights.to(device), num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs)
        # print test_usual_metrics_mal
        print("Test total loss = ",test_loss_all)
        print(f"Test Accuracy {test_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {test_usual_metrics_mal['balanced_accuracy']:.3f}")
        print(f"Test Mean Absolute Error {test_usual_metrics_mal['mae']:.3f}, UOC Index {test_usual_metrics_mal['uoc_index']:.3f}, QWK {test_usual_metrics_mal['qwk']:.3f}")
    
    if config_args.test_ext:
        # train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
        #                                                 resize_shape=config_args.crop_size,
        #                                                 splitnumber=config_args.splitnumber,
        #                                                 path_to_save_files=config_args.path_to_save_dataset,
        #                                                 margin_too_big_size=config_args.margin_too_big_size, 
        #                                                 number_ord_classes=config_args.number_ord_classes)
        if config_args.model_name == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_name=\"name_model\"")
        dist.init_process_group(backend='nccl')
        # rank = dist.get_rank()
        # torch.cuda.set_device(rank)
        # device = torch.device(f"cuda:{rank}")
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
        path_model = config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt"
        checkpoint = torch.load(path_model, map_location=device)
        if isinstance(checkpoint, torch.nn.Module):
            print("Checkpoint contains a full model. Removing DDP wrapper if needed.")
            model = checkpoint
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model = model.module  # Remove DDP wrapper
        else:
            print("Checkpoint contains only state_dict. Initializing model first.")
            model = EfficientNetB0Regularized(dropout_rate=0.3)
            model.load_state_dict(checkpoint)

        model.to(device)
        average_annotations_df = pd.read_csv(os.path.join(config_args.path_to_save_dataset, "average_annotations_LIDC-IDRI.csv"))
        # get ordinal_malignancy from average_annotations_df filtering by split_{splitnumber} == train
        ordinal_malignancy_label_train = average_annotations_df[average_annotations_df["split_" + str(config_args.splitnumber)] == "train"][f"ordinal_malignancy_{config_args.number_ord_classes}classes"]
        classes_array = np.array([int(c) for c in ordinal_malignancy_label_train])
        class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(classes_array), y=classes_array)
        print(f"{class_weights=}")
        class_weights = (
            torch.from_numpy(class_weights).float().to(device)
        )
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
        keep_indeterminates=True # we consider indeterminates those diagnosed 1-3 years after the CT/blood collection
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
        path_to_save_figs = config_args.path_to_save_outputs + "/Test/" + "ConfMatrix_TestLungAmbition_" + config_args.model_name
        path_to_save_csvs = config_args.path_to_save_outputs + "/Test/" + "TestResultsLungAmbition_" + config_args.model_name
        test_usual_metrics_mal, results_1, results_c_a, results_a_a = test_lungAmbition(testmodel=model, 
                                             data_loader=test_loader, 
                                             arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                             device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs)
        # print test_usual_metrics_mal
        print(f"Test Accuracy {test_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {test_usual_metrics_mal['balanced_accuracy']:.3f}")
        print(f"Test Mean Absolute Error {test_usual_metrics_mal['mae']:.3f}, UOC Index {test_usual_metrics_mal['uoc_index']:.3f}, QWK {test_usual_metrics_mal['qwk']:.3f}")
    # Clean up
    # dist.destroy_process_group()
sys.stdout.close()