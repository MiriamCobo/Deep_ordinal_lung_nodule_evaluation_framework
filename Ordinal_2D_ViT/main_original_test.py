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
from monai.networks.nets import ViT
torch.cuda.empty_cache()

class ViTForDDP(ViT):
    def forward(self, x):
        x = self.patch_embedding(x)
        if hasattr(self, "cls_token"):
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if hasattr(self, "classification_head"):
            x = self.classification_head(x[:, 0])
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
        resize_shape=(config_args.crop_size, config_args.crop_size)
        path_model = config_args.path_to_save_outputs + "/Model/" + config_args.model_name+ ".pt"
        checkpoint = torch.load(path_model, map_location=device)
        if isinstance(checkpoint, torch.nn.Module):
            print("Checkpoint contains a full model. Removing DDP wrapper if needed.")
            model = checkpoint
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model = model.module  # Remove DDP wrapper
        else:
            print("Checkpoint contains only state_dict. Initializing model first.")
            model = ViTForDDP(
                        in_channels=1,               # Number of image channels (e.g. grayscale = 1)
                        img_size=resize_shape,       # Input image size (adjust to your actual input)
                        patch_size=(16, 16),     # Size of each patch
                        hidden_size=768,             # Dimensionality of the patch embeddings
                        mlp_dim=3072,                # Hidden layer size in the MLP
                        num_layers=12,               # Number of transformer layers
                        num_heads=12,                # Number of self-attention heads
                        classification=True,         # Whether to output classification scores
                        num_classes=3,               # Output classes
                        dropout_rate=0.2,            # Dropout rate
                        spatial_dims=2,              # For 2D input
                        post_activation= False # Whether to apply activation after the final layer
                    )
            model.load_state_dict(checkpoint)

        model.to(device)
        # model = DDP(model, device_ids=[rank])
        train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                      resize_shape=config_args.crop_size,
                                                      splitnumber=config_args.splitnumber,
                                                      path_to_save_files=config_args.path_to_save_dataset,
                                                      margin_too_big_size=config_args.margin_too_big_size, 
                                                      number_ord_classes=config_args.number_ord_classes,
                                                      threeD=False)
        print(f"Loaded LIDC data for fold {config_args.splitnumber}")
        first_item = next(iter(train_loader))
        numattributes=first_item[2].shape[1]
        # train_loader contains x, y_mask, y_attributes, y_mal, sampleID
        image_shape = first_item[0].shape
        mask_shape = first_item[1].shape
        print(f"Image shape: {image_shape}, Mask shape: {mask_shape}")
        print(f"y_mal shape{first_item[3].shape}, sampleID shape: {first_item[4].shape}")
        print(f"Attributes shape: {first_item[2].shape}")
        # check numattributes is same size as attr_label_names
        assert numattributes == 8, f"Number of attributes {numattributes} is different from 8"
        # select correct attribute names:
        attr_label_names_privileged_info = ['subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
        print("All attributes in dataset: " + str(attr_label_names))
        print("Attributes used in privileged information: " + str(attr_label_names_privileged_info))
        # monitor_system()
        print("Training samples: " + str(len(train_loader.dataset)))
        print("Val samples: " + str(len(val_loader.dataset)))
        print("Test samples: " + str(len(test_loader.dataset)))
        all_labels = []
        for _, _, _, y_mal, _ in train_loader:  # y_mal: [B]
            labels_np = y_mal.cpu().numpy()     # to numpy
            labels_np = labels_np.flatten()     # ensure 1D
            all_labels.extend(labels_np)        # collect
        all_labels = np.array(all_labels)
        # print counts of each class in all_labels
        all_labels = np.array(all_labels).astype(int)
        unique, counts = np.unique(all_labels, return_counts=True)
        for label, count in zip(unique, counts):
            print(f"Class {label}: {count} samples")
        class_weights_np = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=np.unique(all_labels),
            y=all_labels
        )
        print(f"{class_weights_np=}")
        class_weights = torch.from_numpy(class_weights_np).float().to(device)
        best_aggregation_type = "avg"
        path_to_save_figs = config_args.path_to_save_outputs + "/Test/" + "ConfMatrix_TestLIDC_" + config_args.model_name
        path_to_save_csvs = config_args.path_to_save_outputs + "/Test/" + "TestResultsLIDC_" + config_args.model_name
        test_loss_all, test_usual_metrics_mal, results_1, results_c_a, results_a_a = test_lidc(testmodel=model.to(device), 
                                            data_loader=test_loader, 
                                            arguments=config_args, class_weights=class_weights.to(device), num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, best_aggregation_type=best_aggregation_type)
        # print test_usual_metrics_mal
        print("Test total loss = ",test_loss_all)
        print(f"Test Accuracy {test_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {test_usual_metrics_mal['balanced_accuracy']:.3f}")
        print(f"Test Mean Absolute Error {test_usual_metrics_mal['mae']:.3f}, UOC Index {test_usual_metrics_mal['uoc_index']:.3f}, QWK {test_usual_metrics_mal['qwk']:.3f}")
        dist.destroy_process_group()
    if config_args.test_ext:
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
        resize_shape=(config_args.crop_size, config_args.crop_size)
        path_model = config_args.path_to_save_outputs + "/Model/" + config_args.model_name+ ".pt"
        checkpoint = torch.load(path_model, map_location=device)
        if isinstance(checkpoint, torch.nn.Module):
            print("Checkpoint contains a full model. Removing DDP wrapper if needed.")
            model = checkpoint
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model = model.module  # Remove DDP wrapper
        else:
            print("Checkpoint contains only state_dict. Initializing model first.")
            model = ViTForDDP(
                        in_channels=1,               # Number of image channels (e.g. grayscale = 1)
                        img_size=resize_shape,       # Input image size (adjust to your actual input)
                        patch_size=(16, 16),     # Size of each patch
                        hidden_size=768,             # Dimensionality of the patch embeddings
                        mlp_dim=3072,                # Hidden layer size in the MLP
                        num_layers=12,               # Number of transformer layers
                        num_heads=12,                # Number of self-attention heads
                        classification=True,         # Whether to output classification scores
                        num_classes=3,               # Output classes
                        dropout_rate=0.2,            # Dropout rate
                        spatial_dims=2,              # For 2D input
                        post_activation= False # Whether to apply activation after the final layer
                    )
            model.load_state_dict(checkpoint)

        model.to(device)
        if not config_args.test:
            train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                        resize_shape=config_args.crop_size,
                                                        splitnumber=config_args.splitnumber,
                                                        path_to_save_files=config_args.path_to_save_dataset,
                                                        margin_too_big_size=config_args.margin_too_big_size, 
                                                        number_ord_classes=config_args.number_ord_classes,
                                                        threeD=False)
            print(f"Loaded LIDC data to calculate weights for fold {config_args.splitnumber}")
            first_item = next(iter(train_loader))
            numattributes=first_item[2].shape[1]
            # train_loader contains x, y_mask, y_attributes, y_mal, sampleID
            image_shape = first_item[0].shape
            mask_shape = first_item[1].shape
            print(f"Image shape: {image_shape}, Mask shape: {mask_shape}")
            print(f"y_mal shape{first_item[3].shape}, sampleID shape: {first_item[4].shape}")
            print(f"Attributes shape: {first_item[2].shape}")
            # check numattributes is same size as attr_label_names
            assert numattributes == 8, f"Number of attributes {numattributes} is different from 8"
            # select correct attribute names:
            attr_label_names_privileged_info = ['subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
            print("All attributes in dataset: " + str(attr_label_names))
            print("Attributes used in privileged information: " + str(attr_label_names_privileged_info))
            # monitor_system()
            print("Training samples: " + str(len(train_loader.dataset)))
            print("Val samples: " + str(len(val_loader.dataset)))
            print("Test samples: " + str(len(test_loader.dataset)))
            all_labels = []
            for _, _, _, y_mal, _ in train_loader:  # y_mal: [B]
                labels_np = y_mal.cpu().numpy()     # to numpy
                labels_np = labels_np.flatten()     # ensure 1D
                all_labels.extend(labels_np)        # collect
            all_labels = np.array(all_labels)
            # print counts of each class in all_labels
            all_labels = np.array(all_labels).astype(int)
            unique, counts = np.unique(all_labels, return_counts=True)
            for label, count in zip(unique, counts):
                print(f"Class {label}: {count} samples")
            class_weights_np = class_weight.compute_class_weight(
                class_weight='balanced',
                classes=np.unique(all_labels),
                y=all_labels
            )
            print(f"{class_weights_np=}")
            class_weights = torch.from_numpy(class_weights_np).float().to(device)
            best_aggregation_type = "avg"
        ### LOAD test data from lungAmbition!
        df_merged = pd.read_csv('/gpfs/projects/computacion/cobom/data/LungAmbition/Excels_merged/LungAmbitionMergedAllGroupUpdated3mar2025.csv')
        #### seguir revisando aqui!!!!
        df_merged = df_merged[['ID_proteinData', 'Group', 'GroupUpdated', 'Stage_category', 'NRRD_File', 'SEG_Files', 'Cancer_Status', 'TimeYears_CT_blood']]
        df_merged['SEG_Files'] = df_merged['SEG_Files'].apply(ast.literal_eval)
        # skip patients where SEG_Files is an empty listMalignancy
        df_merged = df_merged[df_merged['SEG_Files'].apply(lambda x: len(x) > 0)]
        df_indet_year1 = df_merged[(df_merged['GroupUpdated'] == 'IndeterminatePreLungCancer') & (df_merged['TimeYears_CT_blood'] == 1)]
        df_indet_year1['Malignancy'] = df_indet_year1.apply(
            lambda row: 0 if row['Cancer_Status'] == 0
            else 1 if row['TimeYears_CT_blood'] in [1, 2, 3]
            else 2,
            axis=1)
        df_indet_year2 = df_merged[(df_merged['GroupUpdated'] == 'IndeterminatePreLungCancer') & (df_merged['TimeYears_CT_blood'] == 2)]
        df_indet_year2['Malignancy'] = df_indet_year2.apply(
            lambda row: 0 if row['Cancer_Status'] == 0
            else 1 if row['TimeYears_CT_blood'] in [1, 2, 3]
            else 2,
            axis=1)
        df_indet_year3 = df_merged[(df_merged['GroupUpdated'] == 'IndeterminatePreLungCancer') & (df_merged['TimeYears_CT_blood'] == 3)]
        df_indet_year3['Malignancy'] = df_indet_year3.apply(
            lambda row: 0 if row['Cancer_Status'] == 0
            else 1 if row['TimeYears_CT_blood'] in [1, 2, 3]
            else 2,
            axis=1)
        df_false_positive = df_merged[(df_merged['GroupUpdated'] == 'False_Positive')]
        df_false_positive['Malignancy'] = df_false_positive.apply(
            lambda row: 0 if row['Cancer_Status'] == 0
            else 1 if row['TimeYears_CT_blood'] in [1, 2, 3]
            else 2,
            axis=1)
        keep_indeterminates=False # we consider indeterminates those diagnosed 1-3 years after the CT/blood collection
        if keep_indeterminates:
            df_merged = df_merged[df_merged['GroupUpdated'].isin(['Lung_Cancer', 'Benign_Nodules', 'IndeterminatePreLungCancer'])]##, 'False_Positive'])] ignore FP for now
            df_merged = df_merged[
                (df_merged['Cancer_Status'] == 0) |
                ((df_merged['Cancer_Status'] == 1) & (df_merged['TimeYears_CT_blood'].isin([0, 1, 2, 3])))
            ]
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
            df_merged = df_merged[df_merged['GroupUpdated'].isin(['Lung_Cancer', 'Benign_Nodules'])]##, 'False_Positive'])] ignore FP for now
            df_merged = df_merged[(df_merged['Cancer_Status'] == 0) | ((df_merged['Cancer_Status'] == 1) & (df_merged['TimeYears_CT_blood'] == 0))]
            # define a new malignancy column, if Cancer_Status is 0, then malignancy is 0, else 2 according to proposed method
            df_merged['Malignancy'] = df_merged['Cancer_Status'].apply(lambda x: 0 if x == 0 else 2)
            print("Total number of malignancy labels:", df_merged.Malignancy.value_counts())
            print(f"Total number of patients per Group to analyze: {df_merged.Group.value_counts()}")
        path_to_folds_csv = config_args.path_to_folds
        n_folds = config_args.n_folds
        # Create an empty list to save metrics
        metrics_list = []
        # for fold_i in range(0, 1): ### revise!!
            # print("Computing fold:", fold_i)
            # fold_data = pd.read_csv(os.path.join(path_to_folds_csv, f'id2splitfold_{fold_i}.csv'))
            # test_index = fold_data[fold_data['split'] == 'test']['ID_proteinData']
            # test = df_merged.loc[df_merged['ID_proteinData'].isin(test_index)]
            # print("Test, total benign nodules", test[test['Malignancy'] == 0].shape[0], "lung cancer", test[test['Malignancy'] == 1].shape[0])
            # careful to correctly load the data write test instead of df_merged!! revise!!
        test_loader = load_lungAmbition(df_merged, batch_size=config_args.batch_size, spatial_size=[32, 32, 32], shuffle=False, type_processing = None, threeD=False)
        path_to_save_figs = config_args.path_to_save_outputs + "/Test/" + "ConfMatrix_TestLungAmbition_" + config_args.model_name
        path_to_save_csvs = config_args.path_to_save_outputs + "/Test/" + "TestResultsLungAmbition_" + config_args.model_name
        test_usual_metrics_mal, results_1, results_c_a, results_a_a = test_lungAmbition(testmodel=model, 
                                            data_loader=test_loader,  
                                            arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, best_aggregation_type=best_aggregation_type)#, fold=fold_i)
        # print test_usual_metrics_mal
        print(f"Test Accuracy {test_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {test_usual_metrics_mal['balanced_accuracy']:.3f}")
        print(f"Test Mean Absolute Error {test_usual_metrics_mal['mae']:.3f}, Test RMSE {test_usual_metrics_mal['rmse']:.3f}, UOC Index {test_usual_metrics_mal['uoc_index']:.3f}, QWK {test_usual_metrics_mal['qwk']:.3f}")
        print("Test indeterminates year 1")
        test_loader_indet_year1 = load_lungAmbition(df_indet_year1, batch_size=config_args.batch_size, spatial_size=[32, 32, 32], shuffle=False, type_processing = None, threeD=False)
        _, _, _, _ = test_lungAmbition(testmodel=model,
                                            data_loader=test_loader_indet_year1,  
                                            arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, indet=True)
        print("Test indeterminates year 2")
        test_loader_indet_year2 = load_lungAmbition(df_indet_year2, batch_size=config_args.batch_size, spatial_size=[32, 32, 32], shuffle=False, type_processing = None, threeD=False)
        _, _, _, _ = test_lungAmbition(testmodel=model,
                                            data_loader=test_loader_indet_year2,  
                                            arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, indet=True)
        print("Test indeterminates year 3")
        test_loader_indet_year3 = load_lungAmbition(df_indet_year3, batch_size=config_args.batch_size, spatial_size=[32, 32, 32], shuffle=False, type_processing = None, threeD=False)
        _, _, _, _ = test_lungAmbition(testmodel=model,
                                            data_loader=test_loader_indet_year3,  
                                            arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, indet=True)    
        print("Test false positives")
        test_loader_false_positive = load_lungAmbition(df_false_positive, batch_size=config_args.batch_size, spatial_size=[32, 32, 32], shuffle=False, type_processing = None, threeD=False)
        _, _, _, _ = test_lungAmbition(testmodel=model,
                                            data_loader=test_loader_false_positive,  
                                            arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, indet=True)                                
        # test_usual_metrics_mal["fold"] = fold_i
        metrics_list.append(test_usual_metrics_mal.copy())
        # Create DataFrame from list of metrics
        df_metrics = pd.DataFrame(metrics_list)
        # Drop the fold column, keep only metric columns
        metric_columns = [col for col in df_metrics.columns if col != "fold"]

        # Explicitly convert all metric columns to float
        df_metrics[metric_columns] = df_metrics[metric_columns].astype(float)
        # Save to CSV
        df_metrics.to_csv(config_args.path_to_save_outputs + "/Test/" + "TestLungAmbition_Metrics"+config_args.model_name+".csv", index=False)
        # summary = df_metrics.drop(columns=["fold"]).agg(["mean", "std"]).T
        # summary = summary.rename(columns={"mean": "Mean", "std": "Std"})

        # # Print summary nicely
        # print("\n LungAmbition Metric Summary Across Folds:")
        # for metric, row in summary.iterrows():
        #     print(f"{metric}: {row['Mean']:.4f} ± {row['Std']:.4f}")
            # Clean up
        dist.destroy_process_group()
sys.stdout.close()