"""
Pytorch implementation of 3DCaps in paper
    Interpretable Medical Image Classification using Prototype Learning and Privileged Information .

Author: 
"""

import sys
import torch
import datetime
import numpy as np
from model.models_M import SimplerTwoDCapsNet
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
import psutil
torch.cuda.empty_cache()

if __name__ == "__main__":
    import argparse
    import os
    import json
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description="ThreeDCaps")
    parser.add_argument('--config', type=str, default="config.json", help="Path to JSON config file")
    # Parse the arguments
    args = parser.parse_args()
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            config_args = SimpleNamespace(**config_dict)
    else:
        raise FileNotFoundError(f"Config file not found at {args.config}")

    if (not config_args.train and not config_args.test):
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
    
    train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                      resize_shape=config_args.crop_size,
                                                      splitnumber=config_args.splitnumber,
                                                      path_to_save_files=config_args.path_to_save_dataset,
                                                      margin_too_big_size=config_args.margin_too_big_size, 
                                                      number_ord_classes=config_args.number_ord_classes,
                                                      threeD=False)
    print(f"Loaded LIDC data for fold {config_args.splitnumber}")
    attr_label_names_privileged_info = ['subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
    print("All attributes in dataset: " + str(attr_label_names))
    print("Attributes used in privileged information: " + str(attr_label_names_privileged_info))
    first_item = next(iter(train_loader))
    numattributes=first_item[2].shape[1]
    # train_loader contains x, y_mask, y_attributes, y_mal, sampleID
    image_shape = first_item[0].shape
    mask_shape = first_item[1].shape
    print(f"Image shape: {image_shape}, Mask shape: {mask_shape}")
    print(f"y_mal shape{first_item[3].shape}, sampleID shape: {first_item[4].shape}")
    print(f"Attributes shape: {first_item[2].shape}")
    if config_args.train:
        dist.init_process_group(backend='nccl')
        # Set up device
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")

        seed = 1
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        logging.basicConfig(stream=sys.stdout, level=logging.INFO)

        resize_shape=(config_args.crop_size, config_args.crop_size)
        all_epochs_metrics = pd.DataFrame(columns=[
            'epoch', 'train_loss', 'train_acc', 'train_bal_acc', 'train_mae', 'train_uoc_index', 'train_QWK', 
            'train_correct_att_within1_norm', 'train_correct_att_norm', 'val_loss',
            'val_acc_avg', 'val_bal_acc_avg', 'val_mae_avg', 'val_uoc_index_avg', 'val_QWK_avg',
            'val_acc_max', 'val_bal_acc_max', 'val_mae_max', 'val_uoc_index_max', 'val_QWK_max',
            'val_correct_att_within1_norm', 'val_correct_att_norm'
        ])
        model = SimplerTwoDCapsNet(input_size=[1, *resize_shape], numcaps=8, routings=config_args.routings,
                             out_dim_caps=config_args.out_dim_caps, activation_fn="softmax", num_ord_classes=config_args.number_ord_classes,
                             device=device)
        model.to(device)
        model = DDP(model, device_ids=[rank])
        print(model)
        # monitor_system()

        optimizer = torch.optim.AdamW(model.parameters(), lr=config_args.lr, weight_decay=0.01, amsgrad=True)
        # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #     optimizer, mode='min', factor=0.5, patience=5)
        scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer,
            base_lr=1e-5,    # Minimum LR
            max_lr=1e-3,     # Maximum LR
            step_size_up=2000,  # Number of iterations to increase LR
            mode='triangular2',  # Scale function: triangular2 reduces amplitude by half each cycle
            cycle_momentum=False # Disable momentum updates (not needed for Adam)
        )

        print("Training samples: " + str(len(train_loader.dataset)))
        print("Val samples: " + str(len(val_loader.dataset)))
        print("Test samples: " + str(len(test_loader.dataset)))
        sample_ids = np.array([data[-1].item() if torch.is_tensor(data[-1]) else data[-1] for data in train_loader.dataset]).flatten()  # Extract sampleID directly from the dataset
        print(f"sample_ids shape: {np.shape(sample_ids)}")
        num_samples = int(config_args.shareAttrLabels * len(sample_ids))  # Number of samples to include
        print("num_samples", num_samples)
        sys.stdout.flush()
        train_samples_with_attrLabels_Loss = torch.tensor(np.random.choice(sample_ids, num_samples, replace=False), dtype=torch.long)
        print(train_samples_with_attrLabels_Loss)
        ### not all training samples are assumed to have attribute labels. 
        ### By controlling config_args.shareAttrLabels, you can simulate scenarios where
        ### only a subset of the dataset has attribute labels, mimicking a semi-supervised learning setup
        print(str(len(train_samples_with_attrLabels_Loss)) + " samples are being considered of having attribute labels")
        best_val_bal_acc = 0.0
        best_epoch_val_bal_acc = 0
        datestr = str(datetime.datetime.now())
        print("This run has datestr " + datestr)
        patience = 20 # change to retrain 16 feb 2024
        early_stop = False
        epochs_no_improve = 0
        ## defining class weights to acount for class imbalance, here we calculate them in 2D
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
        print("Training")
        lrs = []
        best_aggregation_type = None
        for epoch in range(config_args.epochs):
            print("Epoch " + str(epoch) + ' ' + '-' * 70)
            model, all_train_loss, usual_metrics_mal, correct_att_within1_norm, correct_att_norm = train_model( ### here Id return epoch metrics
                model, train_loader, config_args, optim=optimizer,
                idx_with_attri=train_samples_with_attrLabels_Loss, 
                class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                lam_attr=config_args.lam_attr, lam_recon=config_args.lam_recon, device=device)
            print('Train total loss = %.3f, pred loss = %.3f, attribute loss = %.3f, reconstruction loss = %.3f' % (
                all_train_loss['total'], all_train_loss['pred'], all_train_loss['attr'], all_train_loss['recon']))
            print(f"Training Accuracy {usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {usual_metrics_mal['balanced_accuracy']:.3f}")
            print(f"Training Mean Absolute Error {usual_metrics_mal['mae']:.3f}, UOC Index {usual_metrics_mal['uoc_index']:.3f}, QWK {usual_metrics_mal['qwk']:.3f}")
            print("Training Attributes within 1: " + str(correct_att_within1_norm))
            print("Training Attributes: " + str(correct_att_norm))
            # careful because in training metrics are per slice and in val and test aggregated in 3D
            print("Validation")
            val_loss_all, val_metrics_dict, val_correct_att_within1_norm, val_correct_att_norm = val_lidc(testmodel=model, 
                                             data_loader=val_loader, lam_attr=config_args.lam_attr, lam_recon=config_args.lam_recon,
                                             attr_label_names = attr_label_names,
                                             arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                             device=device)
            print('Val total loss = %.3f, val pred loss = %.3f, val attribute loss = %.3f, val reconstruction loss = %.3f' % (
                val_loss_all['total'], val_loss_all['pred'], val_loss_all['attr'], val_loss_all['recon']))
            # scheduler.step(val_loss_all['total'])
            scheduler.step()
            lrs.append(scheduler.get_last_lr()[0])
            # Separate metrics
            val_metrics_avg = val_metrics_dict["avg_agg"]
            val_metrics_max = val_metrics_dict["max_agg"]

            print(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
            bal_acc_avg = val_metrics_avg['balanced_accuracy']
            bal_acc_max = val_metrics_max['balanced_accuracy']

            # Use the aggregation that yields higher balanced accuracy
            if bal_acc_avg >= bal_acc_max:
                best_agg_type = "avg"
                val_bal_acc = bal_acc_avg
                selected_metrics = val_metrics_avg
            else:
                best_agg_type = "max"
                val_bal_acc = bal_acc_max
                selected_metrics = val_metrics_max

            print(f"Selected aggregation for early stopping: {best_agg_type.upper()} (Balanced Accuracy: {val_bal_acc:.3f})")
            print(f"Validation Accuracy {selected_metrics['accuracy']:.3f}, Balanced Accuracy {val_bal_acc:.3f}")
            print(f"Validation Mean Absolute Error {selected_metrics['mae']:.3f}, UOC Index {selected_metrics['uoc_index']:.3f}, QWK {selected_metrics['qwk']:.3f}")

            if val_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_bal_acc
                epochs_no_improve = 0
                best_epoch_val_bal_acc = epoch
                best_aggregation_type = best_agg_type
                print("New best val accuracy. Saving model.")
                torch.save(model, config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print("Early stopping")
                    break
            all_epochs_metrics = pd.concat([all_epochs_metrics if not all_epochs_metrics.empty else None,
                                    pd.DataFrame([[
                                        epoch,
                                        all_train_loss['total'],
                                        usual_metrics_mal['accuracy'],
                                        usual_metrics_mal['balanced_accuracy'],
                                        usual_metrics_mal['mae'],
                                        usual_metrics_mal['uoc_index'],
                                        usual_metrics_mal['qwk'],
                                        correct_att_within1_norm,
                                        correct_att_norm,
                                        val_loss_all['total'],
                                        val_metrics_avg['accuracy'],
                                        val_metrics_avg['balanced_accuracy'],
                                        val_metrics_avg['mae'],
                                        val_metrics_avg['uoc_index'],
                                        val_metrics_avg['qwk'],
                                        val_metrics_max['accuracy'],
                                        val_metrics_max['balanced_accuracy'],
                                        val_metrics_max['mae'],
                                        val_metrics_max['uoc_index'],
                                        val_metrics_max['qwk'],
                                        val_correct_att_within1_norm,
                                        val_correct_att_norm
                                    ]], columns=all_epochs_metrics.columns)], ignore_index=True)
            sys.stdout.flush()
        print(f"Training completed, best validation balanced accuracy: {best_val_bal_acc} at epoch {best_epoch_val_bal_acc}, with best aggregation type: {best_aggregation_type}")
        # plot training and validation metrics
        path_to_save_figs = config_args.path_to_save_outputs + "/Figures/" + "training_val_metrics_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".png"
        all_epochs_metrics = all_epochs_metrics.apply(lambda col: col.apply(lambda x: x.detach().cpu().numpy() if hasattr(x, 'detach') else x)) # convert to numpy if there are pytorch tensors
        all_epochs_metrics.to_csv(config_args.path_to_save_outputs + "/Results/" + "training_val_metrics_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".csv", index=False)
        plot_training_metrics(all_epochs_metrics, path_to_save_figs, names_attributes=attr_label_names_privileged_info)
        plt.plot(lrs)
        plt.xlabel("Iterations")
        plt.ylabel("Learning Rate")
        plt.title("Cyclic Learning Rate Progression")
        plt.savefig(config_args.path_to_save_outputs + "/Figures/" + "cyclic_lr_progression_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".png")
        plt.close()

    if config_args.test: 
        if not config_args.train:
            dist.init_process_group(backend='nccl')
            # if device does not exist, create it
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
            path_model = config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt"
            checkpoint = torch.load(path_model, map_location=device)
            if isinstance(checkpoint, torch.nn.Module):
                print("Checkpoint contains a full model. Removing DDP wrapper if needed.")
                model = checkpoint
                if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                    model = model.module  # Remove DDP wrapper
            else:
                print("Checkpoint contains only state_dict. Initializing model first.")
                model = SimplerTwoDCapsNet(input_size=[1, *resize_shape], numcaps=8, routings=config_args.routings,
                             out_dim_caps=config_args.out_dim_caps, activation_fn="softmax", num_ord_classes=config_args.number_ord_classes,
                             device=device)
                model.to(device)
                model.load_state_dict(checkpoint)
            all_labels = []
            for _, _, _, y_mal, _ in train_loader:  # y_mal: [B]
                labels_np = y_mal.cpu().numpy()     # to numpy
                labels_np = labels_np.flatten()     # ensure 1D
                all_labels.extend(labels_np)        # collect
            all_labels = np.array(all_labels)
            class_weights_np = class_weight.compute_class_weight(
                class_weight='balanced',
                classes=np.unique(all_labels),
                y=all_labels
            )
            print(f"{class_weights_np=}")
            class_weights = torch.from_numpy(class_weights_np).float().to(device)
            best_aggregation_type = "max"

        path_to_save_figs = config_args.path_to_save_outputs + "/Test/" + "ConfMatrix_TestLIDC_" + config_args.model_name
        path_to_save_csvs = config_args.path_to_save_outputs + "/Test/" + "TestResultsLIDC_" + config_args.model_name
        test_loss_all, test_usual_metrics_mal, test_correct_att_within1_norm, test_correct_att_norm, results_1, results_c_a, results_a_a = test_lidc(testmodel=model, 
                                            data_loader=test_loader, lam_attr=config_args.lam_attr, lam_recon=config_args.lam_recon,
                                            attr_label_names = attr_label_names,
                                            arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                            device=device, path_to_save_figs = path_to_save_figs, path_to_save_csvs = path_to_save_csvs, best_aggregation_type=best_aggregation_type)
        # print test_usual_metrics_mal
        print('Test total loss = %.3f, test pred loss = %.3f, test attribute loss = %.3f, test reconstruction loss = %.3f' % (
                test_loss_all['total'], test_loss_all['pred'], test_loss_all['attr'], test_loss_all['recon']))
        print(f"Test Accuracy {test_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {test_usual_metrics_mal['balanced_accuracy']:.3f}")
        print(f"Test Mean Absolute Error {test_usual_metrics_mal['mae']:.3f}, UOC Index {test_usual_metrics_mal['uoc_index']:.3f}, QWK {test_usual_metrics_mal['qwk']:.3f}")
        print("Test Attributes within 1: " + str(test_correct_att_within1_norm))
        print("Test Attributes: " + str(test_correct_att_norm))
        if config_args.train:
            # Clean up
            dist.destroy_process_group()
    
    if config_args.test_ext:
        str_cuda=config_args.gpu_device
        device = torch.device(str_cuda if torch.cuda.is_available() else "cpu")
        ### LOAD test data from lungAmbition!
        if config_args.model_name == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_name=\"name_model\"")
        path_model = config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt"
        model = torch.load(path_model)
        path_to_save_figs = config_args.path_to_save_outputs + "/Test/" + "ConfMatrix_TestLungAmbition_" + config_args.model_name
        test_loss_all, test_usual_metrics_mal, test_correct_att_within1_norm, test_correct_att_norm = test_lungAmbition(testmodel=model, 
                                             data_loader=test_loader,
                                             arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                             device=device, path_to_save_figs = path_to_save_figs)
        # print test_usual_metrics_mal
        print('Test total loss = %.3f, test pred loss = %.3f' % (
            test_loss_all['total'], test_loss_all['pred']))
        print(f"Test Accuracy {test_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {test_usual_metrics_mal['balanced_accuracy']:.3f}")
        print(f"Test Mean Absolute Error {test_usual_metrics_mal['mae']:.3f}, UOC Index {test_usual_metrics_mal['uoc_index']:.3f}, QWK {test_usual_metrics_mal['qwk']:.3f}")

sys.stdout.close()