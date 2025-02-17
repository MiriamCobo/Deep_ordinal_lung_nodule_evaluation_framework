"""
Pytorch implementation of 3DCaps in paper
    Interpretable Medical Image Classification using Prototype Learning and Privileged Information .

Author: 
"""

import sys
import torch
import datetime
import numpy as np
from model.models_M import SimplerThreeDCapsNet
from model.train_M import train_model
from model.test_M import val_lidc, test_lidc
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
import gc
import torch.multiprocessing as mp
import psutil

def monitor_system():
    """Monitor GPU memory, RAM usage, and CPU usage."""
    print("\n  **System Monitoring**  ")

    # Check RAM usage
    ram = psutil.virtual_memory()
    print(f"RAM Total: {ram.total / 1024**3:.2f} GB")
    print(f"RAM Used: {ram.used / 1024**3:.2f} GB")
    print(f"RAM Available: {ram.available / 1024**3:.2f} GB")
    print(f"RAM Usage: {ram.percent}%")

    # Check CPU usage
    print(f"CPU Usage: {psutil.cpu_percent()}%")

    # Check GPU information if CUDA is available
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"\n Number of GPUs: {num_gpus}")

        for i in range(num_gpus):
            total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**2  # Convert to MB
            allocated_memory = torch.cuda.memory_allocated(i) / 1024**2  # MB
            reserved_memory = torch.cuda.memory_reserved(i) / 1024**2  # MB
            available_memory = total_memory - allocated_memory  # MB

            print(f"\n🔹 GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"   🔸 Total Memory: {total_memory:.2f} MB")
            print(f"   🔸 Memory Allocated: {allocated_memory:.2f} MB")
            print(f"   🔸 Memory Reserved: {reserved_memory:.2f} MB")
            print(f"   🔸 Memory Free: {available_memory:.2f} MB")
    else:
        print("No GPU available!")

if __name__ == "__main__":
    import argparse
    import os
    import json
    from types import SimpleNamespace
    torch.cuda.empty_cache()
    mp.set_start_method("forkserver", force=True)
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

    if (not config_args.train and not config_args.test) or (config_args.train and config_args.test):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")
    
    # create from config_args.path_to_save_outputs subpaths to save data and results
    for path in [
        config_args.path_to_save_outputs,
        f"{config_args.path_to_save_outputs}/Model",
        f"{config_args.path_to_save_outputs}/Results",
        f"{config_args.path_to_save_outputs}/Figures",
        config_args.path_to_save_dataset,
    ]:
        os.makedirs(path, exist_ok=True)

    # get gpu
    str_cuda=config_args.gpu_device
    device = torch.device(str_cuda if torch.cuda.is_available() else print("Erroooooor!!!!!!!!!!!!!!!!!"))
    print(f"CUDA Available: {torch.cuda.is_available()}")
    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs: {num_gpus}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Allocated Memory: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB")
        print(f"  Cached Memory: {torch.cuda.memory_reserved(i) / 1024**2:.2f} MB")
    # paralelization
    # Initialize process group
    # dist.init_process_group(backend='nccl')

    # # Set up device
    # rank = dist.get_rank()
    # world_size = dist.get_world_size()
    # torch.cuda.set_device(rank)
    # device = torch.device(f"cuda:{rank}")

    # Set memory limits to prevent excessive RAM usage
    # torch.cuda.set_per_process_memory_fraction(0.8, device=rank)  # Limits PyTorch memory allocation
    # Ensure PyTorch multiprocessing does not fork too many threads
    # os.environ["OMP_NUM_THREADS"] = "1"
    print("Before reading data")
    monitor_system()
    sys.stdout.flush()
    train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                      resize_shape=config_args.crop_size,
                                                      splitnumber=config_args.splitnumber,
                                                      path_to_save_files=config_args.path_to_save_dataset,
                                                      margin_too_big_size=config_args.margin_too_big_size, 
                                                      number_ord_classes=config_args.number_ord_classes)#,
                                                    #  rank = rank, num_replicas = world_size)
    print(f"Loaded LIDC data for fold {config_args.splitnumber}")
    monitor_system()

    # save output files in sys file
    # sys.stdout = open(os.path.join(config_args.path_to_save_outputs, config_args.name_output_file), mode='w')
    # original_stdout = sys.stdout
    print(config_args)# save prints in a txt file
    # Confirm the selected mode
    if getattr(config_args, "train", True):
        print("Running in training mode...")
    elif getattr(config_args, "test", True):
        print("Running in testing mode...")

    seed = 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    # logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    print("Before train_loader next iter")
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
    sys.stdout.flush()
    resize_shape=(config_args.crop_size, config_args.crop_size, config_args.crop_size)
    all_epochs_metrics = pd.DataFrame(columns=['epoch', 'train_loss', 'train_acc', 'train_bal_acc', 'train_mae', 'train_uoc_index', 'train_QWK', 'train_correct_att_within1_norm', 'train_correct_att_norm', 'val_loss', 'val_acc', 'val_bal_acc', 'val_mae', 'val_uoc_index', 'val_QWK', 'val_correct_att_within1_norm', 'val_correct_att_norm'])
    if config_args.train: ### revise this!!!
        model = SimplerThreeDCapsNet(input_size=[1, *resize_shape], numcaps=numattributes, routings=config_args.routings,
                             out_dim_caps=config_args.out_dim_caps, activation_fn="softmax", num_ord_classes=config_args.number_ord_classes,
                             device=device)
        monitor_system()
        sys.stdout.flush()
        model.to(device)
        # model = DDP(
        # model,
        # device_ids=[rank], 
        # output_device=rank,
        # find_unused_parameters=True,  # Helps if model has conditional branches
        # broadcast_buffers=False,  # Reduces memory usage
        # gradient_as_bucket_view=True  # Optimizes memory use for gradient communication
        # )
        torch.cuda.empty_cache()
        print(model)
        sys.stdout.flush()

        optimizer = torch.optim.AdamW(model.parameters(), lr=config_args.lr, weight_decay=0.01, amsgrad=True)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.1, patience=4)

        print("Training samples: " + str(len(train_loader.dataset)))
        print("Val samples: " + str(len(val_loader.dataset)))
        print("Test samples: " + str(len(test_loader.dataset)))
        sample_ids = np.array([data[-1] for data in train_loader.dataset]).flatten()  # Extract sampleID directly from the dataset
        num_samples = int(config_args.shareAttrLabels * len(sample_ids))  # Number of samples to include
        train_samples_with_attrLabels_Loss = torch.tensor(np.random.choice(sample_ids, num_samples, replace=False))
        ### not all training samples are assumed to have attribute labels. 
        ### By controlling config_args.shareAttrLabels, you can simulate scenarios where
        ### only a subset of the dataset has attribute labels, mimicking a semi-supervised learning setup
        print(str(len(train_samples_with_attrLabels_Loss)) + " samples are being considered of having attribute labels")
        # for now we are going to consider all attribute labels
        best_val_bal_acc = 0.0
        best_epoch_val_bal_acc = 0
        datestr = str(datetime.datetime.now())
        print("This run has datestr " + datestr)
        patience = 10
        early_stop = False
        epochs_no_improve = 0
        ## consider defining class weights to acount for class imbalance!!!
        # class weights can be read from config_args.splitnumber in average_annotations_df 
        average_annotations_df = pd.read_csv(os.path.join(config_args.path_to_save_dataset, "average_annotations_LIDC-IDRI.csv"))
        # get ordinal_malignancy from average_annotations_df filtering by split_{splitnumber} == train
        ordinal_malignancy_label_train = average_annotations_df[average_annotations_df["split_" + str(config_args.splitnumber)] == "train"][f"ordinal_malignancy_{config_args.number_ord_classes}classes"]
        classes_array = np.array([int(c) for c in ordinal_malignancy_label_train])
        class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(classes_array), y=classes_array)
        print(f"{class_weights=}")
        class_weights = (
            torch.from_numpy(class_weights).float().to(device)
        )  # Transform to Tensor
        print("Training")
        for epoch in range(config_args.epochs):
            print("Epoch " + str(epoch) + ' ' + '-' * 70)
            model, all_train_loss, usual_metrics_mal, correct_att_within1_norm, correct_att_norm = train_model( ### here Id return epoch metrics
                model, train_loader, config_args, optim=optimizer,
                idx_with_attri=train_samples_with_attrLabels_Loss, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                lam_attr=config_args.lam_attr, device=device)
            print('Train total loss = %.3f, pred loss = %.3f, attribute loss = %.3f' % (
                all_train_loss['total'], all_train_loss['pred'], all_train_loss['attr']))
            print(f"Training Accuracy {usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {usual_metrics_mal['balanced_accuracy']:.3f}")
            print(f"Training Mean Absolute Error {usual_metrics_mal['mae']:.3f}, UOC Index {usual_metrics_mal['uoc_index']:.3f}, QWK {usual_metrics_mal['qwk']:.3f}")
            print("Training Attributes within 1: " + str(correct_att_within1_norm))
            print("Training Attributes: " + str(correct_att_norm))

            ### seguir aqui!
            print("Validation")
            val_loss_all, val_usual_metrics_mal, val_correct_att_within1_norm, val_correct_att_norm = val_lidc(testmodel=model, 
                                             data_loader=val_loader, attr_label_names = attr_label_names, 
                                             arguments=config_args, class_weights=class_weights, num_ord_classes=config_args.number_ord_classes,
                                             lam_attr=config_args.lam_attr, device=device)
            print('Val total loss = %.3f, val pred loss = %.3f, val attribute loss = %.3f' % (
                val_loss_all['total'], val_loss_all['pred'], val_loss_all['attr']))
            scheduler.step(val_loss_all['total'])

            print(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
            val_bal_acc = val_usual_metrics_mal['balanced_accuracy']
            print(f"Validation Accuracy {val_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {val_bal_acc:.3f}")
            print(f"Validation Mean Absolute Error {val_usual_metrics_mal['mae']:.3f}, UOC Index {val_usual_metrics_mal['uoc_index']:.3f}, QWK {val_usual_metrics_mal['qwk']:.3f}")
            print("Validation Attributes within 1: " + str(val_correct_att_within1_norm))
            print("Validation Attributes: " + str(val_correct_att_norm))
            if val_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_bal_acc
                epochs_no_improve = 0
                best_epoch_val_bal_acc = epoch
                print("New best val accuracy. Saving model")
                torch.save(model, config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print("Early stopping")
                    break
            all_epochs_metrics = pd.concat([all_epochs_metrics if not all_epochs_metrics.empty else None, 
                                            pd.DataFrame([[epoch, 
                                                           all_train_loss['total'], 
                                                           usual_metrics_mal['accuracy'], 
                                                           usual_metrics_mal['balanced_accuracy'], 
                                                           usual_metrics_mal['mae'], 
                                                           usual_metrics_mal['uoc_index'], 
                                                           usual_metrics_mal['qwk'],
                                                           correct_att_within1_norm, 
                                                           correct_att_norm, val_loss_all['total'], 
                                                           val_usual_metrics_mal['accuracy'], 
                                                           val_usual_metrics_mal['balanced_accuracy'], 
                                                           val_usual_metrics_mal['mae'], 
                                                           val_usual_metrics_mal['uoc_index'], 
                                                           val_usual_metrics_mal['qwk'],
                                                           val_correct_att_within1_norm, val_correct_att_norm]], columns=all_epochs_metrics.columns)], ignore_index=True)
            sys.stdout.flush()
            torch.cuda.empty_cache()
            gc.collect()
        print(f"Training completed, best validation balanced accuracy: {best_val_bal_acc} at epoch {best_epoch_val_bal_acc}")
        # plot training and validation metrics
        path_to_save_figs = config_args.path_to_save_outputs + "/Figures/" + "training_val_metrics_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".png"
        all_epochs_metrics = all_epochs_metrics.apply(lambda col: col.apply(lambda x: x.detach().cpu().numpy() if hasattr(x, 'detach') else x)) # convert to numpy if there are pytorch tensors
        all_epochs_metrics.to_csv(config_args.path_to_save_outputs + "/Results/" + "training_val_metrics_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".csv", index=False)
        plot_training_metrics(all_epochs_metrics, path_to_save_figs, names_attributes=attr_label_names_privileged_info)
        # Clean up
        dist.destroy_process_group()
    
    if config_args.test: ### seguir aqui!
        if config_args.model_path == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_path=\"path_to_model\"")
        path = config_args.model_path
        model = torch.load(path)

        path_to_save_conf_matrix = config_args.path_to_save_outputs + "/Results" + "conf_matrix_test_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".png"
        _, test_acc, te_attr_acc = test_lidc(testmodel=model, data_loader=test_loader, arguments=config_args, path_to_save_figs=path_to_save_conf_matrix)
        print('test acc = %.4f (within 1 score)' % test_acc)
        print("attr test acc = " + str(te_attr_acc))
sys.stdout.close()