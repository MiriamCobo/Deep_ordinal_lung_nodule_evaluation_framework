"""
Pytorch implementation of 3DCaps in paper
    Interpretable Medical Image Classification using Prototype Learning and Privileged Information .

Author: 
"""

import sys
import torch
import datetime
import numpy as np
from models_M import SimplerThreeDCapsNet
from loading_lidc import load_lidc
from train_M import train_model
from test_M import val_lidc, test_lidc
import pandas as pd
from sklearn.utils import class_weight
import logging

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

    if (not config_args.train and not config_args.test) or (config_args.train and config_args.test):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")
    
    # create from config_args.path_to_save_csvs subpaths to save data and results
    if not os.path.exists(config_args.path_to_save_csvs):
        os.makedirs(config_args.path_to_save_csvs)
    if not os.path.exists(config_args.path_to_save_csvs + "/Model"):
        os.makedirs(config_args.path_to_save_csvs + "/Model")
    if not os.path.exists(config_args.path_to_save_csvs + "/Results"):
        os.makedirs(config_args.path_to_save_csvs + "/Results")
    if not os.path.exists(config_args.path_to_save_csvs + "/Datasets"):
        os.makedirs(config_args.path_to_save_csvs + "/Datasets")
    if not os.path.exists(config_args.path_to_save_csvs + "/Datasets/LIDC-IDRI"):
        os.makedirs(config_args.path_to_save_csvs + "/Datasets/LIDC-IDRI")
    # save output files in sys file
    sys.stdout = open(os.path.join(config_args.path_to_save_csvs, config_args.name_output_file), mode='w')
    original_stdout = sys.stdout
    print(config_args)# save prints in a txt file
    # Confirm the selected mode
    if getattr(config_args, "train", True):
        print("Running in training mode...")
    elif getattr(config_args, "test", True):
        print("Running in testing mode...")
    
    train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=config_args.batch_size,
                                                      resize_shape=config_args.crop_size,
                                                      splitnumber=config_args.splitnumber,
                                                      path_to_save_files=config_args.path_to_save_csvs + "/Datasets/LIDC-IDRI",
                                                      margin_too_big_size=config_args.margin_too_big_size)
    print(f"Loaded LIDC data for fold {config_args.splitnumber}")
    numattributes = next(iter(train_loader))[2].shape[1]
    # check numattributes is same size as attr_label_names
    assert numattributes == 8, f"Number of attributes {numattributes} is different from 8"
    print("Attributes: " + str(attr_label_names))

    # get gpu
    pin_memory = torch.cuda.is_available()
    str_cuda="cuda:0"
    device = torch.device(str_cuda if torch.cuda.is_available() else "cpu")
    seed = 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)


    if config_args.train: ### revise this!!!
        model = SimplerThreeDCapsNet(input_size=[1, *config_args.resize_shape], numcaps=numattributes, routings=config_args.routings,
                             out_dim_caps=config_args.out_dim_caps, activation_fn="sigmoid")
        model.to(device)
        print(model)

        opt_specs = [{'params': model.conv1.parameters(), 'lr': config_args.lr},
                     {'params': model.primarycaps.parameters(), 'lr': config_args.lr},
                     {'params': model.digitcaps.parameters(), 'lr': config_args.lr},
                     {'params': model.decoder.parameters(), 'lr': config_args.lr},
                     {'params': model.predOutLayers.parameters(), 'lr': config_args.lr},
                     {'params': model.relu.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer0.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer1.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer2.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer3.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer4.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer5.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer6.parameters(), 'lr': config_args.lr},
                     {'params': model.attrOutLayer7.parameters(), 'lr': config_args.lr}]
        optimizer = torch.optim.Adam(opt_specs)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.05, patience=3, verbose=True
        )

        print("training samples: " + str(len(train_loader.dataset)))
        print("val samples: " + str(len(val_loader.dataset)))
        print("test samples: " + str(len(test_loader.dataset)))
        train_samples_with_attrLabels_Loss = torch.randperm(len(train_loader.dataset))[
                                             :int(config_args.shareAttrLabels * len(train_loader.dataset))]
        ### not all training samples are assumed to have attribute labels. 
        ### By controlling config_args.shareAttrLabels, you can simulate scenarios where
        ### only a subset of the dataset has attribute labels, mimicking a semi-supervised learning setup
        print(str(len(train_samples_with_attrLabels_Loss)) + " samples are being considered of having attribute labels")
        # for now we are going to consider all attribute labels
        best_val_bal_acc = 0.0
        datestr = str(datetime.datetime.now())
        print("this run has datestr " + datestr)
        earlyStopping_counter = 0
        earlyStopping_max = 10
        ## consider defining class weights to acount for class imbalance!!!
        # class weights can be read from config_args.split_number in average_annotations_df 
        average_annotations_df = pd.read_csv(os.path.join(config_args.path_to_save_csvs + "/Datasets/LIDC-IDRI", "average_annotations_LIDC-IDRI.csv"))
        # get ordinal_malignancy from average_annotations_df filtering by split_{splitnumber} == train
        ordinal_malignancy_label_train = average_annotations_df[average_annotations_df["split_" + str(config_args.split_number)] == "train"]["ordinal_malignancy"]
        classes_array = np.array([int(c) for c in ordinal_malignancy_label_train])
        class_weights = class_weight.compute_class_weight('balanced', np.unique(classes_array), classes_array)
        print(f"{class_weights=}")
        class_weights = (
            torch.from_numpy(class_weights).float().to(device)
        )  # Transform to Tensor
        print("Training")
        for ep in range(config_args.epochs):
            print("Epoch " + str(ep) + ' ' + '-' * 70)
            model, usual_metrics_mal, correct_att_within1_norm, correct_att_norm = train_model( ### here Id return epoch metrics
                model, train_loader, config_args, epoch=ep, optim=optimizer,
                idx_with_attri=train_samples_with_attrLabels_Loss, class_weights=class_weights,
                device=device)
            print(f"Accuracy {usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {usual_metrics_mal['balanced_accuracy']:.3f}")
            print(f"Mean Absolute Error {usual_metrics_mal['mae']:.3f}, UOC Index {usual_metrics_mal['uoc_index']:.3f}")
            print("Attributes within 1: " + str(correct_att_within1_norm))
            print("Attributes: " + str(correct_att_norm))

            ### seguir aqui!
            print("Validation")
            val_loss_all, val_usual_metrics_mal, val_correct_att_within1_norm, val_correct_att_norm = val_lidc(testmodel=model, 
                                             data_loader=val_loader, attr_label_names = attr_label_names, 
                                             arguments=config_args, class_weights=class_weights,
                                             device=device)
            print('val total loss = %.3f, val pred loss = %.3f, val attribute loss' % (
                val_loss_all['total'], val_loss_all['pred'], val_loss_all['attr']))
            scheduler.step(val_loss_all['total'])

            print(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
            val_bal_acc = val_usual_metrics_mal['balanced_accuracy']
            print(f"Accuracy {val_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {val_bal_acc:.3f}")
            print(f"Mean Absolute Error {val_usual_metrics_mal['mae']:.3f}, UOC Index {val_usual_metrics_mal['uoc_index']:.3f}")
            if val_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_bal_acc
                earlyStopping_counter = 0
                print("Saving model")
                torch.save(model, config_args.path_to_save_csvs + "/Model/" + config_args.model_name + str(ep) + ".pt")
            else:
                earlyStopping_counter += 1
                if earlyStopping_counter >= earlyStopping_max:
                    print("Early stopping")
        print("Training finished")

    if config_args.test: ### seguir aqui!
        if config_args.model_path == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_path=\"path_to_model\"")
        if config_args.epoch == None:
            raise TypeError("Please specify the epoch of chosen model by setting the parameter --epoch=[int]")
        path = config_args.model_path
        model = torch.load(path)

        print("PE_test_acc (Testing accuracy with use of prototypes): " + str(test_acc))
        print("PE_test_attr_acc: " + str(test_attracc))
        print("dc without exchange:" + str(test_dc))
        _, test_acc, te_attr_acc = test_lidc(testmodel=model, data_loader=test_loader, arguments=config_args)
        print('test acc = %.4f (within 1 score)' % test_acc)
        print("attr test acc = " + str(te_attr_acc))
sys.stdout.close()