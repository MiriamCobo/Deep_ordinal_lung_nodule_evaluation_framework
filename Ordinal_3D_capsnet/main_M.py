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
from loading_data_M import load_lidc
from train_M import train_model
from test_M import test
import pandas as pd
from sklearn.utils import class_weight

torch.cuda.empty_cache()

if __name__ == "__main__":
    import argparse
    import os
    import json

    parser = argparse.ArgumentParser(description="ThreeDCaps")
    parser.add_argument('--config', type=str, default="config.json", help="Path to JSON config file")
    # Parse the arguments
    args = parser.parse_args()
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config_args = json.load(f)
        for key, value in config_args.items():
            if hasattr(args, key):
                setattr(args, key, value)
    print(args)

    if (not args.train and not args.test) or (args.train and args.test):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")
    # create from args.path_to_save_csvs subpaths to save data and results
    if not os.path.exists(args.path_to_save_csvs):
        os.makedirs(args.path_to_save_csvs)
    if not os.path.exists(args.path_to_save_csvs + "/Model"):
        os.makedirs(args.path_to_save_csvs + "/Model")
    if not os.path.exists(args.path_to_save_csvs + "/Results"):
        os.makedirs(args.path_to_save_csvs + "/Results")
    if not os.path.exists(args.path_to_save_csvs + "/Datasets"):
        os.makedirs(args.path_to_save_csvs + "/Datasets")
    if not os.path.exists(args.path_to_save_csvs + "/Datasets/LIDC-IDRI"):
        os.makedirs(args.path_to_save_csvs + "/Datasets/LIDC-IDRI")
    train_loader, val_loader, test_loader, attr_label_names = load_lidc(batch_size=args.batch_size,
                                                      resize_shape=args.crop_size,
                                                      splitnumber=args.split_number,
                                                      path_to_save_files=args.path_to_save_csvs + "/Datasets/LIDC-IDRI")

    numattributes = next(iter(train_loader))[2].shape[1]
    # check numattributes is same size as attr_label_names
    assert numattributes == len(attr_label_names)
    print("Attributes: " + str(attr_label_names))
    ## pending: save output files in sys file!!!

    # get gpu
    pin_memory = torch.cuda.is_available()
    str_cuda="cuda:0"
    device = torch.device(str_cuda if torch.cuda.is_available() else "cpu")
    seed = 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


    if args.train: ### revise this!!!
        model = SimplerThreeDCapsNet(input_size=[1, *args.resize_shape], numcaps=numattributes, routings=3,
                             out_dim_caps=args.out_dim_caps, activation_fn="sigmoid")
        model.to(device)
        print(model)

        opt_specs = [{'params': model.conv1.parameters(), 'lr': args.lr},
                     {'params': model.primarycaps.parameters(), 'lr': args.lr},
                     {'params': model.digitcaps.parameters(), 'lr': args.lr},
                     {'params': model.decoder.parameters(), 'lr': args.lr},
                     {'params': model.predOutLayers.parameters(), 'lr': args.lr},
                     {'params': model.relu.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer0.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer1.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer2.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer3.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer4.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer5.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer6.parameters(), 'lr': args.lr},
                     {'params': model.attrOutLayer7.parameters(), 'lr': args.lr}]
        optimizer = torch.optim.Adam(opt_specs)

        print("training samples: " + str(len(train_loader.dataset)))
        print("val samples: " + str(len(val_loader.dataset)))
        print("test samples: " + str(len(test_loader.dataset)))
        train_samples_with_attrLabels_Loss = torch.randperm(len(train_loader.dataset))[
                                             :int(args.shareAttrLabels * len(train_loader.dataset))]
        ### not all training samples are assumed to have attribute labels. 
        ### By controlling args.shareAttrLabels, you can simulate scenarios where
        ### only a subset of the dataset has attribute labels, mimicking a semi-supervised learning setup
        print(str(len(train_samples_with_attrLabels_Loss)) + " samples are being considered of having attribute labels")
        # for now we are going to consider all attribute labels
        best_val_bal_acc = 0.0
        datestr = str(datetime.datetime.now())
        print("this run has datestr " + datestr)
        earlyStopping_counter = 1
        earlyStopping_max = 10
        ## consider defining class weights to acount for class imbalance!!!
        # class weights can be read from args.split_number in average_annotations_df 
        average_annotations_df = pd.read_csv(os.path.join(args.path_to_save_csvs + "/Datasets/LIDC-IDRI", "average_annotations_LIDC-IDRI.csv"))
        # get ordinal_malignancy from average_annotations_df filtering by split_{splitnumber} == train
        ordinal_malignancy_label_train = average_annotations_df[average_annotations_df["split_" + str(args.split_number)] == "train"]["ordinal_malignancy"]
        classes_array = np.array([int(c) for c in ordinal_malignancy_label_train])
        class_weights = class_weight.compute_class_weight('balanced', np.unique(classes_array), classes_array)
        print(f"{class_weights=}")
        class_weights = (
            torch.from_numpy(class_weights).float().to(device)
        )  # Transform to Tensor
        print("Training")
        for ep in range(args.epochs):
            print("Epoch " + str(ep) + ' ' + '-' * 70)
            model, usual_metrics_mal, correct_att_within1_norm, correct_att_norm = train_model( ### here Id return epoch metrics
                model, train_loader, args, epoch=ep, optim=optimizer,
                idx_with_attri=train_samples_with_attrLabels_Loss, class_weights=class_weights,
                device=device)
            print(f"Accuracy {usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {usual_metrics_mal['balanced_accuracy']:.3f}")
            print(f"Mean Absolute Error {usual_metrics_mal['mae']:.3f}, UOC Index {usual_metrics_mal['uoc_index']:.3f}")
            print("Attributes within 1: " + str(correct_att_within1_norm))
            print("Attributes: " + str(correct_att_norm))

            ### seguir aqui!
            print("Validation")
            val_loss, val_acc, _ = test(testmodel=model, data_loader=val_loader, arguments=args)
            print('val acc = %.3f, val loss = %.3f' % (
                val_acc, val_loss))

            print("Epoch " + str(ep) + ' ' + '-' * 70)
        print("Training finished")

    if args.test:
        if args.model_path == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_path=\"path_to_model\"")
        if args.epoch == None:
            raise TypeError("Please specify the epoch of chosen model by setting the parameter --epoch=[int]")
        path = args.model_path
        model = torch.load(path)

        test_acc, test_attracc, test_dc = test_indepth(testmodel=model,
                                                       data_loader=test_loader,
                                                       epoch=args.epoch,
                                                       prototypefoldername=path.split("_")[0])
        print("PE_test_acc (Testing accuracy with use of prototypes): " + str(test_acc))
        print("PE_test_attr_acc: " + str(test_attracc))
        print("dc without exchange:" + str(test_dc))
        _, test_acc, te_attr_acc = test(testmodel=model, data_loader=test_loader, arguments=args)
        print('test acc = %.4f (within 1 score)' % test_acc)
        print("attr test acc = " + str(te_attr_acc))

        test_indepth_attripredCorr(testmodel=model,
                                   train_loader=train_loader,
                                   test_loader=test_loader,
                                   epoch=args.epoch,
                                   prototypefoldername=path.split("_")[0])