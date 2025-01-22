"""
Pytorch implementation of 3DCaps in paper
    Interpretable Medical Image Classification using Prototype Learning and Privileged Information .

Author: 
"""

import sys
import torch
import datetime
import numpy as np
from models_M import ThreeDCapsNet
from loading_data_M import load_lidc
from train import train_model
from test import test, test_indepth, test_indepth_attripredCorr, test_show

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
    train_loader, val_loader, test_loader = load_lidc(batch_size=args.batch_size,
                                                      resize_shape=args.crop_size,
                                                      splitnumber=args.split_number,
                                                      path_to_save_files=args.path_to_save_csvs + "/Datasets/LIDC-IDRI")

    numattributes = next(iter(train_loader))[2].shape[1]
    print("#attributes=#caps : " + str(numattributes))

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

    if args.train: ### revise this!!!
        model = ThreeDCapsNet(input_size=[1, *args.resize_shape], numcaps=numattributes, routings=3,
                             out_dim_caps=args.out_dim_caps, activation_fn="sigmoid")
        model.cuda()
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
        print(str(len(train_samples_with_attrLabels_Loss)) + " samples are being considered of having attribute labels")

        best_val_acc = 0.0
        datestr = str(datetime.datetime.now())
        print("this run has datestr " + datestr)
        earlyStopping_counter = 1
        earlyStopping_max = 10  # push iterations
        for ep in range(args.epochs):
            valwProtoE_acc, valwProtoE_attracc, _ = test_indepth(testmodel=model,
                                                                    data_loader=val_loader,
                                                                    epoch=ep,
                                                                    prototypefoldername=datestr)
            print("PE_val_acc: " + str(valwProtoE_acc))
            print("PE_val_attracc: " + str(valwProtoE_attracc))

            if valwProtoE_acc > best_val_acc:
                torch.save(model, str(datestr) + "_" + str(valwProtoE_acc) + "_" + str(ep) + '.pth')
                print("Save new best model with path: " + str(datestr) + "_" + str(valwProtoE_acc) + "_" + str(ep) + '.pth')
                best_val_acc = valwProtoE_acc
                earlyStopping_counter = 1
            else:
                earlyStopping_counter += 1
                if earlyStopping_counter > earlyStopping_max:
                    sys.exit()

            print("Training")
            model, tr_acc, tr_attr_acc = train_model(
                model, train_loader, args, epoch=ep, optim=optimizer,
                idx_with_attri=train_samples_with_attrLabels_Loss)
            print('train acc = %.4f (within 1 score)' % tr_acc)

            print("Validation")
            val_loss, val_acc, _ = test(testmodel=model, data_loader=val_loader, arguments=args)
            print('val acc = %.4f (within 1 score), val loss = %.5f' % (
                val_acc, val_loss))

            print("Epoch " + str(ep) + ' ' + '-' * 70)
        print("Training finished")