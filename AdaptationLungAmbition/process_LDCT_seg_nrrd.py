import nrrd
import numpy as np
import pandas as pd
from tqdm import trange
from monai.transforms import (
    LoadImaged,
    Rotate90d,
    Flipd,
    EnsureChannelFirstd,
    CropForegroundd,
    ResizeWithPadOrCrop,
    Resized,
    Spacingd,
    ScaleIntensityRanged,
    ToTensord,
    SqueezeDimd,
    Compose
)
from monai.data import Dataset, GridPatchDataset, PatchIterd, DataLoader
from monai.utils import set_determinism
import torch
import argparse
import os

# Set seed for reproducibility
set_determinism(seed=1)

def preprocess_data(df_merged, batch_size, padding=1, spatial_size=[32, 32, -1], shuffle=False):
    """
    Load and preprocess nrrd data and corresponding masks from folders using MONAI.
    
    Parameters:
    - df_merged: DataFrame containing paths to images and masks.
    - resize_shape: Tuple (height, width) to resize 2D slices.
    - padding: Number of pixels for bounding box padding.
    - pad_depth: Boolean flag to decide padding along depth (z-axis).
    
    Returns:
    - processed_data: Dictionary with resized images, masks, and IDs.
    """
    data_list = []

    for _, row in df_merged.iterrows():
        if len(row['SEG_Files']) > 0:
            img_path = row['NRRD_File'].replace('tenerife/', '')
            for seg_file in row['SEG_Files']:
                seg_path = seg_file.replace('tenerife/', '')
                data_list.append({
                    "image": img_path,
                    "seg": seg_path,
                    "id": row["ID_proteinData"]
                })
    print(data_list)
    # Define MONAI transforms
    transforms = [
        LoadImaged(keys=["image", "seg"]),
        EnsureChannelFirstd(keys=["image", "seg"]),
        Rotate90d(keys=["image", "seg"], k=3, spatial_axes=(0, 1)),
        Flipd(keys=["image", "seg"], spatial_axis=1),
        CropForegroundd(keys=["image", "seg"], source_key="seg", k_divisible=1, margin=[padding, padding, 0]),
        Resized(keys=["image", "seg"], spatial_size=spatial_size),
        ScaleIntensityRanged(keys=["image"], a_min=-1400, a_max=400, b_min=0.0, b_max=1.0, clip=True),
        ToTensord(keys=["image", "seg"])
    ]
    # Create a dataset and loader
    dataset = Dataset(data=data_list, transform=transforms)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return loader
    

if __name__ == "__main__":
    # read the csv file
    df_merged = pd.read_csv('/home/ubuntu/data/LungAmbition/Excels_merged/LungAmbitionMergedAll7nov2024.csv')
    df_merged = df_merged[['ID_proteinData', 'Group', 'Stage_category', 'NRRD_File', 'SEG_Files']]
    batch_size = 128

    parser = argparse.ArgumentParser(description="ProtoCaps")
    parser.add_argument('--epochs', default=1000, type=int)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--lr', default=0.02, type=float,
                        help="Initial learning rate")
    parser.add_argument('--lam_recon', default=0.512, type=float,
                        help="The coefficient for the loss of decoder")
    parser.add_argument('--routings', default=3, type=int,
                        help="Number of iterations used in routing algorithm. should > 0")
    parser.add_argument('--warmup', default=100, type=int,
                        help="Number of epochs before prototypes are fitted.")
    parser.add_argument('--push_step', default=10, type=int,
                        help="Prototypes are pushed every [push_step] epoch.")
    parser.add_argument('--split_number', default=0, type=int)
    parser.add_argument('--shareAttrLabels', default=1.0, type=float)
    parser.add_argument('--threeD', default=False, type=bool)
    parser.add_argument('--resize_shape', nargs='+', type=int, default=[32,32],  # for 3D experiments:[48, 48, 48]
                        help="Size of boxes cropped out of CT volumes as model input")
    parser.add_argument('--train', default=False, type=bool)
    parser.add_argument('--test', default=False, type=bool)
    parser.add_argument('--model_path', type=str, help="Set the path of the model to be tested")
    parser.add_argument('--epoch', type=int, help="Set the epoch of chosen model")
    # small out_dim_caps leads to different prototypes per attribute class
    parser.add_argument('--out_dim_caps', type=int, default=16, help="Set dimension of output capsule vectors.")
    parser.add_argument('--num_protos', type=int, default=2, help="Set number of prototypes per attribute class")
    args = parser.parse_args()
    print(args)

    if (not args.train and not args.test) or (args.train and args.test):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")

    test_loader = preprocess_data(df_merged, batch_size=args.batch_size, spatial_size=args.resize_shape.append(-1), padding=1, shuffle=False)
    train_loader, val_loader, test_loader = load_lidc(batch_size=args.batch_size,
                                                      resize_shape=args.resize_shape,
                                                      threeD=args.threeD,
                                                      splitnumber=args.split_number)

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

        # test_show(testmodel=model, data_loader=test_loader,
        #                            epoch=args.epoch,
        #                            prototypefoldername=path.split("_")[0])
