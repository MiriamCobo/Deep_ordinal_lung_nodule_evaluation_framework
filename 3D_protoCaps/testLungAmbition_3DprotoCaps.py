import nrrd
import numpy as np
import pandas as pd
from tqdm import trange
# from monai.transforms import (
#     LoadImaged,
#     Rotate90d,
#     Flipd,
#     EnsureChannelFirstd,
#     CropForegroundd,
#     ResizeWithPadOrCrop,
#     Resized,
#     Spacingd,
#     ScaleIntensityRanged,
#     ToTensord,
#     Compose,
#     SqueezeDimd
# )
# from monai.data import Dataset, GridPatchDataset, PatchIterd, DataLoader
# from monai.utils import set_determinism
import torch
import argparse
import os
from sklearn.metrics import confusion_matrix
from torchmetrics import Dice
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
# from loss import xcaps_loss
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import ast
sys.path.append("/home/ubuntu/data/ZZ_miriam/ProtoCapsExtension/LoadData")
from load_LungAmbition3D_test_data import load_lungAmbition
from loss import xcaps_loss
# from test import test, test_indepth, test_indepth_attripredCorr, test_show

# Set working directory
data_directory = "/home/ubuntu/data/ZZ_miriam/ProtoCapsExtension/3D_protoCaps"
os.chdir(data_directory)
sys.path.append(data_directory)

# Check the current working directory
print("Current Working Directory:", os.getcwd())

def unravel_index(index, shape):
    out = []
    for dim in reversed(shape):
        out.append((index % dim).item())
        index = index // dim
    return tuple(reversed(out))

def test_only_model_custom(testmodel, data_loader, path_to_save_figs, arguments):
    """
    Test model
    :param testmodel: model to be tested
    :param data_loader: data_loader used for testing
    :param arguments: parser arguments
    :return: [tested model, mal_accuracy, attribute_accuracies]
    """
    testmodel.eval()
    test_loss_total = 0
    correct_mal = 0
    ### # save predictions
    y_true_mal = []
    y_pred_mal = []
    id_patient = []
    seg_path = []

    with torch.no_grad():
        for batch in data_loader:
            x = batch["image"].to("cuda", dtype=torch.float)
            y_mask = batch["seg"].to("cuda", dtype=torch.float)
            y_mal=batch["mal"]
            sampleID=batch["id"]
            id_patient.extend(batch["id"])
            seg_path.extend(batch["seg_path"])
            pred_mal, pred_attr, x_recon, dists_to_protos = testmodel(x)
            # pred_mal = torch.squeeze(pred_mal)

            # loss, L_pred, L_recon, L_attr, L_cluster, L_sep = xcaps_loss(y_mal, pred_mal, y_mask, x_recon,
            #                                                              arguments.lam_recon, y_attributes,
            #                                                              pred_attr,
            #                                                              1.0, epoch=0,
            #                                                              dists_to_protos=dists_to_protos,
            #                                                              sample_id=sampleID,
            #                                                              idx_with_attri=sampleID,
            #                                                              max_dist=testmodel.out_dim_caps,
            #                                                              arguments=arguments)
            # test_loss_total += loss.item() * x.size(0)

            # if len(pred_mal.shape) < 2:
            #     pred_mal = torch.unsqueeze(pred_mal, 0)
            pred_mal=np.argmax(pred_mal.cpu().detach().numpy(), axis=1) + 1
            mal_confusion_matrix = confusion_matrix(y_mal.cpu().detach().numpy(),
                                                    pred_mal,
                                                    labels=[1, 2, 3, 4, 5])
            ## the following two lines where added by me:
            print("Malignancy confusion matrix: ")
            print(mal_confusion_matrix)
            print("pred_mal:", pred_mal)
            print("y_mal:", y_mal.cpu().detach().numpy())

            ### append to pred_label and gold_label
            y_true_mal.extend(y_mal.cpu().detach().numpy())
            y_pred_mal.extend(pred_mal)

            mal_correct_within_one = sum(np.diagonal(mal_confusion_matrix, offset=0)) + \
                                     sum(np.diagonal(mal_confusion_matrix, offset=1)) + \
                                     sum(np.diagonal(mal_confusion_matrix, offset=-1))
            correct_mal += mal_correct_within_one

    ### calculate global confusion matrix with pred_label and gold_label
    # Save confusion matrix as a figure if path_to_save_figs is provided
    if path_to_save_figs:
        # save y_true_mal, y_pred_mal, id_patient
        df = pd.DataFrame({'ID_proteinData': id_patient, 'y_true_mal': y_true_mal, 'y_pred_mal': y_pred_mal, 'seg_path': seg_path})
        os.makedirs(path_to_save_figs, exist_ok=True)
        # save df as csv
        df.to_csv(os.path.join(path_to_save_figs, f"CorrectSizesCorrectCropRun_8feb25_modelGlobal_noProto_malignancy_predictions.csv"), index=False)
        plt.figure(figsize=(8, 6))
        mal_confusion_matrix = confusion_matrix(df['y_true_mal'], df['y_pred_mal'], labels=[1, 2, 3, 4, 5])
        sns.heatmap(mal_confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=[1, 2, 3, 4, 5],
                    yticklabels=[1, 2, 3, 4, 5])
        plt.xlabel("Predicted Malignancy")
        plt.ylabel("True Malignancy")
        plt.title(f"Malignancy Confusion Matrix Lung Ambition for the model (no prototypes)")
        plt.savefig(os.path.join(path_to_save_figs, f"CorrectSizesCorrectCropRun_8feb25_modelGlobal_noProto_malignancy_confusion.png"))
        plt.close()
    return correct_mal / len(data_loader.dataset)


def test_custom(testmodel, data_loader, epoch,
                 prototypefoldername, path_to_save_figs=None):
    """
    Test model using malignancy scores and compute performance.

    Parameters:
    - testmodel: Model to be tested.
    - data_loader: DataLoader for test data.
    - epoch: Epoch number.
    - prototypefoldername: Directory to prototype files.

    Returns:
    - Malignancy accuracy and Dice score.
    """
    testmodel.eval()
    correct_mal = 0
    dc_score = 0
    total_samples = 0  # To track the total number of samples processed

    # save predictions
    y_true_mal = []
    y_pred_mal = []
    id_patient = []
    seg_path = []

    with torch.no_grad():
        for batch in data_loader:
            x = batch["image"].to("cuda", dtype=torch.float)
            y_mask = batch["seg"].to("cuda", dtype=torch.float)
            y_mal=batch["mal"]
            id_patient.extend(batch["id"])
            seg_path.extend(batch["seg_path"])

            _, _, pred_mask, dists_to_protos = testmodel(x)

            dice = Dice(average='micro').to("cuda")
            dc_score += (dice(pred_mask, y_mask.type(torch.int64)) * y_mask.shape[0])

            _, min_proto_idx0 = torch.min(torch.flatten(dists_to_protos[0], start_dim=1), dim=-1)
            min_proto_idx0 = [unravel_index(i, dists_to_protos[0][0].shape) for i in min_proto_idx0]
            _, min_proto_idx1 = torch.min(torch.flatten(dists_to_protos[1], start_dim=1), dim=-1)
            min_proto_idx1 = [unravel_index(i, dists_to_protos[1][0].shape) for i in min_proto_idx1]
            _, min_proto_idx2 = torch.min(torch.flatten(dists_to_protos[2], start_dim=1), dim=-1)
            min_proto_idx2 = [unravel_index(i, dists_to_protos[2][0].shape) for i in min_proto_idx2]
            _, min_proto_idx3 = torch.min(torch.flatten(dists_to_protos[3], start_dim=1), dim=-1)
            min_proto_idx3 = [unravel_index(i, dists_to_protos[3][0].shape) for i in min_proto_idx3]
            _, min_proto_idx4 = torch.min(torch.flatten(dists_to_protos[4], start_dim=1), dim=-1)
            min_proto_idx4 = [unravel_index(i, dists_to_protos[4][0].shape) for i in min_proto_idx4]
            _, min_proto_idx5 = torch.min(torch.flatten(dists_to_protos[5], start_dim=1), dim=-1)
            min_proto_idx5 = [unravel_index(i, dists_to_protos[5][0].shape) for i in min_proto_idx5]
            _, min_proto_idx6 = torch.min(torch.flatten(dists_to_protos[6], start_dim=1), dim=-1)
            min_proto_idx6 = [unravel_index(i, dists_to_protos[6][0].shape) for i in min_proto_idx6]
            _, min_proto_idx7 = torch.min(torch.flatten(dists_to_protos[7], start_dim=1), dim=-1)
            min_proto_idx7 = [unravel_index(i, dists_to_protos[7][0].shape) for i in min_proto_idx7]
            min_proto_idx_allcaps = [min_proto_idx0, min_proto_idx1, min_proto_idx2, min_proto_idx3,
                                     min_proto_idx4, min_proto_idx5, min_proto_idx6, min_proto_idx7]

            x_ex = torch.zeros((x.shape[0], len(min_proto_idx_allcaps), testmodel.protodigis0.shape[-1]))

            folder_dir = "./prototypes/" + str(prototypefoldername) + "/" + str(epoch)
            for sai in range(x.shape[0]):
                for capsule_idx in range(len(min_proto_idx_allcaps)):

                    x_ex[sai, capsule_idx, :] = testmodel.protodigis_list[capsule_idx][
                        min_proto_idx_allcaps[capsule_idx][sai][0], min_proto_idx_allcaps[capsule_idx][sai][1]]


            pred_p, _, _ = testmodel.forwardCapsule(x_ex=x_ex.to("cuda", dtype=torch.float))
            print("Shape of y_mal:", y_mal.cpu().detach().numpy().shape)
            print("Shape of pred_p:", pred_p.cpu().detach().numpy().shape)
            print("y_mal:", y_mal.cpu().detach().numpy())
            print("pred_p:", np.argmax(pred_p.cpu().detach().numpy(), axis=1) + 1)
            y_true_mal.extend(y_mal.cpu().detach().numpy())
            y_pred_mal.extend(np.argmax(pred_p.cpu().detach().numpy(), axis=1) + 1)
            mal_confusion_matrix = confusion_matrix(y_mal.cpu().detach().numpy(),
                                                    np.argmax(pred_p.cpu().detach().numpy(), axis=1) + 1,
                                                    labels=[1, 2, 3, 4, 5])
            mal_correct_within_one = sum(np.diagonal(mal_confusion_matrix, offset=0)) + \
                                     sum(np.diagonal(mal_confusion_matrix, offset=1)) + \
                                     sum(np.diagonal(mal_confusion_matrix, offset=-1))
            correct_mal += mal_correct_within_one
            # Track the total number of samples
            total_samples += x.shape[0]


    # Save confusion matrix as a figure if path_to_save_figs is provided
    if path_to_save_figs:
        # save y_true_mal, y_pred_mal, id_patient
        df = pd.DataFrame({'ID_proteinData': id_patient, 'y_true_mal': y_true_mal, 'y_pred_mal': y_pred_mal, 'seg_path': seg_path})
        os.makedirs(path_to_save_figs, exist_ok=True)
        # save df as csv
        df.to_csv(os.path.join(path_to_save_figs, f"CorrectSizesCorrectCropRun_4feb25_malignancy_predictions_epoch_{epoch}.csv"), index=False)
        plt.figure(figsize=(8, 6))
        mal_confusion_matrix = confusion_matrix(df['y_true_mal'], df['y_pred_mal'], labels=[1, 2, 3, 4, 5])
        sns.heatmap(mal_confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=[1, 2, 3, 4, 5],
                    yticklabels=[1, 2, 3, 4, 5])
        plt.xlabel("Predicted Malignancy")
        plt.ylabel("True Malignancy")
        plt.title(f"Malignancy Confusion Matrix Lung Ambition - Epoch {epoch}")
        plt.savefig(os.path.join(path_to_save_figs, f"CorrectSizesCorrectCropRun_4feb25_malignancy_confusion_epoch_{epoch}.png"))
        plt.close()

    # Return results using the total sample count
    return (correct_mal / total_samples, dc_score / total_samples)

if __name__ == "__main__":
    # read the csv file
    df_merged = pd.read_csv('/home/ubuntu/data/LungAmbition/Excels_merged/LungAmbitionMergedAll7nov2024.csv')
    df_merged = df_merged[['ID_proteinData', 'Stage_category', 'NRRD_File', 'SEG_Files']]
    df_merged['SEG_Files'] = df_merged['SEG_Files'].apply(ast.literal_eval)
    # read pandas csv
    df_folds = pd.read_csv('/home/ubuntu/data/LungAmbition/folds-prov/id2splitfold_0.csv')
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
    df_merged = df_merged[(df_merged['Cancer_Status'] == 0) | ((df_merged['Cancer_Status'] == 1) & (df_merged['TimeYears_CT_blood'] == 0))]
    # skip patients where SEG_Files is an empty listMalignancy
    df_merged = df_merged[df_merged['SEG_Files'].apply(lambda x: len(x) > 0)]
    # define a new malignancy column, if Cancer_Status is 0, then malignancy is 1, else 5
    df_merged['Malignancy'] = df_merged['Cancer_Status'].apply(lambda x: 1 if x == 0 else 5)
    print("Total number of malignancy labels:", df_merged.Malignancy.value_counts())
    print(f"Total number of patients per Group to analyze: {df_merged.Group.value_counts()}")
    # read csv file containing nodule bounding box sizes
    df_seg_dimensions = pd.read_csv('/home/ubuntu/data/LungAmbition/Excel/SEG_bounding_box_dimensions_15enero25.csv')

    parser = argparse.ArgumentParser(description="ProtoCaps")
    parser.add_argument('--epochs', default=1000, type=int)
    parser.add_argument('--batch_size', default=2, type=int)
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
    parser.add_argument('--test', default=True, type=bool) ###
    parser.add_argument('--model_path', default="2025-01-16 08:11:00.848027_0.9560117302052786_110.pth", type=str, help="Set the path of the model to be tested") ###
    parser.add_argument('--epoch', default=210, type=int, help="Set the epoch of chosen model") ###
    # small out_dim_caps leads to different prototypes per attribute class
    parser.add_argument('--out_dim_caps', type=int, default=16, help="Set dimension of output capsule vectors.")
    parser.add_argument('--num_protos', type=int, default=2, help="Set number of prototypes per attribute class")
    args = parser.parse_args()
    print(args)

    if (not args.train and not args.test) or (args.train and args.test):
        raise TypeError(
            "Please specify, whether you want to run the training or testing code by setting the parameter --train=True or --test=True")

    test_loader = load_lungAmbition(df_merged, batch_size=args.batch_size, spatial_size=[48, 48, 48], shuffle=False)

    if args.test:
        if args.model_path == None:
            raise TypeError("Please specify the path to model by setting the parameter --model_path=\"path_to_model\"")
        if args.epoch == None:
            raise TypeError("Please specify the epoch of chosen model by setting the parameter --epoch=[int]")
        path = args.model_path
        model = torch.load(path)

        
        test_acc = test_only_model_custom(testmodel=model, data_loader=test_loader, path_to_save_figs="/home/ubuntu/data/protoCapsExtension/Original_ProtoCaps_lidc-idri/ResultsLungAmbition", arguments=args)
        malignancy_acc, dice_score = test_custom(testmodel=model,
                                                       data_loader=test_loader,
                                                       epoch=args.epoch,
                                                       prototypefoldername=path.split("_")[0],
                                                       path_to_save_figs="/home/ubuntu/data/protoCapsExtension/Original_ProtoCaps_lidc-idri/ResultsLungAmbition")
        print(f"Malignancy Accuracy (with prototypes): {malignancy_acc:.3f}")
        print(f"Dice Score (with prototypes): {dice_score:.3f}")
        print(f"Test Accuracy (only model): {test_acc:.3f}")

        # test_show(testmodel=model, data_loader=test_loader,
        #                            epoch=args.epoch,
        #                            prototypefoldername=path.split("_")[0])