import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, confusion_matrix, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import torch

np.set_printoptions(precision=3)
n_folds=3
name_file= '40protein_processing'
path_to_save_results = "/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/protein_processing"
path_to_folds_csv = f'/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/folds-def_{n_folds}folds'
keep_false_positives_as_separate_test = True
if keep_false_positives_as_separate_test:
    name_file= name_file + "_keep_FP_separated_test"
sys.stdout=open(os.path.join(path_to_save_results, "run_out_"+name_file+".txt"),'w')
# save prints in a txt file
original_stdout = sys.stdout

df_merged = pd.read_csv('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/protein_processing/LungAmbitionMergedAllGroupUpdated3mar2025.csv') # read data in df_merged
# filter df_merged by GroupUpdated to keep only Lung_Cancer, Benign_Nodules and False_Positive
df_merged = df_merged[df_merged['GroupUpdated'].isin(['Lung_Cancer', 'Benign_Nodules', 'False_Positive'])]
columns_to_drop = ['ID_imagingData','Cancer_Status',
                    'TimeYears_CT_blood','TimeMonths_CT_blood',
                    'Age','Sex','Stage_category','NRRD_File','SEG_Files', 'GroupUpdated']

df_merged = df_merged.drop(columns=columns_to_drop)
print("Initial shape df_merged:", df_merged.shape)
df1=pd.read_csv('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_3D_capsnet/protein_processing/INTEGRAL_protein_list_revised.csv', sep=";")
list_4proteins_to_include = ['AP-N', 'PVRL4', 'TCL1A', 'EGFR']
columns_to_keep = ['ID_proteinData', 'Group']  # Siempre mantener estas

for column in df_merged.columns:
    if column in columns_to_keep:
        continue
    elif column in df1['INTEGRAL_us_cohort'].values:
        columns_to_keep.append(column)
    elif column in list_4proteins_to_include:
        columns_to_keep.append(column)

print(set(df1['INTEGRAL_us_cohort'].values) - set(columns_to_keep))
n_total_final_columns = len(columns_to_keep) - 2
# Ahora seleccionamos sólo las columnas válidas
df_merged = df_merged[columns_to_keep]
print("Number of protein columns in df_merged after dropping columns not in INTEGRAL_us_cohort:", n_total_final_columns)
print("Shape df_merged after selecting proteins:", df_merged.shape)
# save df
df_merged.to_csv(os.path.join(path_to_save_results, 'df_merged_33proteins_23june25.csv'), index=False)
if keep_false_positives_as_separate_test:
    y_false_positives = df_merged[df_merged['Group'] == 'False_Positive']['Group']
    # convert label to 1
    y_false_positives = y_false_positives.replace({'False_Positive': 0})
    ID_false_positives = df_merged[df_merged['Group'] == 'False_Positive']['ID_proteinData']
    # create list to store wrong predicted false positives
    list_ID_wrong_predicted_false_positives = []
    test_false_positives=df_merged[df_merged['Group'] == 'False_Positive']
    X_false_positives = df_merged[df_merged['Group'] == 'False_Positive'].drop(columns=['ID_proteinData', 'Group'])
    # drop in df_cur rows where Group is False_Positive
    df_merged = df_merged[df_merged['Group'].isin(['Lung_Cancer', 'Benign_Nodules'])]
    print("Number of false positives:", X_false_positives.shape[0])
    # save false_positive_metrics in df
    false_positive_metrics = pd.DataFrame(columns=['AUC', 'Balanced_accuracy', 'Accuracy', 'Precision', 'Recall', 'F1-score'])
else:
    df_merged = df_merged[df_merged['Group'].isin(['Lung_Cancer', 'Benign_Nodules', 'False_Positive'])]
    # print shape of excel
    print("Dimensions excel after dropping rows where Group is False_Positive:", df_merged.shape)
# get column to predict Group
y_target = df_merged['Group']
# encode y
y_target = y_target.replace({'Lung_Cancer': 1, 'Benign_Nodules': 0, 'False_Positive': 0})

# save best metrics for each fold
fold_metrics_df = pd.DataFrame(columns=['Fold', 'Accuracy', 'Specificity', 'NPV', 'Precision', 'Recall', 'F1-score'])
# save top features for each fold
top_features_df_list = []

for fold in range(0, n_folds):
    print("=" * 80)
    print(f"Fold {fold + 1}:")
    # read train, test and val indices for each fold
    fold_data = pd.read_csv(os.path.join(path_to_folds_csv, f'id2splitfold_{fold}.csv'))
    # get corresponding ID_proteinData for split (train, test, val) in fold_data and read then in df_cur, 
    # loc the rows in df_merged with ID_proteinData in df_cur
    train_index = fold_data[fold_data['split'] == 'train']['ID_proteinData']
    test_index = fold_data[fold_data['split'] == 'test']['ID_proteinData']
    val_index = fold_data[fold_data['split'] == 'val']['ID_proteinData']
    # get first train, text, val, then split into X_train, X_test, X_val and y_train, y_test, y_val
    train = df_merged.loc[df_merged['ID_proteinData'].isin(train_index)]
    test = df_merged.loc[df_merged['ID_proteinData'].isin(test_index)]
    val = df_merged.loc[df_merged['ID_proteinData'].isin(val_index)]
    # join train and val together in train_val
    train_val = pd.concat([train, val], axis=0)
    X_train = train.drop(columns=['ID_proteinData', 'Group'])
    y_train = y_target.loc[y_target.index.isin(X_train.index)]
    X_test = test.drop(columns=['ID_proteinData', 'Group'])
    y_test = y_target.loc[y_target.index.isin(X_test.index)]
    X_val = val.drop(columns=['ID_proteinData', 'Group'])
    y_val = y_target.loc[y_target.index.isin(X_val.index)]
    
    print("Training data:", X_train.shape, y_train.shape, "Benign patients train:", len(y_train[y_train == 0]), "Lung cancer patients train:", len(y_train[y_train == 1]))
    print("Validation data:", X_val.shape, y_val.shape, "Benign patients val:", len(y_val[y_val == 0]), "Lung cancer patients val:", len(y_val[y_val == 1]))
    print("Test data:", X_test.shape, y_test.shape, "Benign patients test:", len(y_test[y_test == 0]), "Lung cancer patients test:", len(y_test[y_test == 1]))
    print("Number of samples per class in y_train")
    print(y_train.value_counts())
    print("Number of samples per class in y_test")
    print(y_test.value_counts())
    print("Number of samples per class in y_val")
    print(y_val.value_counts())
    # join X_val in X_train and y_val in y_train
    X_train = pd.concat([X_train, X_val], axis=0)
    y_train = np.concatenate((y_train, y_val), axis=0)
    print("Training data after joining with validation data:", X_train.shape, y_train.shape, "Benign patients train:", len(y_train[y_train == 0]), "Lung cancer patients train:", len(y_train[y_train == 1]))
    # convert to str the columns of X_train, X_test
    X_train.columns = X_train.columns.astype(str)
    X_test.columns = X_test.columns.astype(str)
    # scale the data using StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

sys.stdout.close()