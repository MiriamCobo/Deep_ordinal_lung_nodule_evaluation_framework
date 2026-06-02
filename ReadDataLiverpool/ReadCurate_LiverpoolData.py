import ast
import os
import pandas as pd
import numpy as np
import shutil

path_to_images_seg = "/gpfs/projects/computacion/cobom/data/LIVERPOOL"
df_cur_raw = pd.read_excel('/gpfs/projects/computacion/cobom/data/Excels_Liverpool/UKLS IDs_Groups outcome MD 20260505_Diego1june26.xlsx', 
                           sheet_name='LungAmbition')
# drop rows that only contain nan values
df_cur_raw = df_cur_raw.dropna(how='all')
valid_ids = set(df_cur_raw['Bytesnet ID'].astype(str))
# df_cur_raw['Group'] is 'Group (Control, benign, cancer)' if same value as 'Outcome_long-term'
# otherwie if 'Outcome_long-term' is cancer and 'Group (Control, benign, cancer)' is control or benign,
# then 'Group' will be 'IndeterminatePreLungCancer'
print("Counts in column Outcome_long-term", df_cur_raw['Outcome_long-term'].value_counts(dropna=False))
print("Counts in column Group (Control, benign, cancer)", df_cur_raw['Group (Control, benign, cancer)'].value_counts(dropna=False))
mask = (
    (df_cur_raw['Outcome_long-term'] == 'cancer') &
    (df_cur_raw['Group (Control, benign, cancer)'] != 'cancer')
)

df_cur_raw['Group'] = np.where(
    mask,
    'IndeterminatePreLungCancer',
    df_cur_raw['Group (Control, benign, cancer)']
)
print("Counts in the new column Group", df_cur_raw['Group'].value_counts(dropna=False))
def find_and_copy_nrrd_files(src_root_dirs, dst_root):
    patient_count = 0  # Counter for the number of patients
    patient_data = []  # List to store patient information
    all_sub_dir_names = []  # List to store all encountered subdirectory names for each patient
    unique_sub_dir_names = set()  # Set to store unique subdirectory names

    # Loop over each source root directory
    for src_root in src_root_dirs:
        group_name = os.path.basename(src_root)  # Get the group name from the directory name
        
        # Walk through the root directory
        for root, dirs, files in os.walk(src_root):
            for dir_name in dirs:
                # Check if the directory name is a number (patient ID)
                try:
                    if dir_name in valid_ids:
                        patient_dir = os.path.join(root, dir_name)
                        patient_info = {
                            "Patient_ID": dir_name,
                            "Group": df_cur_raw.loc[df_cur_raw['Bytesnet ID'] == dir_name, 'Group'].values[0],
                            "Sub_dir": None,
                            "NRRD": "no",
                            "SEG": "no"
                        }

                        # Collect subdirectories directly within the patient directory
                        sub_dirs_found = []
                        for sub_dir in os.listdir(patient_dir):
                            sub_dir_path = os.path.join(patient_dir, sub_dir)
                            if os.path.isdir(sub_dir_path):
                                sub_dirs_found.append(sub_dir)
                                unique_sub_dir_names.add(sub_dir)  # Add to the set of unique subdirectory names
                                # if sub_dir in ['CT_23-03-2015 (3 NODULOS)']: #### REVISAR ESTO PARA LEER CADA NODULO POR SEPARADO!
                                #     print(f"Skipping subdirectory: {sub_dir}, corresponding to patient {patient_dir}")
                                if sub_dir in ["CT_blood", "CT Blood and Diag", 'CT Blood', 'CT_Blood and Diag', 'CT_Blood',
                                            'CT_Blood and diag', 'CT Blood and diag', 'CT_Blood and dIAG', 'Date_CT_blood']:
                                    nrrd_dir = os.path.join(sub_dir_path, "NRRD")
                                    if os.path.exists(nrrd_dir):
                                        # Update patient info with the found subdirectory
                                        patient_info["Sub_dir"] = sub_dir

                                        # List the files in the NRRD directory
                                        nrrd_files = os.listdir(nrrd_dir)
                                        nrrd_file_found = False
                                        seg_file_found = False

                                        for file_name in nrrd_files:
                                            if file_name.endswith('.nrrd'):
                                                if '_SE' in file_name or '_seg' in file_name or "_Seg" in file_name:
                                                    seg_file_found = True
                                                else:
                                                    nrrd_file_found = True

                                                # Create the corresponding group directory in the destination root
                                                dst_group_dir = os.path.join(dst_root, patient_group_excel)
                                                dst_patient_dir = os.path.join(dst_group_dir, dir_name)
                                                os.makedirs(dst_patient_dir, exist_ok=True)

                                                # Copy the required files to the destination directory
                                                src_file = os.path.join(nrrd_dir, file_name)
                                                dst_file = os.path.join(dst_patient_dir, file_name)
                                                shutil.copy(src_file, dst_file)

                                        # Update patient info based on found files
                                        patient_info["NRRD"] = "yes" if nrrd_file_found else "no"
                                        patient_info["SEG"] = "yes" if seg_file_found else "no"
                                    # update patient count
                                    patient_count += 1
                                else:
                                    print(f"Skipping subdirectory: {sub_dir}, corresponding to patient {patient_dir}")
                        all_sub_dir_names.append({
                            "Patient_ID": dir_name,
                            "Group": patient_group_excel,
                            "Sub_dirs": sub_dirs_found
                        })
                        
                        # Append the patient information to the list
                        patient_data.append(patient_info)
                    # else:
                    #     print(f"Skipping directory: {dir_name}, corresponding to root {root}")
                    #     if int(dir_name) not in df_cur_raw['ID_imagingData'].values:
                    #             print(f"Patient {dir_name} not in the excel file")
                except ValueError:
                    pass
    print(f"Total number of patients: {patient_count}")
                    

    # Create DataFrames from the collected data
    df_patient_info = pd.DataFrame(patient_data)
    df_sub_dirs = pd.DataFrame(all_sub_dir_names)
    
    return df_patient_info, df_sub_dirs, list(unique_sub_dir_names)

# Define the source root directories and the destination root directory
source_roots = ["/home/ubuntu/tenerife/data/nextcloud/LungAmbition/LUNG AMBITION ALLIANCE/Benign_Nodules",
"/home/ubuntu/tenerife/data/nextcloud/LungAmbition/LUNG AMBITION ALLIANCE/False_Positive",
 "/home/ubuntu/tenerife/data/nextcloud/LungAmbition/LUNG AMBITION ALLIANCE/Lung_cancer",
 "/home/ubuntu/tenerife/data/nextcloud/LungAmbition/LUNG AMBITION ALLIANCE/Controles"]  # Update these paths
destination_root = "/home/ubuntu/tenerife/data/LungAmbition/LDCT_data"  # Update this path

# Call the function
df_patient_info, df_sub_dirs, unique_sub_dir_names = find_and_copy_nrrd_files(source_roots, destination_root)

# Save the DataFrame to a CSV file
df_patient_info.to_csv("/home/ubuntu/tenerife/data/LungAmbition/LDCT_data/CT_patient_info.csv", index=False)

# Display the DataFrame
df_patient_info