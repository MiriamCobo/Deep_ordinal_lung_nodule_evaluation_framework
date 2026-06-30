import ast
import os
import pandas as pd
import numpy as np
import shutil

path_to_images_seg = "/gpfs/projects/computacion/cobom/data/LIVERPOOL"
df_cur_raw = pd.read_excel('/gpfs/projects/computacion/cobom/data/Excels_Liverpool/UKLS IDs_Groups outcome MD 20260505_Diego1june26.xlsx', 
                           sheet_name='Hoja1')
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
    patient_count = 0
    patient_data = []
    all_sub_dir_names = []
    unique_sub_dir_names = set()

    valid_ct_folders = {
        "ct_blood",
        "ct blood",
        "ct blood and diag",
        "ct_blood and diag",
        "ct blood and diag"
    }

    valid_ids = set(df_cur_raw['Bytesnet ID'].astype(str))

    for src_root in src_root_dirs:

        for dir_name in os.listdir(src_root):
            patient_dir = os.path.join(src_root, dir_name)

            if not os.path.isdir(patient_dir):
                continue

            if dir_name not in valid_ids:
                continue

            patient_info = {
                "Patient_ID": dir_name,
                "Group": df_cur_raw.loc[
                    df_cur_raw['Bytesnet ID'] == dir_name,
                    'Group'
                ].values[0],
                "Sub_dir": None,
                "NRRD": "no",
                "SEG": "no"
            }

            sub_dirs_found = []
            patient_found_files = False

            for sub_dir in os.listdir(patient_dir):
                sub_dir_path = os.path.join(patient_dir, sub_dir)

                if not os.path.isdir(sub_dir_path):
                    continue

                sub_dirs_found.append(sub_dir)
                unique_sub_dir_names.add(sub_dir)

                if sub_dir.strip().lower() not in valid_ct_folders:
                    continue

                # -------------------------------
                # CHECK NRRD DIRECTORY EXISTS
                # -------------------------------
                expected_nrrd_path = os.path.join(sub_dir_path, "NRRD")

                if not os.path.exists(expected_nrrd_path):
                    existing_folders = [
                        d for d in os.listdir(sub_dir_path)
                        if os.path.isdir(os.path.join(sub_dir_path, d))
                    ]

                    print(
                        f"[WARNING] Missing NRRD folder for patient {dir_name} in {sub_dir_path}\n"
                        f"           Available folders: {existing_folders}"
                    )
                    continue

                patient_info["Sub_dir"] = sub_dir

                nrrd_files = os.listdir(expected_nrrd_path)

                nrrd_file_found = False
                seg_file_found = False

                dst_group_dir = os.path.join(dst_root, patient_info["Group"])
                dst_patient_dir = os.path.join(dst_group_dir, dir_name)
                os.makedirs(dst_patient_dir, exist_ok=True)

                for file_name in nrrd_files:
                    if not file_name.lower().endswith(".nrrd"):
                        continue

                    src_file = os.path.join(expected_nrrd_path, file_name)
                    dst_file = os.path.join(dst_patient_dir, file_name)

                    shutil.copy(src_file, dst_file)

                    if "_seg" in file_name.lower():
                        seg_file_found = True
                    else:
                        nrrd_file_found = True

                patient_info["NRRD"] = "yes" if nrrd_file_found else "no"
                patient_info["SEG"] = "yes" if seg_file_found else "no"

                patient_found_files = True

            all_sub_dir_names.append({
                "Patient_ID": dir_name,
                "Group": patient_info["Group"],
                "Sub_dirs": sub_dirs_found
            })

            if patient_found_files:
                patient_count += 1

            patient_data.append(patient_info)

    print(f"Total number of patients: {patient_count}")

    return (
        pd.DataFrame(patient_data),
        pd.DataFrame(all_sub_dir_names),
        list(unique_sub_dir_names)
    )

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