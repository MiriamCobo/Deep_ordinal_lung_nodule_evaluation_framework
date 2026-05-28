import pandas as pd
import ast
import numpy as np
print("Revise PreLC in 3D architecture (ViT)")

# ---------- LOAD DATA ----------
df = pd.read_csv('/gpfs/projects/computacion/cobom/data/LungAmbition/Excels_merged/LungAmbitionMergedAllGroupUpdated3mar2025.csv')

print("Raw counts:")
print(df['GroupUpdated'].value_counts())
print(df['TimeYears_CT_blood'].value_counts())

# Keep relevant columns
cols = ['ID_proteinData', 'Group', 'GroupUpdated', 'Stage_category',
        'NRRD_File', 'SEG_Files', 'Cancer_Status', 'TimeYears_CT_blood']
df = df[cols].copy()

# ---------- SAFE PARSE SEG_Files (DO IT ONCE) ----------
def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except:
        return None

df['SEG_eval'] = df['SEG_Files'].apply(safe_eval)

# length of segmentation list
df['SEG_len'] = df['SEG_eval'].apply(lambda x: len(x) if isinstance(x, list) else 0)

# ---------- DIAGNOSTIC: bad rows ----------
df_missing = df[
    (df['GroupUpdated'] == 'IndeterminatePreLungCancer') &
    (df['SEG_len'] == 0)
][['ID_proteinData', 'TimeYears_CT_blood', 'SEG_Files']]

print("\nPatients silently dropped (Indeterminate only):")
print(df_missing)

# ---------- DEFINE MALIGNANCY ----------
df['Malignancy'] = 2
df.loc[df['Cancer_Status'] == 0, 'Malignancy'] = 0
df.loc[
    (df['Cancer_Status'] != 0) &
    (df['TimeYears_CT_blood'].isin([1, 2, 3])),
    'Malignancy'
] = 1

# ---------- INDIVIDUAL GROUPS ----------
df_indet = df[df['GroupUpdated'] == 'IndeterminatePreLungCancer'].copy()

df_indet_year1 = df_indet[df_indet['TimeYears_CT_blood'] == 1]
df_indet_year2 = df_indet[df_indet['TimeYears_CT_blood'] == 2]
df_indet_year3 = df_indet[df_indet['TimeYears_CT_blood'] == 3]

df_false_positive = df[df['GroupUpdated'] == 'False_Positive']

# ---------- CONSISTENT NODULE COUNTS ----------
nodule_count_y1 = df_indet_year1['SEG_len'].sum()
nodule_count_y2 = df_indet_year2['SEG_len'].sum()
nodule_count_y3 = df_indet_year3['SEG_len'].sum()

# ---------- PRINT FINAL RESULTS ----------
print(
    f"\nNumber of patients in indeterminate year 1: {len(df_indet_year1)}, Nodules: {nodule_count_y1}\n"
    f"Number of patients in indeterminate year 2: {len(df_indet_year2)}, Nodules: {nodule_count_y2}\n"
    f"Number of patients in indeterminate year 3: {len(df_indet_year3)}, Nodules: {nodule_count_y3}\n"
    f"Number of false positives: {len(df_false_positive)}"
)
def print_multi_nodule_patients(df_year, year_name):
    multi = df_year[df_year['SEG_len'] > 1][
        ['ID_proteinData', 'TimeYears_CT_blood', 'SEG_len', 'SEG_Files']
    ].copy()

    print(f"\n===== Patients with >1 nodule segmentation in {year_name} =====")
    print(f"Total: {len(multi)}")

    if len(multi) > 0:
        print(multi.to_string(index=False))
    else:
        print("None")

# Year 1
print_multi_nodule_patients(df_indet_year1, "Year 1")

# Year 2
print_multi_nodule_patients(df_indet_year2, "Year 2")

# Year 3
print_multi_nodule_patients(df_indet_year3, "Year 3")

print("Done revising PreLC in 3D architecture (ViT)")

print("Revise PreLC in 2D architecture (ViT)")

df = pd.read_csv('/gpfs/projects/computacion/cobom/data/LungAmbition/Excels_merged/LungAmbitionMergedAllGroupUpdated3mar2025.csv')
df = df[cols].copy()
df['SEG_Files'] = df['SEG_Files'].apply(ast.literal_eval)
df = df[df['SEG_Files'].str.len() > 0].copy()

df['Malignancy'] = 2
df.loc[df['Cancer_Status'] == 0, 'Malignancy'] = 0
df.loc[df['TimeYears_CT_blood'].isin([1, 2, 3]) & (df['Cancer_Status'] != 0), 'Malignancy'] = 1

df_indet_year1 = df[(df['GroupUpdated'] == 'IndeterminatePreLungCancer') & (df['TimeYears_CT_blood'] == 1)]
df_indet_year2 = df[(df['GroupUpdated'] == 'IndeterminatePreLungCancer') & (df['TimeYears_CT_blood'] == 2)]
df_indet_year3 = df[(df['GroupUpdated'] == 'IndeterminatePreLungCancer') & (df['TimeYears_CT_blood'] == 3)]
df_false_positive = df[df['GroupUpdated'] == 'False_Positive']

print(
    f"Number of patients in indeterminate year 1: {len(df_indet_year1)}\n"
    f"Number of patients in indeterminate year 2: {len(df_indet_year2)}\n"
    f"Number of patients in indeterminate year 3: {len(df_indet_year3)}\n"
    f"Number of false positives: {len(df_false_positive)}"
)