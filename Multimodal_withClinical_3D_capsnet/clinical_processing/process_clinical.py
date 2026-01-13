import pandas as pd
import numpy as np

# read csv
df = pd.read_csv('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_withClinical_3D_capsnet/protein_processing/LungAmbitionMergedAllGroupUpdated3mar2025.csv')
# filter
columns_of_interest = ['ID_proteinData', 'Age', 'Sex', 'Smoking_pack_years', 
                       'Family_history_lung_cancer', 'Personal_history_cancer']
df = df[columns_of_interest]
# read excel
df_excel = pd.read_excel('/gpfs/projects/computacion/cobom/data/LungAmbition/Excel/LungAmbition18octDef.xlsx', sheet_name='LungAmbition')
df_excel = df_excel[['ID_proteinData', 'Emphysema']]
# drop columns where ID_proteinData is NaN
df_excel = df_excel.dropna(subset=['ID_proteinData'])
# treat ID_proteinData as string
df['ID_proteinData'] = df['ID_proteinData'].astype(str)
df_excel['ID_proteinData'] = df_excel['ID_proteinData'].astype(str)
# join both dataframes on 'ID_proteinData'
df_final = pd.merge(df, df_excel, on='ID_proteinData', how='inner')
# which patients in df are not in df_final
df_final_ids = set(df_final['ID_proteinData'])
df_ids = set(df['ID_proteinData'])
missing_ids = df_ids - df_final_ids
print(f"Missing IDs: {missing_ids}")
# encode in df_final columns that contain 'si' as 1 and 'no' as 0
binary_columns = ['Family_history_lung_cancer', 'Personal_history_cancer', 'Emphysema']
for col in binary_columns:
    df_final[col] = df_final[col].map({'si': 1, 'no': 0})
# rename sex as Sex_Male and encode 1 for M and 0 for F
df_final = df_final.rename(columns={"sex": "Sex_Male"})
df_final["Sex_Male"] = df_final["Sex"].apply(lambda x: 1 if x == "M" else 0)
# drop Sex column
df_final = df_final.drop(columns=["Sex"])
# ensure size is 211 rows by 7 columns
assert df_final.shape == (211, 7), f"Dataframe shape is {df_final.shape}, expected (211, 7)"
# save to csv
df_final.to_csv('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/Multimodal_withClinical_3D_capsnet/clinical_processing/df_6clinical_variables.csv', index=False)