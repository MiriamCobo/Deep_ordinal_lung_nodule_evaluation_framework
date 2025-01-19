"""
Load LIDC-IDRI data in Monai for training CapsNet in 3D with ordinal labels
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pylidc as pl

# dataframe to store data
columns = [
    "scan_id", "nodule_id", "annotation_id",
    "subtlety", "internalStructure", "calcification", "sphericity",
    "margin", "lobulation", "spiculation", "texture", "malignancy",
    "mean_subtlety", "std_subtlety",
    "mean_internalStructure", "std_internalStructure",
    "mean_calcification", "std_calcification",
    "mean_sphericity", "std_sphericity",
    "mean_margin", "std_margin",
    "mean_lobulation", "std_lobulation",
    "mean_spiculation", "std_spiculation",
    "mean_texture", "std_texture",
    "mean_malignancy", "std_malignancy"
]

df = pd.DataFrame(columns=columns)

# Load LIDC-IDRI data
scan = pl.query(pl.Scan).all()
totalnod = 0
for scan_id, sc in enumerate(scan):
    nodules = sc.cluster_annotations()
    print(f"This scan {scan_id} has {len(nodules)} nodules.")
    for nodule_id, nod in enumerate(nodules):
        if 3 <= len(nod) <= 4:  # Filter nodules with 3-4 annotations
            attributes = {
                "subtlety": [],
                "internalStructure": [],
                "calcification": [],
                "sphericity": [],
                "margin": [],
                "lobulation": [],
                "spiculation": [],
                "texture": [],
                "malignancy": []
            }

            # Collect attribute values for all annotations in the nodule
            for annotation_id, annotation in enumerate(nod):
                for key in attributes:
                    attributes[key].append(getattr(annotation, key))

                # Append individual annotation data to the DataFrame
                df = df.append({
                    "scan_id": scan_id,
                    "nodule_id": nodule_id,
                    "annotation_id": annotation_id,
                    **{key: getattr(annotation, key) for key in attributes}
                }, ignore_index=True)

            # Compute means and standard deviations for each attribute
            means_stds = {f"mean_{key}": np.mean(values) for key, values in attributes.items()}
            means_stds.update({f"std_{key}": np.std(values) for key, values in attributes.items()})

            # Update the DataFrame with aggregated data for the nodule
            for annotation_id, annotation in enumerate(nod):
                df.loc[
                    (df["scan_id"] == scan_id) & (df["nodule_id"] == nodule_id) & (df["annotation_id"] == annotation_id),
                    list(means_stds.keys())
                ] = list(means_stds.values())
