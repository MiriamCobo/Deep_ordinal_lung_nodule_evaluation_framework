from loading_data_M import load_lidc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

path_to_save_files = "/home/ubuntu/data/protoCapsExtension/ThreeDProtoCaps/Original_3D_architecture"
if not os.path.exists(path_to_save_files):
    os.makedirs(path_to_save_files)

path_to_save_LIDC_IDRI = os.path.join(path_to_save_files, "Datasets", "LIDC-IDRI")
if not os.path.exists(path_to_save_LIDC_IDRI):
        os.makedirs(path_to_save_LIDC_IDRI)

# save a dummy file prueba.txt to check if the path is correct
with open(f"{path_to_save_LIDC_IDRI}/prueba.txt", "w") as f:
    f.write("Hello, World!")
splitnumber = 1
batch_size = 4
crop_size = 48

train_loader, val_loader, test_loader = load_lidc(path_to_save_files=path_to_save_LIDC_IDRI, 
                                                  splitnumber=splitnumber, batch_size=batch_size, resize_shape=crop_size)