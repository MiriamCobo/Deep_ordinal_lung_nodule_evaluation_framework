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

splitnumber = 1 ## change splitnumber to load all the 5 fold
batch_size = 4
crop_size = 48
margin_too_big_size = 2

train_loader, val_loader, test_loader = load_lidc(path_to_save_files=path_to_save_LIDC_IDRI, 
                                                  splitnumber=splitnumber, batch_size=batch_size, resize_shape=crop_size,
                                                  margin_too_big_size=margin_too_big_size)