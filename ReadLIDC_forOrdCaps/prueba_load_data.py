from loading_data_M import load_lidc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

path_to_save_files = "/home/ubuntu/data/protoCapsExtension/ThreeDProtoCaps/Datasets/LIDC-IDRI"
if not os.path.exists(path_to_save_files):
    os.makedirs(path_to_save_files)

splitnumber = 1 ## change splitnumber to load all the 5 fold
batch_size = 4
crop_size = 32
margin_too_big_size = 0
num_ord_classes=4

train_loader, vclasses3_margin0al_loader, test_loader = load_lidc(path_to_save_files=path_to_save_files, 
                                                  splitnumber=splitnumber, batch_size=batch_size, resize_shape=crop_size,
                                                  margin_too_big_size=margin_too_big_size,
                                                  number_ord_classes=num_ord_classes)