# """
# Pytorch implementation of 3DCaps in paper
#     Interpretable Medical Image Classification using Prototype Learning and Privileged Information .

# Author: 
# """

# import sys
# import torch
# import datetime
# import numpy as np
# from model.models_M import SimplerThreeDCapsNet
# from model.train_M import train_model
# from model.test_M import val_lidc, test_lidc
# import pandas as pd
# from sklearn.utils import class_weight
# import logging
# from model.plots import plot_training_metrics
# sys.path.append('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/LoadData')
# from loading_LIDC_8feb import load_lidc
# # for paralelization
# import torch.optim as optim
# import torch.distributed as dist
# from torch.nn.parallel import DistributedDataParallel as DDP
# import gc
# import torch.multiprocessing as mp

# def setup_distributed():
#     """Sets up distributed training for SLURM-based execution."""
#     os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "127.0.0.1")
#     os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "29500")

#     rank = int(os.getenv("SLURM_PROCID", "0"))  # Rank assigned by SLURM
#     world_size = int(os.getenv("SLURM_NTASKS", "1"))  # Total tasks (number of GPUs)

#     print(f"SLURM Rank {rank}: Initializing process group with {world_size} GPUs")
#     dist.init_process_group("nccl", rank=rank, world_size=world_size)
#     torch.cuda.set_device(rank)

#     return rank, world_size

# def train(rank, world_size, config_args):
#     """Main training function across GPUs"""
#     rank, world_size = setup_distributed()
    
#     # Set seed for reproducibility
#     seed = 1
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     np.random.seed(seed)
    
#     train_loader, val_loader, test_loader, attr_label_names = load_lidc(
#         batch_size=config_args.batch_size // world_size,
#         resize_shape=config_args.crop_size,
#         splitnumber=config_args.splitnumber,
#         path_to_save_files=config_args.path_to_save_dataset,
#         margin_too_big_size=config_args.margin_too_big_size,
#         number_ord_classes=config_args.number_ord_classes
#     )
    
#     train_sampler = DistributedSampler(train_loader.dataset, num_replicas=world_size, rank=rank)
#     train_loader = DataLoader(train_loader.dataset, batch_size=config_args.batch_size // world_size, sampler=train_sampler)
#     print(f"Loaded LIDC data for fold {config_args.splitnumber}")
#     print(f"Rank {rank}: Data loaded and distributed")
#     resize_shape=(config_args.crop_size, config_args.crop_size, config_args.crop_size)
    
#     model = SimplerThreeDCapsNet(
#         input_size=[1, *resize_shape],
#         numcaps=8,
#         routings=config_args.routings,
#         out_dim_caps=config_args.out_dim_caps,
#         activation_fn="softmax",
#         num_ord_classes=config_args.number_ord_classes,
#         device=rank
#     ).to(rank)
    
#     model = DDP(model, device_ids=[rank])

#     optimizer = optim.AdamW(model.parameters(), lr=config_args.lr, weight_decay=0.01, amsgrad=True)
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=4)
#     sys.stdout.flush()
#     first_item = next(iter(train_loader))
#     numattributes=first_item[2].shape[1]
#     # train_loader contains x, y_mask, y_attributes, y_mal, sampleID
#     image_shape = first_item[0].shape
#     mask_shape = first_item[1].shape
#     print(f"Image shape: {image_shape}, Mask shape: {mask_shape}")
#     print(f"y_mal shape{first_item[3].shape}, sampleID shape: {first_item[4].shape}")
#     print(f"Attributes shape: {first_item[2].shape}")
#     # check numattributes is same size as attr_label_names
#     assert numattributes == 8, f"Number of attributes {numattributes} is different from 8"
#     # select correct attribute names:
#     attr_label_names_privileged_info = ['subtlety', 'internalStructure', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture']
#     print("All attributes in dataset: " + str(attr_label_names))
#     print("Attributes used in privileged information: " + str(attr_label_names_privileged_info))

#     all_epochs_metrics = pd.DataFrame(columns=['epoch', 'train_loss', 'train_acc', 'train_bal_acc', 'train_mae', 'train_uoc_index', 'train_QWK', 'train_correct_att_within1_norm', 'train_correct_att_norm', 'val_loss', 'val_acc', 'val_bal_acc', 'val_mae', 'val_uoc_index', 'val_QWK', 'val_correct_att_within1_norm', 'val_correct_att_norm'])
    
#     for epoch in range(config_args.epochs):
#         print(f"Rank {rank}: Starting Epoch {epoch}")
#         sys.stdout.flush()
#         train_sampler.set_epoch(epoch)
        
#         model.train()
#         model, train_loss, train_metrics, correct_att_within1_norm, correct_att_norm = train_model(
#             model, train_loader, config_args, optim=optimizer, class_weights=None,
#             num_ord_classes=config_args.number_ord_classes, lam_attr=config_args.lam_attr, device=rank
#         )
#         print('Train total loss = %.3f, pred loss = %.3f, attribute loss = %.3f' % (
#                 all_train_loss['total'], all_train_loss['pred'], all_train_loss['attr']))
#         print(f"Training Accuracy {usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {usual_metrics_mal['balanced_accuracy']:.3f}")
#         print(f"Training Mean Absolute Error {usual_metrics_mal['mae']:.3f}, UOC Index {usual_metrics_mal['uoc_index']:.3f}, QWK {usual_metrics_mal['qwk']:.3f}")
#         print("Training Attributes within 1: " + str(correct_att_within1_norm))
#         print("Training Attributes: " + str(correct_att_norm))

#         print("Validation")
#         val_loss, val_metrics, val_correct_att_within1_norm, val_correct_att_norm = val_lidc(
#             testmodel=model, data_loader=val_loader, attr_label_names=attr_label_names,
#             arguments=config_args, class_weights=None, num_ord_classes=config_args.number_ord_classes,
#             lam_attr=config_args.lam_attr, device=rank
#         )
#         print('Val total loss = %.3f, val pred loss = %.3f, val attribute loss = %.3f' % (
#                 val_loss_all['total'], val_loss_all['pred'], val_loss_all['attr']))
#         scheduler.step(val_loss['total'])
#         print(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
#         val_bal_acc = val_usual_metrics_mal['balanced_accuracy']
#         print(f"Validation Accuracy {val_usual_metrics_mal['accuracy']:.3f}, Balanced Accuracy {val_bal_acc:.3f}")
#         print(f"Validation Mean Absolute Error {val_usual_metrics_mal['mae']:.3f}, UOC Index {val_usual_metrics_mal['uoc_index']:.3f}, QWK {val_usual_metrics_mal['qwk']:.3f}")
#         print("Validation Attributes within 1: " + str(val_correct_att_within1_norm))
#         print("Validation Attributes: " + str(val_correct_att_norm))
#         if val_bal_acc > best_val_bal_acc:
#             best_val_bal_acc = val_bal_acc
#             epochs_no_improve = 0
#             best_epoch_val_bal_acc = epoch
#             print("New best val accuracy. Saving model")
#             torch.save(model, config_args.path_to_save_outputs + "/Model/" + config_args.model_name + ".pt")
#         else:
#             epochs_no_improve += 1
#             if epochs_no_improve >= patience:
#                 print("Early stopping")
#                 break
#         all_epochs_metrics = pd.concat([all_epochs_metrics if not all_epochs_metrics.empty else None, 
#                                         pd.DataFrame([[epoch, 
#                                                         all_train_loss['total'], 
#                                                         usual_metrics_mal['accuracy'], 
#                                                         usual_metrics_mal['balanced_accuracy'], 
#                                                         usual_metrics_mal['mae'], 
#                                                         usual_metrics_mal['uoc_index'], 
#                                                         usual_metrics_mal['qwk'],
#                                                         correct_att_within1_norm, 
#                                                         correct_att_norm, val_loss_all['total'], 
#                                                         val_usual_metrics_mal['accuracy'], 
#                                                         val_usual_metrics_mal['balanced_accuracy'], 
#                                                         val_usual_metrics_mal['mae'], 
#                                                         val_usual_metrics_mal['uoc_index'], 
#                                                         val_usual_metrics_mal['qwk'],
#                                                         val_correct_att_within1_norm, val_correct_att_norm]], columns=all_epochs_metrics.columns)], ignore_index=True)
#         sys.stdout.flush()
#         torch.cuda.empty_cache()
#         gc.collect()
#         print(f"Rank {rank}: Epoch {epoch} completed")
    
#     print(f"Rank {rank}: Training completed!")
#     path_to_save_figs = config_args.path_to_save_outputs + "/Figures/" + "training_val_metrics_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".png"
#     all_epochs_metrics = all_epochs_metrics.apply(lambda col: col.apply(lambda x: x.detach().cpu().numpy() if hasattr(x, 'detach') else x)) # convert to numpy if there are pytorch tensors
#     all_epochs_metrics.to_csv(config_args.path_to_save_outputs + "/Results/" + "training_val_metrics_lidc_" + str(config_args.splitnumber) + "_model_" + str(config_args.model_name) + ".csv", index=False)
#     plot_training_metrics(all_epochs_metrics, path_to_save_figs, names_attributes=attr_label_names_privileged_info)
#     dist.destroy_process_group()

# if __name__ == "__main__":
    
# sys.stdout.close()