"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import torch
from torch import nn

from model.capsulelayers import DenseCapsule, PrimaryCapsule

class SimplerThreeDCapsNet(nn.Module):
    def __init__(self, input_size, numcaps, routings, out_dim_caps, activation_fn, num_ord_classes, device="cuda:0"):
        super(SimplerThreeDCapsNet, self).__init__()
        self.input_size = input_size
        self.numcaps = numcaps # this is the number of attributes, i.e., 8
        self.routings = routings
        self.out_dim_caps = out_dim_caps
        self.num_ord_classes = num_ord_classes
        self.device = device

        # Layer 1: Just a conventional Conv3D layer, there is only one channel
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=input_size[0], out_channels=32, kernel_size=9, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(32),
        ) # output size (B, 32, 46, 46)
        ## input size (32, 32, 32) -> output size (32, 28, 28, 28) (kernel 5 -> no learning)
        ### input size (32, 32, 32) -> output size (128, 24, 24, 24) (kernel 9)
        #### input size (32, 32, 32) -> output size (64, 24, 24, 24) (kernel 9)
        # Layer 2: Conv3D layer with `squash` activation, then reshape to [None, num_caps, dim_caps]
        self.primarycaps = PrimaryCapsule(32, 32, 8, kernel_size=9, stride=2, padding=0)
        # basically this is a Conv3D with squash and reshaping the output
        # (B,32,22,22,22) then resizing to (B,42592,8)
        ## -> (64, 24, 24, 24) then resizing to (B, 110592, 8)
        ### (128,8,8,8) then resizing to (B, 8192, 8)
        #### (64,8,8,8) then resizing to (B, 4096, 8)

        # Layer 3: Capsule layer. Routing algorithm works here.
        self.digitcaps = DenseCapsule(in_num_caps=2048, in_dim_caps=8,
                                        out_num_caps=numcaps, out_dim_caps=out_dim_caps, device=self.device, routings=routings,
                                        activation_fn=activation_fn) # out_dim_caps is 16 in the original implementation
        # output shape is (B, out_num_caps, out_dim_caps), i.e., (B, 8, 16)
        # Decoder network. Check https://github.com/VinAIResearch/3D-UCaps for a 3D capsnet for segmentation
        # input (B, 32, 8, 8, 8)
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(32, 32, kernel_size=5, stride=2, padding=2, output_padding=1),  # (B, 32, 8, 8, 8) → (B, 32, 16, 16, 16)
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(32)
        )

        self.dec1 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(32),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(32)
        )  # Output: (B, 32, 16, 16, 16)

        # Second Upsample Block (16 → 32)
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(32, 32, kernel_size=5, stride=2, padding=2, output_padding=1)  # (B, 32, 16, 16, 16) → (B, 32, 32, 32, 32)
        )

        self.dec2 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),  # (B, 32, 32, 32, 32) → (B, 32, 32, 32, 32)
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(32),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),  # (B, 32, 32, 32, 32) → (B, 16, 32, 32, 32)
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(16)
        )

        # Final Output Layer
        self.out_conv = nn.Sequential(
            nn.Conv3d(16, 1, kernel_size=1),  # (B, 16, 32, 32, 32) → (B, 1, 32, 32, 32)
            nn.Sigmoid()
        )

        # Prediction layers
        self.predOutLayers = nn.Sequential(
            nn.Flatten(), # (B, 8, 16) -> (B, 128) (B, numcaps x out_dim_caps)
            nn.Linear(in_features=numcaps * out_dim_caps, out_features=self.num_ord_classes)
        ) # in dlordinal is designed to work directly with raw logits

        # Attribute layers, each layer correspond to one capsule
        self.attrOutLayer0 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer1 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer2 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer3 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer4 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer5 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer6 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )
        self.attrOutLayer7 = nn.Sequential(
            nn.Linear(in_features=out_dim_caps, out_features=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_init = self.conv1(x)
        x_caps, x_dec = self.primarycaps(x_init)
        x1 = self.digitcaps(x_caps)

        # attribute out
        capsout0 = self.attrOutLayer0(x1[:, 0, :])
        capsout1 = self.attrOutLayer1(x1[:, 1, :])
        capsout2 = self.attrOutLayer2(x1[:, 2, :])
        capsout3 = self.attrOutLayer3(x1[:, 3, :])
        capsout4 = self.attrOutLayer4(x1[:, 4, :])
        capsout5 = self.attrOutLayer5(x1[:, 5, :])
        capsout6 = self.attrOutLayer6(x1[:, 6, :])
        capsout7 = self.attrOutLayer7(x1[:, 7, :])
        pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)

        # reconstruction
        x2 = self.up1(x_dec) # (B, 32, 24, 24, 24)
        # print("x2 size after up1", x2.size())
        x2 = self.dec1(x2)
        # print("x2 size after dec1", x2.size())
        x2 = self.up2(x2)
        # print("x2 size after up2", x2.size())
        x2 = self.dec2(x2)
        reconstruction = self.out_conv(x2)
        # print("reconstruction size", reconstruction.size())

        # prediction out
        pred = self.predOutLayers(x1)

        return pred, pred_attr, reconstruction#.view(-1, *self.input_size)
    
# class SimplerThreeDCapsNetRecon(nn.Module):
#     def __init__(self, input_size, numcaps, routings, out_dim_caps, activation_fn, num_ord_classes, device="cuda:0"):
#         super(SimplerThreeDCapsNetRecon, self).__init__()
#         self.input_size = input_size # (B, 1, 48, 48, 48)
#         self.numcaps = numcaps # this is the number of attributes, i.e., 8
#         self.routings = routings
#         self.out_dim_caps = out_dim_caps
#         self.num_ord_classes = num_ord_classes
#         self.device = device

#         # Layer 1: Just a conventional Conv3D layer, there is only one channel
#         self.conv1 = nn.Sequential(
#             nn.Conv3d(in_channels=input_size[0], out_channels=64, kernel_size=9, stride=1, padding=0),
#             nn.ReLU(inplace=True)
#         ) # output size (B, 64, 42, 42)
#         # with 128 output channels, output size (B, 128, ?

#         # Layer 2: Conv3D layer with `squash` activation, then reshape to [None, num_caps, dim_caps]
#         self.primarycaps = PrimaryCapsule(64, 64, 8, kernel_size=9, stride=2, padding=0)
#         # basically this is a Conv3D with squash and reshaping the output
#         # (B, 64, ?), then resizing to (B, 32768, 8)
#         # (B, 128, 16, 16, 16), then resizing to (B, 65536, 8)

#         # Layer 3: Capsule layer. Routing algorithm works here.
#         self.digitcaps = DenseCapsule(in_num_caps=32768, in_dim_caps=8,
#                                         out_num_caps=numcaps, out_dim_caps=out_dim_caps, device=self.device, routings=routings,
#                                         activation_fn=activation_fn) # out_dim_caps is 16 in the original implementation
#         # output shape is (B, out_num_caps, out_dim_caps), i.e., (B, 8, 16)
#         # Decoder network. Check https://github.com/VinAIResearch/3D-UCaps for a 3D capsnet for segmentation
#         self.decoder = nn.Sequential(
#             nn.ConvTranspose3d(in_channels=out_dim_caps,
#                 out_channels=32,  
#                        kernel_size=4,  
#                        stride=2,  
#                        padding=1),  # Output: (B, 32, 4, 4, 4)
#             nn.ReLU(inplace=True),

#             nn.ConvTranspose3d(in_channels=32,
#                             out_channels=16,  
#                             kernel_size=4,  
#                             stride=2,  
#                             padding=1),  # Output: (B, 16, 8, 8, 8)
#             nn.ReLU(inplace=True),

#             nn.ConvTranspose3d(in_channels=16,
#                             out_channels=8,  
#                             kernel_size=4,  
#                             stride=2,  
#                             padding=1),  # Output: (B, 8, 16, 16, 16)
#             nn.ReLU(inplace=True),

#             nn.ConvTranspose3d(in_channels=8,
#                             out_channels=4,  
#                             kernel_size=4,  
#                             stride=2,  
#                             padding=1),  # Output: (B, 4, 32, 32, 32)
#             nn.ReLU(inplace=True),

#             nn.ConvTranspose3d(in_channels=4,
#                             out_channels=input_size[0],  
#                             kernel_size=4,  
#                             stride=2,  
#                             padding=1),  # Output: (B, 1, 48, 48, 48)
#             nn.Sigmoid()
#         )

#         # Prediction layers
#         self.predOutLayers = nn.Sequential(
#             nn.Flatten(), # (B, 8, 16) -> (B, 128) (B, numcaps x out_dim_caps)
#             nn.Linear(in_features=numcaps * out_dim_caps, out_features=self.num_ord_classes)
#         ) # in dlordinal is designed to work directly with raw logits

#         # Attribute layers, each layer correspond to one capsule
#         self.attrOutLayer0 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer1 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer2 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer3 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer4 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer5 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer6 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )
#         self.attrOutLayer7 = nn.Sequential(
#             nn.Linear(in_features=out_dim_caps, out_features=1),
#             nn.Sigmoid()
#         )

#     def forwardCapsule(self, x_ex):
#         capsout0 = self.attrOutLayer0(x_ex[:, 0, :])
#         capsout1 = self.attrOutLayer1(x_ex[:, 1, :])
#         capsout2 = self.attrOutLayer2(x_ex[:, 2, :])
#         capsout3 = self.attrOutLayer3(x_ex[:, 3, :])
#         capsout4 = self.attrOutLayer4(x_ex[:, 4, :])
#         capsout5 = self.attrOutLayer5(x_ex[:, 5, :])
#         capsout6 = self.attrOutLayer6(x_ex[:, 6, :])
#         capsout7 = self.attrOutLayer7(x_ex[:, 7, :])
#         pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)
#         reconstruction = self.decoder(x_ex.view(x_ex.shape[0], self.out_dim_caps, 2, 2, 2))
#         pred = self.predOutLayers(x_ex)

#         return pred, pred_attr, reconstruction.view(-1, *self.input_size)

#     def forward(self, x):
#         x = self.conv1(x)
#         x = self.primarycaps(x)
#         x = self.digitcaps(x)

#         # attribute out
#         capsout0 = self.attrOutLayer0(x[:, 0, :])
#         capsout1 = self.attrOutLayer1(x[:, 1, :])
#         capsout2 = self.attrOutLayer2(x[:, 2, :])
#         capsout3 = self.attrOutLayer3(x[:, 3, :])
#         capsout4 = self.attrOutLayer4(x[:, 4, :])
#         capsout5 = self.attrOutLayer5(x[:, 5, :])
#         capsout6 = self.attrOutLayer6(x[:, 6, :])
#         capsout7 = self.attrOutLayer7(x[:, 7, :])
#         pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)

#         # reconstruction
#         reconstruction = self.decoder(x.view(x.shape[0], self.out_dim_caps, 2, 2, 2))

#         # prediction out
#         pred = self.predOutLayers(x)


#         return pred, pred_attr, reconstruction.view(-1, *self.input_size)