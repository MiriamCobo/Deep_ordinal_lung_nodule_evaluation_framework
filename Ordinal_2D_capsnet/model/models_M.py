"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import torch
from torch import nn

from model.capsulelayers import DenseCapsule, PrimaryCapsule

class SimplerTwoDCapsNet(nn.Module):
    def __init__(self, input_size, numcaps, routings, out_dim_caps, activation_fn, num_ord_classes, device="cuda:0"):
        super(SimplerTwoDCapsNet, self).__init__()
        self.input_size = input_size
        self.numcaps = numcaps # this is the number of attributes, i.e., 8
        self.routings = routings
        self.out_dim_caps = out_dim_caps
        self.num_ord_classes = num_ord_classes
        self.device = device

        # Layer 1: Just a conventional Conv3D layer, there is only one channel
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=input_size[0], out_channels=32, kernel_size=9, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
        ) # outpput (B, 32, 24, 24)
        # Layer 2: Conv3D layer with `squash` activation, then reshape to [None, num_caps, dim_caps]
        self.primarycaps = PrimaryCapsule(32, 32, 8, kernel_size=9, stride=2, padding=0)
        # basically this is a Conv2D with squash and reshaping the output
        # output (B, 256, 8)

        # Layer 3: Capsule layer. Routing algorithm works here.
        self.digitcaps = DenseCapsule(in_num_caps=256, in_dim_caps=8,
                                        out_num_caps=numcaps, out_dim_caps=out_dim_caps, device=self.device, routings=routings,
                                        activation_fn=activation_fn) # out_dim_caps is 16 in the original implementation
        # output shape is (B, out_num_caps, out_dim_caps), i.e., (B, 8, 16)
        # Decoder network. Check https://github.com/VinAIResearch/3D-UCaps for a 3D capsnet for segmentation
        self.decoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(numcaps * out_dim_caps, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, 1024),
                nn.ReLU(inplace=True),
                nn.Linear(1024, input_size[0] * input_size[1] * input_size[2]),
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
        x = self.conv1(x)
        x = self.primarycaps(x)
        x = self.digitcaps(x)

        # attribute out
        capsout0 = self.attrOutLayer0(x[:, 0, :])
        capsout1 = self.attrOutLayer1(x[:, 1, :])
        capsout2 = self.attrOutLayer2(x[:, 2, :])
        capsout3 = self.attrOutLayer3(x[:, 3, :])
        capsout4 = self.attrOutLayer4(x[:, 4, :])
        capsout5 = self.attrOutLayer5(x[:, 5, :])
        capsout6 = self.attrOutLayer6(x[:, 6, :])
        capsout7 = self.attrOutLayer7(x[:, 7, :])
        pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)

        # reconstruction
        reconstruction = self.decoder(x)

        # prediction out
        pred = self.predOutLayers(x)


        return pred, pred_attr, reconstruction.view(-1, *self.input_size)
    
