"""
Proto-Caps model

Author: Luisa Gallée, Github: `https://github.com/XRad-Ulm/Proto-Caps`
"""

import torch
from torch import nn

from capsulelayers import DenseCapsule, PrimaryCapsule


class ThreeDCapsNet(nn.Module):
    def __init__(self, input_size, numcaps, routings, out_dim_caps, activation_fn, numProtos, num_ord_classes):
        super(ThreeDCapsNet, self).__init__()
        self.input_size = input_size
        self.numcaps = numcaps
        self.routings = routings
        self.out_dim_caps = out_dim_caps
        self.numProtos = numProtos
        self.num_ord_classes = num_ord_classes

        # Layer 1: Just a conventional Conv3D layer
        self.conv1 = nn.Conv3d(input_size[0], 256, kernel_size=9, stride=1, padding=0)

        # Layer 2: Conv3D layer with `squash` activation, then reshape to [None, num_caps, dim_caps]
        self.primarycaps = PrimaryCapsule(256, 256, 8, kernel_size=9, stride=2, padding=0)

        # Layer 3: Capsule layer. Routing algorithm works here.
        self.digitcaps = DenseCapsule(in_num_caps=131072, in_dim_caps=8,
                                        out_num_caps=numcaps, out_dim_caps=out_dim_caps, routings=routings,
                                        activation_fn=activation_fn)
        # Decoder network.
        self.decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(numcaps * out_dim_caps, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, input_size[0] * input_size[1] * input_size[2] * input_size[3]),
            nn.Sigmoid()
        )

        # Prediction layers
        self.predOutLayers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=numcaps * out_dim_caps, out_features=self.num_ord_classes),
            nn.Sigmoid()
        ) ### classification layer for the 5 malignancy levels -> not ordinal!!!
        ### its the target malignancy

        self.relu = nn.ReLU()

        # Attribute layers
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

    def forwardCapsule(self, x_ex):
        capsout0 = self.attrOutLayer0(x_ex[:, 0, :])
        capsout1 = self.attrOutLayer1(x_ex[:, 1, :])
        capsout2 = self.attrOutLayer2(x_ex[:, 2, :])
        capsout3 = self.attrOutLayer3(x_ex[:, 3, :])
        capsout4 = self.attrOutLayer4(x_ex[:, 4, :])
        capsout5 = self.attrOutLayer5(x_ex[:, 5, :])
        capsout6 = self.attrOutLayer6(x_ex[:, 6, :])
        capsout7 = self.attrOutLayer7(x_ex[:, 7, :])
        pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)
        reconstruction = self.decoder(x_ex)
        pred = self.predOutLayers(x_ex)

        return pred, pred_attr, reconstruction.view(-1, *self.input_size)

    def forward(self, x):
        x = self.relu(self.conv1(x))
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
            nn.Conv3d(in_channels=input_size[0], out_channels=64, kernel_size=9, stride=1, padding=0),
            nn.ReLU(inplace=True)
        ) # output size (B, 64, 42, 42)
        # with 128 output channels, output size (B, 128, ?

        # Layer 2: Conv3D layer with `squash` activation, then reshape to [None, num_caps, dim_caps]
        self.primarycaps = PrimaryCapsule(64, 64, 8, kernel_size=9, stride=2, padding=0)
        # basically this is a Conv3D with squash and reshaping the output
        # (B, 64, ?), then resizing to (B, 32768, 8)
        # (B, 128, 16, 16, 16), then resizing to (B, 65536, 8)

        # Layer 3: Capsule layer. Routing algorithm works here.
        self.digitcaps = DenseCapsule(in_num_caps=32768, in_dim_caps=8,
                                        out_num_caps=numcaps, out_dim_caps=out_dim_caps, device=self.device, routings=routings,
                                        activation_fn=activation_fn) # out_dim_caps is 16 in the original implementation
        # output shape is (B, out_num_caps, out_dim_caps), i.e., (B, 8, 16)
        # Decoder network. Check https://github.com/VinAIResearch/3D-UCaps for a 3D capsnet for segmentation
        # self.decoder = nn.Sequential( ### this is not correct for a reconstruction
        #     nn.Flatten(),
        #     nn.Linear(numcaps * out_dim_caps, 512),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(512, 1024),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(1024, input_size[0] * input_size[1] * input_size[2] * input_size[3]),
        #     nn.Sigmoid()
        # )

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

    def forwardCapsule(self, x_ex):
        capsout0 = self.attrOutLayer0(x_ex[:, 0, :])
        capsout1 = self.attrOutLayer1(x_ex[:, 1, :])
        capsout2 = self.attrOutLayer2(x_ex[:, 2, :])
        capsout3 = self.attrOutLayer3(x_ex[:, 3, :])
        capsout4 = self.attrOutLayer4(x_ex[:, 4, :])
        capsout5 = self.attrOutLayer5(x_ex[:, 5, :])
        capsout6 = self.attrOutLayer6(x_ex[:, 6, :])
        capsout7 = self.attrOutLayer7(x_ex[:, 7, :])
        pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)
        # reconstruction = self.decoder(x_ex)
        pred = self.predOutLayers(x_ex)

        return pred, pred_attr, # reconstruction.view(-1, *self.input_size)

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
        # reconstruction = self.decoder(x)

        # prediction out
        pred = self.predOutLayers(x)


        return pred, pred_attr#, reconstruction.view(-1, *self.input_size)
    
class SimplerThreeDCapsNetRecon(nn.Module):
    def __init__(self, input_size, numcaps, routings, out_dim_caps, activation_fn, device="cuda:0"):
        super(SimplerThreeDCapsNetRecon, self).__init__()
        self.input_size = input_size
        self.numcaps = numcaps # this is the number of attributes, i.e., 8
        self.routings = routings
        self.out_dim_caps = out_dim_caps
        self.device = device
        # if first 2 layers are 256 -> dense capsule is 131072
        # if first 2 layers are 128 -> dense capsule is 65536

        # Layer 1: Just a conventional Conv3D layer, there is only one channel
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=input_size[0], out_channels=128, kernel_size=9, stride=1, padding=0),
            nn.ReLU(inplace=True)
        ) # output size (B, 64, 42, 42)
        # output size (B, 128, 40, 40, 40)

        # Layer 2: Conv3D layer with `squash` activation, then reshape to [None, num_caps, dim_caps]
        self.primarycaps = PrimaryCapsule(128, 128, 8, kernel_size=9, stride=2, padding=0)
        # basically this is a Conv3D with squash and reshaping the output
        # (B, 64, 19, 19, 19), then resizing to (B, 54872, 8)
        # (B, 128, 16, 16, 16), then resizing to (B, 65536, 8)

        # Layer 3: Capsule layer. Routing algorithm works here.
        self.digitcaps = DenseCapsule(in_num_caps=65536, in_dim_caps=8,
                                        out_num_caps=numcaps, out_dim_caps=out_dim_caps, device=self.device, routings=routings,
                                        activation_fn=activation_fn) # out_dim_caps is 16 in the original implementation
        # output shape is (B, out_num_caps, out_dim_caps), i.e., (B, 8, 16)
        # Decoder network. Check https://github.com/VinAIResearch/3D-UCaps for a 3D capsnet for segmentation
        self.decoder = nn.Sequential(
            # First ConvTranspose3d layer: Upsample to (B, C, 32, 32, 32)
            nn.ConvTranspose3d(
                in_channels=numcaps * out_dim_caps,
                out_channels=64,  # Best channel size based on input data
                kernel_size=4,
                stride=2,
                padding=1
            ),  # Output size (B, 64, 32, 32, 32)
            nn.ReLU(inplace=True),
            # Second ConvTranspose3d layer: Upsample to (B, 1, 48, 48, 48)
            nn.ConvTranspose3d(
                in_channels=64,
                out_channels=input_size[0],  # Match input channel size
                kernel_size=4,
                stride=2,
                padding=1
            ),  # Output size (B, 1, 48, 48, 48)
            nn.Sigmoid()  # To scale the output between 0 and 1
        )

        # Prediction layers
        self.predOutLayers = nn.Sequential(
            nn.Flatten(), # (B, 8, 16) -> (B, 128) (B, numcaps x out_dim_caps)
            nn.Linear(in_features=numcaps * out_dim_caps, out_features=3)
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

    def forwardCapsule(self, x_ex):
        capsout0 = self.attrOutLayer0(x_ex[:, 0, :])
        capsout1 = self.attrOutLayer1(x_ex[:, 1, :])
        capsout2 = self.attrOutLayer2(x_ex[:, 2, :])
        capsout3 = self.attrOutLayer3(x_ex[:, 3, :])
        capsout4 = self.attrOutLayer4(x_ex[:, 4, :])
        capsout5 = self.attrOutLayer5(x_ex[:, 5, :])
        capsout6 = self.attrOutLayer6(x_ex[:, 6, :])
        capsout7 = self.attrOutLayer7(x_ex[:, 7, :])
        pred_attr = torch.cat((capsout0, capsout1, capsout2, capsout3, capsout4, capsout5, capsout6, capsout7), dim=1)
        # reconstruction = self.decoder(x_ex)
        pred = self.predOutLayers(x_ex)

        return pred, pred_attr, # reconstruction.view(-1, *self.input_size)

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
        # reconstruction = self.decoder(x)

        # prediction out
        pred = self.predOutLayers(x)


        return pred, pred_attr#, reconstruction.view(-1, *self.input_size)