"""
Pytorch implementation of Medically informed ordinal framework for lung nodule assessment validated in a novel cohort

Author: Miriam Cobo
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


def squash(inputs, axis=-1):
    """
    The non-linear activation used in Capsule. It drives the length of a large vector to near 1 and small vector to 0
    :param inputs: vectors to be squashed
    :param axis: the axis to squash
    :return: a Tensor with same size as inputs
    """
    norm = torch.norm(inputs, p=2, dim=axis, keepdim=True)
    scale = norm ** 2 / (1 + norm ** 2) / (norm + 1e-8) # normalize
    return scale * inputs


class DenseCapsule(nn.Module):
    """
    The dense capsule layer. It is similar to Dense (FC) layer. Dense layer has `in_num` inputs, each is a scalar, the
    output of the neuron from the former layer, and it has `out_num` output neurons. DenseCapsule just expands the
    output of the neuron from scalar to vector. So its input size = [None, in_num_caps, in_dim_caps] and output size = \
    [None, out_num_caps, out_dim_caps]. For Dense Layer, in_dim_caps = out_dim_caps = 1.

    :param in_num_caps: number of capsules inputted to this layer
    :param in_dim_caps: dimension of input capsules
    :param out_num_caps: number of capsules outputted from this layer
    :param out_dim_caps: dimension of output capsules
    :param routings: number of iterations for the routing algorithm
    """

    def __init__(self, in_num_caps, in_dim_caps, out_num_caps, out_dim_caps, device, routings=3, activation_fn="softmax", K=20):
        super(DenseCapsule, self).__init__()
        self.in_num_caps = in_num_caps
        self.in_dim_caps = in_dim_caps
        self.out_num_caps = out_num_caps
        self.out_dim_caps = out_dim_caps
        self.routings = routings
        self.weight = nn.Parameter(0.01 * torch.randn(out_num_caps, in_num_caps, out_dim_caps, in_dim_caps))
        # torch.randn returns tensor filled with random numbers from a normal distribution with mean 0 and variance 1 
        # this weight is a learnable parameter
        # weight.size = [out_num_caps, in_num_caps, out_dim_caps, in_dim_caps]
        # i.e., weight_size = [8, 54872, 16, 8]
        # Scaling by 0.01 keeps the initial values small, making training more stable
        # Xavier or He initialization could be tested potentially too
        self.activation_fn = activation_fn
        self.device = device
        self.K = K  # Number of quantization bins for REM

    def quantize(self, routing_coeffs):
        """
        Equation (7): Uniform quantization function q_K(c_ij).
        """
        quantized_coeffs = torch.round(routing_coeffs * (self.K - 1)) / (self.K - 1)
        return quantized_coeffs

    def compute_entropy(self, routing_coeffs):
        """
        Equations (8) and (9): Compute entropy for routing coefficients.
        Computes entropy per capsule using probability distributions.
        """
        # Compute probability distribution of routing coefficients
        probs = routing_coeffs / routing_coeffs.sum(dim=-1, keepdim=True)  # Normalize per input capsule

        # Compute entropy per input capsule (sum over last dim)
        entropy = -torch.sum(probs * torch.log2(probs + 1e-8), dim=-1)  # Sum over in_num_caps

        return entropy  # Shape: [batch_size, out_num_caps, in_num_caps]

    def forward(self, x):
        # x.size=[batch, in_num_caps, in_dim_caps]
        # expanded to    [batch, 1,            in_num_caps, in_dim_caps,  1]
        # weight.size   =[       out_num_caps, in_num_caps, out_dim_caps, in_dim_caps]
        # torch.matmul: [out_dim_caps, in_dim_caps] x [in_dim_caps, 1] -> [out_dim_caps, 1]
        # => x_hat.size =[batch, out_num_caps, in_num_caps, out_dim_caps]
        x_hat = torch.squeeze(torch.matmul(self.weight, x[:, None, :, :, None]), dim=-1)
        # x[:, None, :, :, None] expands x to size [batch, 1, in_num_caps, in_dim_caps, 1]
        # i.e. s has size [batch, 1, 54872, 8, 1]
        # intermediate size = [batch, out_num_caps, in_num_caps, out_dim_caps, 1]
        # sequeeze reoves the singleton dimension at the end (dim = -1)
        # x_hat=Weight⋅Input Capsule
        # x_hat.size = [batch, out_num_caps, in_num_caps, out_dim_caps]
        # i.e. x_hat has size [batch, 8, 54872, 16]

        # In forward pass, `x_hat_detached` = `x_hat`;
        # In backward, no gradient can flow from `x_hat_detached` back to `x_hat`.
        x_hat_detached = x_hat.detach()
        # Routing is designed to iteratively refine the
        # relationship between capsules, not to learn parameters.

        # The prior for coupling coefficient, initialized as zeros.
        # b.size = [batch, out_num_caps, in_num_caps]
        b = 0.01 * torch.randn(x.size(0), self.out_num_caps, self.in_num_caps, device=x.device)# torch.zeros(x.size(0), self.out_num_caps, self.in_num_caps, device=x.device) ## change to x.device for umap!!
        # the coupling coefficients are critical in routing-by-agreement algorithm
        # Initializes all logits to 0, meaning that all input capsules 
        # are initially equally "coupled" to all output capsules
        # The logits (b) represent the initial "prior" belief about the coupling strength 
        # between each input capsule and output capsule

        assert self.routings > 0, 'The \'routings\' should be > 0.'
        prev_entropy = None
        for i in range(self.routings):
            # c.size = [batch, out_num_caps, in_num_caps]
            if self.activation_fn == "softmax":
                c = F.softmax(b, dim=1)

                # Equation (7): Apply quantization, from paper https://arxiv.org/pdf/2204.01298
                quantized_c = self.quantize(c)

                # Equation (8) & (9): Compute entropy
                entropy_per_class = self.compute_entropy(quantized_c)
                print("entropy_per_class: ", entropy_per_class)
                # print("entropy_per_class", entropy_per_class)
                # print("Shape entropy_per_class", entropy_per_class.shape)
                entropy_per_class = entropy_per_class.view(x.size(0), self.out_num_caps, 1)
                norm_x_hat = torch.norm(x_hat, dim=-1)
                # print("norm_x_hat", norm_x_hat)
                # print("Shape norm_x_hat", norm_x_hat.shape)
                # print("b", b)
                # print("Shape b", b.shape)
                # print("entropy_per_class", entropy_per_class)
                # print("Shape entropy_per_class", entropy_per_class.shape)
                # Apply entropy regularization: Modify routing logits (b)
                b = b - 0.01 * entropy_per_class * norm_x_hat
                if prev_entropy is not None and torch.abs(entropy_per_class - prev_entropy).mean() < 1e-4:
                    break
                prev_entropy = entropy_per_class
                # when b ijk = 0 for all k, cijk = 1/out_num_caps
                # which in our case means that each coupling coefficient starts as c ijk = 1/8 = 0.125
            elif self.activation_fn == "sigmoid":
                c = torch.sigmoid(b)
            # shape of c is [batch, out_num_caps, in_num_caps]
            elif self.activation_fn == "squash":
                c = squash(b, axis=-1)
            else:
                raise ValueError("Invalid activation_fn")

            # At last iteration, use `x_hat` to compute `outputs` in order to backpropagate gradient
            if i == self.routings - 1: ## final iteration
                # c.size expanded to [batch, out_num_caps, in_num_caps, 1           ]
                # x_hat.size     =   [batch, out_num_caps, in_num_caps, out_dim_caps]
                # => outputs.size=   [batch, out_num_caps, 1,           out_dim_caps]
                outputs = squash(torch.sum(c[:, :, :, None] * x_hat, dim=-2, keepdim=True))
                # outputs = squash(torch.matmul(c[:, :, None, :], x_hat))  # alternative way
                # in the final iteration we allow gradient flow
            else:  # Otherwise, use `x_hat_detached` to update `b`. No gradients flow on this path.
                # this is to refine the coupling coefficients (c)
                outputs = squash(torch.sum(c[:, :, :, None] * x_hat_detached, dim=-2, keepdim=True))
                # outputs = squash(torch.matmul(c[:, :, None, :], x_hat_detached))  # alternative way

                # outputs.size       =[batch, out_num_caps, 1,           out_dim_caps]
                # x_hat_detached.size=[batch, out_num_caps, in_num_caps, out_dim_caps]
                # => b.size          =[batch, out_num_caps, in_num_caps]
                b = b + torch.sum(outputs * x_hat_detached, dim=-1) # logits (b) are updated based on 
                # the agreement between the transformed input capsules (x_hat) and the current output
                # capsules (outputs)
                # dimensions:
                # c size = [batch, out_num_caps, in_num_caps]
                # c[:, :, :, None] size = [batch, out_num_caps, in_num_caps, 1]
                # x_hat_detached size = [batch, out_num_caps, in_num_caps, out_dim_caps]
                # element wise multiplication, matrices dimensions have to be the same, but broadcasting
                # in pytorch allos tensors of different shapes to be automatically extended to
                # compatible shapes for element-wise operations
                # c[:, :, :, None] * x_hat_detached size = [batch, out_num_caps, in_num_caps, out_dim_caps], same as x_hat
                # torch.sum(c[:, :, :, None] * x_hat_detached, dim=-2) size = [batch, out_num_caps, 1, out_dim_caps]
                # uses dim = -2 in the torch.sum oepration to sum over the in_num_caps dimension
                # the squash function normalizes but does not change the shape of the tensor
                # outputs size=[batch,out_num_caps,1,out_dim_caps]
                # now b = b + torch.sum(outputs * x_hat_detached, dim=-1)
                # x hat detached size = [batch, out_num_caps, in_num_caps, out_dim_caps]
                # broadcasting to align dimensions of outputs and x_hat_detached
                # torch.sum(outputs * x_hat_detached, dim=-1) size = [batch, out_num_caps, in_num_caps]
                # -1 indicates summation along the last dimension, out_dim_caps
                # b size = [batch, out_num_caps, in_num_caps]
                # so b is [batch, 16, 54872]
        return torch.squeeze(outputs, dim=-2)
    # sequeeze removes the singleton dimension at the end (dim = -2)
    # outputs.size = [batch, out_num_caps, out_dim_caps]
    # so outputs is [batch, 8, 16]
# so, wrapping up, in_num_caps refers to the total number of capsules from the previous layer
# (e.g., PrimaryCapsule). Each input capsule is a vector of dimension in_dim_caps 
# (in this case, in_dim_caps = 8). 
# in_num_caps determines how many capsules (from the previous layer) contribute to the 
# routing process in the DenseCapsule layer.
# The DenseCapsule layer computes a relationship between each input capsule (54872 total)
# and the output capsules (out_num_caps, e.g., 8), using routing-by-agreement.


class PrimaryCapsule(nn.Module):
    """
    Apply Conv with `out_channels` and then reshape to get capsules
    :param in_channels: input channels
    :param out_channels: output channels
    :param dim_caps: dimension of capsule
    :param kernel_size: kernel size
    :return: output tensor, size=[batch, num_caps, dim_caps]
    """

    def __init__(self, in_channels, out_channels, dim_caps, kernel_size, stride=1, padding=0):
        super(PrimaryCapsule, self).__init__()
        self.dim_caps = dim_caps
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        # self.batch_norm = nn.BatchNorm3d(out_channels) # adding batch normalization
    def forward(self, x):
        outputs = self.conv(x)
        # outputs = self.batch_norm(outputs) # adding batch normalization
        outputs_resized = outputs.view(x.size(0), -1, self.dim_caps) # x.size(0) is the batch size
        # -1 tells pytorch to automatically infer this dimension based on the remaining dimensions
        return squash(outputs_resized), outputs
