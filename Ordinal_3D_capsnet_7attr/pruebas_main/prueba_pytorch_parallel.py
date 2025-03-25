import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import os
from torch.nn.parallel import DistributedDataParallel as DDP

def example(rank, world_size):
    """Function to be run on each GPU"""
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "29500")

    print(f"Rank {rank}: Setting CUDA device to {rank}")
    torch.cuda.set_device(rank)

    # Initialize process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    # Create model
    model = nn.Linear(10, 10).to(rank)
    ddp_model = DDP(model, device_ids=[rank])

    # Define loss function and optimizer
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)

    print(f"Rank {rank}: Model created successfully!")

    # Forward and backward pass
    inputs = torch.randn(20, 10).to(rank)
    labels = torch.randn(20, 10).to(rank)
    outputs = ddp_model(inputs)

    loss = loss_fn(outputs, labels)
    loss.backward()
    optimizer.step()

    print(f"Rank {rank}: Training completed!")
    dist.destroy_process_group()

def main():
    """Main function for distributed training in SLURM"""
    world_size = int(os.getenv("WORLD_SIZE", torch.cuda.device_count()))
    rank = int(os.getenv("RANK", 0))

    print(f"Starting training with world_size={world_size}, rank={rank}")

    example(rank, world_size)

if __name__ == "__main__":
    main() ### this was succesful!! However this launches several training instances on each gpu