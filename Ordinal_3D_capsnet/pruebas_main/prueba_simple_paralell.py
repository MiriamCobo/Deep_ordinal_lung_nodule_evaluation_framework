import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
import psutil
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def ddp_setup(rank: int, world_size: int):
   """
   Args:
       rank: Unique identifier of each process
      world_size: Total number of processes
   """
   os.environ["MASTER_ADDR"] = "localhost"
   os.environ["MASTER_PORT"] = "29500" # default for pytorch
   torch.cuda.set_device(rank)
   init_process_group(backend="nccl", rank=rank, world_size=world_size)

def print_memory_usage(rank):
    process = psutil.Process()
    mem_info = process.memory_info()
    print(f'Rank {rank} - Memory Usage: {mem_info.rss / 1024 ** 2:.2f} MB')

# Define a simple model
class SimpleNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 32)
        self.fc2 = nn.Linear(32, num_classes)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Function for distributed training
def train(rank, world_size):
    print(f"Rank {rank} initializing on GPU {rank}")
    ddp_setup(rank, world_size)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    print("Setting cuda device to", rank)
    print_memory_usage(rank)  # Print initial memory usage
    
    # Generate dataset
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Shape X_train:", X_train.shape)
    print("Shape X_test:", X_test.shape)
    
    # Convert to tensors
    X_train, y_train = torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)
    dataset = TensorDataset(X_train, y_train)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
    print("Data was loaded successfully")
    print_memory_usage(rank)  # Print memory usage after data loading
    
    # Initialize model, loss, optimizer
    model = SimpleNN(input_size=20, num_classes=2).to(rank)
    model = DDP(model, device_ids=[rank])
    print("Model was created successfully")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    print_memory_usage(rank)  # Print memory usage after model initialization
    
    # Training loop
    for epoch in range(5):
        print("Epoch:", epoch)
        sampler.set_epoch(epoch)
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(rank), labels.to(rank)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 10 == 0 and rank == 0:
                print(f'Rank {rank}, Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}')
                print_memory_usage(rank)  # Print memory usage during training
    
    dist.destroy_process_group()

# Main function
def main():
    print("Checking CUDA availability...")
    cuda_available = torch.cuda.is_available()
    print(f'CUDA Available: {cuda_available}')
    print(f'nccl version: {torch.cuda.nccl.version()}')
    
    if cuda_available:
        num_devices = torch.cuda.device_count()
        print(f'Number of GPUs available: {num_devices}')
        for i in range(num_devices):
            print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
    else:
        print("CUDA is not available. Running on CPU.")
    
    world_size = torch.cuda.device_count()
    print("world_size is", world_size)
    if world_size > 0:
        train(0, 1)
        print("Trained model for rank 0")
        mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)
    else:
        print("No CUDA devices found, exiting.")

if __name__ == "__main__":
    main()
