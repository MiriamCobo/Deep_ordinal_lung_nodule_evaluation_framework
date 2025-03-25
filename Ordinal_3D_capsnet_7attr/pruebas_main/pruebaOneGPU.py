import torch
import os
import psutil

def monitor_system():
    """Monitor GPU memory, RAM usage, and CPU usage."""
    print("\n  **System Monitoring**  ")

    # Check RAM usage
    ram = psutil.virtual_memory()
    print(f"RAM Total: {ram.total / 1024**3:.2f} GB")
    print(f"RAM Used: {ram.used / 1024**3:.2f} GB")
    print(f"RAM Available: {ram.available / 1024**3:.2f} GB")
    print(f"RAM Usage: {ram.percent}%")

    # Check CPU usage
    print(f"CPU Usage: {psutil.cpu_percent()}%")

    # Check GPU information if CUDA is available
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"\n Number of GPUs: {num_gpus}")

        for i in range(num_gpus):
            total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**2  # Convert to MB
            allocated_memory = torch.cuda.memory_allocated(i) / 1024**2  # MB
            reserved_memory = torch.cuda.memory_reserved(i) / 1024**2  # MB
            available_memory = total_memory - allocated_memory  # MB

            print(f"\n🔹 GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"   🔸 Total Memory: {total_memory:.2f} MB")
            print(f"   🔸 Memory Allocated: {allocated_memory:.2f} MB")
            print(f"   🔸 Memory Reserved: {reserved_memory:.2f} MB")
            print(f"   🔸 Memory Free: {available_memory:.2f} MB")
    else:
        print("No GPU available!")

# Set GPU device
torch.cuda.set_device(0)

# Check if CUDA is available
cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

# Get the number of GPUs
num_gpus = torch.cuda.device_count()
print(f"Number of GPUs: {num_gpus}")



# Print GPU details
if cuda_available:
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"Memory Cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")

# Create a small tensor and move it to GPU
device = torch.device("cuda:0" if cuda_available else "cpu")
tensor = torch.rand((2, 2)).to(device)

print(f"Tensor on {device}:")
print(tensor)

# Perform a simple matrix multiplication on GPU
result = torch.matmul(tensor, tensor)
print("Matrix Multiplication Result:")
print(result)
monitor_system()

# Print final memory usage
if cuda_available:
    print(f"Final Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"Final Memory Cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
