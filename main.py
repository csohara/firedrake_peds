# main
import torch
from dataset_class import AlphaFieldDataset1D
from firedrake_solver import DiffusionSolver1D
from QoI_firedrake import QuantityOfInterest
from downsample import DownsampleAlpha



# Create dataset with 1 sample (high resolution)
dataset = AlphaFieldDataset1D(n_samples=1, n_elements=100)

# Get alpha
alpha_fd, alpha_tensor, fiber_regions = dataset[0]
print(f"Original alpha shape: {alpha_tensor.shape}")  # [101]

# Downsample alpha
downsampler = DownsampleAlpha(factor=2)
alpha_down = downsampler(alpha_tensor)
print(f"Downsampled alpha shape: {alpha_down.shape}")  # [51]

# Create solver for LOW resolution and solve
solver_low = DiffusionSolver1D(n_elements=50)  # 50 elements = 51 DOFs
u_low = solver_low(alpha_down)
print(f"Solution shape: {u_low.shape}")  # [51]

# Extract QoI from low-res solution
qoi = QuantityOfInterest([0.25, 0.5, 0.75], n_dofs=51)
qoi_values = qoi(u_low)

print(f"QoI values: {qoi_values}")