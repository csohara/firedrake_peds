# main.py
import torch
from dataset_class import AlphaFieldDataset1D
from firedrake_solver import DiffusionSolver1D
from QoI_firedrake import QuantityOfInterest

# Create dataset with 1 sample
dataset = AlphaFieldDataset1D(n_samples=1, n_elements=100)

# Get alpha
alpha_fd, alpha_tensor, fiber_regions = dataset[0]

# Create solver and solve
solver = DiffusionSolver1D(n_elements=100)
u = solver(alpha_tensor)

# Extract QoI
qoi = QuantityOfInterest([0.25, 0.5, 0.75], n_dofs=101)
qoi_values = qoi(u)

print(f"QoI values: {qoi_values}")