import torch
import torch.nn as nn
from firedrake import *
import firedrake.ml.pytorch as fd_ml
import firedrake.adjoint as fda

class DiffusionSolver1D(nn.Module):
    """
    Firedrake solver for 1D diffusion equation wrapped as PyTorch module.
    -div(exp(alpha) * grad(u)) = f
    """
    
    def __init__(self, n_elements=100, L=1.0, f=1.0, g=1.0):
        super().__init__()
        
        # Create mesh and function space
        self.mesh = IntervalMesh(n_elements, L)
        self.V = FunctionSpace(self.mesh, "CG", 1)
        self.f = Constant(f)
        self.g = Constant(g)
        
    def forward(self, alpha_tensor):
        """
        Forward pass: solve PDE for given alpha.
        
        Parameters:
        
        alpha_tensor : torch.Tensor
            The coefficient field [n_dofs]
            
        Returns:
        
        u_tensor : torch.Tensor
            The solution field [n_dofs]
        """
        # Convert to Firedrake function
        alpha = Function(self.V) # creates emopty firedrake function, fills with values from pytorch tensor. 
        alpha.dat.data[:] = alpha_tensor.detach().cpu().numpy() # converts to numpy array 
        
        # Start annotation for autodiff
        fda.continue_annotation()
        
        # Define and solve PDE
        u = TrialFunction(self.V)
        v = TestFunction(self.V)
        
        a = inner(exp(alpha) * grad(u), grad(v)) * dx
        L = self.f * v * dx + self.g * v * ds(2)
        
        bc = DirichletBC(self.V, 0, 1)
        
        u_sol = Function(self.V)
        solve(a == L, u_sol, bcs=[bc])
        
        # Stop annotation
        fda.stop_annotating()
        
        # Create PyTorch operator
        G = fd_ml.fem_operator(
            fda.ReducedFunctional(u_sol, fda.Control(alpha))
        )
        
        # Apply operator to get differentiable output
        u_tensor = G(alpha_tensor.unsqueeze(0)).squeeze(0)
        
        return u_tensor