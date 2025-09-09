import torch
import torch.nn as nn

class QuantityOfInterest(nn.Module):
    def __init__(self, sample_points, n_dofs):
        """
        Parameters:
        sample_points : list
            Points where to evaluate (e.g., [0.25, 0.5, 0.75])
        n_dofs : int
            Number of degrees of freedom (e.g., 101 for 100 elements)
        """
        super().__init__()
        self.sample_points = sample_points
        # Create uniform grid 
        self.x_grid = torch.linspace(0, 1, n_dofs)
        self.indices = self._compute_indices()
    
    # computes distance from every grid point, finds closest and extracts python integer 
    def _compute_indices(self):
        indices = []
        for xi in self.sample_points:
            idx = (torch.abs(self.x_grid - xi)).argmin().item()
            indices.append(idx)
        return indices
    
    def forward(self, u_tensor):
        """
        Extract values at sample points from tensor.
        
        Parameters:
    
        u_tensor : torch.Tensor
            Solution tensor of shape [n_dofs] or [batch, n_dofs]
            
        Returns:
        
        qoi : torch.Tensor
            Values at sample points
        """
        return u_tensor[..., self.indices]