import torch
from torch.utils.data import Dataset
import numpy as np
from firedrake import *

class AlphaFieldDataset1D(Dataset):
    """
    Dataset class to generate multiple alpha fields in Firedrake.
    """
    def __init__(self, n_samples=100, n_elements=100, L=1.0, n_fibres=5, 
                 sigma=0.02, alpha_0=0.1, alpha_1=1.0):
        """
        Parameters:
        
        n_samples : int
            Number of samples to generate
        n_elements : int
            Number of mesh elements (L in PyTorch version)
        L : float
            Domain length [0, L]
        n_fibres : int
            Number of fibres
        sigma : float
            Half-width of each fibre
        alpha_0 : float
            Background alpha value 
        alpha_1 : float
            Fibre alpha value
        """
        self.n_samples = n_samples
        self.n_elements = n_elements
        self.L = L
        self.n_fibres = n_fibres
        self.sigma = sigma
        self.alpha_0 = alpha_0
        self.alpha_1 = alpha_1
        
        # Create mesh and function space
        self.mesh = IntervalMesh(n_elements, L) # 1D mesh from 0 to L
        self.V = FunctionSpace(self.mesh, "CG", 1) # linear continuous elements
        self.x, = SpatialCoordinate(self.mesh)
        
        # Pre-generate all samples and stores them 
        self.samples = [self._generate_sample() for _ in range(n_samples)]
    
    def _generate_sample(self):
        """
        Generate a single alpha field with non-overlapping fibres.
        """
        # Generate non-overlapping fibre centers
        while True:
            centres = np.sort(np.random.uniform(0, self.L, self.n_fibres))
            # Check boundaries
            if centres[0] < self.sigma or centres[-1] > self.L - self.sigma:
                continue
            # Check for overlaps
            if np.all(np.diff(centres) >= 2 * self.sigma):
                break
        
        # Create empty Firedrake function to fill with values
        alpha = Function(self.V)
        
        # Build fibre condition
        start = centres[0] - self.sigma
        end = centres[0] + self.sigma
        fibre_condition = And(self.x >= start, self.x <= end) # start with fibre one
        
        # Add remaining fibres
        for c in centres[1:]:
            start = c - self.sigma
            end = c + self.sigma
            fibre_condition = Or(fibre_condition, 
                               And(self.x >= start, self.x <= end))
        
        # set alpha values, if x satisfies fibre condition use alpah 1 otherwise 0
        alpha.interpolate(conditional(fibre_condition, self.alpha_1, self.alpha_0))
        
        # Convert to tensor for PyTorch 
        alpha_tensor = torch.tensor(alpha.dat.data, dtype=torch.float32)
        
        # Store fibre regions for reference
        fibre_regions = [(c - self.sigma, c + self.sigma) for c in centres]
        
        return alpha, alpha_tensor, fibre_regions
    
    def __getitem__(self, idx):
        """
        Returns:
        --------
        alpha_fd : firedrake.Function
            The alpha field as a Firedrake function 
        alpha_tensor : torch.Tensor
            The alpha field as a PyTorch tensor
        fibre_regions : list
            List of (start, end) tuples for fiber locations
        """
        return self.samples[idx]
    
    def __len__(self):
        return self.n_samples
    

