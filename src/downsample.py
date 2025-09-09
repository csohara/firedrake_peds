import torch
import torch.nn as nn
import torch.nn.functional as F

class DownsampleAlpha(nn.Module):
    """
    Simple downsampler for 1D alpha fields.
    """
    def __init__(self, factor=2):
        super().__init__()
        self.factor = factor
    
    def forward(self, alpha_tensor):
        """
        Downsample a 1D alpha field using average pooling.
        
        Parameters:
        
        alpha_tensor : torch.Tensor
            Input tensor of shape [n_dofs]
            
        Returns:
        
        alpha_down : torch.Tensor
            Downsampled tensor of shape [n_dofs//factor + 1]
        """
        # Add channel dimension for pooling: [L] -> [1, 1, L]
        alpha = alpha_tensor.unsqueeze(0).unsqueeze(0)
        
        # Apply average pooling, kernel for average groups and stride for moving position each time 
        alpha_down = F.avg_pool1d(alpha, kernel_size=self.factor, stride=self.factor)
        
        # Remove extra dimensions: [1, 1, L_down] -> [L_down]
        alpha_down = alpha_down.squeeze(0).squeeze(0)
        
        return alpha_down