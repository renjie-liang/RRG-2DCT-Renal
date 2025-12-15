import random
import numpy as np
import torch
import os

def set_seed(seed=42):
    """Set all random seeds for reproducibility.
    
    Args:
        seed (int): Random seed (default: 42)
    """
    # Python built-in random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    
    # CUDA (if available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
        torch.backends.cudnn.deterministic = True  # Deterministic CuDNN algorithms
        torch.backends.cudnn.benchmark = False     # Disable CuDNN benchmarking
    
    # For DataLoader workers (if used)
    os.environ['PYTHONHASHSEED'] = str(seed)  # For Python hash seed
    
    print(f"All random seeds set to {seed} (CUDA deterministic: {torch.cuda.is_available()})")


# Example usage