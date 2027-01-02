import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np


def clip_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns the symmetric contrastive loss as a 0-dimensional tensor.
    """
    N=logits.size(0)
    true_label=torch.tensor(np.array([i for i in range(N)]))
    criterion = nn.CrossEntropyLoss()
    CLIP_L=(criterion(logits,true_label)+criterion(logits.T,true_label))/2
    return CLIP_L
    
