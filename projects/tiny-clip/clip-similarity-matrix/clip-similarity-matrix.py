import torch
import torch.nn.functional as F


def similarity_matrix(image_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Returns the (N, M) matrix of cosine similarities divided by the temperature.
    """
    image_emb_norm=F.normalize(image_emb,p=2,dim=1)
    text_emb_norm=F.normalize(text_emb,p=2,dim=1)
    score=(1/temperature)*(image_emb_norm @ text_emb_norm.T)
    return score