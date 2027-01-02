import torch
import torch.nn.functional as F


def recall_at_k(similarity: torch.Tensor, targets: list[int], k: int) -> float:
    """
    Returns the fraction of pictures whose correct caption is among the top k.
    """
    batch_size=len(targets)
    rank_simi=(similarity.unsqueeze(2) > similarity.unsqueeze(1)).sum(dim=1).long()
    inx=torch.tensor(targets).long().unsqueeze(1)
    #print(rank_simi.size(),inx.size())
    #print(rank_simi)
    k_get=torch.gather(
        rank_simi,
        dim=1,
        index=inx
    )
    #print(k_get)
    bool_ans=k_get<torch.tensor([k for _ in range(batch_size)]).unsqueeze(1)
    bool_ans_sum=bool_ans.float().squeeze(-1).sum().item()
    return bool_ans_sum/batch_size
    
    
