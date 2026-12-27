def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    import torch
    X_tensor=torch.tensor(X)#shape: batch_size,input_size
    W_tensor=torch.tensor(W)#shape:input_size,output_size
    b_tensor=torch.tensor(b)#shape: output_size
    out_put_tensor=X_tensor@W_tensor+b_tensor.unsqueeze(0).repeat(X_tensor.shape[0], 1)
    return out_put_tensor.detach().cpu().tolist()
    