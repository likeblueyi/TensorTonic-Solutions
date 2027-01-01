import numpy as np

def rnn_step_forward(x_t: list, h_prev: list, Wx: list, Wh: list, b: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (H,).
    """
    # Write code here
    hidden_state=np.array(h_prev)
    x_input=np.array(x_t)
    hidden_linear_matrix=np.array(Wh)
    input_linear_matrix=np.array(Wx)
    input_proj=np.dot(x_input,input_linear_matrix)
    hidden_proj=np.dot(hidden_state,hidden_linear_matrix)
    pre_activate=input_proj+hidden_proj+np.array(b)
    exp_item_pos=np.exp(pre_activate)
    exp_item_neg=np.exp(-pre_activate)
    return (exp_item_pos-exp_item_neg)/(exp_item_pos+exp_item_neg)