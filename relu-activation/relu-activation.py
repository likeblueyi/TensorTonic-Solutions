import numpy as np

def relu(x):
    """
    Implement ReLU activation function.
    """
    def ap_func(arr):
        if isinstance(arr,list):
            return [ap_func(arr[i]) for i in range(len(arr))]
        else:
            if arr>=0:
                return arr
            return 0.0
    return np.array(ap_func(x))
