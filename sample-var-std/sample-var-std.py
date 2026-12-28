import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    sample_var=np.array(x).var(ddof=1)
    return {"variance": sample_var, "standard_deviation": np.sqrt(sample_var)}
    #print(np.sqrt(sample_var))