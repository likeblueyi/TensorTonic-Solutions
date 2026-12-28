import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    def two_norm_length(vec):
        sq_sum=sum([i**2 for i in vec])
        
        return sq_sum**0.5

    def dot_product(vec1,vec2):
        ans=0
        for  i,va1 in enumerate(vec1):
            ans+=vec2[i]*va1
        return ans
    if two_norm_length(a)==0 or two_norm_length(b)==0:
        return 0
    return dot_product(a,b)/(two_norm_length(a)*two_norm_length(b))