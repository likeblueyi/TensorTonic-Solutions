def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    # Write code here
    TP_value,FP_value,FN_value=0,0,0
    for i,va in enumerate(y_true):
        if va!= y_pred[i]:
            FP_value,FN_value=FP_value+1,FN_value+1
        else:
            TP_value+=1
    return 2*TP_value/(2*TP_value+FN_value+FP_value)