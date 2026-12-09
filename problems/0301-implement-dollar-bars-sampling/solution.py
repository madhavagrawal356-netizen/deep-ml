import numpy as np
def dollar_bars(trades: list, dollar_threshold: float) -> list:
    """
    Generate dollar bars from trade data.
    
    Args:
        trades: List of tuples (price, volume) representing individual trades
        dollar_threshold: Dollar amount threshold for creating a new bar
        
    Returns:
        List of dollar bars as tuples (open, high, low, close, volume, dollar_value)
    """
    # Your code here
    current=0
    total=0
    i=0 
    open=0 
    close=0
    highest=0 
    lowest=np.inf
    volume=0 
    result=[]
    while i<len(trades):
        total+=trades[i][0]*trades[i][1]
        if trades[i][0]>highest:
            highest = trades[i][0]
        if trades[i][0]<lowest:
            lowest = trades[i][0]
        volume +=trades[i][1]

        if total>=dollar_threshold:
            close=i 
            result.append((trades[open][0],  highest,lowest,trades[close][0],volume, total))
            open=i+1 
            highest=0
            lowest=np.inf
            volume=0
            total=0 
        i+=1 
    return result

