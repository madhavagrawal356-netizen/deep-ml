import numpy as np

def soft_voting_classifier(probabilities: np.ndarray, weights: list = None) -> list:
    """
    Implement soft voting for ensemble classification.
    
    Args:
        probabilities: 3D array of shape (n_classifiers, n_samples, n_classes)
        weights: Optional list of weights for each classifier
    
    Returns:
        List of predicted class labels for each sample
    """
    probabilities=np.array(probabilities)

    if weights:
        weights=np.array(weights, dtype=float)
        summ = sum(weights)
        weights/=summ 
    else:
        l = len(probabilities)
        w = float(1/l)
        weights = np.full(l,w)
    result=[]
    for i in range(len(probabilities[0])):
        res = np.zeros(len(probabilities[0][0]),dtype=float)
        best=0
        for j in range(len(probabilities)):
            res+=weights[j]*probabilities[j][i] 
        best = np.argmax(res)
        result.append(int(best))
    return result
