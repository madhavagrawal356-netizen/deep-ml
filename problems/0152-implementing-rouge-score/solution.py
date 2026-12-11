# Implement your function below.

def rouge_1_score(reference: str, candidate: str) -> dict:
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    ref_counts = {}
    for w in ref_tokens:
        ref_counts[w] = ref_counts.get(w, 0) + 1
        
    cand_counts = {}
    for w in cand_tokens:
        cand_counts[w] = cand_counts.get(w, 0) + 1
        
    overlap = sum(min(ref_counts[w], cand_counts[w]) for w in ref_counts if w in cand_counts)
    
    precision = overlap / len(cand_tokens) if cand_tokens else 0.0
    recall = overlap / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }
    
    