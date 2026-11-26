import numpy as np

def build_rag_prompt(question, q_emb, chunks, chunk_embs, k, min_score, max_chars):
    """Return (prompt string, list of included chunk indices in citation order)."""
    q_emb = np.array(q_emb)
    chunk_embs = np.array(chunk_embs)
    scores=[]
    def cosine_similarity(a, b):
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return np.dot(a, b) / denom
    for emb in chunk_embs:
        scores.append(cosine_similarity(emb, q_emb))
    scores=np.array(scores)
    sorted_indices = sorted(range(len(scores)), key=lambda i: (-scores[i], i)) 
    used = []
    selected_chunks = []
    seen = set()
    total_chars = 0
    for idx in sorted_indices:
        if scores[idx] < min_score:
            break

        text = chunks[idx].strip()
        if text in seen:
            continue
        if total_chars + len(text) > max_chars:
            continue
        used.append(idx)
        selected_chunks.append(text)
        seen.add(text)
        total_chars += len(text)

        if len(used) == k:
            break
    if selected_chunks:
        context = "\n".join(
        f"[{i+1}] {chunk}"
        for i, chunk in enumerate(selected_chunks)
    )
    else:
        context = "(no relevant context)"

    prompt = (
    "Answer the question using only the context below. Cite passages like [1].\n\n"
    f"Context:\n{context}\n\n"
    f"Question: {question}"
)
    return prompt, used
   
