import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    if seqs == []:
        return np.ndarray((0,0), dtype=int)
    if max_len == None:
        max_len = len(max(seqs, key=len))

    result = np.full((len(seqs), max_len), 0, dtype=int)
    for i, seq in enumerate(seqs):
        len_seq = len(seq)
        if  max_len >= len_seq:
            seq = np.append(seq, (np.full(max_len - len_seq, pad_value)))
        else:
            seq = seq[:max_len]
        result[i, :len(seq)] = seq
    return result
    