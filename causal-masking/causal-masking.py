import numpy as np

def apply_causal_mask(scores: np.ndarray, mask_value: float = -1e9) -> np.ndarray:
    """
    Returns a causally masked NumPy array matching the shape of scores.
    """
    # Write code here
    T = scores.shape[-1]
    mask = np.triu(np.ones((T,T), dtype=bool), k=1)
    scores = scores.astype(float)

    masked_scores = np.where(mask, mask_value, scores)
    return masked_scores