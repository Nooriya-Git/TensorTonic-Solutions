import numpy as np

def sigmoid(a):
    e = np.exp(-np.abs(a))
    return np.where(a>=0, 1 / (1 + e), e / (1 + e))
    
def gru_cell_forward(x: list, h_prev: list, params: dict) -> np.ndarray:
    """
    Returns the updated hidden state as a NumPy array matching the shape of h_prev.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    h_prev = np.asarray(h_prev, dtype=float)
    original_shape = h_prev.shape

    if x.ndim == 1:
        x = x.reshape(1, -1)
    Wz = np.asarray(params["Wz"], dtype=float)
    Uz = np.asarray(params["Uz"], dtype=float)
    bz = np.asarray(params["bz"], dtype=float)
    Wr = np.asarray(params["Wr"], dtype=float)
    Ur = np.asarray(params["Ur"], dtype=float)
    br = np.asarray(params["br"], dtype=float)
    Wh = np.asarray(params["Wh"], dtype=float)
    Uh = np.asarray(params["Uh"], dtype=float)
    bh = np.asarray(params["bh"], dtype=float)

    zt = sigmoid(x @ Wz + h_prev @ Uz + bz)
    rt = sigmoid(x @ Wr + h_prev @ Ur + br)
    h_tilda = np.tanh(x @ Wh + (rt * h_prev) @ Uh + bh)
    h = (1 - zt) * h_prev + zt * h_tilda
    return h.reshape(original_shape)    
    