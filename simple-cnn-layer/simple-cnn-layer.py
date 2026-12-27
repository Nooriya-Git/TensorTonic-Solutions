import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    # Write code here
    # Extract input dimensions
    N, C_in, H, width = x.shape

    # Extract filter dimensions
    C_out, _, K_h, K_w = W.shape

    # Calculate output dimensions
    H_out = H - K_h + 1
    W_out = width- K_w + 1

    # Initialize output
    output = np.zeros((N, C_out, H_out, W_out), dtype=float)

    # iterate over batch
    for n in range(N):

        # iterate over output channels(filtes)
        for c in range(C_out):

            # iterate over output height
            for i in range(H_out):

                # iterate over output width
                for j in range(W_out):

                    # extarct patch from input channels
                    patch = x[n, :, i:i+K_h, j:j+K_w]

                    # Element wise multiplication and summation
                    output[n, c, i, j] = np.sum(patch * W[c]) + b[c]
                    
    return output