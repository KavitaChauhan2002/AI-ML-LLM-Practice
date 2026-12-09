import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Compute scaled causal self-attention.

    Each position attends only to itself and earlier positions.

    Args:
        q, k, v: Tensors with the same shape (..., T, d).

    Returns:
        (output, weights):
            output: float32 tensor with the same shape as q.
            weights: float32 tensor with shape (..., T, T).
    """
    # Work in float32 and preserve the input device.
    q = q.to(dtype=torch.float32)
    k = k.to(dtype=torch.float32)
    v = v.to(dtype=torch.float32)

    seq_len = q.shape[-2]
    head_dim = q.shape[-1]

    # 1. Scaled dot-product attention scores: (..., T, T)
    scores = torch.matmul(q, k.transpose(-2, -1))
    scores = scores / math.sqrt(head_dim)

    # 2. Mask future positions (strictly above the main diagonal).
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device),
        diagonal=1,
    )
    scores = scores.masked_fill(causal_mask, float("-inf"))

    # 3. Normalize each row into attention weights.
    weights = torch.softmax(scores, dim=-1)

    # 4. Combine value vectors using the attention weights.
    output = torch.matmul(weights, v)

    return output.to(torch.float32), weights.to(torch.float32)


if __name__ == "__main__":
    q = torch.tensor([[
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ]])
    k = q.clone()
    v = torch.tensor([[
        [1.0, 0.0],
        [0.0, 1.0],
        [2.0, 2.0],
    ]])

    output, weights = causal_attention(q, k, v)

    print("Output:")
    print(output)
    print("\nAttention weights:")
    print(weights)
