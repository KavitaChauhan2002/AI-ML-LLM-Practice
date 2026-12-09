# Causal Self-Attention (PyTorch)

## Problem

Implement scaled causal self-attention for tensors with shape `(..., T, d)`.
Each position may attend to itself and earlier positions, but never to future
positions. The implementation supports any number of leading dimensions, such
as batch and attention-head dimensions.

## Formula

```text
scores  = Q K^T / sqrt(d)
weights = softmax(causal_mask(scores), dim=-1)
output  = weights V
```

The causal mask replaces scores for future positions (`j > i`) with
negative infinity. Softmax therefore assigns those positions exactly zero
attention weight.

## Implementation

See [solution.py](solution.py).

## Run

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
python Python/Causal-Self-Attention/solution.py
```

## Example

For a sequence length of 3, the allowed-attention pattern is:

```text
1 0 0
1 1 0
1 1 1
```

Each row of the attention-weight matrix sums to 1, and all future-position
weights are exactly 0.

## Complexity

For sequence length `T` and vector dimension `d`:

- Time: O(T²d) per batch/head.
- Attention-score and weight memory: O(T²) per batch/head.
