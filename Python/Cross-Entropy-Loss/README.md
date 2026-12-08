# Cross-Entropy Loss

## Problem
Given unnormalized model scores (logits) and the correct class index at each position, calculate categorical cross-entropy. Sequence models commonly produce logits shaped (batch, sequence_length, vocabulary_size); padded target positions may be ignored.

## Formula
For the correct class y:

~~~text
CrossEntropy = -log( exp(logit[y]) / sum_j exp(logit[j]) )
~~~

This is the negative log-probability assigned to the correct class.

## Key details
1. **Logits, not probabilities:** softmax is applied internally.
2. **Numerical stability:** subtract the maximum logit before exponentiation.
3. **Padding mask:** targets equal to ignore_index (default -1) do not contribute.
4. **Reduction:** mean averages valid positions; sum adds valid losses; none returns each position's loss and zero for ignored positions.

## Run from repository root
~~~bash
python -m pip install -r requirements.txt
python Python/Cross-Entropy-Loss/solution.py
~~~

## Shapes
- logits: (B, T, V)
- targets: (B, T)
- V: vocabulary size

The final logits axis is the class axis. For N positions and V classes, time complexity is O(N × V), with O(N × V) intermediate space.

This educational NumPy implementation demonstrates the calculation; production training usually uses a framework's fused cross-entropy operation.
