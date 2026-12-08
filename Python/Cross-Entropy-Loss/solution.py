"""Numerically stable categorical cross-entropy for batched sequence logits."""

import numpy as np


def cross_entropy_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -1,
    reduction: str = "mean",
) -> float | np.ndarray:
    """Compute cross-entropy from logits shaped (..., classes).

    targets must have shape logits.shape[:-1] and contain integer class IDs.
    Ignored targets contribute zero to 'none' and are excluded from mean/sum.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)

    if logits.ndim < 2:
        raise ValueError("logits must have at least 2 dimensions.")
    if targets.shape != logits.shape[:-1]:
        raise ValueError("targets shape must equal logits.shape[:-1].")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("targets must contain integer class indices.")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'.")

    classes = logits.shape[-1]
    valid = targets != ignore_index
    invalid = valid & ((targets < 0) | (targets >= classes))
    if np.any(invalid):
        raise ValueError("Target class index is outside the valid class range.")

    # Stable log-softmax: subtract the maximum logit before exponentiation.
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    logsumexp = np.log(np.sum(np.exp(shifted), axis=-1))
    log_probs = shifted - logsumexp[..., np.newaxis]

    safe_targets = np.where(valid, targets, 0)
    selected = np.take_along_axis(
        log_probs, safe_targets[..., np.newaxis], axis=-1
    ).squeeze(axis=-1)
    losses = np.where(valid, -selected, 0.0)

    if reduction == "none":
        return losses
    if reduction == "sum":
        return float(np.sum(losses))

    count = int(np.sum(valid))
    if count == 0:
        raise ValueError("Cannot compute mean loss: all targets are ignored.")
    return float(np.sum(losses) / count)


if __name__ == "__main__":
    logits = np.array([[2.0, 1.0, 0.1], [0.5, 1.5, 2.5]])
    targets = np.array([0, -1])  # -1 represents an ignored/padding position
    print("Mean cross-entropy:", cross_entropy_loss(logits, targets))
    print("Per-position loss:", cross_entropy_loss(logits, targets, reduction="none"))
