"""Educational implementation of one Byte Pair Encoding merge step."""


def merge_most_frequent(ids: list[int], new_id: int) -> tuple[tuple[int, int], list[int]]:
    """Merge every non-overlapping occurrence of the most frequent adjacent pair."""
    if len(ids) < 2:
        raise ValueError("At least two token IDs are required.")

    counts: dict[tuple[int, int], int] = {}
    for left, right in zip(ids, ids[1:]):
        pair = (left, right)
        counts[pair] = counts.get(pair, 0) + 1

    # In a tie, max() selects the first pair encountered.
    best_pair = max(counts, key=counts.get)

    merged: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1

    return best_pair, merged


if __name__ == "__main__":
    tokens = [1, 2, 1, 2, 1, 3]
    pair, result = merge_most_frequent(tokens, new_id=10)
    print("Input:", tokens)
    print("Most frequent pair:", pair)
    print("After merge:", result)
