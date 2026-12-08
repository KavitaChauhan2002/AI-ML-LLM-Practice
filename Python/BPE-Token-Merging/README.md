# Byte Pair Encoding (BPE): One Merge Step

## Problem
Given token IDs, find the most frequent adjacent pair and replace each non-overlapping occurrence with a new token ID.

## Concept
Byte Pair Encoding is a subword tokenization method. It repeatedly merges frequent neighboring units to build larger subword tokens.

## Example
Input: [1, 2, 1, 2, 1, 3]

Adjacent pair counts:
- (1, 2): 3 occurrences
- (2, 1): 2 occurrences
- (1, 3): 1 occurrence

The most frequent pair is (1, 2). Replacing its non-overlapping occurrences from left to right gives:

~~~text
[1, 2, 1, 2, 1, 3]
[10, 10, 1, 3]
~~~

## Run
~~~bash
python solution.py
~~~

## Complexity
For n token IDs, counting pairs and creating the merged sequence each take O(n) expected time. Auxiliary space is O(n).

Pair frequencies count overlapping adjacent windows, while replacement is left-to-right and non-overlapping. If frequencies tie, the first pair encountered wins.
