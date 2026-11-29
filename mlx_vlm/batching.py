# Copyright © 2026 Neywa Labs Inc.

"""Length grouping and array padding for batched inputs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np


def batch_indices(
    lengths: Sequence[int],
    token_budget: int,
    *,
    max_batch_size: int | None = None,
    prefix_length: int = 0,
    pad_to_multiple: int = 1,
) -> Iterator[list[int]]:
    """Group rows longest first under a padded-token budget and optional row cap.

    No row is padded past twice its length before alignment. A shared prefix
    counts against the budget but not that length ratio. Oversized rows run alone.
    """
    if token_budget < 1 or pad_to_multiple < 1:
        raise ValueError("Token budget and padding multiple must be positive.")
    if max_batch_size is not None and max_batch_size < 1:
        raise ValueError("Batch size must be positive.")
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    limit = len(order) if max_batch_size is None else max_batch_size
    start = 0
    while start < len(order):
        longest, size = lengths[order[start]], 1
        width = ((longest + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
        while (
            start + size < len(order)
            and size < limit
            and (size + 1) * (prefix_length + width) <= token_budget
            and 2 * lengths[order[start + size]] >= longest
        ):
            size += 1
        yield order[start : start + size]
        start += size


def pad_arrays(
    arrays: Sequence[np.ndarray],
    *,
    padding_value: int | float = 0,
    pad_to_multiple: int = 1,
    min_length: int = 1,
    max_length: int | None = None,
) -> np.ndarray:
    """Stack arrays, right-padding only the last axis without truncation.

    Leading dimensions and dtypes must match. A maximum length caps alignment
    padding, never input data. Suitable for token vectors and feature matrices.
    """
    if not arrays:
        raise ValueError("Cannot pad an empty collection.")
    if pad_to_multiple < 1 or min_length < 1:
        raise ValueError("Padding multiple and minimum length must be positive.")
    if max_length is not None and max_length < min_length:
        raise ValueError("max_length must be at least min_length.")
    first = arrays[0]
    if first.ndim < 1:
        raise ValueError("Arrays must have at least one dimension.")
    for array in arrays:
        if array.shape[:-1] != first.shape[:-1] or array.ndim != first.ndim:
            raise ValueError("Arrays must have matching non-time dimensions.")
        if array.dtype != first.dtype:
            raise ValueError("Arrays must have matching dtypes.")
    longest = max(array.shape[-1] for array in arrays)
    if max_length is not None and longest > max_length:
        raise ValueError(
            f"Input length {longest} exceeds max_length={max_length}; truncation is disabled."
        )
    length = max(
        min_length,
        ((longest + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple,
    )
    if max_length is not None:
        length = min(length, max_length)
    result = np.full(
        (len(arrays), *first.shape[:-1], length), padding_value, dtype=first.dtype
    )
    for row, array in enumerate(arrays):
        result[row, ..., : array.shape[-1]] = array
    return result
