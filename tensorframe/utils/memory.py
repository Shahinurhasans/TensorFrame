"""
Memory management utilities for TensorFrame.

Covers:
* VRAM / RAM budget estimation and enforcement.
* Chunked processing helpers for out-of-core workloads.
* Arrow buffer size reporting.
"""

from __future__ import annotations

import math
import os
import warnings
from contextlib import contextmanager
from typing import Callable, Generator, Iterator, Optional, TypeVar, Union

import numpy as np
import pandas as pd

from tensorframe.core.extension_array import TensorArray

T = TypeVar("T")


# ------------------------------------------------------------------ #
# Buffer size helpers                                                  #
# ------------------------------------------------------------------ #

def tensor_array_nbytes(arr: TensorArray) -> int:
    """Return the number of bytes occupied by the Arrow buffer of *arr*."""
    child = arr.to_pyarrow().flatten()
    total = 0
    for buf in child.buffers():
        if buf is not None:
            total += buf.size
    return total


def dataframe_nbytes(df: pd.DataFrame) -> int:
    """
    Estimate memory usage of *df* including TensorArray columns.

    Returns bytes.
    """
    total = 0
    for col in df.columns:
        arr = df[col].array
        if isinstance(arr, TensorArray):
            total += tensor_array_nbytes(arr)
        else:
            total += df[col].memory_usage(deep=True)
    return total


def available_ram_bytes() -> int:
    """Best-effort estimate of available system RAM in bytes."""
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        pass
    # Fallback: read /proc/meminfo on Linux
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0  # unknown


def available_vram_bytes(device_index: int = 0) -> int:
    """Best-effort estimate of free VRAM on a CUDA device (bytes)."""
    try:
        import torch
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info(device_index)
            return free
    except (ImportError, RuntimeError):
        pass
    return 0


# ------------------------------------------------------------------ #
# Chunked processing                                                   #
# ------------------------------------------------------------------ #

def iter_chunks(
    df: pd.DataFrame,
    chunk_size: int,
) -> Iterator[pd.DataFrame]:
    """
    Yield non-overlapping row slices of *df* of at most *chunk_size* rows.

    Arrow-backed TensorArray columns remain zero-copy slices within each chunk.
    """
    n = len(df)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        yield df.iloc[start:end]


def auto_chunk_size(
    df: pd.DataFrame,
    target_bytes: Optional[int] = None,
    safety_factor: float = 0.8,
) -> int:
    """
    Compute a chunk size so each chunk fits within *target_bytes* of RAM.

    Parameters
    ----------
    df : pd.DataFrame
    target_bytes : int, optional
        Budget per chunk.  Defaults to 80% of available RAM.
    safety_factor : float, default 0.8
        Fraction of *target_bytes* to actually use (headroom for copies).
    """
    if target_bytes is None:
        avail = available_ram_bytes()
        target_bytes = int(avail * safety_factor) if avail > 0 else 512 * 1024 * 1024

    n = len(df)
    if n == 0:
        return 1

    bytes_per_row = dataframe_nbytes(df) / n
    if bytes_per_row == 0:
        return n

    chunk = int(target_bytes / bytes_per_row)
    return max(1, min(chunk, n))


def process_in_chunks(
    df: pd.DataFrame,
    fn: Callable[[pd.DataFrame], pd.DataFrame],
    chunk_size: Optional[int] = None,
    concat: bool = True,
) -> Union[pd.DataFrame, list]:
    """
    Apply *fn* to *df* in chunks and optionally concatenate the results.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    fn : callable(pd.DataFrame) -> pd.DataFrame
        Function to apply to each chunk.
    chunk_size : int, optional
        Rows per chunk.  Auto-computed from available RAM if omitted.
    concat : bool, default True
        If True, concatenate chunk results into one DataFrame.
        If False, return a list of results.
    """
    if chunk_size is None:
        chunk_size = auto_chunk_size(df)

    results = [fn(chunk) for chunk in iter_chunks(df, chunk_size)]

    if not results:
        return df.iloc[0:0].copy()

    if concat:
        return pd.concat(results, ignore_index=True)
    return results


# ------------------------------------------------------------------ #
# Context manager: memory guard                                        #
# ------------------------------------------------------------------ #

@contextmanager
def memory_guard(
    max_bytes: Optional[int] = None,
    warn: bool = True,
) -> Generator[None, None, None]:
    """
    Context manager that warns (or raises) if the block allocates more than
    *max_bytes* of additional system RAM.

    Requires ``psutil`` for accurate measurement; degrades to a no-op if
    psutil is not installed.

    Example
    -------
    >>> with tf.memory_guard(max_bytes=2 * 1024**3):   # 2 GB
    ...     large_result = tf.ops.pairwise_cosine(df["embeddings"])
    """
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        before = proc.memory_info().rss
        yield
        after = proc.memory_info().rss
        delta = after - before
        if max_bytes is not None and delta > max_bytes:
            msg = (
                f"memory_guard: block allocated {delta / 1024**2:.1f} MB "
                f"(limit was {max_bytes / 1024**2:.1f} MB)"
            )
            if warn:
                warnings.warn(msg, ResourceWarning, stacklevel=2)
            else:
                raise MemoryError(msg)
    except ImportError:
        yield  # psutil not available — silently pass through


# ------------------------------------------------------------------ #
# GPU memory management                                               #
# ------------------------------------------------------------------ #

def estimate_gpu_batch_size(
    tensor_shape: tuple,
    dtype: np.dtype = np.dtype("float32"),
    device_index: int = 0,
    safety_factor: float = 0.7,
) -> int:
    """
    Estimate the maximum batch size that fits in GPU VRAM.

    Parameters
    ----------
    tensor_shape : tuple
        Shape of a single sample (without batch axis).
    dtype : np.dtype
    device_index : int, default 0
    safety_factor : float, default 0.7

    Returns
    -------
    int
        Estimated maximum batch size (at least 1).
    """
    free_vram = available_vram_bytes(device_index)
    if free_vram == 0:
        return 32  # conservative default when VRAM info unavailable

    bytes_per_sample = int(np.prod(tensor_shape)) * dtype.itemsize
    budget = int(free_vram * safety_factor)
    batch = budget // bytes_per_sample
    return max(1, batch)
