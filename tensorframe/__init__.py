"""
TensorFrame
===========
Arrow-backed DataFrames with native tensor column support.

Quick start
-----------
>>> import tensorframe as tf
>>> import numpy as np

# Create a DataFrame with a 1024-D embedding column
>>> embeddings = np.random.randn(1000, 1024).astype("float32")
>>> df = tf.DataFrame({"id": range(1000), "embed": tf.TensorArray(embeddings)})

# Use the .tensor accessor
>>> df["embed"].tensor.l2_normalize()
>>> df["embed"].tensor.dot(query_vector)

# Read from Parquet (tensor columns auto-detected)
>>> df = tf.read_parquet("embeddings.parquet")

# Convert to PyTorch DataLoader for training
>>> loader = tf.to_pytorch_dataloader(
...     df, features=["embed"], targets="label", batch_size=64
... )
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "TensorFrame Contributors"
__license__ = "Apache-2.0"

# ------------------------------------------------------------------ #
# Core types — always available                                        #
# ------------------------------------------------------------------ #
from tensorframe.core.dtype import TensorDtype
from tensorframe.core.extension_array import TensorArray
from tensorframe.core.extension_type import ArrowTensorType

# ------------------------------------------------------------------ #
# I/O                                                                  #
# ------------------------------------------------------------------ #
from tensorframe.io.parquet import read_parquet, write_parquet, read_nifti_batch

# ------------------------------------------------------------------ #
# Operations                                                           #
# ------------------------------------------------------------------ #
from tensorframe.ops.math_ops import (
    l2_normalize,
    l1_normalize,
    mean_pool,
    max_pool,
    dot_product,
    pairwise_cosine,
    concatenate_tensors,
    topk_indices,
)

# ------------------------------------------------------------------ #
# DataLoader bridge (lazy import to avoid hard torch dependency)       #
# ------------------------------------------------------------------ #
from tensorframe.dataloader.pytorch_bridge import (
    TensorFrameDataset,
    to_pytorch_dataloader,
    ChunkedDataLoader,
)

# ------------------------------------------------------------------ #
# Memory utilities                                                     #
# ------------------------------------------------------------------ #
from tensorframe.utils.memory import (
    tensor_array_nbytes,
    dataframe_nbytes,
    iter_chunks,
    auto_chunk_size,
    process_in_chunks,
    memory_guard,
    estimate_gpu_batch_size,
)

# ------------------------------------------------------------------ #
# Accessor registration (side-effect: registers .tensor on pd.Series) #
# ------------------------------------------------------------------ #
import tensorframe.accessor  # noqa: F401  registers .tensor accessor

# ------------------------------------------------------------------ #
# Convenience: expose pandas DataFrame as tf.DataFrame                 #
# ------------------------------------------------------------------ #
import pandas as pd

DataFrame = pd.DataFrame
Series = pd.Series

# ------------------------------------------------------------------ #
# Sub-modules                                                          #
# ------------------------------------------------------------------ #
from tensorframe import ops, utils

__all__ = [
    # Core
    "TensorDtype",
    "TensorArray",
    "ArrowTensorType",
    # I/O
    "read_parquet",
    "write_parquet",
    "read_nifti_batch",
    # Ops
    "ops",
    "l2_normalize",
    "l1_normalize",
    "mean_pool",
    "max_pool",
    "dot_product",
    "pairwise_cosine",
    "concatenate_tensors",
    "topk_indices",
    # DataLoader
    "TensorFrameDataset",
    "to_pytorch_dataloader",
    "ChunkedDataLoader",
    # Memory utils
    "utils",
    "tensor_array_nbytes",
    "dataframe_nbytes",
    "iter_chunks",
    "auto_chunk_size",
    "process_in_chunks",
    "memory_guard",
    "estimate_gpu_batch_size",
    # Convenience re-exports
    "DataFrame",
    "Series",
    # Meta
    "__version__",
]
