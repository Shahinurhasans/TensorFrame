"""
PyTorch DataLoader bridge.

Wraps a TensorFrame DataFrame into a high-throughput ``DataLoader`` that:
* Batches rows without any Python-level loops inside ``__getitem__``.
* Transfers feature tensors and targets from Arrow memory → CPU → GPU in a
  single contiguous transfer (zero-copy from Arrow to PyTorch CPU tensor).
* Handles mixed-type columns (tensor embeddings + scalar tabular features).
* Supports chunked / out-of-core iteration for datasets larger than RAM.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from tensorframe.core.extension_array import TensorArray
from tensorframe.core.dtype import TensorDtype


# ------------------------------------------------------------------ #
# Dataset                                                              #
# ------------------------------------------------------------------ #

class TensorFrameDataset:
    """
    A ``torch.utils.data.Dataset`` backed by a pandas DataFrame that may
    contain ``TensorArray`` columns alongside standard scalar columns.

    Parameters
    ----------
    df : pd.DataFrame
        The source DataFrame.
    features : list of str
        Column names to use as input features (X).
    targets : str or list of str
        Column name(s) to use as labels / targets (y).
    device : str, optional
        If given, tensors are moved to this device in ``__getitem__``.
        Prefer leaving as ``None`` and setting ``pin_memory=True`` on the
        DataLoader + a GPU-side ``device`` on the trainer for maximum
        throughput via the DataLoader worker → CUDA pinned-memory pipeline.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        features: List[str],
        targets: Union[str, List[str]],
        device: Optional[str] = None,
    ) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required.  Install with: pip install torch"
            ) from exc

        self._df = df.reset_index(drop=True)
        self._features = list(features)
        self._targets = [targets] if isinstance(targets, str) else list(targets)
        self._device = device
        self._n = len(df)

        # Pre-compute numpy / torch views of entire columns (zero-copy where
        # possible) so that __getitem__ only does indexing, no per-row Python.
        self._feature_data: List[Tuple[str, np.ndarray]] = []
        for col in self._features:
            series = self._df[col]
            arr = series.array
            if isinstance(arr, TensorArray):
                # Zero-copy: np view of Arrow buffer
                self._feature_data.append((col, arr.to_numpy()))
            else:
                self._feature_data.append((col, series.to_numpy()))

        self._target_data: List[Tuple[str, np.ndarray]] = []
        for col in self._targets:
            series = self._df[col]
            arr = series.array
            if isinstance(arr, TensorArray):
                self._target_data.append((col, arr.to_numpy()))
            else:
                self._target_data.append((col, series.to_numpy()))

    # ---- Dataset protocol ------------------------------------------ #

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        item: Dict[str, Any] = {}

        for col, data in self._feature_data:
            row = data[idx]
            t = torch.from_numpy(np.ascontiguousarray(row))
            if self._device:
                t = t.to(self._device)
            item[col] = t

        if len(self._target_data) == 1:
            col, data = self._target_data[0]
            row = data[idx]
            t = torch.tensor(row) if np.ndim(row) == 0 else torch.from_numpy(
                np.ascontiguousarray(row)
            )
            if self._device:
                t = t.to(self._device)
            item["target"] = t
        else:
            for col, data in self._target_data:
                row = data[idx]
                t = (
                    torch.tensor(row)
                    if np.ndim(row) == 0
                    else torch.from_numpy(np.ascontiguousarray(row))
                )
                if self._device:
                    t = t.to(self._device)
                item[col] = t

        return item

    def get_feature_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Return {column_name: tensor_shape} for feature columns."""
        shapes = {}
        for col, data in self._feature_data:
            shapes[col] = data.shape[1:] if data.ndim > 1 else ()
        return shapes

    def get_target_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Return {column_name: tensor_shape} for target columns."""
        shapes = {}
        for col, data in self._target_data:
            shapes[col] = data.shape[1:] if data.ndim > 1 else ()
        return shapes


# ------------------------------------------------------------------ #
# Public factory function                                             #
# ------------------------------------------------------------------ #

def to_pytorch_dataloader(
    df: pd.DataFrame,
    *,
    features: Union[str, List[str]],
    targets: Union[str, List[str]],
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    device: Optional[str] = None,
    prefetch_factor: Optional[int] = None,
    persistent_workers: bool = False,
) -> "torch.utils.data.DataLoader":
    """
    Wrap a DataFrame into a ``torch.utils.data.DataLoader``.

    Parameters
    ----------
    df : pd.DataFrame
        Source data.  May contain ``TensorArray`` columns alongside standard
        scalar columns (int, float, string-encoded labels, etc.).
    features : str or list of str
        Feature column names.
    targets : str or list of str
        Target / label column name(s).
    batch_size : int, default 32
    shuffle : bool, default True
    num_workers : int, default 0
        Number of worker processes for data loading.
    pin_memory : bool, default False
        Pin CPU tensors for faster GPU transfer.  Recommended when training
        on CUDA.
    drop_last : bool, default False
        Drop the last incomplete batch.
    device : str, optional
        Move tensors to device inside ``__getitem__``.  Usually better to
        leave ``None`` and handle device transfer in the training loop.
    prefetch_factor : int, optional
        Passed to DataLoader when ``num_workers > 0``.
    persistent_workers : bool, default False
        Keep worker processes alive between epochs.

    Returns
    -------
    torch.utils.data.DataLoader

    Example
    -------
    >>> loader = tf.to_pytorch_dataloader(
    ...     df,
    ...     features=["image_embed", "clinical_age"],
    ...     targets="label",
    ...     batch_size=64,
    ...     shuffle=True,
    ...     pin_memory=True,
    ... )
    >>> for batch in loader:
    ...     x = batch["image_embed"]   # torch.Tensor (64, 1024)
    ...     y = batch["target"]        # torch.Tensor (64,)
    """
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required.  Install with: pip install torch"
        ) from exc

    if isinstance(features, str):
        features = [features]

    dataset = TensorFrameDataset(df, features, targets, device=device)

    loader_kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    if prefetch_factor is not None and num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(dataset, **loader_kwargs)


# ------------------------------------------------------------------ #
# Chunked / out-of-core iteration                                     #
# ------------------------------------------------------------------ #

class ChunkedDataLoader:
    """
    Iterate over a very large DataFrame in chunks, yielding one
    ``DataLoader`` per chunk.

    Useful when the full dataset does not fit into memory.  Each chunk is
    loaded from disk on demand (e.g., via ``tf.read_parquet`` with row-group
    filters) and released after iteration.

    Parameters
    ----------
    parquet_path : str
        Path to the Parquet file.
    chunk_size : int, default 10_000
        Number of rows per chunk.
    features / targets / **kwargs
        Forwarded to ``to_pytorch_dataloader``.
    """

    def __init__(
        self,
        parquet_path: str,
        chunk_size: int = 10_000,
        features: Union[str, List[str]] = (),
        targets: Union[str, List[str]] = (),
        **dataloader_kwargs,
    ) -> None:
        import pyarrow.parquet as pq

        self._path = parquet_path
        self._chunk_size = chunk_size
        self._features = features
        self._targets = targets
        self._kwargs = dataloader_kwargs

        pf = pq.ParquetFile(parquet_path)
        self._total_rows = pf.metadata.num_rows
        self._n_chunks = (self._total_rows + chunk_size - 1) // chunk_size

    def __len__(self) -> int:
        return self._n_chunks

    def __iter__(self):
        import pyarrow.parquet as pq
        from tensorframe.io.parquet import _arrow_table_to_dataframe

        pf = pq.ParquetFile(self._path)
        batch_reader = pf.iter_batches(batch_size=self._chunk_size)

        for batch in batch_reader:
            table = pa_table_from_batch(batch)
            df_chunk = _arrow_table_to_dataframe(table, set(), {})
            loader = to_pytorch_dataloader(
                df_chunk,
                features=self._features,
                targets=self._targets,
                **self._kwargs,
            )
            yield loader


def pa_table_from_batch(record_batch) -> "pa.Table":
    """Wrap a RecordBatch in a Table for uniform downstream processing."""
    import pyarrow as pa
    return pa.Table.from_batches([record_batch])
