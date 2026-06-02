"""
Vectorised mathematical operations on TensorArray / pandas Series.

All functions accept either a ``pd.Series[TensorArray]`` or a raw
``TensorArray`` and return the same type.  Dispatching order:

1. PyTorch (GPU/CPU SIMD via ATen kernels)
2. NumPy (CPU BLAS/LAPACK)
"""

from __future__ import annotations

from typing import Optional, Union, TYPE_CHECKING

import numpy as np
import pandas as pd

from tensorframe.core.extension_array import TensorArray
from tensorframe.core.dtype import TensorDtype

if TYPE_CHECKING:
    import torch


# ------------------------------------------------------------------ #
# Internal dispatch helpers                                            #
# ------------------------------------------------------------------ #

def _as_tensor_array(x: Union[TensorArray, pd.Series]) -> TensorArray:
    if isinstance(x, pd.Series):
        if not isinstance(x.array, TensorArray):
            raise TypeError(
                f"Expected a Series backed by TensorArray, got dtype={x.dtype}"
            )
        return x.array
    if isinstance(x, TensorArray):
        return x
    raise TypeError(f"Expected TensorArray or Series[TensorArray], got {type(x)}")


def _wrap_result(
    result_np: np.ndarray,
    source: Union[TensorArray, pd.Series],
    dtype: Optional[TensorDtype] = None,
) -> Union[TensorArray, pd.Series]:
    n = result_np.shape[0]
    tensor_shape = result_np.shape[1:] if result_np.ndim > 1 else (1,)
    np_dtype = result_np.dtype
    out_dtype = dtype or TensorDtype(tensor_shape, np_dtype)

    out_arr = TensorArray(
        result_np if result_np.ndim > 1 else result_np[:, None],
        dtype=out_dtype,
    )

    if isinstance(source, pd.Series):
        return pd.Series(out_arr, index=source.index, name=source.name)
    return out_arr


# ------------------------------------------------------------------ #
# Public operations                                                    #
# ------------------------------------------------------------------ #

def l2_normalize(
    x: Union[TensorArray, pd.Series],
    axis: int = -1,
    eps: float = 1e-12,
) -> Union[TensorArray, pd.Series]:
    """
    L2-normalise each tensor along *axis*.

    Each row is divided by its L2 norm so ``||row||₂ == 1``.

    Parameters
    ----------
    x : TensorArray or Series[TensorArray]
    axis : int, default -1
        Axis along which to normalise.
    eps : float, default 1e-12
        Epsilon to prevent division by zero.
    """
    arr = _as_tensor_array(x)
    try:
        import torch
        import torch.nn.functional as F
        t = arr.to_pytorch()
        normed = F.normalize(t, p=2, dim=axis, eps=eps)
        result_np = normed.detach().numpy()
    except ImportError:
        data = arr.to_numpy()
        norms = np.linalg.norm(data, axis=axis, keepdims=True)
        norms = np.maximum(norms, eps)
        result_np = data / norms

    return _wrap_result(result_np, x, arr.dtype)


def l1_normalize(
    x: Union[TensorArray, pd.Series],
    axis: int = -1,
    eps: float = 1e-12,
) -> Union[TensorArray, pd.Series]:
    """L1-normalise each tensor along *axis*."""
    arr = _as_tensor_array(x)
    data = arr.to_numpy()
    norms = np.abs(data).sum(axis=axis, keepdims=True)
    norms = np.maximum(norms, eps)
    result_np = data / norms
    return _wrap_result(result_np, x, arr.dtype)


def mean_pool(
    x: Union[TensorArray, pd.Series],
    axis: int = -1,
) -> pd.Series:
    """
    Mean-pool each tensor along *axis*, reducing that dimension.

    If the tensor is 1-D this returns a scalar float Series.
    """
    arr = _as_tensor_array(x)
    data = arr.to_numpy()
    reduced = data.mean(axis=axis)

    if isinstance(x, pd.Series):
        idx = x.index
        name = x.name
    else:
        idx = None
        name = None

    if reduced.ndim == 1:
        return pd.Series(reduced, index=idx, name=name)

    new_dtype = TensorDtype(reduced.shape[1:], arr.dtype.numpy_dtype)
    return pd.Series(TensorArray(reduced, dtype=new_dtype), index=idx, name=name)


def max_pool(
    x: Union[TensorArray, pd.Series],
    axis: int = -1,
) -> pd.Series:
    """Max-pool each tensor along *axis*."""
    arr = _as_tensor_array(x)
    data = arr.to_numpy()
    reduced = data.max(axis=axis)

    if isinstance(x, pd.Series):
        idx, name = x.index, x.name
    else:
        idx, name = None, None

    if reduced.ndim == 1:
        return pd.Series(reduced, index=idx, name=name)
    new_dtype = TensorDtype(reduced.shape[1:], arr.dtype.numpy_dtype)
    return pd.Series(TensorArray(reduced, dtype=new_dtype), index=idx, name=name)


def dot_product(
    x: Union[TensorArray, pd.Series],
    vector: Union[np.ndarray, "torch.Tensor"],
) -> pd.Series:
    """
    Compute dot product of each tensor row with a fixed *vector*.

    Parameters
    ----------
    x : TensorArray or Series[TensorArray]
        Tensor column. Tensors are flattened if multi-dimensional.
    vector : 1-D array-like
        The query vector.  Must have length equal to ``flat_size``.

    Returns
    -------
    pd.Series of float scores (one per row).
    """
    arr = _as_tensor_array(x)
    idx = x.index if isinstance(x, pd.Series) else None
    name = x.name if isinstance(x, pd.Series) else None

    data = arr.to_numpy().reshape(len(arr), -1).astype(np.float32)

    if isinstance(vector, np.ndarray):
        vec = vector.astype(np.float32).ravel()
    else:
        try:
            import torch
            if isinstance(vector, torch.Tensor):
                vec = vector.detach().cpu().numpy().astype(np.float32).ravel()
            else:
                vec = np.asarray(vector, dtype=np.float32).ravel()
        except ImportError:
            vec = np.asarray(vector, dtype=np.float32).ravel()

    if vec.shape[0] != data.shape[1]:
        raise ValueError(
            f"vector length {vec.shape[0]} != tensor flat_size {data.shape[1]}"
        )

    try:
        import torch
        scores = (torch.from_numpy(data) @ torch.from_numpy(vec)).numpy()
    except ImportError:
        scores = data @ vec

    return pd.Series(scores.astype(np.float64), index=idx, name=name)


def pairwise_cosine(
    x: Union[TensorArray, pd.Series],
) -> np.ndarray:
    """
    Compute an (N, N) pairwise cosine similarity matrix.

    Returns
    -------
    np.ndarray of shape (N, N), values in [-1, 1].
    """
    arr = _as_tensor_array(x)
    data = arr.to_numpy().reshape(len(arr), -1).astype(np.float32)

    try:
        import torch
        t = torch.from_numpy(data)
        t_norm = t / (t.norm(dim=1, keepdim=True) + 1e-12)
        return (t_norm @ t_norm.T).numpy()
    except ImportError:
        norms = np.linalg.norm(data, axis=1, keepdims=True) + 1e-12
        normed = data / norms
        return normed @ normed.T


def concatenate_tensors(
    *series: Union[TensorArray, pd.Series],
    axis: int = -1,
) -> Union[TensorArray, pd.Series]:
    """
    Concatenate multiple tensor columns element-wise along a tensor axis.

    All series must have the same number of rows.  Their flat sizes will be
    concatenated along the given *axis*.

    Example
    -------
    >>> combined = tf.ops.concatenate_tensors(df["emb_a"], df["emb_b"])
    >>> combined.tensor.shape  # (512 + 256,)
    (768,)
    """
    arrays = [_as_tensor_array(s) for s in series]
    if not arrays:
        raise ValueError("Need at least one array to concatenate")

    if len({len(a) for a in arrays}) > 1:
        raise ValueError("All arrays must have the same length")

    numpy_arrays = [a.to_numpy() for a in arrays]
    try:
        result_np = np.concatenate(
            [a.reshape(len(a), -1) for a in numpy_arrays], axis=1
        )
    except ValueError as exc:
        raise ValueError(
            f"Could not concatenate tensors along axis={axis}: {exc}"
        ) from exc

    new_flat_size = result_np.shape[1]
    base_dtype = arrays[0].dtype.numpy_dtype
    new_dtype = TensorDtype((new_flat_size,), base_dtype)
    out_arr = TensorArray(result_np, dtype=new_dtype)

    source = series[0]
    if isinstance(source, pd.Series):
        return pd.Series(out_arr, index=source.index, name=source.name)
    return out_arr


def topk_indices(
    scores: pd.Series,
    k: int,
    largest: bool = True,
) -> np.ndarray:
    """
    Return the row indices corresponding to the top-*k* scores.

    Parameters
    ----------
    scores : pd.Series of float
    k : int
    largest : bool, default True
        If True, return the *k* largest; otherwise the *k* smallest.
    """
    values = scores.to_numpy()
    if largest:
        return np.argpartition(values, -k)[-k:]
    return np.argpartition(values, k)[:k]
