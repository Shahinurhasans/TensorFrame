"""
``.tensor`` accessor for ``pd.Series`` containing ``TensorArray`` columns.

Provides vectorised mathematical operations that dispatch directly to
PyTorch (GPU/CPU SIMD) when available, falling back to NumPy otherwise.

Usage
-----
>>> import pandas as pd
>>> import tensorframe as tf
>>> s = pd.Series(tf.TensorArray(np.random.randn(100, 512).astype("float32")))
>>> s.tensor.l2_normalize()          # returns a new Series[TensorArray]
>>> s.tensor.dot(target_vec)         # dot product with a fixed vector → float Series
>>> s.tensor.mean(axis=1)            # mean across the feature dimension
"""

from __future__ import annotations

from typing import Optional, Sequence, Union, TYPE_CHECKING

import numpy as np
import pandas as pd

from tensorframe.core.extension_array import TensorArray
from tensorframe.core.dtype import TensorDtype

if TYPE_CHECKING:
    import torch


@pd.api.extensions.register_series_accessor("tensor")
class TensorAccessor:
    """
    Accessor registered under ``.tensor`` on any Series whose dtype is
    a ``TensorDtype`` (i.e., backed by a ``TensorArray``).
    """

    def __init__(self, series: pd.Series) -> None:
        if not isinstance(series.array, TensorArray):
            raise AttributeError(
                "The `.tensor` accessor is only available on Series backed "
                f"by a TensorArray.  Got dtype={series.dtype}"
            )
        self._series = series
        self._array: TensorArray = series.array  # type: ignore[assignment]

    # ---------------------------------------------------------------- #
    # Shape / dtype info                                                #
    # ---------------------------------------------------------------- #

    @property
    def shape(self):
        """Shape of individual tensors (without row axis)."""
        return self._array.tensor_shape

    @property
    def ndim(self) -> int:
        return len(self._array.tensor_shape) + 1  # +1 for rows

    @property
    def flat_size(self) -> int:
        return self._array.dtype.flat_size

    # ---------------------------------------------------------------- #
    # Conversion                                                        #
    # ---------------------------------------------------------------- #

    def to_pytorch(self, device: Optional[str] = None) -> "torch.Tensor":
        """
        Return a PyTorch tensor of shape ``(N, *shape)``.

        Zero-copy when the Series has no nulls and PyTorch is on CPU.

        Parameters
        ----------
        device : str, optional
            Target device, e.g. ``"cuda"``.  Triggers a GPU copy if set.
        """
        t = self._array.to_pytorch()
        if device is not None:
            t = t.to(device)
        return t

    def to_numpy(self, copy: bool = False) -> np.ndarray:
        """Return the backing data as a numpy array of shape ``(N, *shape)``."""
        return self._array.to_numpy(copy=copy)

    # ---------------------------------------------------------------- #
    # Mathematical primitives                                           #
    # ---------------------------------------------------------------- #

    def l2_normalize(self, axis: int = -1, eps: float = 1e-12) -> pd.Series:
        """
        L2-normalise each tensor along *axis*.

        Dispatches to PyTorch when available for SIMD acceleration.
        Returns a new ``Series[TensorArray]``.
        """
        try:
            import torch
            import torch.nn.functional as F

            t = self._array.to_pytorch()  # (N, *shape)
            normed = F.normalize(t, p=2, dim=axis, eps=eps)
            result = TensorArray.from_torch(normed)
        except ImportError:
            data = self._array.to_numpy()
            norms = np.linalg.norm(data, axis=axis, keepdims=True)
            norms = np.maximum(norms, eps)
            normed_np = data / norms
            result = TensorArray(normed_np, dtype=self._array.dtype)

        return pd.Series(result, index=self._series.index, name=self._series.name)

    # alias
    normalize = l2_normalize

    def dot(
        self,
        other: Union[np.ndarray, "torch.Tensor", Sequence[float]],
    ) -> pd.Series:
        """
        Dot product of each row tensor with *other*.

        ``other`` must be 1-D with length equal to ``flat_size``.
        Returns a ``pd.Series`` of scalar float values.

        Example
        -------
        >>> target = torch.randn(1024)
        >>> scores = df["embeddings"].tensor.dot(target)
        >>> filtered = df[scores > 0.90]
        """
        other_np = self._coerce_to_numpy_1d(other)
        data = self._array.to_numpy()

        if data.ndim != 2:
            n = len(data)
            data = data.reshape(n, -1)

        if other_np.shape[0] != data.shape[1]:
            raise ValueError(
                f"Dimension mismatch: tensors have flat_size={data.shape[1]}, "
                f"but `other` has shape {other_np.shape}"
            )

        data32 = data.astype(np.float32)
        vec32 = other_np.astype(np.float32)

        try:
            import torch

            # Explicit copy ensures writeable buffer for torch.from_numpy
            scores = (torch.from_numpy(data32.copy()) @ torch.from_numpy(vec32.copy())).numpy()
        except ImportError:
            # Non-BLAS fallback: avoid MKL/OpenMP conflict
            scores = (data32 * vec32[None, :]).sum(axis=1)

        return pd.Series(scores.astype(np.float64), index=self._series.index, name=self._series.name)

    def cosine_similarity(
        self,
        other: Union[np.ndarray, "torch.Tensor", Sequence[float]],
        eps: float = 1e-12,
    ) -> pd.Series:
        """Cosine similarity of each tensor row to *other*."""
        other_np = self._coerce_to_numpy_1d(other).astype(np.float32)
        data = self._array.to_numpy().reshape(len(self._array), -1).astype(np.float32)

        try:
            import torch

            t = torch.from_numpy(data.copy())
            q = torch.from_numpy(other_np.copy())
            row_norms = t.norm(dim=1)
            q_norm = q.norm()
            denom = torch.clamp(row_norms * q_norm, min=eps)
            scores = (t @ q) / denom
            result = scores.numpy().astype(np.float64)
        except ImportError:
            # Non-BLAS fallback: element-wise multiply + sum avoids MKL conflict
            dots = (data * other_np[None, :]).sum(axis=1)
            row_norms = np.sqrt((data * data).sum(axis=1))
            q_norm = float(np.sqrt((other_np * other_np).sum()))
            denom = np.maximum(row_norms * q_norm, eps)
            result = (dots / denom).astype(np.float64)

        return pd.Series(result, index=self._series.index, name=self._series.name)

    def mean(self, axis: int = -1) -> pd.Series:
        """
        Mean of each tensor along *axis*.

        If ``axis`` reduces to a scalar (all tensor dims), returns a float Series.
        Otherwise returns a ``Series[TensorArray]`` of lower-rank tensors.
        """
        data = self._array.to_numpy()
        result = data.mean(axis=axis)

        if result.ndim == 1:
            return pd.Series(result, index=self._series.index, name=self._series.name)

        reduced_dtype = TensorDtype(result.shape[1:], self._array.dtype.numpy_dtype)
        return pd.Series(
            TensorArray(result, dtype=reduced_dtype),
            index=self._series.index,
            name=self._series.name,
        )

    def sum(self, axis: int = -1) -> pd.Series:
        """Sum each tensor along *axis*."""
        data = self._array.to_numpy()
        result = data.sum(axis=axis)
        if result.ndim == 1:
            return pd.Series(result, index=self._series.index, name=self._series.name)
        reduced_dtype = TensorDtype(result.shape[1:], self._array.dtype.numpy_dtype)
        return pd.Series(
            TensorArray(result, dtype=reduced_dtype),
            index=self._series.index,
            name=self._series.name,
        )

    def norm(self, ord: int = 2, axis: int = -1) -> pd.Series:
        """Compute vector norms of each tensor row along *axis*."""
        data = self._array.to_numpy().reshape(len(self._array), -1).astype(np.float32)
        try:
            import torch
            norms = torch.from_numpy(data.copy()).norm(p=ord, dim=axis).numpy()
        except ImportError:
            norms = (np.abs(data) ** ord).sum(axis=axis) ** (1.0 / ord)
        return pd.Series(norms.astype(np.float64), index=self._series.index, name=self._series.name)

    def pairwise_distances(
        self,
        metric: str = "euclidean",
    ) -> np.ndarray:
        """
        Compute an (N, N) pairwise distance matrix.

        Parameters
        ----------
        metric : {"euclidean", "cosine", "dot"}
        """
        data = self._array.to_numpy().reshape(len(self._array), -1).astype(np.float32)

        try:
            import torch

            t = torch.from_numpy(data)
            if metric == "euclidean":
                diffs = t.unsqueeze(0) - t.unsqueeze(1)
                return diffs.norm(dim=-1).numpy()
            if metric == "cosine":
                t_norm = t / (t.norm(dim=-1, keepdim=True) + 1e-12)
                return (1.0 - t_norm @ t_norm.T).numpy()
            if metric == "dot":
                return (t @ t.T).numpy()
        except ImportError:
            pass

        if metric == "euclidean":
            diff = data[:, None, :] - data[None, :, :]
            return np.sqrt((diff ** 2).sum(axis=-1))
        if metric == "cosine":
            norms = np.linalg.norm(data, axis=1, keepdims=True) + 1e-12
            normed = data / norms
            return 1.0 - normed @ normed.T
        if metric == "dot":
            return data @ data.T
        raise ValueError(f"Unknown metric: {metric!r}")

    def reshape(self, *shape: int) -> pd.Series:
        """
        Reshape each tensor to a new shape.

        The product of dimensions must remain the same.

        Example
        -------
        >>> s.tensor.reshape(32, 32)   # reshape 1024-D to (32, 32)
        """
        data = self._array.to_numpy()
        n = len(data)
        flat_size = self._array.dtype.flat_size
        new_flat = int(np.prod(shape))
        if new_flat != flat_size:
            raise ValueError(
                f"Cannot reshape tensors of flat_size={flat_size} to {shape} "
                f"(flat_size={new_flat})"
            )
        reshaped = data.reshape(n, *shape)
        new_dtype = TensorDtype(shape, self._array.dtype.numpy_dtype)
        return pd.Series(
            TensorArray(reshaped, dtype=new_dtype),
            index=self._series.index,
            name=self._series.name,
        )

    def apply(self, func, **kwargs) -> pd.Series:
        """
        Apply a function element-wise to each tensor row.

        *func* receives a numpy array of shape ``(*shape,)`` and must
        return a numpy array of fixed shape.
        """
        results = [func(row, **kwargs) for row in self._array]
        first = results[0]
        if isinstance(first, np.ndarray):
            new_dtype = TensorDtype(first.shape, first.dtype)
            stacked = np.stack(results)
            return pd.Series(
                TensorArray(stacked, dtype=new_dtype),
                index=self._series.index,
                name=self._series.name,
            )
        return pd.Series(results, index=self._series.index, name=self._series.name)

    # ---------------------------------------------------------------- #
    # Internal helpers                                                  #
    # ---------------------------------------------------------------- #

    def _coerce_to_numpy_1d(
        self,
        other: Union[np.ndarray, "torch.Tensor", Sequence[float]],
    ) -> np.ndarray:
        if isinstance(other, np.ndarray):
            return other.ravel()
        try:
            import torch
            if isinstance(other, torch.Tensor):
                return other.detach().cpu().numpy().ravel()
        except ImportError:
            pass
        return np.asarray(other, dtype=np.float64).ravel()
