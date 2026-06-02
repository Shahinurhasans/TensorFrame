"""
TensorArray — the core Arrow-backed pandas ExtensionArray.

Each row stores a fixed-shape n-dimensional tensor.  Internally the data
lives in a single Arrow ``FixedSizeListArray`` whose child is a flat
primitive array, giving us one large contiguous C memory block.

Zero-copy semantics
-------------------
* ``TensorArray → numpy``   : wraps the Arrow buffer via ``np.frombuffer``.
* ``TensorArray → PyTorch`` : calls ``torch.from_numpy`` on the zero-copy view.
* ``TensorArray → JAX``     : wraps via ``jnp.asarray`` (copies to accelerator).

Non-contiguous memory
---------------------
Arrow slices carry an ``offset`` into the child buffer.  We detect this case
and slice the numpy view accordingly, keeping the operation zero-copy for
offset-only slices.  Only when Arrow chunking makes true non-contiguity
unavoidable do we materialise a copy.
"""

from __future__ import annotations

import warnings
from typing import (
    Any,
    Iterator,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
    Union,
)

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas.api.extensions import ExtensionArray

from tensorframe.core.dtype import TensorDtype
from tensorframe.core.extension_type import (
    ArrowTensorType,
    numpy_dtype_to_arrow,
    arrow_dtype_to_numpy,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch
    import jax.numpy as jnp


# ------------------------------------------------------------------ #
# Sentinel / helpers                                                   #
# ------------------------------------------------------------------ #

def _is_na(val: Any) -> bool:
    if val is None or val is pd.NA:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _build_fixed_list_array(
    flat_values: np.ndarray,   # shape (N * flat_size,)
    n: int,
    flat_size: int,
    arrow_dtype: pa.DataType,
    validity_mask: Optional[np.ndarray] = None,  # bool (N,), True = valid
) -> pa.Array:
    """Build an Arrow FixedSizeListArray from a flat numpy buffer."""
    values_arrow = pa.array(flat_values, type=arrow_dtype)
    list_type = pa.list_(arrow_dtype, flat_size)

    if validity_mask is not None and not validity_mask.all():
        # Arrow mask convention: True = *null* (opposite of validity)
        null_mask = pa.array((~validity_mask).tolist())
        return pa.FixedSizeListArray.from_arrays(
            values_arrow, type=list_type, mask=null_mask
        )

    return pa.FixedSizeListArray.from_arrays(values_arrow, type=list_type)


# ------------------------------------------------------------------ #
# TensorArray                                                          #
# ------------------------------------------------------------------ #

class TensorArray(ExtensionArray):
    """
    A pandas ``ExtensionArray`` for fixed-shape tensor columns backed by
    Apache Arrow ``FixedSizeListArray``.

    Parameters
    ----------
    data : np.ndarray | pa.Array | pa.ChunkedArray | TensorArray | list
        Source data.  numpy input must have shape ``(N, *tensor_shape)``.
    dtype : TensorDtype, optional
        Explicit dtype.  Inferred when *data* is numpy or when the Arrow
        array already carries shape metadata.
    copy : bool, default False
        Force a copy of the underlying buffer.

    Examples
    --------
    >>> import numpy as np
    >>> from tensorframe.core.extension_array import TensorArray
    >>> arr = TensorArray(np.random.randn(100, 1024).astype("float32"))
    >>> arr.dtype
    tensor[1024,float32]
    >>> arr.to_pytorch().shape
    torch.Size([100, 1024])
    """

    # pandas requires _dtype as a class attribute so that isinstance checks
    # on the *class* work correctly even before instantiation.
    _dtype: TensorDtype

    # ---------------------------------------------------------------- #
    # Construction                                                      #
    # ---------------------------------------------------------------- #

    def __init__(
        self,
        data: Union[
            np.ndarray,
            pa.Array,
            pa.ChunkedArray,
            "TensorArray",
            list,
        ],
        dtype: Optional[TensorDtype] = None,
        copy: bool = False,
    ) -> None:
        if isinstance(data, TensorArray):
            self._arrow = data._arrow.copy() if copy else data._arrow
            self._dtype = data._dtype
            return

        if isinstance(data, pa.ChunkedArray):
            data = data.combine_chunks()  # makes one contiguous array

        if isinstance(data, pa.Array):
            self._init_from_arrow(data, dtype, copy)
            return

        if isinstance(data, np.ndarray):
            self._init_from_numpy(data, dtype, copy)
            return

        # Fallback: treat as sequence of tensors / scalars
        self._init_from_sequence(list(data), dtype)

    # -- private init helpers ---------------------------------------- #

    def _init_from_numpy(
        self,
        data: np.ndarray,
        dtype: Optional[TensorDtype],
        copy: bool,
    ) -> None:
        if data.ndim < 2:
            raise ValueError(
                f"TensorArray requires at least 2-D input (N, *shape), got shape {data.shape}"
            )
        n = data.shape[0]
        tensor_shape = data.shape[1:]
        flat_size = int(np.prod(tensor_shape))
        np_dtype = data.dtype

        if dtype is not None:
            # Cast to requested dtype
            if dtype.numpy_dtype != np_dtype:
                data = data.astype(dtype.numpy_dtype, copy=False)
                np_dtype = dtype.numpy_dtype
            tensor_shape = dtype.shape

        # Ensure C-contiguous so we can safely pass buffer to Arrow
        if not data.flags["C_CONTIGUOUS"] or copy:
            data = np.ascontiguousarray(data, dtype=np_dtype)

        arrow_dtype = numpy_dtype_to_arrow(np_dtype)
        flat_buf = data.reshape(n * flat_size)
        self._arrow = _build_fixed_list_array(flat_buf, n, flat_size, arrow_dtype)
        self._dtype = TensorDtype(tensor_shape, np_dtype)

    def _init_from_arrow(
        self,
        data: pa.Array,
        dtype: Optional[TensorDtype],
        copy: bool,
    ) -> None:
        if not isinstance(data.type, (pa.FixedSizeListType, ArrowTensorType)):
            raise TypeError(
                f"Expected Arrow FixedSizeListArray, got {data.type}"
            )
        self._arrow = data
        if dtype is not None:
            self._dtype = dtype
        else:
            # Reconstruct TensorDtype from Arrow metadata
            list_size = data.type.list_size
            value_type = data.type.value_type
            np_dtype = arrow_dtype_to_numpy(value_type)
            # Check if ArrowTensorType carries full shape info
            if isinstance(data.type, ArrowTensorType):
                self._dtype = TensorDtype(data.type.shape, np_dtype)
            else:
                self._dtype = TensorDtype((list_size,), np_dtype)

    def _init_from_sequence(
        self,
        scalars: list,
        dtype: Optional[TensorDtype],
    ) -> None:
        valid = [s for s in scalars if not _is_na(s)]
        if not valid:
            if dtype is None:
                raise ValueError("Cannot infer TensorDtype from all-NA sequence")
            n = len(scalars)
            flat_size = dtype.flat_size
            arrow_dtype = numpy_dtype_to_arrow(dtype.numpy_dtype)
            empty_vals = np.zeros(n * flat_size, dtype=dtype.numpy_dtype)
            null_mask = np.ones(n, dtype=bool)  # all null
            self._arrow = _build_fixed_list_array(
                empty_vals, n, flat_size, arrow_dtype, ~null_mask
            )
            self._dtype = dtype
            return

        first = np.asarray(valid[0])
        tensor_shape = first.shape if first.ndim > 0 else (1,)
        np_dtype = dtype.numpy_dtype if dtype else first.dtype
        flat_size = int(np.prod(tensor_shape))
        arrow_dtype = numpy_dtype_to_arrow(np_dtype)
        n = len(scalars)

        flat_buf = np.zeros(n * flat_size, dtype=np_dtype)
        validity = np.ones(n, dtype=bool)

        for i, s in enumerate(scalars):
            if _is_na(s):
                validity[i] = False
            else:
                flat_buf[i * flat_size : (i + 1) * flat_size] = (
                    np.asarray(s, dtype=np_dtype).ravel()
                )

        self._arrow = _build_fixed_list_array(
            flat_buf, n, flat_size, arrow_dtype, validity
        )
        self._dtype = TensorDtype(tensor_shape, np_dtype)

    # ---------------------------------------------------------------- #
    # ExtensionArray required interface                                  #
    # ---------------------------------------------------------------- #

    @property
    def dtype(self) -> TensorDtype:  # type: ignore[override]
        return self._dtype

    def __len__(self) -> int:
        return len(self._arrow)

    def __getitem__(self, key):  # type: ignore[override]
        if isinstance(key, int):
            return self._scalar_at(key)

        if isinstance(key, slice):
            return TensorArray(self._arrow[key], dtype=self._dtype)

        if isinstance(key, (list, np.ndarray, pd.array)):
            key = np.asarray(key)
            if key.dtype == bool:
                (indices,) = np.where(key)
                return self.take(indices.tolist())
            return self.take(key.tolist())

        raise TypeError(f"Unsupported index type {type(key)}")

    def __setitem__(self, key, value) -> None:
        # Arrow arrays are immutable; materialise, mutate, rebuild.
        np_data = self._to_numpy_maybe_zero_copy()
        np_data = np_data.copy()  # own the buffer before mutating
        if isinstance(value, TensorArray):
            value = value._to_numpy_maybe_zero_copy()
        np_data[key] = np.asarray(value, dtype=self._dtype.numpy_dtype)
        rebuilt = TensorArray(np_data, dtype=self._dtype)
        self._arrow = rebuilt._arrow

    def __iter__(self) -> Iterator[np.ndarray]:
        np_data = self._to_numpy_maybe_zero_copy()
        yield from np_data

    def __contains__(self, item) -> bool:
        if _is_na(item):
            return bool(self._arrow.null_count > 0)
        item_arr = np.asarray(item, dtype=self._dtype.numpy_dtype)
        for row in self:
            if np.array_equal(row, item_arr):
                return True
        return False

    def __eq__(self, other):  # type: ignore[override]
        if isinstance(other, TensorArray):
            a = self._to_numpy_maybe_zero_copy().reshape(len(self), -1)
            b = other._to_numpy_maybe_zero_copy().reshape(len(other), -1)
            return np.all(a == b, axis=1)
        return NotImplemented

    def isna(self) -> np.ndarray:
        return np.asarray(self._arrow.is_null().to_pylist(), dtype=bool)

    def take(
        self,
        indices: Sequence[int],
        *,
        allow_fill: bool = False,
        fill_value=None,
    ) -> "TensorArray":
        indices_arr = np.asarray(indices, dtype=np.intp)

        if allow_fill:
            mask = indices_arr == -1
            if mask.any():
                safe_indices = np.where(mask, 0, indices_arr)
                taken = self._arrow.take(pa.array(safe_indices.tolist()))
                np_result = self._arrow_to_numpy(taken).copy()
                if fill_value is not None and not _is_na(fill_value):
                    fv = np.asarray(fill_value, dtype=self._dtype.numpy_dtype)
                    np_result[mask] = fv
                else:
                    np_result[mask] = (
                        np.nan
                        if np.issubdtype(self._dtype.numpy_dtype, np.floating)
                        else 0
                    )
                return TensorArray(np_result, dtype=self._dtype)
            # No -1 in indices — fall through to normal path.

        if len(indices_arr) == 0:
            return TensorArray(
                np.empty((0, *self._dtype.shape), dtype=self._dtype.numpy_dtype),
                dtype=self._dtype,
            )

        taken = self._arrow.take(pa.array(indices_arr.tolist()))
        return TensorArray(taken, dtype=self._dtype)

    def copy(self) -> "TensorArray":
        np_copy = self._to_numpy_maybe_zero_copy().copy()
        return TensorArray(np_copy, dtype=self._dtype)

    @classmethod
    def _from_sequence(
        cls,
        scalars,
        *,
        dtype=None,
        copy: bool = False,
    ) -> "TensorArray":
        return cls(list(scalars), dtype=dtype)

    @classmethod
    def _from_sequence_of_strings(cls, strings, *, dtype=None, copy: bool = False):
        raise NotImplementedError("TensorArray cannot be constructed from strings")

    @classmethod
    def _from_factorized(cls, values, original: "TensorArray") -> "TensorArray":
        raise NotImplementedError("Factorisation not supported for TensorArray")

    @classmethod
    def _concat_same_type(cls, to_concat: Sequence["TensorArray"]) -> "TensorArray":
        if not to_concat:
            raise ValueError("Nothing to concatenate")
        dtype = to_concat[0].dtype
        arrays = [arr._arrow for arr in to_concat]
        combined = pa.concat_arrays(arrays)
        return cls(combined, dtype=dtype)

    # ---- reductions ------------------------------------------------- #

    def _reduce(self, name: str, *, skipna: bool = True, **kwargs):
        np_data = self._to_numpy_maybe_zero_copy()
        if name == "sum":
            return np_data.sum(axis=0)
        if name == "mean":
            return np_data.mean(axis=0)
        if name == "std":
            return np_data.std(axis=0)
        if name == "var":
            return np_data.var(axis=0)
        if name == "min":
            return np_data.min(axis=0)
        if name == "max":
            return np_data.max(axis=0)
        raise TypeError(f"Reduction '{name}' not supported for TensorArray")

    # ---- sorting ---------------------------------------------------- #

    def _values_for_argsort(self) -> np.ndarray:
        flat = self._to_numpy_maybe_zero_copy().reshape(len(self), -1)
        return np.linalg.norm(flat.astype(np.float64), axis=1)

    def _values_for_factorize(self):
        flat = self._to_numpy_maybe_zero_copy().reshape(len(self), -1)
        return flat, pd.NA

    # ---------------------------------------------------------------- #
    # Memory & interop                                                  #
    # ---------------------------------------------------------------- #

    def _to_numpy_maybe_zero_copy(self) -> np.ndarray:
        """
        Return a numpy view of the Arrow buffer when possible (zero-copy).

        Zero-copy is possible when:
        * No null values exist in the array.
        * The child buffer is a simple primitive buffer (not dict-encoded).

        Non-contiguous case (Arrow slice with offset):
        Arrow allows slices of a buffer by recording an offset.  We honour
        this by slicing the numpy view — still zero-copy, no allocation.

        Falls back to a copy only when nulls are present.
        """
        shape = self._dtype.shape
        n = len(self)
        flat_size = self._dtype.flat_size
        np_dtype = self._dtype.numpy_dtype

        if n == 0:
            return np.empty((0, *shape), dtype=np_dtype)

        if self._arrow.null_count > 0:
            warnings.warn(
                "TensorArray contains null values; falling back to copy "
                "for numpy conversion (null rows become zeros).",
                UserWarning,
                stacklevel=3,
            )
            return self._materialise_with_nulls(n, shape, np_dtype, flat_size)

        # Access child buffer (the flat scalar values)
        child: pa.Array = self._arrow.flatten()  # shape (N * flat_size,)

        bufs = child.buffers()
        # For a primitive array: bufs[0] = validity bitmap, bufs[1] = data
        data_buf = bufs[1] if len(bufs) > 1 else None

        if data_buf is None:
            # Degenerate empty buffer
            return np.zeros((n, *shape), dtype=np_dtype)

        # Zero-copy wrap
        raw = np.frombuffer(data_buf, dtype=np_dtype)

        # Arrow slices embed an offset into the child array
        offset = child.offset
        start = offset
        end = offset + n * flat_size

        if end > len(raw):
            # Shouldn't happen with a well-formed Arrow array, but guard anyway
            return self._materialise_with_nulls(n, shape, np_dtype, flat_size)

        flat_view = raw[start:end]

        # Reshape.  This is still zero-copy as long as the slice is contiguous,
        # which it always is for FixedSizeList (uniform stride, no gaps).
        return flat_view.reshape(n, *shape)

    def _materialise_with_nulls(
        self,
        n: int,
        shape: Tuple[int, ...],
        np_dtype: np.dtype,
        flat_size: int,
    ) -> np.ndarray:
        """Slow path: copy data element by element, nulls → zeros / NaN."""
        result = np.zeros((n, *shape), dtype=np_dtype)
        is_float = np.issubdtype(np_dtype, np.floating)

        for i, val in enumerate(self._arrow.to_pylist()):
            if val is None:
                if is_float:
                    result[i] = np.nan
                # int → stays zero
            else:
                result[i] = np.array(val, dtype=np_dtype).reshape(shape)

        return result

    @staticmethod
    def _arrow_to_numpy(arrow_arr: pa.Array) -> np.ndarray:
        """Convert a FixedSizeListArray to numpy (may copy if nulls present)."""
        list_size = arrow_arr.type.list_size
        n = len(arrow_arr)
        np_dtype = arrow_dtype_to_numpy(arrow_arr.type.value_type)

        if arrow_arr.null_count > 0:
            result = np.zeros((n, list_size), dtype=np_dtype)
            for i, val in enumerate(arrow_arr.to_pylist()):
                if val is not None:
                    result[i] = np.array(val, dtype=np_dtype)
            return result

        child = arrow_arr.flatten()
        bufs = child.buffers()
        raw = np.frombuffer(bufs[1], dtype=np_dtype)
        offset = child.offset
        return raw[offset : offset + n * list_size].reshape(n, list_size)

    # ---- public conversion API ------------------------------------- #

    def to_numpy(
        self,
        dtype=None,
        copy: bool = False,
        na_value=pd.NA,
    ) -> np.ndarray:
        """Return the array data as a numpy ndarray of shape (N, *shape)."""
        result = self._to_numpy_maybe_zero_copy()
        if copy and not result.flags["WRITEABLE"]:
            result = result.copy()
        if dtype is not None:
            result = result.astype(dtype, copy=False)
        return result

    def to_pytorch(self) -> "torch.Tensor":
        """
        Return a PyTorch tensor from Arrow-backed data.

        Arrow buffers are immutable (read-only), so ``torch.from_numpy``
        requires a writeable copy.  This performs exactly one contiguous
        ``memcpy`` from the Arrow buffer into a new numpy array and then
        wraps that array with ``torch.from_numpy`` — zero additional copies.

        If the data was constructed from numpy and the internal buffer
        happens to already be writeable (e.g., after a ``setitem`` rebuild),
        this is truly zero-copy.

        Requires PyTorch (``pip install torch``).
        """
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for to_pytorch(). "
                "Install it with: pip install torch"
            ) from exc

        np_view = self._to_numpy_maybe_zero_copy()
        # Arrow buffers are read-only; torch.from_numpy requires WRITEABLE.
        # One memcpy is unavoidable on this path — still far cheaper than
        # any Python-loop-based approach.
        if not np_view.flags["WRITEABLE"]:
            np_view = np.array(np_view)  # single contiguous copy, same dtype
        return torch.from_numpy(np_view)

    def to_jax(self) -> "jnp.ndarray":
        """
        Return a JAX array.  JAX always copies from CPU memory on devices.
        """
        try:
            import jax.numpy as jnp
        except ImportError as exc:
            raise ImportError(
                "JAX is required for to_jax(). "
                "Install it with: pip install jax jaxlib"
            ) from exc

        return jnp.asarray(self._to_numpy_maybe_zero_copy())

    def to_pyarrow(self) -> pa.Array:
        """Return the raw Arrow FixedSizeListArray."""
        return self._arrow

    # ---- shape utilities ------------------------------------------- #

    @property
    def tensor_shape(self) -> Tuple[int, ...]:
        """Shape of each individual tensor (row shape), e.g. (1024,)."""
        return self._dtype.shape

    @property
    def array_shape(self) -> Tuple[int, ...]:
        """Full shape including row axis, e.g. (N, 1024)."""
        return (len(self), *self._dtype.shape)

    # ---- private scalar accessor ----------------------------------- #

    def _scalar_at(self, index: int) -> Union[np.ndarray, type(pd.NA)]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"Index {index} out of range for TensorArray of length {len(self)}")
        val = self._arrow[index]
        if val.as_py() is None:
            return pd.NA
        return (
            np.array(val.as_py(), dtype=self._dtype.numpy_dtype)
            .reshape(self._dtype.shape)
        )

    # ---- formatting ------------------------------------------------ #

    def __repr__(self) -> str:
        return (
            f"TensorArray(shape={self._dtype.shape}, "
            f"dtype={self._dtype.numpy_dtype.name}, "
            f"length={len(self)})"
        )

    def _formatter(self, boxed: bool = False):
        def _fmt(x):
            if isinstance(x, np.ndarray):
                return f"Tensor{list(x.shape)}"
            return "NA"
        return _fmt

    # ---------------------------------------------------------------- #
    # Static / class-level factories                                    #
    # ---------------------------------------------------------------- #

    @classmethod
    def zeros(
        cls,
        n: int,
        shape: Union[int, Tuple[int, ...]],
        dtype: Union[np.dtype, str] = np.float32,
    ) -> "TensorArray":
        """Create a TensorArray filled with zeros."""
        if isinstance(shape, int):
            shape = (shape,)
        np_dtype = np.dtype(dtype)
        data = np.zeros((n, *shape), dtype=np_dtype)
        return cls(data)

    @classmethod
    def from_torch(cls, tensor: "torch.Tensor") -> "TensorArray":
        """
        Create a TensorArray from a PyTorch tensor of shape (N, *shape).

        Converts to numpy first; zero-copy if tensor is CPU and contiguous.
        """
        import torch  # noqa: F401
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        np_data = tensor.detach().numpy()
        return cls(np_data)

    @classmethod
    def from_parquet_column(
        cls,
        arrow_col: Union[pa.Array, pa.ChunkedArray],
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[np.dtype] = None,
    ) -> "TensorArray":
        """
        Construct a TensorArray from a raw Arrow column read from Parquet.

        Parquet stores nested arrays as FixedSizeList or LargeList.  We
        normalise to FixedSizeList here.
        """
        if isinstance(arrow_col, pa.ChunkedArray):
            arrow_col = arrow_col.combine_chunks()

        if isinstance(arrow_col.type, pa.FixedSizeListType):
            tensor_dtype: Optional[TensorDtype] = None
            if shape is not None and dtype is not None:
                tensor_dtype = TensorDtype(shape, dtype)
            return cls(arrow_col, dtype=tensor_dtype)

        # Variable-length list — try to infer fixed size from first non-null row
        first_val = None
        for row in arrow_col:
            v = row.as_py()
            if v is not None:
                first_val = v
                break

        if first_val is None:
            raise ValueError("Cannot infer tensor shape from all-null column")

        flat = np.asarray(first_val)
        inferred_shape = shape if shape is not None else flat.shape
        inferred_dtype = np.dtype(dtype) if dtype is not None else flat.dtype

        # Re-build as FixedSizeList
        n = len(arrow_col)
        flat_size = int(np.prod(inferred_shape))
        arrow_dtype = numpy_dtype_to_arrow(inferred_dtype)
        buf = np.zeros(n * flat_size, dtype=inferred_dtype)
        validity = np.ones(n, dtype=bool)

        for i, row in enumerate(arrow_col):
            val = row.as_py()
            if val is None:
                validity[i] = False
            else:
                buf[i * flat_size : (i + 1) * flat_size] = (
                    np.asarray(val, dtype=inferred_dtype).ravel()
                )

        arrow_arr = _build_fixed_list_array(buf, n, flat_size, arrow_dtype, validity)
        return cls(arrow_arr, dtype=TensorDtype(inferred_shape, inferred_dtype))
