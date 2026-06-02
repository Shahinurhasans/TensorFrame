"""TensorDtype — the pandas ExtensionDtype for tensor columns."""

from __future__ import annotations

import re
from typing import Tuple, Type, Union

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype, register_extension_dtype

_NUMPY_DTYPE_MAP = {
    "float16": np.dtype("float16"),
    "float32": np.dtype("float32"),
    "float64": np.dtype("float64"),
    "int8":    np.dtype("int8"),
    "int16":   np.dtype("int16"),
    "int32":   np.dtype("int32"),
    "int64":   np.dtype("int64"),
    "uint8":   np.dtype("uint8"),
    "uint16":  np.dtype("uint16"),
    "uint32":  np.dtype("uint32"),
    "uint64":  np.dtype("uint64"),
    "bool":    np.dtype("bool"),
}

# e.g. "tensor[1024,float32]" or "tensor[(256,256),float32]"
_DTYPE_RE = re.compile(
    r"^tensor\[(?P<shape>[0-9,]+)\s*,\s*(?P<dtype>[a-z0-9]+)\]$"
)


@register_extension_dtype
class TensorDtype(ExtensionDtype):
    """
    Pandas ExtensionDtype representing a column of fixed-shape tensors.

    Parameters
    ----------
    shape : tuple of int
        The shape of each individual tensor element (excluding the row axis).
        E.g., (1024,) for 1-D embeddings, (3, 224, 224) for RGB images.
    numpy_dtype : np.dtype or dtype-like, default float32
        The element dtype stored within each tensor.

    Examples
    --------
    >>> TensorDtype((1024,), np.float32)
    tensor[1024,float32]
    >>> TensorDtype((3, 224, 224), "float16")
    tensor[3,224,224,float16]
    """

    name = "tensor"  # required by pandas registry

    def __init__(
        self,
        shape: Tuple[int, ...],
        numpy_dtype: Union[np.dtype, str, type] = np.float32,
    ) -> None:
        if isinstance(shape, int):
            shape = (shape,)
        self._shape: Tuple[int, ...] = tuple(int(d) for d in shape)
        self._numpy_dtype: np.dtype = np.dtype(numpy_dtype)

    # ------------------------------------------------------------------ #
    # Properties required / recommended by pandas ExtensionDtype          #
    # ------------------------------------------------------------------ #

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def numpy_dtype(self) -> np.dtype:
        return self._numpy_dtype

    @property
    def flat_size(self) -> int:
        """Total number of scalar elements per tensor row."""
        n = 1
        for d in self._shape:
            n *= d
        return n

    @property
    def type(self) -> Type[np.ndarray]:
        return np.ndarray

    @property
    def name(self) -> str:  # type: ignore[override]
        dims = ",".join(str(d) for d in self._shape)
        return f"tensor[{dims},{self._numpy_dtype.name}]"

    @property
    def kind(self) -> str:
        return "O"  # pandas treats extension arrays as object-kind

    @property
    def na_value(self):
        return pd.NA

    # ------------------------------------------------------------------ #
    # Construction helpers                                                 #
    # ------------------------------------------------------------------ #

    @classmethod
    def construct_array_type(cls):
        from tensorframe.core.extension_array import TensorArray
        return TensorArray

    @classmethod
    def construct_from_string(cls, string: str) -> "TensorDtype":
        """
        Parse a dtype string like ``"tensor[1024,float32]"``.

        Called by pandas when you do ``pd.array([...], dtype="tensor[1024,float32]")``.
        """
        if not isinstance(string, str):
            raise TypeError
        m = _DTYPE_RE.match(string.strip())
        if m is None:
            raise TypeError(f"Cannot construct TensorDtype from '{string}'")
        shape = tuple(int(x) for x in m.group("shape").split(","))
        dtype_str = m.group("dtype")
        if dtype_str not in _NUMPY_DTYPE_MAP:
            raise TypeError(f"Unsupported element dtype '{dtype_str}'")
        return cls(shape, _NUMPY_DTYPE_MAP[dtype_str])

    # ------------------------------------------------------------------ #
    # Dunder helpers                                                       #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        return self.name

    def __str__(self) -> str:
        return self.name

    def __hash__(self) -> int:
        return hash((self._shape, self._numpy_dtype.str))

    def __eq__(self, other) -> bool:
        if isinstance(other, TensorDtype):
            return self._shape == other._shape and self._numpy_dtype == other._numpy_dtype
        if isinstance(other, str):
            try:
                return self == TensorDtype.construct_from_string(other)
            except TypeError:
                return False
        return False
