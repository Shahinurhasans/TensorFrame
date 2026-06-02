"""
Arrow ExtensionType for TensorFrame.

Registers ``tensorframe.tensor`` as a named Arrow extension type so that
Arrow tables written to Parquet / IPC preserve the tensor metadata and
can be round-tripped back to TensorArray without losing shape information.
"""

from __future__ import annotations

import json
from typing import Tuple

import pyarrow as pa
import numpy as np


# ------------------------------------------------------------------ #
# dtype helpers                                                        #
# ------------------------------------------------------------------ #

def numpy_dtype_to_arrow(np_dtype: np.dtype) -> pa.DataType:
    """Map numpy dtype → Arrow primitive type."""
    mapping = {
        np.dtype("float16"): pa.float16(),
        np.dtype("float32"): pa.float32(),
        np.dtype("float64"): pa.float64(),
        np.dtype("int8"):    pa.int8(),
        np.dtype("int16"):   pa.int16(),
        np.dtype("int32"):   pa.int32(),
        np.dtype("int64"):   pa.int64(),
        np.dtype("uint8"):   pa.uint8(),
        np.dtype("uint16"):  pa.uint16(),
        np.dtype("uint32"):  pa.uint32(),
        np.dtype("uint64"):  pa.uint64(),
        np.dtype("bool"):    pa.bool_(),
    }
    dt = np.dtype(np_dtype)
    if dt not in mapping:
        raise TypeError(f"Unsupported numpy dtype for TensorArray: {dt}")
    return mapping[dt]


def arrow_dtype_to_numpy(arrow_type: pa.DataType) -> np.dtype:
    """Map Arrow primitive type → numpy dtype."""
    mapping = {
        pa.float16(): np.dtype("float16"),
        pa.float32(): np.dtype("float32"),
        pa.float64(): np.dtype("float64"),
        pa.int8():    np.dtype("int8"),
        pa.int16():   np.dtype("int16"),
        pa.int32():   np.dtype("int32"),
        pa.int64():   np.dtype("int64"),
        pa.uint8():   np.dtype("uint8"),
        pa.uint16():  np.dtype("uint16"),
        pa.uint32():  np.dtype("uint32"),
        pa.uint64():  np.dtype("uint64"),
        pa.bool_():   np.dtype("bool"),
    }
    for k, v in mapping.items():
        if arrow_type == k:
            return v
    raise TypeError(f"Unsupported Arrow type for TensorArray: {arrow_type}")


# ------------------------------------------------------------------ #
# Arrow ExtensionType                                                  #
# ------------------------------------------------------------------ #

class ArrowTensorType(pa.ExtensionType):
    """
    Arrow extension type ``tensorframe.tensor``.

    Storage is a ``FixedSizeList`` (contiguous C memory block) of a primitive
    scalar type.  The extension metadata records the original n-D shape so
    that high-dimensional tensors (e.g., (256, 256, 3)) survive round-trips
    through Parquet / IPC without flattening information.

    Parameters
    ----------
    shape : tuple of int
        Shape of each individual tensor, e.g. (1024,) or (3, 224, 224).
    numpy_dtype : np.dtype
        Element dtype, e.g. np.float32.
    """

    _EXT_NAME = "tensorframe.tensor"

    def __init__(
        self,
        shape: Tuple[int, ...],
        numpy_dtype: np.dtype = np.dtype("float32"),
    ) -> None:
        self._shape = tuple(int(d) for d in shape)
        self._numpy_dtype = np.dtype(numpy_dtype)
        flat_size = 1
        for d in self._shape:
            flat_size *= d
        arrow_value_type = numpy_dtype_to_arrow(self._numpy_dtype)
        storage_type = pa.list_(arrow_value_type, flat_size)
        # super().__init__ registers the type with Arrow
        super().__init__(storage_type, self._EXT_NAME)

    # ---- properties ------------------------------------------------- #

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def numpy_dtype(self) -> np.dtype:
        return self._numpy_dtype

    @property
    def flat_size(self) -> int:
        n = 1
        for d in self._shape:
            n *= d
        return n

    # ---- Arrow serialisation ---------------------------------------- #

    def __arrow_ext_serialize__(self) -> bytes:
        meta = {"shape": list(self._shape), "dtype": self._numpy_dtype.name}
        return json.dumps(meta).encode()

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> "ArrowTensorType":
        meta = json.loads(serialized.decode())
        shape = tuple(meta["shape"])
        dtype = np.dtype(meta["dtype"])
        return cls(shape, dtype)

    # ---- helpers ---------------------------------------------------- #

    def __repr__(self) -> str:
        return (
            f"ArrowTensorType(shape={self._shape}, "
            f"dtype={self._numpy_dtype.name})"
        )

    def __eq__(self, other) -> bool:
        if isinstance(other, ArrowTensorType):
            return self._shape == other._shape and self._numpy_dtype == other._numpy_dtype
        return False

    def __hash__(self) -> int:
        return hash((self._shape, self._numpy_dtype.str))


# ------------------------------------------------------------------ #
# Registration                                                         #
# ------------------------------------------------------------------ #

def _register_extension_type() -> None:
    """Register ArrowTensorType once with the Arrow type registry."""
    try:
        pa.register_extension_type(ArrowTensorType((1,), np.dtype("float32")))
    except pa.ArrowKeyError:
        pass  # already registered in this process


_register_extension_type()
