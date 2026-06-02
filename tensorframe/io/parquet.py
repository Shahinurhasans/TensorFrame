"""
I/O layer: read_parquet and write_parquet with automatic tensor column detection.

Arrow's Parquet reader returns FixedSizeList columns directly as Arrow arrays.
We detect these columns and transparently wrap them in TensorArray, so the
returned DataFrame has proper tensor-typed columns without any extra user code.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tensorframe.core.dtype import TensorDtype
from tensorframe.core.extension_array import TensorArray


# --------------------------------------------------------------------------- #
# Column-detection helpers                                                     #
# --------------------------------------------------------------------------- #

def _is_tensor_column(arrow_type: pa.DataType) -> bool:
    """Return True if the Arrow type looks like a fixed-shape tensor column."""
    if isinstance(arrow_type, pa.FixedSizeListType):
        return True
    # Nested FixedSizeList (e.g. shape (3, 224, 224))
    if isinstance(arrow_type, pa.ListType):
        return _is_tensor_column(arrow_type.value_type)
    return False


def _infer_tensor_shape_and_dtype(
    arrow_type: pa.DataType,
) -> Tuple[Tuple[int, ...], np.dtype]:
    """
    Walk nested FixedSizeList / ListType to recover the full tensor shape.

    Returns ``(shape, numpy_dtype)``.
    """
    dims: List[int] = []
    t = arrow_type
    while isinstance(t, (pa.FixedSizeListType, pa.lib.FixedSizeListType)):
        dims.append(t.list_size)
        t = t.value_type
    if not dims:
        raise TypeError(f"Cannot extract tensor shape from {arrow_type}")
    from tensorframe.core.extension_type import arrow_dtype_to_numpy
    np_dtype = arrow_dtype_to_numpy(t)
    return tuple(dims), np_dtype


# --------------------------------------------------------------------------- #
# Public I/O API                                                               #
# --------------------------------------------------------------------------- #

def read_parquet(
    path: Union[str, Path, os.PathLike],
    *,
    tensor_columns: Optional[List[str]] = None,
    tensor_shape_map: Optional[Dict[str, Tuple[int, ...]]] = None,
    columns: Optional[List[str]] = None,
    use_threads: bool = True,
    memory_map: bool = True,
    filters=None,
    **kwargs,
) -> pd.DataFrame:
    """
    Read a Parquet file into a pandas DataFrame with automatic tensor column
    detection.

    Any column whose Arrow type is ``FixedSizeList`` (or nested) is
    automatically wrapped in a ``TensorArray``.  Standard scalar columns are
    returned as normal pandas Series.

    Parameters
    ----------
    path : str or Path
        Location of the Parquet file (local, GCS, S3, or HDFS URI).
    tensor_columns : list of str, optional
        Columns to *force* as tensor columns even if stored as variable-length
        lists.  Useful when data was written without fixed-size metadata.
    tensor_shape_map : dict {col_name: shape}, optional
        Override the inferred tensor shape per column, e.g.
        ``{"image_features": (3, 224, 224)}``.
    columns : list of str, optional
        Subset of columns to read.
    use_threads : bool, default True
        Use multiple threads for reading.
    memory_map : bool, default True
        Memory-map the file for zero-copy reads where possible.
    filters : pyarrow filter expression, optional
        Row-group level filtering (pushed down to Parquet reader).
    **kwargs
        Forwarded to ``pyarrow.parquet.read_table``.

    Returns
    -------
    pd.DataFrame
        DataFrame where fixed-shape list columns are automatically wrapped
        as ``TensorArray`` columns with the appropriate ``TensorDtype``.

    Examples
    --------
    >>> df = tf.read_parquet("embeddings.parquet")
    >>> df["image_embed"].dtype
    tensor[1024,float32]
    """
    path = str(path)

    table: pa.Table = pq.read_table(
        path,
        columns=columns,
        use_threads=use_threads,
        memory_map=memory_map,
        filters=filters,
        **kwargs,
    )

    tensor_columns = set(tensor_columns or [])
    tensor_shape_map = tensor_shape_map or {}

    return _arrow_table_to_dataframe(table, tensor_columns, tensor_shape_map)


def write_parquet(
    df: pd.DataFrame,
    path: Union[str, Path, os.PathLike],
    *,
    compression: str = "snappy",
    use_dictionary: bool = True,
    write_statistics: bool = True,
    **kwargs,
) -> None:
    """
    Write a DataFrame (possibly containing TensorArray columns) to Parquet.

    TensorArray columns are stored as Arrow ``FixedSizeList`` with embedded
    shape metadata so that ``read_parquet`` can reconstruct them exactly.

    Parameters
    ----------
    df : pd.DataFrame
    path : str or Path
    compression : str, default "snappy"
    """
    table = _dataframe_to_arrow_table(df)
    pq.write_table(
        table,
        str(path),
        compression=compression,
        use_dictionary=use_dictionary,
        write_statistics=write_statistics,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Internal helpers                                                             #
# --------------------------------------------------------------------------- #

def _arrow_table_to_dataframe(
    table: pa.Table,
    force_tensor_cols: set,
    shape_overrides: Dict[str, Tuple[int, ...]],
) -> pd.DataFrame:
    """
    Convert an Arrow Table to a pandas DataFrame, wrapping any fixed-size list
    columns as TensorArray.
    """
    series_dict: Dict[str, pd.Series] = {}

    for col_name in table.schema.names:
        col_arrow = table.column(col_name)
        arrow_type = col_arrow.type

        force = col_name in force_tensor_cols
        is_fixed_list = _is_tensor_column(arrow_type)

        if is_fixed_list or force:
            try:
                if col_name in shape_overrides:
                    shape = shape_overrides[col_name]
                    # dtype will be inferred from the actual data
                    tensor_arr = TensorArray.from_parquet_column(
                        col_arrow, shape=shape
                    )
                else:
                    tensor_arr = TensorArray.from_parquet_column(col_arrow)

                series_dict[col_name] = pd.Series(
                    tensor_arr, name=col_name
                )
            except Exception as exc:
                # Fall back to standard pandas conversion on failure
                import warnings
                warnings.warn(
                    f"Failed to parse column '{col_name}' as TensorArray "
                    f"({exc}); loading as object dtype.",
                    UserWarning,
                    stacklevel=4,
                )
                series_dict[col_name] = col_arrow.to_pandas()
        else:
            series_dict[col_name] = col_arrow.to_pandas()

    return pd.DataFrame(series_dict)


def _dataframe_to_arrow_table(df: pd.DataFrame) -> pa.Table:
    """Convert a DataFrame with possible TensorArray columns to Arrow Table."""
    arrays: List[pa.Array] = []
    fields: List[pa.Field] = []

    for col_name in df.columns:
        series = df[col_name]
        col_arr = series.array

        if isinstance(col_arr, TensorArray):
            arrow_arr = col_arr.to_pyarrow()
            fields.append(pa.field(col_name, arrow_arr.type))
            arrays.append(arrow_arr)
        else:
            arrow_arr = pa.Array.from_pandas(series)
            fields.append(pa.field(col_name, arrow_arr.type))
            arrays.append(arrow_arr)

    schema = pa.schema(fields)
    return pa.table(dict(zip(df.columns, arrays)), schema=schema)


# --------------------------------------------------------------------------- #
# NIfTI / medical imaging support                                              #
# --------------------------------------------------------------------------- #

def read_nifti_batch(
    paths: List[Union[str, Path]],
    *,
    slice_axis: int = 2,
    dtype: Union[np.dtype, str] = np.float32,
    normalize: bool = True,
) -> "pd.DataFrame":
    """
    Load a batch of NIfTI (.nii / .nii.gz) files into a DataFrame with a
    tensor column representing each volumetric image.

    Parameters
    ----------
    paths : list of str or Path
        Paths to ``.nii`` or ``.nii.gz`` files.
    slice_axis : int, default 2
        Spatial axis along which to extract 2-D slices when building a
        slice-level DataFrame.  Set to ``-1`` to keep full 3-D volumes.
    dtype : dtype, default float32
        Output dtype for the tensor values.
    normalize : bool, default True
        Normalise voxel intensities to [0, 1] per volume.

    Returns
    -------
    pd.DataFrame
        Columns: ``path``, ``volume`` (TensorArray), ``shape``.
    """
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError(
            "nibabel is required for read_nifti_batch(). "
            "Install it with: pip install nibabel"
        ) from exc

    np_dtype = np.dtype(dtype)
    records = []

    for p in paths:
        img = nib.load(str(p))
        data = np.asarray(img.dataobj, dtype=np_dtype)

        if normalize:
            lo, hi = data.min(), data.max()
            if hi > lo:
                data = (data - lo) / (hi - lo)

        records.append({"path": str(p), "volume": data, "shape": data.shape})

    if not records:
        return pd.DataFrame(columns=["path", "volume", "shape"])

    # Determine if all volumes share the same shape
    shapes = [r["shape"] for r in records]
    same_shape = len(set(shapes)) == 1

    df = pd.DataFrame({"path": [r["path"] for r in records]})
    df["shape"] = [r["shape"] for r in records]

    if same_shape:
        volumes = np.stack([r["volume"] for r in records])  # (N, *shape)
        df["volume"] = pd.Series(TensorArray(volumes))
    else:
        # Variable shapes — store as object column
        df["volume"] = [r["volume"] for r in records]

    return df
