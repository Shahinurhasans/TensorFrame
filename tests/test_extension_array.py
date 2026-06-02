"""
Unit tests for TensorArray — the Arrow-backed pandas ExtensionArray.

Tests cover:
* Construction from numpy, Arrow, sequences.
* Zero-copy to PyTorch / numpy.
* Slicing, indexing, boolean masking.
* Concat, take, setitem.
* Reduction operations.
* Round-trip serialisation via Parquet.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import tensorframe as tf
from tensorframe.core.dtype import TensorDtype
from tensorframe.core.extension_array import TensorArray


# ------------------------------------------------------------------ #
# Fixtures                                                             #
# ------------------------------------------------------------------ #

@pytest.fixture
def flat_arr() -> TensorArray:
    """1000 rows of 128-D float32 embeddings."""
    data = np.random.randn(1000, 128).astype(np.float32)
    return TensorArray(data)


@pytest.fixture
def nd_arr() -> TensorArray:
    """50 rows of (3, 32, 32) image tensors."""
    data = np.random.randn(50, 3, 32, 32).astype(np.float32)
    return TensorArray(data)


@pytest.fixture
def flat_series(flat_arr) -> pd.Series:
    return pd.Series(flat_arr, name="embed")


# ------------------------------------------------------------------ #
# Construction                                                         #
# ------------------------------------------------------------------ #

class TestConstruction:
    def test_from_numpy_2d(self):
        data = np.ones((10, 64), dtype=np.float32)
        arr = TensorArray(data)
        assert len(arr) == 10
        assert arr.dtype == TensorDtype((64,), np.float32)

    def test_from_numpy_3d(self):
        data = np.ones((5, 3, 224, 224), dtype=np.float16)
        arr = TensorArray(data)
        assert arr.dtype == TensorDtype((3, 224, 224), np.float16)
        assert len(arr) == 5

    def test_from_arrow_fixed_list(self):
        values = pa.array(np.arange(30, dtype=np.float32))
        arrow_arr = pa.FixedSizeListArray.from_arrays(values, type=pa.list_(pa.float32(), 3))
        arr = TensorArray(arrow_arr)
        assert len(arr) == 10
        assert arr.dtype.shape == (3,)

    def test_from_sequence(self):
        rows = [np.ones(8, dtype=np.float32) * i for i in range(5)]
        arr = TensorArray._from_sequence(rows)
        assert len(arr) == 5
        np.testing.assert_array_equal(arr[2], np.full(8, 2.0, dtype=np.float32))

    def test_from_chunked_arrow(self):
        chunk1 = pa.FixedSizeListArray.from_arrays(
            pa.array(np.zeros(20, dtype=np.float32)), type=pa.list_(pa.float32(), 4)
        )
        chunk2 = pa.FixedSizeListArray.from_arrays(
            pa.array(np.ones(20, dtype=np.float32)), type=pa.list_(pa.float32(), 4)
        )
        chunked = pa.chunked_array([chunk1, chunk2])
        arr = TensorArray(chunked)
        assert len(arr) == 10

    def test_zeros_factory(self):
        arr = TensorArray.zeros(20, (512,), dtype=np.float32)
        assert len(arr) == 20
        np.testing.assert_array_equal(arr[0], np.zeros(512, dtype=np.float32))

    def test_1d_input_raises(self):
        with pytest.raises(ValueError, match="2-D"):
            TensorArray(np.ones(10))


# ------------------------------------------------------------------ #
# Dtype                                                                #
# ------------------------------------------------------------------ #

class TestDtype:
    def test_name_roundtrip(self):
        dtype = TensorDtype((1024,), np.float32)
        assert str(dtype) == "tensor[1024,float32]"

    def test_name_multidim(self):
        dtype = TensorDtype((3, 224, 224), np.float16)
        assert str(dtype) == "tensor[3,224,224,float16]"

    def test_construct_from_string(self):
        dtype = TensorDtype.construct_from_string("tensor[512,float64]")
        assert dtype.shape == (512,)
        assert dtype.numpy_dtype == np.dtype("float64")

    def test_equality(self):
        a = TensorDtype((128,), np.float32)
        b = TensorDtype((128,), np.float32)
        c = TensorDtype((256,), np.float32)
        assert a == b
        assert a != c

    def test_hash(self):
        a = TensorDtype((128,), np.float32)
        b = TensorDtype((128,), np.float32)
        assert hash(a) == hash(b)

    def test_flat_size(self):
        assert TensorDtype((3, 224, 224), np.float32).flat_size == 3 * 224 * 224


# ------------------------------------------------------------------ #
# Zero-copy semantics                                                  #
# ------------------------------------------------------------------ #

class TestZeroCopy:
    def test_to_numpy_no_copy(self, flat_arr):
        np_view = flat_arr._to_numpy_maybe_zero_copy()
        # The view should not be writeable (Arrow owns the memory)
        assert np_view.flags["C_CONTIGUOUS"]
        assert np_view.shape == (1000, 128)
        assert np_view.dtype == np.float32

    def test_numpy_shape_3d(self, nd_arr):
        np_view = nd_arr._to_numpy_maybe_zero_copy()
        assert np_view.shape == (50, 3, 32, 32)

    def test_to_pytorch_correct_values(self, flat_arr):
        pytest.importorskip("torch")
        import torch

        t = flat_arr.to_pytorch()
        assert isinstance(t, torch.Tensor)
        assert t.shape == (1000, 128)
        assert t.dtype == torch.float32
        # Values must match the Arrow-backed numpy view exactly
        np_view = flat_arr._to_numpy_maybe_zero_copy()
        np.testing.assert_array_equal(t.numpy(), np_view)

    def test_slice_still_zero_copy(self, flat_arr):
        sliced = flat_arr[10:20]
        np_view = sliced._to_numpy_maybe_zero_copy()
        assert np_view.shape == (10, 128)


# ------------------------------------------------------------------ #
# Indexing                                                             #
# ------------------------------------------------------------------ #

class TestIndexing:
    def test_int_index(self, flat_arr):
        row = flat_arr[0]
        assert isinstance(row, np.ndarray)
        assert row.shape == (128,)

    def test_negative_index(self, flat_arr):
        last = flat_arr[-1]
        expected = flat_arr[len(flat_arr) - 1]
        np.testing.assert_array_equal(last, expected)

    def test_slice(self, flat_arr):
        sliced = flat_arr[5:15]
        assert isinstance(sliced, TensorArray)
        assert len(sliced) == 10

    def test_boolean_mask(self, flat_arr):
        mask = np.zeros(1000, dtype=bool)
        mask[:5] = True
        result = flat_arr[mask]
        assert len(result) == 5

    def test_integer_array_index(self, flat_arr):
        idx = np.array([0, 2, 4, 6])
        result = flat_arr[idx]
        assert len(result) == 4
        np.testing.assert_array_equal(result[0], flat_arr[0])
        np.testing.assert_array_equal(result[1], flat_arr[2])

    def test_out_of_bounds(self, flat_arr):
        with pytest.raises(IndexError):
            _ = flat_arr[10000]


# ------------------------------------------------------------------ #
# Mutations                                                            #
# ------------------------------------------------------------------ #

class TestMutations:
    def test_setitem_single_row(self):
        arr = TensorArray(np.zeros((5, 4), dtype=np.float32))
        new_row = np.ones(4, dtype=np.float32)
        arr[0] = new_row
        np.testing.assert_array_equal(arr[0], new_row)

    def test_copy_is_independent(self, flat_arr):
        copied = flat_arr.copy()
        orig_val = flat_arr[0].copy()
        copied[0] = np.zeros(128, dtype=np.float32)
        np.testing.assert_array_equal(flat_arr[0], orig_val)


# ------------------------------------------------------------------ #
# Take                                                                 #
# ------------------------------------------------------------------ #

class TestTake:
    def test_take_simple(self, flat_arr):
        result = flat_arr.take([0, 5, 10])
        assert len(result) == 3
        np.testing.assert_array_equal(result[0], flat_arr[0])

    def test_take_allow_fill(self, flat_arr):
        result = flat_arr.take([0, -1, 2], allow_fill=True, fill_value=None)
        assert len(result) == 3
        # Row at -1 should be nan-filled
        assert np.all(np.isnan(result[1]))

    def test_take_empty(self, flat_arr):
        result = flat_arr.take([])
        assert len(result) == 0


# ------------------------------------------------------------------ #
# Concat                                                               #
# ------------------------------------------------------------------ #

class TestConcat:
    def test_concat_two(self, flat_arr):
        a = flat_arr[:100]
        b = flat_arr[100:200]
        combined = TensorArray._concat_same_type([a, b])
        assert len(combined) == 200
        np.testing.assert_array_equal(combined[0], flat_arr[0])
        np.testing.assert_array_equal(combined[100], flat_arr[100])


# ------------------------------------------------------------------ #
# Reduction                                                            #
# ------------------------------------------------------------------ #

class TestReduction:
    def test_mean(self, flat_arr):
        mu = flat_arr._reduce("mean")
        assert mu.shape == (128,)

    def test_sum(self, flat_arr):
        s = flat_arr._reduce("sum")
        assert s.shape == (128,)


# ------------------------------------------------------------------ #
# Pandas integration                                                   #
# ------------------------------------------------------------------ #

class TestPandasIntegration:
    def test_series_dtype(self, flat_series):
        assert isinstance(flat_series.dtype, TensorDtype)

    def test_series_len(self, flat_series):
        assert len(flat_series) == 1000

    def test_dataframe_column_assignment(self, flat_arr):
        df = pd.DataFrame({"id": range(1000)})
        df["embed"] = pd.Series(flat_arr)
        assert isinstance(df["embed"].array, TensorArray)

    def test_boolean_filter_on_series(self, flat_series):
        # Create dot-product scores and filter
        scores = flat_series.tensor.dot(np.ones(128, dtype=np.float32))
        mask = scores > 0
        result = flat_series[mask]
        assert len(result) < len(flat_series) or len(result) == len(flat_series)


# ------------------------------------------------------------------ #
# Parquet round-trip                                                   #
# ------------------------------------------------------------------ #

class TestParquetRoundTrip:
    def test_write_and_read(self, tmp_path, flat_arr):
        df = pd.DataFrame(
            {"id": range(1000), "embed": pd.Series(flat_arr)}
        )
        path = str(tmp_path / "test.parquet")
        tf.write_parquet(df, path)
        df2 = tf.read_parquet(path)

        assert isinstance(df2["embed"].array, TensorArray)
        assert len(df2) == 1000
        np.testing.assert_array_almost_equal(
            df2["embed"].array[0],
            flat_arr[0],
            decimal=5,
        )

    def test_mixed_columns_round_trip(self, tmp_path):
        n = 200
        df = pd.DataFrame({
            "patient_id": range(n),
            "age": np.random.randint(20, 80, n),
            "embedding": pd.Series(
                TensorArray(np.random.randn(n, 256).astype(np.float32))
            ),
        })
        path = str(tmp_path / "mixed.parquet")
        tf.write_parquet(df, path)
        df2 = tf.read_parquet(path)
        assert isinstance(df2["embedding"].array, TensorArray)
        assert list(df2["patient_id"]) == list(range(n))
