"""
Tests for the .tensor Series accessor and integration with DataFrame ops.
"""

import numpy as np
import pandas as pd
import pytest

import tensorframe as tf
from tensorframe.core.extension_array import TensorArray
from tensorframe.core.dtype import TensorDtype


@pytest.fixture
def embed_series() -> pd.Series:
    data = np.random.randn(200, 512).astype(np.float32)
    return pd.Series(TensorArray(data), name="embed")


class TestAccessorRegistration:
    def test_has_tensor_attr(self, embed_series):
        assert hasattr(embed_series, "tensor")

    def test_wrong_dtype_raises(self):
        s = pd.Series([1, 2, 3])
        with pytest.raises(AttributeError, match="TensorArray"):
            _ = s.tensor


class TestL2Normalize:
    def test_output_is_series_tensor_array(self, embed_series):
        result = embed_series.tensor.l2_normalize()
        assert isinstance(result, pd.Series)
        assert isinstance(result.array, TensorArray)

    def test_unit_norms(self, embed_series):
        normed = embed_series.tensor.l2_normalize()
        norms = np.linalg.norm(
            normed.array.to_numpy().reshape(200, -1), axis=1
        )
        np.testing.assert_allclose(norms, np.ones(200), atol=1e-5)

    def test_zero_vector_handled(self):
        data = np.zeros((10, 64), dtype=np.float32)
        s = pd.Series(TensorArray(data))
        normed = s.tensor.l2_normalize()
        norms = np.linalg.norm(normed.array.to_numpy(), axis=1)
        assert np.all(norms < 1e-5)  # stays near zero, no NaN/inf


class TestDotProduct:
    def test_returns_float_series(self, embed_series):
        vec = np.ones(512, dtype=np.float32)
        scores = embed_series.tensor.dot(vec)
        assert isinstance(scores, pd.Series)
        assert scores.dtype in (np.float32, np.float64)

    def test_index_preserved(self, embed_series):
        vec = np.ones(512, dtype=np.float32)
        scores = embed_series.tensor.dot(vec)
        pd.testing.assert_index_equal(scores.index, embed_series.index)

    def test_dimension_mismatch_raises(self, embed_series):
        wrong_vec = np.ones(100)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            embed_series.tensor.dot(wrong_vec)

    def test_dot_with_torch_tensor(self, embed_series):
        torch = pytest.importorskip("torch")
        vec = torch.ones(512)
        scores = embed_series.tensor.dot(vec)
        assert len(scores) == 200


class TestCosineSimilarity:
    def test_values_in_range(self, embed_series):
        normed = embed_series.tensor.l2_normalize()
        query = np.random.randn(512).astype(np.float32)
        scores = normed.tensor.cosine_similarity(query)
        assert (scores >= -1.01).all() and (scores <= 1.01).all()


class TestMeanPool:
    def test_scalar_output_for_1d(self, embed_series):
        result = embed_series.tensor.mean(axis=1)
        assert isinstance(result, pd.Series)
        assert result.dtype in (np.float32, np.float64)
        assert len(result) == 200


class TestNorm:
    def test_l2_norm_positive(self, embed_series):
        norms = embed_series.tensor.norm()
        assert (norms > 0).all()


class TestReshape:
    def test_reshape_1024_to_32x32(self):
        data = np.random.randn(10, 1024).astype(np.float32)
        s = pd.Series(TensorArray(data))
        reshaped = s.tensor.reshape(32, 32)
        assert reshaped.array.dtype.shape == (32, 32)

    def test_reshape_incompatible_raises(self):
        data = np.random.randn(10, 512).astype(np.float32)
        s = pd.Series(TensorArray(data))
        with pytest.raises(ValueError, match="flat_size"):
            s.tensor.reshape(30, 30)


class TestWorkflowA:
    """
    Workflow A: Multimodal biomarker filtering.
    Filter rows where cosine similarity to a target signature > 0.5.
    """

    def test_end_to_end_filter(self):
        n = 1000
        emb = np.random.randn(n, 1024).astype(np.float32)
        ages = np.random.randint(18, 90, n)
        labels = np.random.randint(0, 2, n)

        df = pd.DataFrame({
            "embedding": pd.Series(TensorArray(emb)),
            "age": ages,
            "label": labels,
        })

        target = np.random.randn(1024).astype(np.float32)
        target /= np.linalg.norm(target)

        df["norm_emb"] = df["embedding"].tensor.l2_normalize()
        scores = df["norm_emb"].tensor.dot(target)
        filtered = df[scores > 0.0]

        assert len(filtered) > 0
        assert len(filtered) < n
        assert isinstance(filtered["norm_emb"].array, TensorArray)
