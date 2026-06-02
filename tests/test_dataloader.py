"""
Tests for the PyTorch DataLoader bridge.

Workflow B: Large-scale model benchmarking — simulate 100 WSI feature sets,
15 models, and verify sub-100ms filtering.
"""

import time

import numpy as np
import pandas as pd
import pytest

import tensorframe as tf
from tensorframe.core.extension_array import TensorArray


torch = pytest.importorskip("torch", reason="PyTorch not installed")


@pytest.fixture
def classification_df():
    """Small DataFrame for DataLoader tests."""
    n = 256
    return pd.DataFrame({
        "embed": pd.Series(TensorArray(np.random.randn(n, 512).astype(np.float32))),
        "age":   np.random.randint(20, 80, n).astype(np.float32),
        "label": np.random.randint(0, 2, n),
    })


class TestTensorFrameDataset:
    def test_len(self, classification_df):
        from tensorframe.dataloader.pytorch_bridge import TensorFrameDataset
        ds = TensorFrameDataset(classification_df, ["embed", "age"], "label")
        assert len(ds) == 256

    def test_getitem_shapes(self, classification_df):
        from tensorframe.dataloader.pytorch_bridge import TensorFrameDataset
        ds = TensorFrameDataset(classification_df, ["embed"], "label")
        item = ds[0]
        assert item["embed"].shape == (512,)
        assert item["target"].shape == ()

    def test_feature_shapes(self, classification_df):
        from tensorframe.dataloader.pytorch_bridge import TensorFrameDataset
        ds = TensorFrameDataset(classification_df, ["embed", "age"], "label")
        shapes = ds.get_feature_shapes()
        assert shapes["embed"] == (512,)
        assert shapes["age"] == ()


class TestToDataLoader:
    def test_creates_dataloader(self, classification_df):
        loader = tf.to_pytorch_dataloader(
            classification_df,
            features=["embed"],
            targets="label",
            batch_size=32,
            shuffle=False,
        )
        assert loader is not None

    def test_batch_shapes(self, classification_df):
        loader = tf.to_pytorch_dataloader(
            classification_df,
            features=["embed"],
            targets="label",
            batch_size=32,
            shuffle=False,
        )
        batch = next(iter(loader))
        assert batch["embed"].shape == (32, 512)
        assert batch["target"].shape == (32,)

    def test_full_epoch(self, classification_df):
        loader = tf.to_pytorch_dataloader(
            classification_df,
            features=["embed"],
            targets="label",
            batch_size=64,
            shuffle=False,
        )
        total = sum(b["embed"].shape[0] for b in loader)
        assert total == 256


class TestWorkflowB:
    """
    Workflow B: 100 WSI × 15 architecture features.
    Build the combined frame and verify that filtering by one model's
    features completes in under 100 ms.
    """

    def test_multi_model_filter_speed(self):
        n_slides = 100
        n_models = 15
        feat_dim = 1024

        # Build one column per model
        cols = {"slide_id": list(range(n_slides))}
        for m in range(n_models):
            feats = np.random.randn(n_slides, feat_dim).astype(np.float32)
            cols[f"model_{m}_features"] = pd.Series(TensorArray(feats))

        df = pd.DataFrame(cols)

        # Filter by model_7 feature norm > threshold
        query_model = "model_7_features"
        target_vec = np.random.randn(feat_dim).astype(np.float32)

        start = time.perf_counter()
        scores = df[query_model].tensor.dot(target_vec)
        threshold = float(np.median(scores))
        filtered = df[scores > threshold]
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert len(filtered) > 0
        assert elapsed_ms < 100.0, (
            f"Filtering took {elapsed_ms:.1f} ms, expected < 100 ms"
        )
