import json

import numpy as np
import pytest
import torch

from ecgxai.data.dataset import PTBXLDataset, get_dataloaders


@pytest.mark.parametrize("variant", ["raw", "filt"])
def test_dataset_returns_float32_and_matches_manual_normalization(prepared_data, variant):
    path = prepared_data.processed_dir
    dataset = PTBXLDataset(path, "val", variant, return_ids=True)
    x, y, ecg_id = dataset[0]
    assert ecg_id == 10
    assert x.shape == (12, 1000) and x.dtype == torch.float32
    assert y.shape == (5,) and y.dtype == torch.float32
    signal = np.load(path / f"val_X_{variant}.npy")[0]
    stats = json.loads((path / f"norm_stats_{variant}.json").read_text(encoding="utf-8"))
    expected = (signal - np.array(stats["mean"])[:, None]) / np.array(stats["std"])[:, None]
    np.testing.assert_allclose(x.numpy(), expected.astype(np.float32))
    plain, labels = PTBXLDataset(path, "val", variant, normalize=False)[0]
    np.testing.assert_array_equal(plain.numpy(), signal)
    np.testing.assert_array_equal(labels.numpy(), np.load(path / "val_y.npy")[0])


def test_dataloaders_only_shuffle_train_with_config_seed(prepared_data, pipeline_config_path):
    train, val, test = get_dataloaders(pipeline_config_path, batch_size=2)
    again, _, _ = get_dataloaders(pipeline_config_path, batch_size=2)
    assert list(train.sampler) == list(again.sampler)
    assert list(val.sampler) == [0]
    assert list(test.sampler) == [0, 1]
    for loader, n in [(train, 2), (val, 1), (test, 2)]:
        x, y = next(iter(loader))
        assert x.shape == (n, 12, 1000)
        assert y.shape == (n, 5)
