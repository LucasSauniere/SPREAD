"""Train/validation/test split (risk R-09, decisions D-08, D-15, D-20 stage 1: exact).

The paper scripts call torch.manual_seed(1), build a PSF_Reader with scale=0.1 and immediately call
get_dataloaders(proportions=[0.8, 0.1, 0.1]). The split is torch.utils.data.random_split on the
global torch generator. It depends only on the dataset length and the torch version, not on the data.
get_dataloaders returns (train, test, val); every caller unpacks (train, val, test), so the second
subset is used for validation and the third as the test set.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import random_split

BASELINE = json.loads((Path(__file__).parent / "baseline_values.json").read_text())


def _sha256(indices):
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def test_reader_split_is_random_split_on_global_rng(paper_reader):
    """No RNG is consumed between the seed and the split inside PSF_Reader (with noise_level=None)."""
    reader = paper_reader()
    torch.manual_seed(1)
    train, second, third = reader.get_dataloaders(batch_size=8, proportions=[0.8, 0.1, 0.1], shuffle=True)
    torch.manual_seed(1)
    ref = random_split(range(40), [32, 4, 4])
    assert [len(dl.dataset) for dl in (train, second, third)] == [32, 4, 4]
    for got, want in zip((train, second, third), ref):
        assert list(got.dataset.indices) == list(want.indices)
    # Evaluation loaders keep subset order (shuffle=False): S/N values are assigned in this order.
    assert torch.equal(torch.cat([b[0] for b in third]), third.dataset[:][0])


def test_split_sizes_and_remainder_go_to_train(paper_reader):
    reader = paper_reader()
    torch.manual_seed(1)
    loaders = reader.get_dataloaders(batch_size=8, proportions=[0.7, 0.15, 0.1])
    # int(0.15*40) = 6, int(0.1*40) = 4, remainder 2 is added to train
    assert [len(dl.dataset) for dl in loaders] == [30, 6, 4]
    assert reader.num_samples_train == 28  # recorded *before* the remainder is added


def test_two_way_split_when_third_proportion_is_zero(paper_reader):
    loaders = paper_reader().get_dataloaders(batch_size=8, proportions=[0.8, 0.2, 0])
    assert len(loaders) == 2


def test_paper_split_indices_are_pinned():
    """The 10,000-sample paper split under torch 2.3.1, recorded as SHA-256 of int64 indices.

    This is the split every paper model is evaluated on, provided the original runs used a torch
    version with the same randperm stream (unverified, D-08). Indices are positions in the 10k
    subset; parent-file row = 10 * index.
    """
    ref = BASELINE["paper_split"]
    assert torch.__version__.split("+")[0] == ref["torch_version"], "split stream is torch-version specific"
    torch.manual_seed(1)
    train, second, third = random_split(range(10000), [8000, 1000, 1000])
    for name, subset in (("train", train), ("val_second_subset", second), ("test_third_subset", third)):
        entry = ref[name]
        assert len(subset) == entry["size"]
        assert list(subset.indices[:5]) == entry["first_indices"]
        assert _sha256(subset.indices) == entry["sha256_int64"]
    all_idx = np.concatenate([train.indices, second.indices, third.indices])
    assert np.array_equal(np.sort(all_idx), np.arange(10000))


@pytest.mark.xfail(strict=True, reason="R-09: get_dataloaders returns (train, test, val); callers read it as (train, val, test)")
def test_return_order_matches_caller_names(paper_reader):
    reader = paper_reader()
    torch.manual_seed(1)
    # Documented order of proportions: [train, test, val]. Here test share = 6, val share = 2.
    returned = reader.get_dataloaders(batch_size=8, proportions=[0.8, 0.15, 0.05])
    # Callers do `train, val, test = ...`; the names should get the matching shares.
    _, val, test = returned
    assert len(val.dataset) == 2 and len(test.dataset) == 6
