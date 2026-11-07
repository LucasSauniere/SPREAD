"""Symmetry preprocessing ("absolution") against the paper's conversion rules.

spread-paper section_3_methods.tex, tab:conversion_rules (PartSym):
    n = 1, 3, 5: no conversion for any N_supports
    n = 2:       convert for even N_supports
    n = 4:       convert for N_supports in {0, 1, 2, 4, 6}
    n = 6:       convert for all N_supports
FullSym: all even radial orders converted. NoSym: nothing converted.
Targets are Noll j = 2..28 (piston dropped), i.e. radial orders n = 1..6.
"""
import numpy as np
import pytest
import torch

from spread.data_utils import absolution_coefs


def noll_radial_order(j):
    n = 0
    while (n + 1) * (n + 2) // 2 < j:
        n += 1
    return n


RADIAL_ORDERS = np.array([noll_radial_order(j) for j in range(2, 29)])  # 27 targets


def paper_partsym_converts(n, n_supports):
    if n in (1, 3, 5):
        return False
    if n == 2:
        return n_supports % 2 == 0
    if n == 4:
        return n_supports in (0, 1, 2, 4, 6)
    if n == 6:
        return True
    raise ValueError(n)


def converted_mask(version, full):
    coefs = -np.ones((1, 27))
    return absolution_coefs(coefs, optics_version=version, full_absolution_even=full)[0] > 0


def test_radial_orders_of_targets():
    assert np.bincount(RADIAL_ORDERS).tolist() == [0, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("n_supports", range(8))
def test_partsym_matches_paper_table(n_supports):
    expected = np.array([paper_partsym_converts(n, n_supports) for n in RADIAL_ORDERS])
    np.testing.assert_array_equal(converted_mask(f"1_{n_supports}", full=False), expected)


@pytest.mark.parametrize("n_supports", range(8))
def test_fullsym_converts_all_even_orders(n_supports):
    expected = RADIAL_ORDERS % 2 == 0
    np.testing.assert_array_equal(converted_mask(f"1_{n_supports}", full=True), expected)


def test_conversion_is_abs_on_selected_columns_only():
    rng = np.random.default_rng(0)
    coefs = rng.uniform(-1, 1, size=(50, 27))
    out = absolution_coefs(coefs, optics_version="1_4")
    mask = converted_mask("1_4", full=False)
    np.testing.assert_array_equal(out[:, mask], np.abs(coefs[:, mask]))
    np.testing.assert_array_equal(out[:, ~mask], coefs[:, ~mask])


def test_numpy_and_torch_paths_agree():
    rng = np.random.default_rng(1)
    coefs = rng.uniform(-1, 1, size=(10, 27)).astype(np.float32)
    out_np = absolution_coefs(coefs, optics_version="1_2", full_absolution_even=True)
    out_t = absolution_coefs(torch.from_numpy(coefs), optics_version="1_2", full_absolution_even=True)
    np.testing.assert_array_equal(out_np, out_t.numpy())


def test_version_without_underscore_assumes_three_supports():
    np.testing.assert_array_equal(converted_mask("2", full=False), converted_mask("1_3", full=False))


def test_reader_applies_symmetry_after_normalization(paper_reader, physical_dataset):
    _, weights_m, _ = physical_dataset
    plain = paper_reader().preprocess()[2]
    part = paper_reader(use_absolution=True).preprocess()[2]
    full = paper_reader(use_absolution=True, full_absolution_even=True).preprocess()[2]
    np.testing.assert_array_equal(part, absolution_coefs(plain, optics_version="1_3"))
    np.testing.assert_array_equal(full, absolution_coefs(plain, optics_version="1_3", full_absolution_even=True))
    # For v1_3 PartSym only n = 6 (Noll 22..28) is converted.
    assert converted_mask("1_3", full=False).sum() == 7
