"""Shared fixtures for the SPREAD characterization tests.

These tests pin the behaviour of the research code as it is on branch ``poc`` before any refactor
(prompt 03 of the release plan). Where the current behaviour is a known defect, the test asserts the
*desired* behaviour and is marked ``xfail(strict=True)`` with the risk-register ID, so a fix turns it
into an unexpected pass that must be acknowledged by removing the marker.

No test reads private data or needs a GPU. Datasets are tiny HDF5 files written with the schema of the
2024 paper parents (``release/datasets/schema.md``), from PSFs computed by SPREAD's vendored PSFcraft.
"""
import os
import tempfile

# spread.data_utils evaluates os.path.join(GLOBAL_PATH, ...) at import time on CPU hosts and raises
# TypeError when the variable is unset (risk R-06). Point it at an empty directory before any test
# imports spread; tests that read data patch spread.data_utils.global_path to their own tmp_path.
os.environ.setdefault("GLOBAL_PATH", tempfile.mkdtemp(prefix="spread-tests-global-"))
os.environ.setdefault("MPLBACKEND", "Agg")

import h5py
import numpy as np
import pytest
import torch

# Paper configuration (spread-paper section_2_theory.tex, Eq. of the WFE budget; 28 Noll terms).
PAPER_WFE_BUDGET_NM = [0, 100, 100, 50, 50, 50, 36, 36, 36, 36, 18, 18, 18, 18, 18,
                       9, 9, 9, 9, 9, 9, 5, 5, 5, 5, 5, 5, 5]
PAPER_WAVELENGTH_M = 1e-6
PAPER_OPTICS_VERSION = "1_3"
PAPER_FILENAME = "NewtonianTelescope_v1_3_N32_P1e5_J28_ChM_W1000nm.hdf5"


def write_parent_like_file(path, psfs, psfs_oversamp, weights_m, psf_wo_aberration,
                           wavelength_m=PAPER_WAVELENGTH_M, budget_nm=PAPER_WFE_BUDGET_NM):
    """Write an HDF5 file with the 2024 paper-parent schema (inventory §6, schema.md).

    Reproduces the parents' mislabelled ``wavelength`` unit (value in metres, attribute
    'nanometers'), because SPREAD reads the value as it is stored.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n = psfs.shape[0]
    with h5py.File(path, "w") as f:
        data = f.create_group("DATA")
        data["all_psfs"] = psfs.astype(np.float64)
        data["all_psfs_oversamp"] = psfs_oversamp.astype(np.float64)
        data["all_weights"] = weights_m.astype(np.float64)
        meta = f.create_group("METADATA")
        meta["PSF_wo_aberration"] = psf_wo_aberration.astype(np.float32)
        meta["chromatism"] = np.bytes_("mono")
        meta["max_J"] = len(budget_nm)
        meta["max_J"].attrs["unit"] = "Noll index"
        meta["n_orders"] = len(budget_nm)
        meta["n_orders"].attrs["unit"] = "Noll index"
        meta["n_psfs"] = n
        meta["size_psf"] = psfs.shape[-1]
        meta["wavelength"] = wavelength_m
        meta["wavelength"].attrs["unit"] = "nanometers"
        meta["wfe_budget"] = np.asarray(budget_nm, dtype=np.int64)
        meta["wfe_budget"].attrs["unit"] = "nanometers"


@pytest.fixture(scope="session")
def physical_dataset(tmp_path_factory):
    """40 real PSFs of the paper optics (v1_3, 1000 nm), as a GLOBAL_PATH tree.

    Coefficients are drawn U(-B, +B) in metres with a fixed seed, like PSFcraft's sampler. PSFs are
    computed with SPREAD's vendored PSFcraft, which reproduces the 2024 parents to 2e-16 of peak
    (test_psf_physics.py). Returns (global_path, weights_m, psfs).
    """
    from spread.psfcraft.generator import PSF_Generator

    root = tmp_path_factory.mktemp("global_path")
    rng = np.random.default_rng(20261107)
    budget_m = np.asarray(PAPER_WFE_BUDGET_NM) * 1e-9
    n = 40
    weights = rng.uniform(-budget_m, budget_m, size=(n, len(budget_m)))
    gen = PSF_Generator(optics_name="NewtonianTelescope", optics_version=PAPER_OPTICS_VERSION,
                        size_psf=32, N_psfs=n, wfe_budget=PAPER_WFE_BUDGET_NM,
                        source=PAPER_WAVELENGTH_M)
    over, det = [], []
    for w in weights:
        _, o, d = gen.simulate_single_psf(wfe_budget=w, source=PAPER_WAVELENGTH_M)
        over.append(o)
        det.append(d)
    _, o0, _ = gen.simulate_single_psf(wfe_budget=np.zeros(len(budget_m)), source=PAPER_WAVELENGTH_M)
    path = root / "PSFCraft" / "NewtonianTelescope" / f"v{PAPER_OPTICS_VERSION}" / PAPER_FILENAME
    write_parent_like_file(path, np.stack(det), np.stack(over), weights, o0)
    return root, weights, np.stack(det)


@pytest.fixture
def use_global_path(monkeypatch):
    """Point spread.data_utils at a data root for one test (data paths are read at call time)."""
    import spread.data_utils as du

    def _set(root):
        monkeypatch.setattr(du, "global_path", str(root))
    return _set


@pytest.fixture
def paper_reader(physical_dataset, use_global_path):
    """A PSF_Reader built like runs/spread/1_Train_all.py, on the tiny physical dataset (scale=1)."""
    import spread
    root, _, _ = physical_dataset
    use_global_path(root)

    def _make(**kwargs):
        args = dict(oversampled=False, scale=1, wavelength="1000", optics_version=PAPER_OPTICS_VERSION,
                    use_absolution=False, full_absolution_even=False, N_orders=28)
        args.update(kwargs)
        return spread.PSF_Reader(**args)
    return _make


@pytest.fixture(autouse=True)
def _single_thread_torch():
    """Fix the intra-op thread count so seeded comparisons are run under one known setting (R-25)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
