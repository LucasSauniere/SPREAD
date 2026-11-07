"""PSF_Reader: dataset naming, HDF5 schema, subsampling and normalization (workflow-map stage 2).

The paper (section_3_methods) states: 100,000 PSFs per dataset, 10,000 used, PSFs min-max normalized
per dataset, coefficients max-normalized, piston dropped (27 targets for J = 28).
"""
import numpy as np
import pytest
import torch

from conftest import PAPER_FILENAME, PAPER_WFE_BUDGET_NM, write_parent_like_file


def test_filemaker_builds_paper_dataset_name():
    from spread.data_utils import filemaker
    params, name = filemaker(optics_version="1_3", psf_size="32", num_psfs="1e5", N_orders="28",
                             chromatism="mono", wavelength="1000")
    assert name == PAPER_FILENAME
    assert params["chromatism"] == "M"


def test_reader_resolves_path_under_global_path(paper_reader, physical_dataset):
    root, _, _ = physical_dataset
    reader = paper_reader()
    assert reader.filepath == str(root / "PSFCraft" / "NewtonianTelescope" / "v1_3" / PAPER_FILENAME)


def test_missing_dataset_raises(tmp_path, use_global_path):
    import spread
    use_global_path(tmp_path)
    with pytest.raises(FileNotFoundError):
        spread.PSF_Reader(optics_version="1_3", wavelength="1000", N_orders=28)


def test_metadata_is_loaded_as_stored(paper_reader):
    reader = paper_reader()
    assert reader.max_J == 28
    assert reader.N_orders == 27  # max_J - min_J: piston is not a target
    assert reader.size_psf == 32 and reader.n_psfs == 40
    assert reader.chromatism == "mono"
    # Stored in metres although labelled 'nanometers' (R-11); SPREAD uses the value as metres.
    assert reader.source == 1e-6
    assert list(reader.wfe_budget) == PAPER_WFE_BUDGET_NM


def test_scale_takes_every_int_one_over_scale_th_row(tmp_path, use_global_path):
    """scale = 0.1 keeps rows 0, 10, 20, ...: the paper's 10,000 of 100,000 (data_utils.py:550)."""
    import spread
    n = 100
    psfs = np.arange(n, dtype=np.float64)[:, None, None] * np.ones((1, 32, 32))
    weights = np.arange(n, dtype=np.float64)[:, None] * np.ones((1, 28)) * 1e-9
    path = tmp_path / "PSFCraft" / "NewtonianTelescope" / "v1_3" / PAPER_FILENAME
    write_parent_like_file(path, psfs, np.zeros((n, 4, 4)), weights, np.zeros((4, 4)))
    use_global_path(tmp_path)
    reader = spread.PSF_Reader(optics_version="1_3", wavelength="1000", N_orders=28, scale=0.1)
    got_psfs, got_weights = reader.get_psfs_weights()
    np.testing.assert_array_equal(got_psfs[:, 0, 0], np.arange(0, n, 10))
    np.testing.assert_array_equal(got_weights[:, 0], np.arange(0, n, 10) * 1e-9)


def test_preprocess_shapes_and_normalization(paper_reader, physical_dataset):
    _, weights_m, psfs = physical_dataset
    reader = paper_reader()
    x, noisy, y = reader.preprocess()
    assert noisy is None
    assert x.shape == (40, 1, 32, 32) and x.dtype == np.float64
    assert y.shape == (40, 27)
    # PSFs: min-max over the whole subset (train + val + test together, R-12), not per image.
    np.testing.assert_array_equal(x[:, 0], (psfs - psfs.min()) / (psfs.max() - psfs.min()))
    assert x.min() == 0.0 and x.max() == 1.0
    # Coefficients: piston dropped, divided by the subset's largest *signed* value (not |max| nor the
    # 100 nm budget), so the most negative coefficient can lie below -1.
    w = weights_m[:, 1:]
    np.testing.assert_array_equal(y, w / w.max())
    assert reader.dict_min_max_mean_std["Y"]["max"] == w.max()
    assert reader.dict_min_max_mean_std["X"]["min"] == psfs.min()


def test_normalization_constant_is_empirical_not_budget(paper_reader, physical_dataset):
    """R-12: the nm conversion sqrt(MSE) * 100 used for figures assumes max = 100 nm exactly."""
    _, weights_m, _ = physical_dataset
    reader = paper_reader()
    reader.preprocess()
    ymax_nm = reader.dict_min_max_mean_std["Y"]["max"] * 1e9
    assert ymax_nm < max(PAPER_WFE_BUDGET_NM)
    assert ymax_nm == pytest.approx(weights_m[:, 1:].max() * 1e9)


def test_get_dataset_tensors_are_float32(paper_reader):
    ds = paper_reader().get_dataset()
    x, y = ds.tensors
    assert x.dtype == torch.float32 and y.dtype == torch.float32
    assert tuple(x.shape) == (40, 1, 32, 32) and tuple(y.shape) == (40, 27)


def test_add_noise_uses_global_numpy_rng_and_clips(paper_reader):
    reader = paper_reader()
    x, _, _ = reader.preprocess()
    np.random.seed(3)
    a = reader.add_noise(x, 0.1)
    np.random.seed(3)
    b = reader.add_noise(x, 0.1)
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 1


def test_model_path_naming(paper_reader, physical_dataset):
    """get_model_path names checkpoints <Task>[_<Sym>]_Res32_<dataset>.pth under PSFZerNet/.

    The lost paper checkpoints used an older scheme (ZerNetNoSym_..., no _Res32; inventory §7.2).
    """
    root, _, _ = physical_dataset
    base = root / "PSFZerNet" / "NewtonianTelescope" / "v1_3"
    stem = PAPER_FILENAME.replace(".hdf5", ".pth")
    assert paper_reader().get_model_path("Diffusion") == str(base / f"Diffusion_Res32_{stem}")
    assert paper_reader().get_model_path("ZerNet") == str(base / f"ZerNet_NoSym_Res32_{stem}")
    assert (paper_reader(use_absolution=True).get_model_path("ZerNet_eps")
            == str(base / f"ZerNet_eps_PartSym_Res32_{stem}"))
    assert (paper_reader(use_absolution=True, full_absolution_even=True).get_model_path("StepNet")
            == str(base / f"StepNet_Res32_{stem}"))
    with pytest.raises(ValueError):
        paper_reader(full_absolution_even=True).get_model_path("ZerNet")


def test_predictions_path_depends_on_directory_depth(paper_reader, physical_dataset):
    """get_predictions_path keeps the first 4 '/'-components of the data path (R-06)."""
    root, _, _ = physical_dataset
    reader = paper_reader()
    parts = reader.filepath.split("/")
    expected = "/".join(parts[:4] + ["spread", "estimations", "NoSym_" + PAPER_FILENAME])
    assert reader.get_predictions_path() == expected
    # Correct only when GLOBAL_PATH has exactly 3 components (e.g. /mnt/cppm_fs_dispers/data).
    assert not reader.get_predictions_path().startswith(str(root))
