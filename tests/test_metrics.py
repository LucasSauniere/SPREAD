"""Losses and image metrics, checked against analytic values."""
import numpy as np
import pytest
import torch

from spread.pytorch_utils import RMSELoss
from spread.utils import (compute_centroid, compute_encircled_energy, compute_fwhm, compute_persample_error,
                          compute_psnr, compute_strehl_ratio, to_numpy)


def gaussian(sigma, size=32, center=(15.5, 15.5)):
    y, x = np.indices((size, size))
    return np.exp(-((x - center[1]) ** 2 + (y - center[0]) ** 2) / (2 * sigma ** 2))


def test_rmse_loss_is_root_of_mse():
    a, b = torch.randn(10, 27), torch.randn(10, 27)
    assert RMSELoss()(a, b).item() == pytest.approx(torch.sqrt(torch.mean((a - b) ** 2)).item(), rel=1e-6)


def test_coefficient_rmse_in_nm_convention():
    """Figures convert normalized RMSE to nm by * 100 (max budget). Exact when y is divided by 100 nm."""
    rng = np.random.default_rng(0)
    err_nm = rng.normal(0, 7.0, size=(1000, 27))
    rmse_norm = RMSELoss()(torch.from_numpy(err_nm / 100), torch.zeros(1000, 27)).item()
    assert rmse_norm * 100 == pytest.approx(np.sqrt(np.mean(err_nm ** 2)), rel=1e-12)


@pytest.mark.parametrize("mode,func", [("rmse", lambda d: np.sqrt(np.mean(d ** 2, axis=(1, 2)))),
                                       ("mse", lambda d: np.mean(d ** 2, axis=(1, 2))),
                                       ("mae", lambda d: np.mean(np.abs(d), axis=(1, 2)))])
def test_persample_error(mode, func):
    rng = np.random.default_rng(1)
    a, b = rng.random((5, 8, 8)), rng.random((5, 8, 8))
    np.testing.assert_allclose(compute_persample_error(a, b, mode), func(a - b))
    with pytest.raises(ValueError):
        compute_persample_error(a, b, "max")


def test_psnr_of_known_mse():
    x = torch.zeros(16, 16)
    y = x + 0.1
    assert compute_psnr(x, y) == pytest.approx(20.0, abs=1e-5)  # 20 log10(1 / 0.1)
    assert compute_psnr(x, x) == float("inf")


def test_centroid_and_encircled_energy_of_gaussian():
    g = gaussian(2.0, center=(12.0, 18.0))
    np.testing.assert_allclose(compute_centroid(g), [18.0, 12.0], atol=1e-9)  # (x, y)
    # 2D Gaussian: EE(r) = 1 - exp(-r^2 / 2 sigma^2). Whole pixels are counted, so use a wide PSF.
    wide = gaussian(5.0, size=64, center=(32.0, 32.0))
    assert compute_encircled_energy(wide, 5.0 * 1.1774) == pytest.approx(0.5, abs=0.03)
    radii = [1, 2, 4, 8, 16]
    ee = [compute_encircled_energy(wide, r) for r in radii]
    assert all(b >= a for a, b in zip(ee, ee[1:]))
    assert compute_encircled_energy(g, 15) == pytest.approx(1.0, abs=1e-6)


def test_strehl_ratio_is_peak_ratio():
    g = gaussian(2.0)
    assert compute_strehl_ratio(g, 0.5 * g) == pytest.approx(0.5)


def test_to_numpy():
    assert isinstance(to_numpy(torch.ones(2)), np.ndarray)
    assert isinstance(to_numpy([1, 2]), np.ndarray)


@pytest.mark.xfail(strict=True, reason="R-28: compute_fwhm needs two roots of the radial profile, which has one; "
                                       "returns NaN for any centred PSF. Not used by paper figures.")
def test_fwhm_of_gaussian():
    sigma = 2.0
    assert compute_fwhm(gaussian(sigma, center=(16, 16))) == pytest.approx(2 * np.sqrt(2 * np.log(2)) * sigma, rel=0.1)
