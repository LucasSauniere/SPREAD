"""SPREAD's vendored PSF simulator (spread/psfcraft) against the 2024 paper data.

Progressive reconstruction (paper Fig. recon_quality) recomputes PSFs from estimated coefficients with
this vendored copy, not with upstream PSFcraft. It must give the same PSF as the generator that made
the training data, and it must actually apply the aberrations (risk R-23: with poppy >= 1.1.2 the
Zernike term is silently dropped because only _get_optical_system is overridden).
"""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

from conftest import PAPER_WFE_BUDGET_NM

# Row 10 of the surviving parent NewtonianTelescope_v1_3_N32_P1e5_J28_ChM_W1000nm.hdf5, committed by
# the dataset-generation workflow (prompt 02) so this check runs without the data mount.
FIXTURE = Path(__file__).resolve().parents[1] / "dataset_generation" / "fixtures" / "parent_row_v1_3_w1000nm_row10.json"
RECOMPUTE_REL_TOL = 1e-12  # D-11 / Q-14, approved 2026-11-06


@pytest.fixture(scope="module")
def generator():
    from spread.psfcraft.generator import PSF_Generator
    return PSF_Generator(optics_name="NewtonianTelescope", optics_version="1_3", size_psf=32, N_psfs=1,
                         wfe_budget=PAPER_WFE_BUDGET_NM, source=1e-6)


def test_poppy_pin():
    assert version("poppy") == "1.1.1", "poppy >= 1.1.2 drops the vendored PSFcraft aberrations (R-23)"


def test_vendored_optics_use_paper_pixel_scale(generator):
    # Paper section_3_methods: delta_px = 0.05 arcsec/px, 32x32 detector.
    assert generator.obj.pixelscale == 0.05
    assert generator.obj._get_default_fov() == pytest.approx(0.05 * 32)


def test_vendored_psf_reproduces_2024_parent_row(generator):
    fx = json.loads(FIXTURE.read_text())
    assert fx["optics_version"] == "1_3" and fx["wavelength_m"] == 1e-6
    _, over, det = generator.simulate_single_psf(wfe_budget=np.array(fx["coefficients_m"]),
                                                 source=fx["wavelength_m"])
    assert det.shape == (32, 32)
    assert over.shape == (128, 128)  # 4x oversampling, as in the 2024 parents
    a, b = fx["central_slice"]
    tol = RECOMPUTE_REL_TOL * fx["peak"]
    assert np.abs(det[a:b, a:b] - np.array(fx["central_pixels"])).max() <= tol
    assert abs(det.max() - fx["peak"]) <= tol
    assert abs(det.sum() - fx["sum"]) <= 32 * tol


def test_aberrations_change_the_psf(generator):
    """Guard against R-23: an aberrated PSF must differ from the unaberrated one."""
    fx = json.loads(FIXTURE.read_text())
    _, _, aberrated = generator.simulate_single_psf(wfe_budget=np.array(fx["coefficients_m"]), source=1e-6)
    _, _, perfect = generator.simulate_single_psf(wfe_budget=np.zeros(28), source=1e-6)
    assert np.abs(aberrated - perfect).max() / perfect.max() > 0.1
    # A perfect, centred PSF is symmetric under 180 degree rotation about the array centre.
    assert np.allclose(perfect, perfect[::-1, ::-1], rtol=0, atol=1e-12 * perfect.max())


def _psf(version, coefficients_m):
    from spread.psfcraft.generator import PSF_Generator
    gen = PSF_Generator(optics_name="NewtonianTelescope", optics_version=version, size_psf=32, N_psfs=1,
                        wfe_budget=PAPER_WFE_BUDGET_NM, source=1e-6)
    return gen.simulate_single_psf(wfe_budget=coefficients_m, source=1e-6)[2]


# Noll 4 defocus and 5 astigmatism have radial order n = 2 (even); Noll 7 coma has n = 3 (odd).
EVEN, ODD = [3, 4], [6]


def _mixed_wavefront():
    a = np.zeros(28)
    a[3], a[4], a[6] = 60e-9, -40e-9, 30e-9
    return a


def test_even_order_sign_is_invisible_for_point_symmetric_pupil():
    """Physics behind the FullSym rule (paper tab:conversion_rules; v1_0 has no struts).

    With a point-symmetric pupil P(r) = P(-r), PSF[W](k) = PSF[-W(-r)](k) exactly, because the two
    pupil fields have complex-conjugate Fourier transforms. Writing W = E + O (even and odd parts
    under r -> -r) gives PSF[E + O] = PSF[-E + O]: the signs of all even-n Zernike terms leave no
    trace in the image, so only |a_j| can be learnt for them.
    """
    a = _mixed_wavefront()
    flipped = a.copy()
    flipped[EVEN] *= -1
    psf, psf_flipped = _psf("1_0", a), _psf("1_0", flipped)
    assert np.abs(psf_flipped - psf).max() <= 1e-10 * psf.max()


def test_odd_order_sign_is_visible_for_point_symmetric_pupil():
    # Flipping odd terms gives PSF[E - O] = PSF[W(-r)], the 180-degree-rotated image: a different
    # image, so odd orders are never converted (paper: "1,3,5: no conversion for any N_supports").
    a = _mixed_wavefront()
    flipped = a.copy()
    flipped[ODD] *= -1
    psf, psf_flipped = _psf("1_0", a), _psf("1_0", flipped)
    assert np.abs(psf_flipped - psf).max() > 1e-3 * psf.max()


def test_even_order_sign_is_visible_with_three_struts():
    # Three struts break point symmetry, so the n = 2 sign shows in the image; PartSym therefore keeps
    # n = 2 signed for N_supports = 3 (paper table: n = 2 converted only for even N_supports).
    a = _mixed_wavefront()
    flipped = a.copy()
    flipped[EVEN] *= -1
    psf, psf_flipped = _psf("1_3", a), _psf("1_3", flipped)
    assert np.abs(psf_flipped - psf).max() > 1e-3 * psf.max()


def test_reconstruction_round_trip_on_dataset_psfs(paper_reader, physical_dataset):
    """PSF_Reconstruction (used for paper Fig. recon_quality) maps targets back to the stored PSFs.

    It de-normalizes with max(wfe_budget) = 100 nm, whereas PSF_Reader normalized with the subset's
    empirical maximum (R-12). With targets rescaled to the 100 nm convention the round trip is exact;
    with the reader's targets as they are, coefficients are inflated by 100 nm / max and the PSFs differ.
    """
    from spread.psfcraft import PSF_Reconstruction
    _, weights_m, _ = physical_dataset
    reader = paper_reader()
    x, _, y = reader.preprocess()
    rec = PSF_Reconstruction(reader)
    scale = reader.dict_min_max_mean_std["Y"]["max"] / 100e-9  # empirical max / budget max
    for i in (0, 7):
        exact = rec.reconstruct_psf(y[i] * scale)
        np.testing.assert_allclose(exact, x[i, 0], rtol=0, atol=1e-10)
        as_used = rec.reconstruct_psf(y[i])
        assert np.abs(as_used - x[i, 0]).max() > 1e-6
    assert 0.9 < scale < 1.0


def test_progressive_reconstruction_shape_and_last_step(paper_reader):
    """One PSF per number of Noll terms used (j = 2..k+1); the last uses all 27 targets."""
    from spread.psfcraft import PSF_Reconstruction
    reader = paper_reader()
    _, _, y = reader.preprocess()
    rec = PSF_Reconstruction(reader)
    prog = rec.progressive_reconstructions(y[:2], show_progress=False)
    assert prog.shape == (2, 27, 32, 32)
    np.testing.assert_array_equal(prog[1, -1], rec.reconstruct_psf(y[1]))
