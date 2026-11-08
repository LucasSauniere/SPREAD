"""Diffusion schedule, forward/reverse steps and S/N <-> timestep mapping.

Paper appendix timestep_from_SNR.tex: cosine schedule alpha_bar(t) = f(t)/f(0), s = 8e-3,
S/N(t) = alpha_bar / (1 - alpha_bar), and the closed-form inverse t(S/N) (Eq. snr_to_t_final).
"""
import json
from math import pi
from pathlib import Path

import numpy as np
import pytest
import torch

from spread.denoiser import build_beta_schedule, list_beta_schedules
from spread.denoiser.diffusion import GaussianDiffusion
from spread.denoiser.utils import SNR_to_t, generate_SNR_sampling

BASELINE = json.loads((Path(__file__).parent / "baseline_values.json").read_text())
T = 1000
S = 8e-3


def f_cos(t_cont):
    return np.cos((t_cont + S) / (1 + S) * pi / 2) ** 2


@pytest.fixture(scope="module")
def sched():
    return build_beta_schedule(timesteps=T, type="cosine")


def test_available_schedules():
    assert set(list_beta_schedules()) == {"linear", "cosine", "hyperbolic"}
    with pytest.raises(ValueError):
        build_beta_schedule(10, "sigmoid")


def test_constants_dtype_and_shape(sched):
    for key, value in sched.items():
        if key == "timesteps":
            assert value.dtype == torch.float64 and value.shape == (T + 1,)
        else:
            assert value.dtype == torch.float32 and value.shape == (T,), key


def test_index_k_holds_alpha_bar_at_continuous_t_k_plus_1(sched):
    """alphas_cumprod[k] = f((k+1)/T) / f(0): array index k is diffusion time t = k + 1.

    Agreement is to float32 accumulation error, except at the last index where beta is clamped to
    0.999 (the unclamped value is 1).
    """
    k = np.arange(T)
    expected = f_cos((k + 1) / T) / f_cos(0.0)
    ac = sched["alphas_cumprod"].double().numpy()
    np.testing.assert_allclose(ac[:-1], expected[:-1], rtol=2e-4, atol=1e-9)
    assert sched["betas"][-1].item() == pytest.approx(0.999)
    assert np.all(np.diff(ac) < 0)
    assert np.all((sched["betas"].numpy() > 0) & (sched["betas"].numpy() <= 0.999))


def test_derived_constants_are_consistent(sched):
    ac = sched["alphas_cumprod"]
    torch.testing.assert_close(sched["SNR"], ac / (1 - ac))
    torch.testing.assert_close(sched["sqrt_alphas_cumprod"] ** 2, ac)
    torch.testing.assert_close(sched["alphas_cumprod_prev"][1:], ac[:-1])
    assert sched["alphas_cumprod_prev"][0].item() == 1.0
    assert sched["posterior_variance"][0].item() == 0.0


def test_schedule_baseline_values(sched):
    for key, value in BASELINE["cosine_schedule_T1000"].items():
        if key.startswith("_"):
            continue
        name, idx = key[:-1].split("[")
        assert sched[name][int(idx)].item() == pytest.approx(value, rel=1e-6), key


def test_q_sample_is_variance_preserving_interpolation(sched):
    diff = GaussianDiffusion(denoiser=None, constants_dict=sched, num_timesteps=T, device="cpu")
    x0 = torch.rand(4, 1, 32, 32)
    eps = torch.randn_like(x0)
    t = torch.tensor([0, 10, 500, 999])
    xt = diff.q_sample(x0, t, noise=eps)
    a = sched["sqrt_alphas_cumprod"][t].view(-1, 1, 1, 1)
    b = sched["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)
    torch.testing.assert_close(xt, a * x0 + b * eps)
    torch.testing.assert_close(a ** 2 + b ** 2, torch.ones_like(a))


def test_p_sample_adds_no_noise_at_index_zero(sched):
    diff = GaussianDiffusion(denoiser=None, constants_dict=sched, num_timesteps=T, device="cpu")
    xt = torch.rand(3, 1, 8, 8)
    eps_hat = torch.randn_like(xt)
    t = torch.tensor([0, 0, 0])
    torch.manual_seed(0)
    a = diff.p_sample(xt, eps_hat, t)
    torch.manual_seed(1)
    b = diff.p_sample(xt, eps_hat, t)
    torch.testing.assert_close(a, b)
    mean = (xt - sched["betas"][0] * eps_hat / sched["sqrt_one_minus_alphas_cumprod"][0]) * sched["sqrt_recip_alphas"][0]
    torch.testing.assert_close(a, mean)


def test_snr_to_t_inverts_the_continuous_schedule():
    t_cont = torch.linspace(0.01, 0.99, 99, dtype=torch.float64)
    ab = torch.from_numpy(f_cos(t_cont.numpy()) / f_cos(0.0))
    torch.testing.assert_close(SNR_to_t(ab / (1 - ab)), t_cont, rtol=0, atol=1e-6)


def test_snr_to_t_of_discrete_snr_is_index_plus_one(sched):
    """Mapping SNR[k] back with the continuous formula gives t*T = k + 1: index k is time k + 1.

    This is why generate_SNR_sampling subtracts one (D-22, R-26).
    """
    k = torch.arange(10, 990)
    t_scaled = SNR_to_t(sched["SNR"][k]) * T
    torch.testing.assert_close(t_scaled - k, torch.ones_like(t_scaled), rtol=0, atol=5e-3)


def _reference_timesteps(min_snr, max_snr, n):
    snrs = 10.0 ** np.linspace(np.log10(min_snr), np.log10(max_snr), n)[::-1]
    a = np.cos(np.pi / (2 * (1 + 1 / S)))
    t = (2 * (1 + S) * np.arccos(a * np.sqrt(snrs / (1 + snrs))) / np.pi - S) * T
    return snrs, t


def test_evaluation_timesteps_match_float64_reference():
    """S/N grid of runs/spread/2_Test.py: 1,000 test PSFs, S/N log-spaced from 1e4 down to 1."""
    snrs, ts = generate_SNR_sampling(min_snr=1, max_snr=1e4, num_timesteps=T, num_samples=1000)
    ref_snrs, ref_t = _reference_timesteps(1, 1e4, 1000)
    np.testing.assert_allclose(snrs.numpy(), ref_snrs, rtol=1e-5)
    assert ts.dtype == torch.int64
    assert torch.all(ts[1:] >= ts[:-1])
    # D-22: index = floor(t*T) - 1 (round down, as for StepNet), computed in float64
    ref = np.clip(np.floor(ref_t).astype(np.int64) - 1, 0, T - 1)
    np.testing.assert_array_equal(ts.numpy(), ref)
    base = BASELINE["evaluation_timesteps_snr_1_to_1e4_n1000"]
    assert (int(ts.min()), int(ts.max()), int(ts.sum())) == (base["min"], base["max"], base["sum"])


def test_assigned_index_is_the_last_step_not_after_t(sched):
    """Each target S/N gets the latest schedule step whose diffusion time k + 1 is <= t(S/N)*T (round
    down, D-22): never noisier than requested, and less than one step cleaner."""
    snrs, ts = generate_SNR_sampling(min_snr=1, max_snr=1e4, num_timesteps=T, num_samples=1000)
    t_scaled = SNR_to_t(snrs.double()) * T
    lag = t_scaled - (ts.double() + 1)
    assert torch.all((lag >= 0) & (lag < 1))


def test_achieved_snr_is_at_least_the_stated_snr(sched):
    """Achieved/stated S/N on the paper grid. Before D-22: median 0.987, range 0.717-1.000 (below the
    stated S/N). After D-22 (round down): median 1.012, range 1.000-1.58 (at or above it).

    Bounds are measured values: the spread comes from the step size, largest at high S/N (1e4: t*T = 2.26).
    """
    snrs, ts = generate_SNR_sampling(min_snr=1, max_snr=1e4, num_timesteps=T, num_samples=1000)
    ratio = (sched["SNR"][ts].double() / snrs.double()).numpy()
    assert 1.010 < np.median(ratio) < 1.014
    assert 1.0 - 1e-6 < ratio.min() < 1.001 and 1.57 < ratio.max() < 1.59


def test_zernet_eps_training_timesteps():
    snrs, ts = generate_SNR_sampling(min_snr=1e0, max_snr=1e4, num_timesteps=T, num_samples=8000)
    assert ts.shape == (8000,) and int(ts.min()) == 1 and int(ts.max()) == 495


def test_timestep_index_stays_in_schedule():
    _, ts = generate_SNR_sampling(min_snr=1e-6, max_snr=1e4, num_timesteps=T, num_samples=64)
    assert int(ts.max()) <= T - 1
    _, ts = generate_SNR_sampling(min_snr=1e6, max_snr=1e9, num_timesteps=T, num_samples=8)
    assert int(ts.min()) == 0
