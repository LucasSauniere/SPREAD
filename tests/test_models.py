"""Network input/output contracts and seeded DDPM sampling, as built by get_default_task_configs."""
import json
from pathlib import Path

import pytest
import torch

from spread.classifier import ZerNet
from spread.denoiser import GaussianDiffusion, StepNet, UNet, build_beta_schedule

BASELINE = json.loads((Path(__file__).parent / "baseline_values.json").read_text())["parameter_counts_img32_J28"]


def paper_unet():
    return UNet(dim=32, init_dim=None, out_dim=1, dim_mults=(1, 2, 4), channels=1,
                with_time_emb=True, convnext_mult=2, return_features=False)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_parameter_counts_pin_checkpoint_layout():
    assert n_params(paper_unet()) == BASELINE["UNet(dim=32, dim_mults=(1,2,4), channels=1)"]
    assert n_params(StepNet(image_size=32)) == BASELINE["StepNet(image_size=32)"]
    assert n_params(ZerNet(num_classes=27, img_size=32)) == BASELINE["ZerNet(num_classes=27, img_size=32)"]


def test_unet_predicts_noise_of_input_shape():
    torch.manual_seed(0)
    net = paper_unet().eval()
    x = torch.randn(3, 1, 32, 32)
    t = torch.tensor([0, 17, 999])
    with torch.no_grad():
        out = net(x, t)
        out_feat, feat = net(x, t, return_features=True)
    assert out.shape == x.shape
    torch.testing.assert_close(out, out_feat)
    assert feat.shape == (3, 128, 8, 8)  # bottleneck: dim * 4 channels at 32 / 4 resolution


def test_stepnet_regresses_one_scalar_per_image():
    out = StepNet(image_size=32)(torch.randn(5, 1, 32, 32))
    assert out.shape == (5,)


def test_zernet_output_shape_and_tanhsecure_bound():
    net = ZerNet(num_classes=27, img_size=32)
    assert net.flattened_size == 1600  # paper section_3_methods: "from 1600 to 256 neurons"
    with torch.no_grad():
        out = net(1e4 * torch.randn(8, 1, 32, 32))
        saturated = net.fcs[-1](1e4 * torch.randn(8, 27))  # TanhSecure alone (paper Eq. TanhSecure)
    assert out.shape == (8, 27)
    assert out.abs().max().item() <= 1.2 * (1 + 1e-6)
    assert saturated.abs().max().item() == pytest.approx(1.2, rel=1e-6)  # float32 precision


def test_zernet_backbone_matches_paper_description():
    """Paper section_3_methods: 3x3 conv (32 ch) with batch norm and ReLU, 3x3 conv (32 ch), max-pool,
    two 3x3 convs (64 ch), max-pool. Restored from the paper-era code 1d5c0c3 (D-21, R-27)."""
    net = ZerNet(num_classes=27, img_size=32)
    kinds = [type(m).__name__ for m in net.cvs]
    assert kinds == ["Conv2d", "BatchNorm2d", "ReLU", "Conv2d", "MaxPool2d", "Conv2d", "Conv2d", "MaxPool2d"]


class TimestepRecorder(torch.nn.Module):
    """Stand-in denoiser: predicts zero noise and records the timestep indices it is called with."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x, t, return_features=False):
        self.seen.append(t.clone())
        return torch.zeros_like(x)


def test_ddpm_sampling_runs_t_plus_one_reverse_steps_per_sample():
    """A sample at array index t gets t + 1 p_sample calls, at indices t, t-1, ..., 0 (D-22).

    Array index k holds diffusion time k + 1 (test_schedules.py) and p_sample at index k maps
    x_{k+1} -> x_k, so the last call, at index 0, is the noise-free step x_1 -> x_0. Before D-22 the
    loop stopped after index 1 and returned x_1.
    """
    sched = build_beta_schedule(1000, "cosine")
    recorder = TimestepRecorder()
    diff = GaussianDiffusion(denoiser=recorder, constants_dict=sched, num_timesteps=1000, device="cpu")
    x = torch.rand(4, 1, 4, 4)
    t = torch.tensor([0, 1, 5, 12])
    torch.manual_seed(0)
    out = diff.ddpm_sampling(x, t)
    assert out.shape == x.shape
    assert len(recorder.seen) == 13  # loop length = max(t) + 1
    seen = torch.cat(recorder.seen).tolist()
    assert sorted(seen) == sorted(list(range(0, 2)) + list(range(0, 6)) + list(range(0, 13)) + [0])
    # Index-0 sample: one deterministic step, x / sqrt(alpha_0) with zero predicted noise.
    torch.testing.assert_close(out[0], x[0] * sched["sqrt_recip_alphas"][0])
    assert torch.equal(t, torch.tensor([0, 1, 5, 12]))  # inputs are not modified in place


class OracleDenoiser(torch.nn.Module):
    """Predicts the noise exactly from a known x0: eps = (x_t - sqrt(abar) x0) / sqrt(1 - abar)."""

    def __init__(self, x0, sched):
        super().__init__()
        self.x0, self.sched = x0, sched

    def forward(self, xt, t, return_features=False):
        a = self.sched["sqrt_alphas_cumprod"][t].view(-1, 1, 1, 1)
        b = self.sched["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)
        return (xt - a * self.x0) / b


def float64_schedule():
    """The constants ddpm_sampling uses, derived consistently in float64 from the cosine betas.

    build_beta_schedule computes them in float32, where 1 - alpha_bar_0 (about 4e-5) carries a 3e-3
    relative error, too coarse for an exact identity check.
    """
    betas = build_beta_schedule(1000, "cosine")["betas"].double()
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    ab_prev = torch.cat([torch.ones(1, dtype=ab.dtype), ab[:-1]])
    return {"betas": betas, "sqrt_alphas_cumprod": ab.sqrt(), "sqrt_one_minus_alphas_cumprod": (1 - ab).sqrt(),
            "sqrt_recip_alphas": alphas.rsqrt(), "posterior_variance": betas * (1 - ab_prev) / (1 - ab)}


@pytest.mark.parametrize("start", [0, 3, 40])
def test_ddpm_with_oracle_denoiser_returns_x0(start):
    """With the exact noise, the last (index-0) step lands on x0 exactly, whatever noise was added on
    the way: x_0 = (x_1 - beta_0 eps / sqrt(1 - abar_0)) / sqrt(alpha_0) = x0, since abar_0 = alpha_0.
    Fails without the index-0 step (D-22)."""
    torch.manual_seed(0)
    x0 = torch.rand(3, 1, 8, 8, dtype=torch.float64)
    t = torch.full((3,), start)
    exact = float64_schedule()
    diff = GaussianDiffusion(denoiser=OracleDenoiser(x0, exact), constants_dict=exact, num_timesteps=1000,
                             device="cpu")
    torch.testing.assert_close(diff.ddpm_sampling(diff.q_sample(x0, t), t), x0, rtol=0, atol=1e-9)
    # Production float32 constants: same result to ~1e-5 of the normalized PSF range (measured).
    prod = build_beta_schedule(1000, "cosine")
    x0f = x0.float()
    diff = GaussianDiffusion(denoiser=OracleDenoiser(x0f, prod), constants_dict=prod, num_timesteps=1000,
                             device="cpu")
    torch.testing.assert_close(diff.ddpm_sampling(diff.q_sample(x0f, t), t), x0f, rtol=0, atol=5e-5)


def test_ddpm_sampling_is_seed_deterministic_on_cpu():
    sched = build_beta_schedule(1000, "cosine")
    torch.manual_seed(0)
    diff = GaussianDiffusion(denoiser=paper_unet().eval(), constants_dict=sched, num_timesteps=1000, device="cpu")
    x = torch.randn(2, 1, 32, 32)
    t = torch.tensor([3, 6])
    torch.manual_seed(42)
    a = diff.ddpm_sampling(x, t)
    torch.manual_seed(42)
    b = diff.ddpm_sampling(x, t)
    assert torch.equal(a, b)
    assert not torch.equal(a, x)


@pytest.mark.xfail(strict=True, raises=NameError, reason="R-28: ddim_sampling uses undefined name 'timesteps_true' "
                                                         "(spread/denoiser/diffusion.py); only DDPM is used in the paper")
def test_ddim_sampling_runs():
    sched = build_beta_schedule(1000, "cosine")
    diff = GaussianDiffusion(denoiser=paper_unet().eval(), constants_dict=sched, num_timesteps=1000, device="cpu")
    diff.ddim_sampling(torch.randn(1, 1, 32, 32), torch.tensor([5]))
