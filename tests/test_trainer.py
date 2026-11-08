"""Trainer_Spread and get_default_task_configs: training configuration, CPU smoke training, checkpoint
round trip and the seeded SPREAD inference path (runs/spread/1_Train_all.py and 2_Test.py, on CPU).
"""
import h5py
import pytest
import torch

import spread
from spread import Trainer_Spread, get_default_task_configs
from spread.pytorch_utils import RMSELoss

ALL_TASKS = ["Diffusion", "StepNet", "ZerNet0", "ZerNet", "ZerNet_eps"]


@pytest.fixture
def loaders(paper_reader):
    reader = paper_reader()
    torch.manual_seed(1)
    train, val, test = reader.get_dataloaders(batch_size=16, proportions=[0.8, 0.1, 0.1], shuffle=True)
    return reader, train, val, test


def test_default_hyperparameters_match_d08_table(loaders):
    """Training configuration of the D-08 retraining: the paper-era values of 1d5c0c3 (D-21).

    15d49a1 (2025-07-17) and 3d20990 (2025-10-27) had changed ZerNet0 to MSE/200 epochs, ZerNet's
    residual timesteps to t < 20 and removed ZerNet's BatchNorm + ReLU; D-21 restored all three.
    """
    reader = loaders[0]
    cfg = get_default_task_configs(reader, task_names=ALL_TASKS, device="cpu")
    assert list(cfg) == ["Diffusion", "ZerNet0", "ZerNet", "ZerNet_eps", "StepNet"]  # training order
    expected = {  # epochs, criterion, lr, scheduler, early stopping (enabled, patience, delta)
        "Diffusion": (80, torch.nn.SmoothL1Loss, 1e-3, torch.optim.lr_scheduler.StepLR, (True, 70, 1e-5)),
        "StepNet": (30, RMSELoss, 1e-3, torch.optim.lr_scheduler.StepLR, (False, 20, 1e-5)),
        "ZerNet0": (100, RMSELoss, 1e-3, torch.optim.lr_scheduler.ReduceLROnPlateau, (True, 30, 2e-5)),
        "ZerNet": (100, RMSELoss, 1e-3, torch.optim.lr_scheduler.ReduceLROnPlateau, (True, 30, 2e-5)),
        "ZerNet_eps": (200, RMSELoss, 1e-3, torch.optim.lr_scheduler.ReduceLROnPlateau, (True, 30, 2e-5)),
    }
    for task, (epochs, crit, lr, sched, early) in expected.items():
        c = cfg[task]
        assert c["num_epochs"] == epochs, task
        assert type(c["criterion"]) is crit, task
        assert c["optimizer"].param_groups[0]["lr"] == lr, task
        assert isinstance(c["optimizer"], torch.optim.Adam), task
        assert type(c["scheduler"]) is sched, task
        assert (c["enable_early_stopping"], c["early_stopping_patience"], c["early_stopping_delta"]) == early, task
    assert (cfg["Diffusion"]["scheduler"].step_size, cfg["Diffusion"]["scheduler"].gamma) == (20, 0.5)
    assert (cfg["StepNet"]["scheduler"].step_size, cfg["StepNet"]["scheduler"].gamma) == (100, 0.5)
    assert cfg["Diffusion"]["model"].num_timesteps == 1000
    assert cfg["StepNet"]["diffusion"] is cfg["Diffusion"]["model"]  # StepNet is trained on the same q_sample


def test_zernet_training_timesteps(loaders):
    """ZerNet sees q_sample at t < 50 (paper era, D-21; robustness to denoising residuals); ZerNet_eps
    the S/N grid."""
    reader = loaders[0]
    cfg = get_default_task_configs(reader, task_names=["Diffusion", "ZerNet", "ZerNet_eps"], device="cpu")
    t_zn = cfg["ZerNet"]["all_timesteps"]
    assert t_zn.shape == (reader.num_samples_train,) and t_zn.dtype == torch.int64
    assert int(t_zn.min()) >= 0 and int(t_zn.max()) <= 49
    t_eps = cfg["ZerNet_eps"]["all_timesteps"]
    assert t_eps.shape == (reader.num_samples_train,) and int(t_eps.max()) <= 999


def test_one_epoch_cpu_training_of_every_task(loaders):
    """CPU smoke run of the training loop, kornia augmentation included."""
    reader, train, val, _ = loaders
    torch.manual_seed(0)
    cfg = get_default_task_configs(reader, task_names=ALL_TASKS, device="cpu")
    for c in cfg.values():
        c["num_epochs"] = 1
    trainer = Trainer_Spread(cfg, train, val, device="cpu")
    trainer.train()
    for task in ALL_TASKS:
        hist = trainer.history[task]
        assert len(hist["train_loss"]) == 1 and len(hist["val_loss"]) == 1, task
        assert all(torch.isfinite(torch.tensor(hist["train_loss"] + hist["val_loss"]))), task


def test_zero_epoch_tasks_are_skipped_and_not_saved(loaders, tmp_path):
    reader, train, val, _ = loaders
    cfg = get_default_task_configs(reader, task_names=["Diffusion", "StepNet"], device="cpu")
    cfg["Diffusion"]["num_epochs"] = 0
    cfg["StepNet"]["num_epochs"] = 0
    trainer = Trainer_Spread(cfg, train, val, device="cpu")
    trainer.train()
    assert trainer.history["Diffusion"]["train_loss"] == []
    trainer.save_models(reader)  # nothing to save, so the missing PSFZerNet directory is not an error


def test_checkpoint_round_trip(loaders):
    reader, train, val, _ = loaders
    torch.manual_seed(0)
    cfg = get_default_task_configs(reader, task_names=["Diffusion", "StepNet", "ZerNet"], device="cpu")
    for c in cfg.values():
        c["num_epochs"] = 1
    trainer = Trainer_Spread(cfg, train, val, device="cpu")
    path = reader.get_model_path("ZerNet")
    import os
    os.makedirs(os.path.dirname(path))  # save_model does not create the directory
    trainer.save_models(reader)
    ckpt = torch.load(path, map_location="cpu")
    assert set(ckpt) == {"ZerNet_state_dict", "config"}  # no git revision, env, data hash or split (D-08)

    torch.manual_seed(123)
    fresh_cfg = get_default_task_configs(reader, task_names=["Diffusion", "StepNet", "ZerNet"], device="cpu",
                                         load_models_only=True)
    fresh = Trainer_Spread(fresh_cfg, train, val, device="cpu")
    fresh.load_models(reader)
    for task in ["Diffusion", "StepNet", "ZerNet"]:
        a = Trainer_Spread.get_model(task, cfg[task]).state_dict()
        b = Trainer_Spread.get_model(task, fresh_cfg[task]).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a), task


def _inference_trainer(reader, train, val, stepnet_output):
    """Untrained paper networks; StepNet forced to a constant normalized timestep for a bounded runtime."""
    cfg = get_default_task_configs(reader, task_names=["Diffusion", "StepNet", "ZerNet"], device="cpu",
                                   load_models_only=True)
    last = cfg["StepNet"]["model"].fc[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(stepnet_output)
    return Trainer_Spread(cfg, train, val, device="cpu")


def test_seeded_spread_inference_is_reproducible_on_cpu(loaders, tmp_path):
    reader, train, val, test = loaders
    batch_t = torch.tensor([2, 5, 9, 3])

    def run():
        torch.manual_seed(7)
        trainer = _inference_trainer(reader, train, val, stepnet_output=0.004)
        torch.manual_seed(11)
        return trainer.predict_spread(test, batch_t=batch_t, sampling_method="ddpm", psf_reader=reader,
                                      reconstruction=False)

    a, b = run(), run()
    assert len(a) == 13
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    images, noisy, den_true, den_pred = a[:4]
    assert images.shape == noisy.shape == den_true.shape == den_pred.shape == (4, 1, 32, 32)
    coefs_true, c_clean, c_den_true, c_den_pred = a[7:11]
    assert coefs_true.shape == c_clean.shape == c_den_true.shape == c_den_pred.shape == (4, 27)
    torch.testing.assert_close(a[12], torch.full((4,), 4.0))  # StepNet output 0.004 * T


def test_estimation_file_schema(loaders, tmp_path):
    """Schema of <...>/spread/estimations/<Sym>_<dataset>.hdf5 written by runs/spread/2_Test.py."""
    reader, train, val, test = loaders
    torch.manual_seed(7)
    trainer = _inference_trainer(reader, train, val, stepnet_output=0.003)
    snrs = torch.tensor([1e4, 1e2, 10.0, 1.0])
    out = tmp_path / "est.hdf5"
    trainer.process_and_save_estimations(str(out), test, torch.tensor([2, 4, 6, 8]), snrs, psf_reader=reader,
                                         reconstruction=False)
    with h5py.File(out, "r") as f:
        assert set(f) == {"psfs_true", "psfs_noisy", "psfs_den_true", "psfs_den_pred", "psfs_rec_clean",
                          "psfs_rec_true", "psfs_rec_pred", "coefs_true", "coefs_clean_pred", "coefs_den_true",
                          "coefs_den_pred", "timesteps_true", "timesteps_pred", "snrs_true"}
        assert f["psfs_true"].shape == (4, 1, 32, 32) and f["coefs_true"].shape == (4, 27)
        assert f["psfs_true"].dtype == "float32"
    loaded = trainer.load_estimations(str(out))
    assert loaded["metadata"]["snrs"]["array"].tolist() == snrs.tolist()


def test_stepnet_estimate_beyond_schedule_is_clamped_to_last_index(loaders, monkeypatch):
    """An estimate >= T (here 2 * T) is clamped to the last schedule index T - 1, as in generate_SNR_sampling.
    Before the R-28 fix the clamp was [0, T] and index T crashed the sampler with a RuntimeError.
    The sampler is replaced by a recorder (1,000 real reverse steps take minutes on CPU)."""
    reader, train, val, test = loaders
    torch.manual_seed(7)
    trainer = _inference_trainer(reader, train, val, stepnet_output=2.0)
    diffusion = trainer.task_configs["Diffusion"]["model"]
    seen = []

    def recorder(x, t, clip_denoised=True):
        seen.append(t.clone())
        assert int(t.max()) < diffusion.num_timesteps  # a valid schedule index
        return x

    monkeypatch.setattr(diffusion, "ddpm_sampling", recorder)
    out = trainer.predict_spread(test, batch_t=torch.tensor([1, 1, 1, 1]), psf_reader=reader, reconstruction=False)
    assert seen[1].tolist() == [999] * 4  # second call: the StepNet estimate
    torch.testing.assert_close(out[12], torch.full((4,), 999.0))


@pytest.mark.xfail(strict=True, raises=KeyError,
                   reason="R-22: runs/classification/train_zernet.py builds a 'ZerNet' config without "
                          "'all_timesteps'/'Diffusion'; the 'ZerNet' task changed meaning in 054070f (2025-03-10)")
def test_classifier_sweep_config_trains(loaders):
    reader, train, val, _ = loaders
    from spread.classifier import ZerNet
    clf = ZerNet(num_classes=reader.N_orders)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    cfg = {"ZerNet": {"model": clf, "optimizer": opt, "criterion": torch.nn.MSELoss(), "num_epochs": 1,
                      "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)}}
    Trainer_Spread(cfg, train, val, device="cpu").train()


@pytest.mark.xfail(strict=True, reason="R-08: runs/spread/2_Test_all.py calls this removed method")
def test_trainer_has_method_called_by_2_test_all():
    assert hasattr(Trainer_Spread, "process_and_save_reconstructions")


@pytest.mark.skipif(torch.cuda.is_available(), reason="characterizes CPU-only hosts")
@pytest.mark.xfail(strict=True, reason="R-17: device defaults to 'cuda' in get_default_task_configs, "
                                       "Trainer_Spread and GaussianDiffusion")
def test_default_device_works_on_cpu_host(loaders):
    get_default_task_configs(loaders[0], task_names=["StepNet"])
