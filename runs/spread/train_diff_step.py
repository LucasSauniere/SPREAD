import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm
import spread
from spread.plot_utils import show_images


def main(use_absolution, full_absolution_even, optics_version,wavelength="1000"):
    # Device will determine whether to run the training on GPU or CPU.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load in the data using the PSF_Reader class.
    psf_reader = spread.PSF_Reader(
        wavelength=wavelength,
        optics_version=optics_version,
        oversampled=False,
        scale=0.1,
        use_absolution=use_absolution,
        full_absolution_even=full_absolution_even,
        N_orders=28,
    )

    batch_size = 128
    proportions = [0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
        batch_size=batch_size,
        proportions=proportions,
        noise_level=None,
        shuffle=True
    )

    img_size = psf_reader.psf_size

    ####################################################################################
    ######################## UNet and GaussianDiffusion ################################
    ####################################################################################

    from spread.combined import UNet

    channels = 1
    unet = UNet(
        dim=img_size,
        init_dim=None,
        out_dim=channels,
        dim_mults=(1, 2, 4,),
        channels=channels,
        with_time_emb=True,
        convnext_mult=2,
        return_features=False,
    ).to(device)

    from spread.denoiser import build_beta_schedule

    num_timesteps = 1000
    constants_dict = build_beta_schedule(timesteps=num_timesteps, type="cosine")

    from spread.combined import GaussianDiffusion

    gaussian_diffusion = GaussianDiffusion(
        denoiser=unet,
        constants_dict=constants_dict,
        num_timesteps=num_timesteps,
        device='cuda',
    )

    denoiser_optimizer = torch.optim.Adam(
        list(unet.parameters()),
        lr=1e-3
    )
    denoiser_criterion = nn.SmoothL1Loss()
    denoiser_scheduler = torch.optim.lr_scheduler.StepLR(denoiser_optimizer, step_size=100, gamma=0.5)

    ####################################################################################
    ######################## Timestep estimator ########################################
    ####################################################################################

    from spread.combined import BinaryCNN

    timestep_estimator = BinaryCNN(image_size=img_size).to(device)
    timestep_optimizer = torch.optim.Adam(
        timestep_estimator.parameters(), lr=1e-3
    )
    timestep_criterion = nn.MSELoss()
    timestep_scheduler = torch.optim.lr_scheduler.StepLR(timestep_optimizer, step_size=100, gamma=0.5)

    task_configs = {
        "Diffusion": {
            "model": gaussian_diffusion,
            "optimizer": denoiser_optimizer,
            "scheduler": denoiser_scheduler,
            "criterion": denoiser_criterion,
            "num_epochs": 200,
            "enable_early_stopping": True,
            "early_stopping_patience": 40,
            "early_stopping_delta": 1e-5,
        },
        "StepNet": {
            "model": timestep_estimator,
            "diffusion": gaussian_diffusion,
            "optimizer": timestep_optimizer,
            "scheduler": timestep_scheduler,
            "criterion": timestep_criterion,
            "num_epochs": 100,
            "enable_early_stopping": False,
            "early_stopping_patience": 20,
            "early_stopping_delta": 1e-5,
        },
    }

    from spread.combined import UnifiedTrainer
    trainer = UnifiedTrainer(task_configs, train_loader, val_loader, device="cuda")

    trainer.train()

    # Plot losses
    # example_task_name = list(task_configs.keys())[0]
    # plot_path = psf_reader.get_model_path(example_task_name).replace(
    #     "/" + example_task_name, "/" + "Losses_"
    # ).replace("pth", "png")
    # trainer.plot_losses(save_path=plot_path)
    # Save models
    trainer.save_models(psf_reader)


if __name__ == "__main__":
    import sys

    # Parse arguments from the command line
    use_absolution = sys.argv[1].lower() == "true"
    full_absolution_even = sys.argv[2].lower() == "true"
    optics_version = sys.argv[3]
    wavelength = sys.argv[4]

    main(use_absolution, full_absolution_even, optics_version, wavelength=wavelength)