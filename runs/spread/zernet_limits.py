
import torch
import spread

def main():
    # Device will determine whether to run the training on GPU or CPU.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
    psf_reader = spread.PSF_Reader(oversampled= False, 
                use_absolution=False,full_absolution_even=False,
                N_orders=6,num_psfs = "1e4",
                scale= 1,
                    )

    batch_size = 128 ; proportions=[0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions, \
                                                        noise_level=None, shuffle=True
                                                        )

    img_size = psf_reader.psf_size

    ####################################################################################
    ######################## ZerNet        ################################
    ####################################################################################

    from spread.classifier import ZerNet
    classifier_0 = ZerNet(num_classes=psf_reader.N_orders).to(device)
    classifier_criterion_0 = torch.nn.MSELoss()
    classifier_optimizer_0 = torch.optim.Adam(classifier_0.parameters(), lr=1e-3)
    classifier_scheduler_0 = torch.optim.lr_scheduler.ReduceLROnPlateau(classifier_optimizer_0, mode='min', factor=0.5, patience=5, )

    classifier_eps = ZerNet(num_classes=psf_reader.N_orders).to(device)
    classifier_criterion_eps = torch.nn.MSELoss()
    classifier_optimizer_eps = torch.optim.Adam(classifier_eps.parameters(), lr=1e-3)
    classifier_scheduler_eps = torch.optim.lr_scheduler.ReduceLROnPlateau(classifier_optimizer_eps, mode='min', factor=0.5, patience=5, )


    ####################################################################################
    ######################## UNet and GaussianDiffusion ################################
    ####################################################################################


    from spread.denoiser import build_beta_schedule
    num_timesteps = 1000
    schedule_dict = build_beta_schedule(timesteps=num_timesteps, type='cosine')

    from spread.denoiser import GaussianDiffusion,UNet
    channels = 1
    unet = UNet(
        dim=img_size,
        init_dim=None,
        out_dim=channels,  # Output for diffusion
        dim_mults=(1, 2, 4,),
        channels=channels,
        with_time_emb=True,
        convnext_mult=2,
        return_features=False,
    # )
    ).to(device)


    gaussian_diffusion = GaussianDiffusion(denoiser=unet,constants_dict=schedule_dict, 
                            num_timesteps=num_timesteps,device='cuda',)

    denoiser_optimizer = torch.optim.Adam(
        list(unet.parameters()),
        lr=1e-3
    )
    denoiser_criterion = torch.nn.SmoothL1Loss()
    denoiser_scheduler = torch.optim.lr_scheduler.StepLR(denoiser_optimizer, step_size=100, gamma=0.5)


    from spread.denoiser.utils import generate_SNR_sampling
    min_snr , max_snr = 1e0 , 1e6
    _ , all_timesteps = generate_SNR_sampling(min_snr = min_snr , max_snr = max_snr, \
                        num_timesteps = num_timesteps, num_samples = len(train_loader.dataset))

    
    ####################################################################################
    ######################## Timestep Estimator #################################################
    ################################################################################

    from spread.denoiser import StepNet

    timestep_estimator = StepNet(image_size=img_size).to(device)
    timestep_optimizer = torch.optim.Adam(
        timestep_estimator.parameters(), lr=1e-3
    )
    timestep_criterion = torch.nn.MSELoss()
    timestep_scheduler = torch.optim.lr_scheduler.StepLR(timestep_optimizer, step_size=100, gamma=0.5)

    task_configs = {   
        "StepNet": {
            "model": timestep_estimator,
            # "diffusion": gaussian_diffusion,
            # "optimizer": timestep_optimizer,
            # "scheduler": timestep_scheduler,
            # "criterion": timestep_criterion,
            "num_epochs": 0,
            # "num_epochs": 30,
            # "enable_early_stopping": False,
            # "early_stopping_patience": 20,
            # "early_stopping_delta": 1e-5,
        },
        "ZerNet": {
            "model": classifier_0,
            "optimizer": classifier_optimizer_0,
            "scheduler": classifier_scheduler_0,
            "criterion": classifier_criterion_0,
            "num_epochs": 100,
            "enable_early_stopping": True,  # Enable early stopping
            "early_stopping_patience": 30,
            "early_stopping_delta": 2e-5,
        },
        "ZerNet_eps": {
            "model": classifier_eps,
            "all_timesteps" : all_timesteps,
            "optimizer": classifier_optimizer_eps,
            "scheduler": classifier_scheduler_eps,
            "criterion": classifier_criterion_eps,
            "num_epochs": 200,
            "enable_early_stopping": True,  # Enable early stopping
            "early_stopping_patience": 30,
            "early_stopping_delta": 2e-5,
                    },
        "Diffusion": {
            "model": gaussian_diffusion,
            # "optimizer": denoiser_optimizer,
            # "scheduler": denoiser_scheduler,
            # "criterion": denoiser_criterion,
            # "num_epochs": 100,
            "num_epochs": 0,
            # "enable_early_stopping": True,  # Enable early stopping
            # "early_stopping_patience": 20,
            # "early_stopping_delta": 1e-4,
        },
    }

    from spread import Trainer_Spread
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")

    trainer.train()
    # Plot losses
    trainer.plot_losses('plot_losses.png')

    # Plot losses
    # example_task_name = list(task_configs.keys())[0]
    # plot_path = psf_reader.get_model_path(example_task_name).replace(
    #     "/" + example_task_name, "/" + "Losses_"
    # ).replace("pth", "png")
    # trainer.plot_losses(save_path=plot_path)
    # Save models
    trainer.save_models(psf_reader)


if __name__ == "__main__":
    main()