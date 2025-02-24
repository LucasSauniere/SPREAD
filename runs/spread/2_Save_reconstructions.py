
def main(use_absolution, full_absolution_even, optics_version,wavelength="1000"):

    import torch
    import spread 
    # Reproductibility
    torch.manual_seed(1)

    # Device will determine whether to run the training on GPU or CPU.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
    psf_reader = spread.PSF_Reader(oversampled= False, scale= 0.1,
                wavelength=wavelength,
                optics_version=optics_version,
                use_absolution=use_absolution,
                full_absolution_even=full_absolution_even,
                N_orders=28,
                    )

    batch_size = 128 ; proportions=[0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
                            batch_size=batch_size,proportions=proportions, \
                            noise_level=None, shuffle=True
                            )

    img_size = psf_reader.psf_size

    from spread.classifier import ZerNet
    classifier = ZerNet(num_classes=psf_reader.N_orders).to(device)

    from spread.denoiser import UNet, GaussianDiffusion, build_beta_schedule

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

    num_timesteps = 1000
    constants_dict = build_beta_schedule(timesteps=num_timesteps, type = "cosine")

    # Initialize the GaussianDiffusion class
    gaussian_diffusion = GaussianDiffusion(
                            denoiser = unet,
                            constants_dict = constants_dict, 
                            num_timesteps = num_timesteps ,
                            device = 'cuda',
                            )

    from spread.denoiser import StepNet
    timestep_estimator = StepNet(image_size=img_size).to(device)

    task_configs = {   
        "ZerNet": {
            "model": classifier,
        },
        "Diffusion": {
            "model": gaussian_diffusion,
        },
        "StepNet": {
            "model": timestep_estimator,
            "diffusion" : gaussian_diffusion,
        },
    }

    from spread import Trainer_Spread
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")

    # Load saved weights
    trainer.load_models(psf_reader)

    # Running spread pipeline.
    from spread.denoiser.utils import generate_SNR_sampling
    snrs_true,timesteps_true = generate_SNR_sampling(min_snr = 1e0 , max_snr = 1e4, num_timesteps = num_timesteps, num_samples = len(test_loader.dataset))

    trainer.process_and_save_reconstructions(rec_path=psf_reader.get_rec_path(),data_loader=test_loader,batch_t=timesteps_true, \
                                snrs_true=snrs_true,sampling_method = 'ddpm',return_values=False)



if __name__ == "__main__":
    import sys

    # Parse arguments from the command line
    use_absolution = sys.argv[1].lower() == "true"
    full_absolution_even = sys.argv[2].lower() == "true"
    optics_version = sys.argv[3]
    wavelength = sys.argv[4]

    main(use_absolution, full_absolution_even, optics_version, wavelength=wavelength)