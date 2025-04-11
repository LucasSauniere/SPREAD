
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

    from spread import Trainer_Spread,get_default_task_configs
    task_configs = get_default_task_configs(psf_reader, 
                                task_names=["ZerNet","ZerNet_eps","Diffusion","StepNet"], # By default set to None, all tasks are used ["Diffusion", "ZerNet", "StepNet"]
                                device=device, load_models_only=True) 
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")

    # Load saved weights
    trainer.load_models(psf_reader)

    # Running spread pipeline.
    from spread.denoiser.utils import generate_SNR_sampling
    min_snr = 1e0 ; max_snr = 1e4 ; num_timesteps = 1000
    snrs_true,timesteps_true = generate_SNR_sampling(min_snr = min_snr , max_snr = max_snr, num_timesteps = num_timesteps, num_samples = len(test_loader.dataset))

    trainer.process_and_save_reconstructions(rec_path=psf_reader.get_predictions_path(),data_loader=test_loader,batch_t=timesteps_true, \
                                snrs_true=snrs_true,sampling_method = 'ddpm',return_values=False)


if __name__ == "__main__":
    import sys

    # Parse arguments from the command line
    use_absolution = sys.argv[1].lower() == "true"
    full_absolution_even = sys.argv[2].lower() == "true"
    optics_version = sys.argv[3]
    wavelength = sys.argv[4]

    main(use_absolution, full_absolution_even, optics_version, wavelength=wavelength)