
def main(use_absolution, full_absolution_even, optics_version,wavelength="1000"):

    import torch
    import spread 
    # Reproductibility
    torch.manual_seed(1)

    # Device will determine whether to run the training on GPU or CPU.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
    psf_reader = spread.PSF_Reader(oversampled= False, 
                scale= 0.1,
                wavelength=wavelength,
                optics_version=optics_version,
                use_absolution=use_absolution,full_absolution_even=full_absolution_even,
                N_orders=28,
                # N_orders=6,num_psfs = "1e4",scale= 1,
                    )

    batch_size = 128 ; proportions=[0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
                            batch_size=batch_size,proportions=proportions, \
                            noise_level=None, shuffle=True
                            )

    img_size = psf_reader.psf_size

    from spread import Trainer_Spread,get_default_task_configs
    task_configs = get_default_task_configs(psf_reader, 
                            task_names=["Diffusion", "StepNet", "ZerNet","ZerNet_eps"], # By default set to None, all tasks are used ["Diffusion", "ZerNet", "StepNet"]
                            # task_names=["Diffusion"], 
                            device=device) 
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)
    trainer.train()
    # # Plot losses
    # example_task_name = list(task_configs.keys())[0]
    # plot_path = psf_reader.get_model_path(example_task_name).replace(
    #     "/" + example_task_name, "/" + "Losses_"
    # ).replace("pth", "png")
    # trainer.plot_losses(save_path=plot_path)
    
    # Plot losses
    trainer.plot_losses('plot_losses.png')
    trainer.save_models(psf_reader)
    

if __name__ == "__main__":
    import sys

    # Parse arguments from the command line
    use_absolution = sys.argv[1].lower() == "true"
    full_absolution_even = sys.argv[2].lower() == "true"
    optics_version = sys.argv[3]
    wavelength = sys.argv[4]

    main(use_absolution, full_absolution_even, optics_version, wavelength=wavelength)