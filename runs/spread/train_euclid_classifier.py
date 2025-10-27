
def main(use_absolution, full_absolution_even, temperature="3300",type_focus='raw'):

    import torch

    import spread
    # Reproductibility
    spread.set_deterministic(seed=42)

    # Device will determine whether to run the training on GPU or CPU.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
    psf_reader = spread.PSF_Reader(oversampled= False, 
            use_absolution=use_absolution,full_absolution_even=full_absolution_even,
            optics_name = "NewtonianTelescope",optics_version='2',

            psf_size=16, num_psfs="1e4", 

            N_orders = 10 if type_focus=='raw' else 21,
            sampling = 10 if type_focus=='raw' else 20,

            chromatism='poly',
            filter_param='Y',temperature=temperature,
                )
    
    batch_size = 128 ; proportions=[0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
                            batch_size=batch_size,proportions=proportions, \
                            noise_level=None, shuffle=True
                            )

    img_size = psf_reader.psf_size

    from spread import Trainer_Spread,get_default_task_configs
    task_configs = get_default_task_configs(psf_reader, 
                            task_names=["Diffusion", "StepNet", "ZerNet"], # By default set to None, all tasks are used ["Diffusion", "ZerNet", "StepNet"]
                            # task_names=["Diffusion", "StepNet", "ZerNet","ZerNet_eps"], 
                            # task_names=["Diffusion"], 
                            device=device) 
    
    task_configs['Diffusion']['num_epochs'] = 0
    task_configs['StepNet']['num_epochs'] = 0

    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)
    trainer.train()
    
    # Plot losses
    path_euclid_losses = "/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/spread/euclid/training/"
    # Add temperature to filename of the plot
    trainer.plot_losses(path_euclid_losses + f'plot_losses_{temperature}_{type_focus}.png')
    trainer.save_models(psf_reader)

    results = trainer.predict_all_at_once(test_loader)
    true_images, true_coefs, pred_coefs = results

    from spread.plot_utils import display_predictions_single
    display_predictions_single(true_coefs,pred_coefs, err_type='rmse',savename=
        path_euclid_losses + f'plot_predictions_{temperature}_{type_focus}.png'
        )
    

if __name__ == "__main__":
    import sys

    # Parse arguments from the command line
    use_absolution = True
    full_absolution_even = True

    STELLAR_TEMPERATURES_MEAN = [40000,15000,8200,6600,5800,4300,3300][::-1]
    type_focus = 'raw'  # 'raw' or 'fine'

    for temperature in STELLAR_TEMPERATURES_MEAN:
        print(f"Training for temperature: {temperature}, {type_focus} focus.")
        main(use_absolution, full_absolution_even, temperature=temperature,type_focus=type_focus)

        # break