import torch
# Reproductibility
torch.manual_seed(1)

import spread
from spread import PSF_Reader

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

wavelength = "1192" # Wavelength in nm
batch_size = 32 ; proportions=[0.8, 0.1, 0.1]

configurations = [
    (False, False),  # NoSym
    (True, False),   # PartSym
    (True, True),    # FullSym
]

max_j = 6
# max_j = 10
# max_j = 15
# max_j = 21

oversampled = False

for oversampled in [False, True]:
    config = configurations[0]  # NoSym
    use_absolution, full_absolution_even = config

    psf_reader = PSF_Reader(
                optics_name="NewtonianTelescope", optics_version="2",
                    psf_size=16, num_psfs="1e4", N_orders=str(max_j), 
                    chromatism="M", wavelength=wavelength,
                    oversampled=oversampled, scale=1,
                    use_absolution=use_absolution,full_absolution_even = full_absolution_even
                    )

    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions, \
                                                        noise_level=None, shuffle=True
                                                        )

    from spread import Trainer_Spread,get_default_task_configs
    task_configs = get_default_task_configs(psf_reader, 
                            task_names=["ZerNet0"], # By default set to None, all tasks are used ["Diffusion", "ZerNet", "StepNet"]
                            # task_names=["Diffusion"], 
                            device=device) 
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")
    trainer.train()
    # # Plot losses
    # example_task_name = list(task_configs.keys())[0]
    # plot_path = psf_reader.get_model_path(example_task_name).replace(
    #     "/" + example_task_name, "/" + "Losses_"
    # ).replace("pth", "png")
    # trainer.plot_losses(save_path=plot_path)

    # Plot losses
    trainer.plot_losses('over_plot_losses.png' if psf_reader.oversampled else 'binned_plot_losses.png')
    trainer.save_models(psf_reader)