import torch
import numpy as np

import spread
# Reproductibility
spread.set_deterministic(seed=42)

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

use_absolution, full_absolution_even = True, True 
from spread.psfcraft.constants import STELLAR_TEMPERATURES_MEAN
# temperature=STELLAR_TEMPERATURES_MEAN[-1]
# temperature = "3300"
# type_focus = 'raw'

mask_absolution = None

if __name__ == "__main__":
    for type_focus in ['raw','defocused']:
        for temperature in STELLAR_TEMPERATURES_MEAN[::-1]:
            print(f"Training SPREAD for type_focus: {type_focus}, temperature: {temperature}")
            # Load in the data using the PSF_Reader class
            psf_reader = spread.PSF_Reader(oversampled= False, 
                    use_absolution=use_absolution,full_absolution_even=full_absolution_even,mask_absolution=mask_absolution,
                    optics_name = "NewtonianTelescope",optics_version='2',
                    psf_size=16, num_psfs="1e4", 

                    N_orders = 10,
                    sampling = 10 if type_focus=='raw' else 11,

                    chromatism='poly',
                    filter_param='Y',temperature=temperature,
                        )

            batch_size = 64 ; proportions=[0.8, 0.1, 0.1]
            train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
                                    batch_size=batch_size,proportions=proportions, \
                                    noise_level=None, shuffle=True
                                    )

            img_size = psf_reader.psf_size

            from spread import Trainer_Spread, get_default_task_configs
            from spread.classifier import ZerNetMini
            from spread.pytorch_utils import init_weights

            from spread import Trainer_Spread,get_default_task_configs

            # models_names = ["Diffusion", "StepNet"]
            models_names = ["Diffusion", "StepNet","ZerNet","ZerNet0"]

            task_configs = get_default_task_configs(psf_reader, 
                                    task_names=models_names, # By default set to None, all tasks are used ["Diffusion", "ZerNet", "StepNet"]
                                    device=device) 

            # task_configs['Diffusion']['num_epochs'] = 0
            # task_configs['StepNet']['num_epochs'] = 0
            task_configs['ZerNet']['num_epochs'] = 300
            task_configs['ZerNet0']['num_epochs'] = 300

            trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)

            trainer.train()

            # Plot losses
            path_euclid_losses = "/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/spread/euclid/training/"
            # Add temperature to filename of the plot
            # trainer.plot_losses(path_euclid_losses + f'plot_losses_{temperature}_{type_focus}.png')
            trainer.plot_losses()

            trainer.save_models(psf_reader)