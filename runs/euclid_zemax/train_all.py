# Load in relevant libraries, and alias where appropriate
import torch
import torch.nn as nn
import spread
import numpy as np

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# from spread import PSF_Reader
from spread.classifier import ZerNet,LeNet5

sources_array = np.array( [
    1.5513, 1.6058, 1.6604, 1.7149, 1.7695, 1.824, 1.8786, 1.9332, 1.9877,
    1.1918, 1.2355, 1.2792, 1.3228, 1.3665, 1.4102, 1.4538, 1.4975, 1.5412,
    0.9653, 0.994, 1.0227, 1.0513, 1.08, 1.1087, 1.1373, 1.166, 1.1947
])* 1e-6


for source in sources_array:
     # source = str(int(float(source)*1e9))  # Convert to microns
    # source = str(int(source*1e9))  # Convert to microns
    source = str(int(round(source * 1e9)))


    for oversampled in [False, True]:
    # for oversampled in [True]:
        # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.   

        psf_reader = spread.PSF_Reader(
            optics_name="NewtonianTelescope", optics_version="2",
                 psf_size=16, num_psfs="1e4", N_orders="21", 
                 chromatism="M", wavelength=source,
                 oversampled=oversampled, scale=1,
                 use_absolution=False,full_absolution_even = False
                )

        batch_size = 32 ; proportions=[0.8, 0.1, 0.1]
        train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions, \
                                                            noise_level=None, shuffle=True
                                                            )

        filename_psfs = psf_reader.filename_psfs

        img_size = psf_reader.psf_size if not oversampled else psf_reader.PSF_wo_aberration.shape[0]


        # classifier = ZerNet(num_classes=psf_reader.N_orders)
        classifier = ZerNet(num_classes=psf_reader.N_orders,img_size = img_size).to(device)
        # classifier = ImprovedZerNet(img_size, psf_reader.N_orders, final_activation='tanh', dropout_rate=0.25).to(device)
        classifier_criterion = torch.nn.MSELoss()
        classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
        classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                classifier_optimizer, mode='min', factor=0.5, patience=5, 
                # verbose=True
            )
        
        task_configs = {   
            "ZerNet0": {
                "model": classifier,
                "optimizer": classifier_optimizer,
                "scheduler": classifier_scheduler,
                "criterion": classifier_criterion,
                "num_epochs": 100,
                "enable_early_stopping": True,  # Enable early stopping
                "early_stopping_patience": 20,
                "early_stopping_delta": 2e-5,
            },
        }

        from spread import Trainer_Spread
        trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")

        trainer.train()
        # Plot losses
        trainer.plot_losses()
        trainer.save_models(psf_reader)


