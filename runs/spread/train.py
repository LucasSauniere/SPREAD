# Load in relevant libraries, and alias where appropriate
import torch
import torch.nn as nn ; from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm

import spread
from spread.plot_utils import show_images 

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
psf_reader = spread.PSF_Reader(oversampled= False, scale= 0.1,
            use_absolution=False,full_absolution_even=False,
            N_orders=28,
                )

batch_size = 128 ; proportions=[0.8, 0.1, 0.1]
train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions, \
                                                       noise_level=None, shuffle=True
                                                       )

img_size = psf_reader.psf_size

####################################################################################
######################## Classifier ################################################
####################################################################################

from spread.combined import ZerNet

# classifier = ZerNet(num_classes=psf_reader.N_orders)
classifier = ZerNet(num_classes=psf_reader.N_orders).to(device)
classifier_criterion = nn.MSELoss()
classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        classifier_optimizer, mode='min', factor=0.5, patience=5, 
        # verbose=True
    )



####################################################################################
######################## UNet and GaussianDiffusion ################################
####################################################################################

from spread.combined import UNet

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

from spread.denoiser import build_beta_schedule

num_timesteps = 1000
constants_dict = build_beta_schedule(timesteps=num_timesteps, type = "cosine")

from spread.combined import GaussianDiffusion
# Initialize the GaussianDiffusion class
gaussian_diffusion = GaussianDiffusion(
                        denoiser = unet,
                        constants_dict = constants_dict, 
                        num_timesteps = num_timesteps ,
                        device = 'cuda',
                        )

# Define a combined optimizer for both UNet and the classifier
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

# timestep_estimator = BinaryCNN(image_size=img_size)
timestep_estimator = BinaryCNN(image_size=img_size).to(device)
timestep_optimizer = torch.optim.Adam(
            timestep_estimator.parameters(), lr=1e-3
        )
timestep_criterion = nn.MSELoss()
timestep_scheduler = torch.optim.lr_scheduler.StepLR(timestep_optimizer, step_size=100, gamma=0.5)


task_configs = {   
    "ZerNet": {
        "model": classifier,
        "optimizer": classifier_optimizer,
        "scheduler": classifier_scheduler,
        "criterion": classifier_criterion,
        "num_epochs": 200,
        # "num_epochs": 2,
        "enable_early_stopping": True,  # Enable early stopping
        "early_stopping_patience": 40,
        "early_stopping_delta": 2e-5,
    },
    "Diffusion": {
        "model": gaussian_diffusion,
        "optimizer": denoiser_optimizer,
        "scheduler": denoiser_scheduler,
        "criterion": denoiser_criterion,
        "num_epochs": 200,
        # "num_epochs": 2,
        "enable_early_stopping": True,  # Enable early stopping
        "early_stopping_patience": 40,
        "early_stopping_delta": 1e-4,
    },
    "StepNet": {
        "model": timestep_estimator,
        "diffusion" : gaussian_diffusion,
        "optimizer": timestep_optimizer,
        "scheduler": timestep_scheduler,
        "criterion": timestep_criterion,  # Predict timesteps as classification task
        "num_epochs": 100,
        # "num_epochs": 2,
        "enable_early_stopping": False,  # Enable early stopping
        "early_stopping_patience": 20,
        "early_stopping_delta": 1e-4,
    },
}

from spread.combined import UnifiedTrainer
trainer = UnifiedTrainer(task_configs, train_loader, val_loader, device="cuda")

trainer.train()
# Plot losses
plot_path = psf_reader.filepath.replace("NewtonianTelescope_","Losses_NewtonianTelescope_").replace("Craft","ZerNet").replace("hdf5","png")
trainer.plot_losses(save_path=plot_path)
trainer.save_models(psf_reader)