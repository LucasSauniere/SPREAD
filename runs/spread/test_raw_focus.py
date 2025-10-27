import torch
# Reproductibility
def set_deterministic(seed=42):
    import torch, random, numpy as np
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_deterministic(42)

import spread

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from spread.plot_utils import display_predictions_single,display_predictions_radial,display_predictions_blandaltman

# Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
psf_reader = spread.PSF_Reader(oversampled= False, 
            use_absolution=False,full_absolution_even=False,
            optics_name = "NewtonianTelescope",optics_version='2',

            # psf_size=16, num_psfs="1e4", N_orders="6",
            # wavelength="965"

            psf_size=16, num_psfs="1e4", 
            chromatism='poly',
            filter_param='Y',temperature="3300",

            # sampling=20,N_orders="21",
            sampling=10,N_orders="10",
                )

batch_size = 64 ; proportions=[0.8, 0.1, 0.1]
train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions, \
                                                       noise_level=None, shuffle=True
                                                       )

img_size = psf_reader.psf_size


import torch
import torch.nn as nn
import torch.nn.functional as F
from spread.classifier.models import TanhSecure

class ZerNetMini(nn.Module):
    """
    Minimal, physics-aware CNN for 16x16 PSFs → Zernike coefficients [-1, 1].
    """
    def __init__(self, num_classes, img_size=16):
        super().__init__()
        self.img_size = img_size

        # --- Feature extractor ---
        self.encoder = nn.Sequential(
            # Conv1: preserve spatial size
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            
            # Conv2: preserve size, mild regularization
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 → 8
            
            # Conv3: extract more compact spatial info
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 8 → 4
        )

        # --- Compute flattened feature size dynamically ---
        with torch.no_grad():
            x = torch.zeros(1, 1, img_size, img_size)
            fsize = self.encoder(x).numel()

        # --- Lightweight regressor ---
        self.decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fsize, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
            nn.Hardtanh(min_val=-1.2, max_val=1.2)
            # TanhSecure(1.2)
            # nn.Tanh()  # maps directly into [-1, 1]
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
    
def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')

img_size = psf_reader.psf_size*6 if psf_reader.oversampled else psf_reader.psf_size
num_zernike = psf_reader.N_orders
classifier = ZerNetMini(num_classes=num_zernike, img_size=img_size).to(device)
classifier.apply(init_weights)

# classifier_criterion = torch.nn.SmoothL1Loss()  # better for coefficient regression with outliers
# classifier_criterion = torch.nn.HuberLoss(delta=0.5)  
classifier_criterion = torch.nn.HuberLoss(delta=1.0)  

classifier_optimizer = torch.optim.AdamW(classifier.parameters(), lr=2e-4, weight_decay=5e-5)

classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    classifier_optimizer, mode="min", factor=0.7, patience=20, verbose=True, min_lr=1e-6
)

task_configs = {
    "ZerNet0": {
        "model": classifier,
        "optimizer": classifier_optimizer,
        "scheduler": classifier_scheduler,
        "criterion": classifier_criterion,
        "num_epochs": 300,
        "enable_early_stopping": True,
        "early_stopping_patience": 40,
        "early_stopping_delta": 1e-5,
    },
}

from spread import Trainer_Spread
trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)

trainer.train()
# Plot losses
trainer.plot_losses('losses_rawfocus_3300.png')

results = trainer.predict_all_at_once(test_loader)
true_images, true_coefs, pred_coefs = results

display_predictions_single(true_coefs,pred_coefs, err_type='rmse',savename='rawfocus_3300_single.png')

