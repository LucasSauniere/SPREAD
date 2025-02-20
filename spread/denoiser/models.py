import torch 
from torch import nn


class StepNet(nn.Module):
    """
    A model to estimate any image related value (between 0 and 1) based on the associated image.
    This can be used both as a timestep estimator and an alpha_cumprod estimator (strength of signal in diffusion).
    """
    def __init__(self, image_size=32):
        super(StepNet, self).__init__()
        self.input_channels = 1
        self.image_size = image_size

        # Convolutional feature extractor
        self.conv = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Downsample by 2
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Downsample by 2 again
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        # Fully connected layers for timestep regression
        conv_output_size = (self.image_size // 4) * (self.image_size // 4) * 128  # After 2 max-pool layers
        self.fc = nn.Sequential(
            nn.Linear(conv_output_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1),  # Predict a single normalized timestep
        )

    def forward(self, x):
        x = self.conv(x)  # Extract features
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)  # Predict normalized timestep
        return x.squeeze(-1)  # Remove the last dimension