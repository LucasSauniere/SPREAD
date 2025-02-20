import torch
from math import pi
from torch import Tensor
from torch.special import expm1
from typing import Tuple, Callable

# # """
# #    ___ _                 _      __ _      _ _   _          
# #   / __| |__ _ ______  __| |___ / _(_)_ _ (_) |_(_)___ _ _  
# #  | (__| / _` (_-<_-< / _` / -_)  _| | ' \| |  _| / _ \ ' \ 
# #   \___|_\__,_/__/__/ \__,_\___|_| |_|_||_|_|\__|_\___/_||_|
                                                           
# # """

import torch
from math import pi
from torch import Tensor
from torch.special import expm1
from typing import Tuple
import numpy as np

class BetaSchedule:
    def __init__(self, timesteps: int):
        self.timesteps = timesteps

    def get_schedule(self) -> Tensor:
        raise NotImplementedError("Subclasses should implement this method.")

# class ConstantBetaSchedule(BetaSchedule):
#     def __init__(self, timesteps: int, beta_start :float = 0.0001, beta_end: float = 0.02):
#         super().__init__(timesteps)
#         self.beta_start = beta_start
#         self.beta_end = beta_end

#     def get_schedule(self) -> Tensor:
#         return torch.linspace(self.beta_start, self.beta_end, self.timesteps, dtype=torch.float64)

class LinearBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int, beta_start :float = 0.0001, beta_end: float = 0.02):
        super().__init__(timesteps)
        self.scale = 1000 / timesteps # Might be deleted, was used for beta_start and beta_end calculation
        self.beta_start = beta_start
        self.beta_end = beta_end

    def get_schedule(self) -> Tensor:
        return torch.linspace(self.beta_start, self.beta_end, self.timesteps, dtype=torch.float64)

class CosineBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int, s: float = 0.008):
        super().__init__(timesteps)
        self.s = s

    def get_schedule(self) -> Tensor:
        t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
        s_tensor = torch.tensor(self.s, dtype=torch.float64)  # Ensure self.s is a tensor
        alphas_cumprod = (torch.cos((t + s_tensor) / (1 + s_tensor) * pi * 0.5) ** 2) / (torch.cos(s_tensor / (1 + s_tensor) * pi * 0.5) ** 2)
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0, 0.999)


# class SigmoidBetaSchedule(BetaSchedule):
#     def __init__(self, timesteps: int, start: int = -3, end: int = 3, tau: int = 1, clamp_min: float = 0):
#         super().__init__(timesteps)
#         self.start = start
#         self.end = end
#         self.tau = tau
#         self.clamp_min = clamp_min

#     def get_schedule(self) -> Tensor:
#         t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
#         v_start = torch.sigmoid(torch.tensor(self.start / self.tau))
#         v_end = torch.sigmoid(torch.tensor(self.end / self.tau))
#         alphas_cumprod = (-torch.sigmoid((t * (self.end - self.start) + self.start) / self.tau) + v_end) / (v_end - v_start)
#         alphas_cumprod = alphas_cumprod.clone() / alphas_cumprod[0]  # Clone to avoid in-place operation
#         betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
#         return torch.clamp(betas, self.clamp_min, 0.999)

# Build Hyperbolic beta schedule knowing alpha_t is defined by 1/(1 + 1/(T-t))
class HyperbolicBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int):
        super().__init__(timesteps)

    def get_schedule(self) -> Tensor:
        # Creating a tensor for t that avoids the endpoint to prevent division by zero
        t = torch.linspace(0, self.timesteps - 1, self.timesteps, dtype=torch.float64)  # Corrected range
        betas = 1 - 1. / (1. + 1. / (self.timesteps - 1 - t))  # Prevents division by zero
        return betas

# # Quadratic leads to same output at hyperbolic
# class QuadraticBetaSchedule(BetaSchedule):
#     def __init__(self, timesteps: int, beta_start :float = 0.0001, beta_end: float = 0.02):
#         super().__init__(timesteps)
#         self.beta_start = beta_start
#         self.beta_end = beta_end

#     def get_schedule(self) -> Tensor:
#         return torch.linspace(self.beta_start**0.5, self.beta_end**0.5, timesteps) ** 2


import sys ; import inspect 
from torch.nn import functional as F

def list_beta_schedules():
    # Get all classes in the current module
    current_module = sys.modules[__name__]
    classes = inspect.getmembers(current_module, inspect.isclass)
    
    # Filter classes that end with 'BetaSchedule'
    schedule_classes = {name.replace('BetaSchedule', '').lower(): cls 
                        for name, cls in classes 
                        if name.endswith('BetaSchedule') and issubclass(cls, BetaSchedule)
                        and name != 'BetaSchedule'}
    
    return schedule_classes

# Make sure to convert constants to float32 if not done already
def build_beta_schedule(timesteps: int, type: str, **kwargs) -> dict:
    # Retrieve the appropriate schedule class based on type
    schedule_classes = list_beta_schedules()  # Assuming this function returns available schedules
    if type.lower() not in schedule_classes:
        raise ValueError(f"Unknown beta schedule: {type}. Available schedules: {', '.join(schedule_classes.keys())}")
    
    # Generate beta values using the selected schedule
    schedule_class = schedule_classes[type.lower()]
    betas = schedule_class(timesteps, **kwargs).get_schedule().float()  # Ensure betas are float32

    # Calculate alphas and cumulative products
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

    # Calculate necessary constants for diffusion
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    log_one_minus_alphas_cumprod = torch.log(1.0 - alphas_cumprod)
    sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
    sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

    # Calculations for posterior q(x_{t-1} | x_t, x_0)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_log_variance_clipped = torch.log(torch.clamp(posterior_variance, min=1e-20))
    posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

    # Construct and return all necessary constants in a dictionary
    timesteps = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
    const_dict = {
        'timesteps': timesteps,
        'betas': betas,
        'alphas_cumprod': alphas_cumprod,
        'alphas_cumprod_prev': alphas_cumprod_prev,
        'sqrt_recip_alphas': sqrt_recip_alphas,
        'sqrt_alphas_cumprod': sqrt_alphas_cumprod,
        'sqrt_one_minus_alphas_cumprod': sqrt_one_minus_alphas_cumprod,
        'log_one_minus_alphas_cumprod': log_one_minus_alphas_cumprod,
        'sqrt_recip_alphas_cumprod': sqrt_recip_alphas_cumprod,
        'sqrt_recipm1_alphas_cumprod': sqrt_recipm1_alphas_cumprod,
        'posterior_variance': posterior_variance,
        'posterior_log_variance_clipped': posterior_log_variance_clipped,
        'posterior_mean_coef1': posterior_mean_coef1,
        'posterior_mean_coef2': posterior_mean_coef2,
        'SNR': alphas_cumprod / (1 - alphas_cumprod)
    }
    return const_dict

    