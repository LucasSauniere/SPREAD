import torch
from math import pi
from torch import Tensor
from torch.special import expm1
from typing import Tuple, Callable


# #   ___             _   _               _      _      __ _      _ _   _          
# #  | __|  _ _ _  __| |_(_)___ _ _  __ _| |  __| |___ / _(_)_ _ (_) |_(_)___ _ _  
# #  | _| || | ' \/ _|  _| / _ \ ' \/ _` | | / _` / -_)  _| | ' \| |  _| / _ \ ' \ 
# #  |_| \_,_|_||_\__|\__|_\___/_||_\__,_|_| \__,_\___|_| |_|_||_|_|\__|_\___/_||_|


# # def linear_beta_schedule(
# #         timesteps: int
# #         ) -> Tensor:
    
# #     scale = 1000 / timesteps
# #     beta_start, beta_end = scale * 0.0001, scale * 0.02
# #     return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)

# # def cosine_beta_schedule(
# #         timesteps: int, 
# #         s: float = 0.008) -> Tensor:
    
# #     t = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
# #     alphas_cumprod = (torch.cos((t + s) / (1 + s) * pi * 0.5) ** 2) / (torch.cos(s / (1 + s) * pi * 0.5) ** 2)
# #     betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
# #     return torch.clamp(betas, 0, 0.999)

# # def sigmoid_beta_schedule(
# #         timesteps: int, 
# #         start: int = -3, 
# #         end: int = 3, 
# #         tau: int = 1, 
# #         clamp_min: float = 0) -> Tensor:
# #     t = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
# #     v_start, v_end = torch.sigmoid(torch.tensor(start / tau)), torch.sigmoid(torch.tensor(end / tau))
# #     alphas_cumprod = (-torch.sigmoid((t * (end - start) + start) / tau) + v_end) / (v_end - v_start)
# #     alphas_cumprod /= alphas_cumprod[0]
# #     betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
# #     return torch.clamp(betas, clamp_min, 0.999)

# # def build_beta_schedule(timesteps: int, kind: str, **kwargs) -> Tensor:
# #     schedules = {
# #         'linear': linear_beta_schedule,
# #         'cosine': cosine_beta_schedule,
# #         'sigmoid': sigmoid_beta_schedule
# #     }
# #     if kind in schedules:
# #         return schedules[kind](timesteps, **kwargs)
# #     else:
# #         raise ValueError(f'Unknown beta schedule: {kind}')
    
# # def linear_beta_log_snr(timesteps: Tensor) -> Tensor:
# #     return -torch.log(expm1(1e-4 + 10 * (timesteps ** 2))).clamp(min=1e-20)

# # def cosine_alpha_log_snr(timesteps: Tensor, s: float = 0.008) -> Tensor:
# #     return -torch.log((torch.cos((timesteps + s) / (1 + s) * pi * 0.5) ** -2) - 1).clamp(min=1e-20)

# # def log_snr_to_alpha(log_snr: Tensor) -> Tuple[Tensor, Tensor]:
# #     return torch.sqrt(torch.sigmoid(log_snr)), torch.sqrt(torch.sigmoid(-log_snr))

# # def build_noise_schedule(schedule: str) -> Callable:
# #     schedules = {
# #         'linear': linear_beta_log_snr,
# #         'cosine': cosine_alpha_log_snr
# #     }
# #     if schedule in schedules:
# #         return schedules[schedule]
# #     else:
# #         raise ValueError(f'Unknown noise schedule: {schedule}')



# ################ VERSION IN PSFZERNET ################
# from torch import nn 
# import torch.nn.functional as F
# # Different type of beta schedule
# def linear_beta_schedule(timesteps, beta_start = 1e-4, beta_end = 0.02):
#     """
#     linar schedule 
#     proposed in original DDPM paper https://arxiv.org/abs/2006.11239
#     """
#     return torch.linspace(beta_start, beta_end, timesteps)

# def cosine_beta_schedule(timesteps, 
#                         #  s=0.008,
#                          s=0.002
#                          ):
#     """
#     cosine schedule 
#     proposed in https://arxiv.org/abs/2102.09672
#     """
#     steps = timesteps + 1
#     x = torch.linspace(0, timesteps, steps)
#     alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
#     alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
#     betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
#     return torch.clip(betas, 0.0001, 0.9999)

# def sigmoid_beta_schedule(timesteps, 
#                           start = -3, end = 3, 
#                           tau = 1, clamp_min = 1e-5):
#     """
#     sigmoid schedule
#     proposed in https://arxiv.org/abs/2212.11972 - Figure 8
#     better for images > 64x64, when used during training
#     """
#     steps = timesteps + 1
#     t = torch.linspace(0, timesteps, steps, dtype = torch.float64) / timesteps
#     v_start = torch.tensor(start / tau).sigmoid()
#     v_end = torch.tensor(end / tau).sigmoid()
#     alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
#     alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
#     betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
#     return torch.clip(betas, 0, 0.999)




# # Function to get alphas and betas
# def get_alph_bet(timesteps, schedule=cosine_beta_schedule):
    
#     # define beta
#     betas = schedule(timesteps)

#     # define alphas 
#     alphas = 1. - betas
#     alphas_cumprod = torch.cumprod(alphas, axis=0) # cumulative product of alpha
#     alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)  # corresponding to the prev const
#     sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

#     # calculations for diffusion q(x_t | x_{t-1}) and others
#     sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
#     sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

#     # calculations for posterior q(x_{t-1} | x_t, x_0)
#     posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
    
#     const_dict = {
#         'betas': betas,
#         'sqrt_recip_alphas': sqrt_recip_alphas,
#         'sqrt_alphas_cumprod': sqrt_alphas_cumprod,
#         'sqrt_one_minus_alphas_cumprod': sqrt_one_minus_alphas_cumprod,
#         'posterior_variance': posterior_variance
#     }
    
#     return const_dict

# # extract the values needed for time t
# def extract(constants, batch_t, x_shape):
#     diffusion_batch_size = batch_t.shape[0]
#     # get a list of the appropriate constants of each timesteps
#     out = constants.gather(-1, batch_t.cpu()) 
#     return out.reshape(diffusion_batch_size, *((1,) * (len(x_shape) - 1))).to(batch_t.device)

# # forward diffusion (using the nice property)
# def q_sample(constants_dict, batch_x0, batch_t, noise=None):
#     if noise is None:
#         noise = torch.randn_like(batch_x0)

#     sqrt_alphas_cumprod_t = extract(constants_dict['sqrt_alphas_cumprod'], batch_t, batch_x0.shape)
#     sqrt_one_minus_alphas_cumprod_t = extract(
#         constants_dict['sqrt_one_minus_alphas_cumprod'], batch_t, batch_x0.shape
#     )
#     return sqrt_alphas_cumprod_t * batch_x0 + sqrt_one_minus_alphas_cumprod_t * noise

################ VERSION IN PSFZERNET ################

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

class LinearBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int):
        super().__init__(timesteps)
        self.scale = 1000 / timesteps

    def get_schedule(self) -> Tensor:
        beta_start, beta_end = self.scale * 0.0001, self.scale * 0.02
        return torch.linspace(beta_start, beta_end, self.timesteps, dtype=torch.float64)

class CosineBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int, s: float = 0.008):
        super().__init__(timesteps)
        self.s = s

    # def get_schedule(self) -> Tensor:
    #     t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
    #     alphas_cumprod = (torch.cos((t + self.s) / (1 + self.s) * pi * 0.5) ** 2) / (torch.cos(self.s / (1 + self.s) * pi * 0.5) ** 2)
    #     betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    #     return torch.clamp(betas, 0, 0.999)

    def get_schedule(self) -> Tensor:
        t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
        s_tensor = torch.tensor(self.s, dtype=torch.float64)  # Ensure self.s is a tensor
        alphas_cumprod = (torch.cos((t + s_tensor) / (1 + s_tensor) * pi * 0.5) ** 2) / (torch.cos(s_tensor / (1 + s_tensor) * pi * 0.5) ** 2)
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0, 0.999)

class SigmoidBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int, start: int = -3, end: int = 3, tau: int = 1, clamp_min: float = 0):
        super().__init__(timesteps)
        self.start = start
        self.end = end
        self.tau = tau
        self.clamp_min = clamp_min

    def get_schedule(self) -> Tensor:
        t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
        v_start = torch.sigmoid(torch.tensor(self.start / self.tau))
        v_end = torch.sigmoid(torch.tensor(self.end / self.tau))
        alphas_cumprod = (-torch.sigmoid((t * (self.end - self.start) + self.start) / self.tau) + v_end) / (v_end - v_start)
        alphas_cumprod = alphas_cumprod.clone() / alphas_cumprod[0]  # Clone to avoid in-place operation
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, self.clamp_min, 0.999)

# Build Hyperbolic beta schedule knowing alpha_t is defined by 1/(1 + 1/(T-t))
class HyperbolicBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int):
        super().__init__(timesteps)

    def get_schedule(self) -> Tensor:
        # Creating a tensor for t that avoids the endpoint to prevent division by zero
        t = torch.linspace(0, self.timesteps - 1, self.timesteps, dtype=torch.float64)  # Corrected range
        betas = 1 - 1. / (1. + 1. / (self.timesteps - 1 - t))  # Prevents division by zero
        return betas


import sys ; import inspect 
from torch.nn import functional as F
def build_beta_schedule(timesteps: int, type: str, **kwargs) -> np.ndarray:
    # Get all classes in the current module
    current_module = sys.modules[__name__]
    classes = inspect.getmembers(current_module, inspect.isclass)
    
    # Filter classes that end with 'BetaSchedule'
    schedule_classes = {name.replace('BetaSchedule', '').lower(): cls 
                        for name, cls in classes 
                        if name.endswith('BetaSchedule') and issubclass(cls, BetaSchedule)}
    
    if type.lower() in schedule_classes:
        schedule_class = schedule_classes[type.lower()]
        betas = schedule_class(timesteps, **kwargs).get_schedule()
        # define alphas 
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0) # cumulative product of alpha
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)  # corresponding to the prev const
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        
        const_dict = {
            'betas': betas,
            'sqrt_recip_alphas': sqrt_recip_alphas,
            'sqrt_alphas_cumprod': sqrt_alphas_cumprod,
            'sqrt_one_minus_alphas_cumprod': sqrt_one_minus_alphas_cumprod,
            'posterior_variance': posterior_variance
        }
        
        return const_dict
    else:
        raise ValueError(f'Unknown beta schedule: {type}. Available schedules: {", ".join(schedule_classes.keys())}')


# class DiffusionConstants:
#     def __init__(self, beta_schedule: BetaSchedule):
#         self.betas = beta_schedule.get_schedule()
#         self.alphas = 1. - self.betas
#         self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
#         self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
#         self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
#         self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
#         self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
#         self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)



# # Example usage in training:
# # beta_schedule = build_beta_schedule(1000, 'cosine', s=0.008)