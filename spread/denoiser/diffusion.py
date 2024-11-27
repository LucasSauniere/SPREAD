
from functools import partial
import torch
from torch import nn
from tqdm.auto import tqdm

class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        denoise_fn,
        *,
        image_size=32,
        channels=1,
        timesteps=1000,
        loss_type='l1',
        constants_dict=None  # Dictionary containing precomputed constants
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn
        self.loss_type = loss_type
        self.device = next(denoise_fn.parameters()).device

        # Initialize constants from `constants_dict`
        if constants_dict:
            self.num_timesteps = timesteps
            for key, value in constants_dict.items():
                # Register each constant as a buffer, cloning and detaching to avoid warnings
                self.register_buffer(key, value.clone().detach())

            # Should remove this, and call directly the variable
            self.constants_dict = constants_dict
        else:
            raise ValueError("constants_dict must be provided with all required constants.")

    # Extracts constants for the specified time steps, reshaping to match `x_shape`
    def extract(self, constants, batch_t, x_shape):
        batch_size = batch_t.shape[0]
        out = constants.gather(-1, batch_t.cpu())
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(batch_t.device)

    # Forward diffusion step: adds noise to the input `batch_x0` at the specified time `batch_t`
    def q_sample(self, batch_x0, batch_t, noise=None):
        if noise is None:
            noise = torch.randn_like(batch_x0)
        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, batch_t, batch_x0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, batch_t, batch_x0.shape)
        return sqrt_alphas_cumprod_t * batch_x0 + sqrt_one_minus_alphas_cumprod_t * noise

    @torch.no_grad()
    def p_sample(self, batch_xt, predicted_noise, batch_t):
        # We first get every constants needed and send them in right device
        betas_t = self.extract(self.constants_dict['betas'], batch_t, batch_xt.shape).to(batch_xt.device)
        sqrt_one_minus_alphas_cumprod_t = self.extract(
            self.constants_dict['sqrt_one_minus_alphas_cumprod'], batch_t, batch_xt.shape
        ).to(batch_xt.device)
        sqrt_recip_alphas_t = self.extract(
            self.constants_dict['sqrt_recip_alphas'], batch_t, batch_xt.shape
        ).to(batch_xt.device)
        
        # Equation 11 in the ddpm paper
        # Use predicted noise to predict the mean (mu theta)
        model_mean = sqrt_recip_alphas_t * (
            batch_xt - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )
        
        # We have to be careful to not add noise if we want to predict the final image
        predicted_image = torch.zeros(batch_xt.shape).to(batch_xt.device)
        t_zero_index = (batch_t == torch.zeros(batch_t.shape).to(batch_xt.device))
        
        # Algorithm 2 line 4, we add noise when timestep is not 1:
        posterior_variance_t = self.extract(self.constants_dict['posterior_variance'], batch_t, batch_xt.shape)
        noise = torch.randn_like(batch_xt)  # create noise, same shape as batch_x
        predicted_image[~t_zero_index] = model_mean[~t_zero_index] + (
            torch.sqrt(posterior_variance_t[~t_zero_index]) * noise[~t_zero_index]
        ) 
        
        # If t=1 we don't add noise to mu
        predicted_image[t_zero_index] = model_mean[t_zero_index]
        
        return predicted_image

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sampling(self, shape):
        # DEVICE = model.device
        b = shape[0]
        # start from pure noise (for each example in the batch)
        batch_xt = torch.randn(shape, device=self.device)
        
        batch_t = torch.ones(shape[0]) * self.num_timesteps  # create a vector with batch-size time the timestep
        batch_t = batch_t.type(torch.int64).to(self.device)
        
        imgs = []

        for t in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
            batch_t -= 1
            predicted_noise = self.denoise_fn(batch_xt, batch_t)
            
            batch_xt = self.p_sample(batch_xt, predicted_noise, batch_t)
            
            imgs.append(batch_xt.cpu())
            
        return imgs

    # def p_losses(self, batch_x0, batch_t, noise):
    #     batch_xt = self.q_sample(batch_x0, batch_t, noise)
    #     predicted_noise = self.denoise_fn(batch_xt, batch_t)
    #     predicted_image = self.p_sample(batch_xt, predicted_noise, batch_t)
        
    #     if self.loss_type == 'l1':
    #         loss = nn.L1Loss(reduction='none')(predicted_image, batch_x0)
    #     elif self.loss_type == 'l2':
    #         loss = nn.MSELoss(reduction='none')(predicted_image, batch_x0)
    #     else:
    #         raise ValueError("Invalid loss type. Must be 'l1' or 'l2'.")
        
    #     return loss, predicted_image

    
    # # Reverse diffusion step to denoise `batch_xt` based on predicted noise from the model
    # @torch.no_grad()
    # def p_sample(self, batch_xt, predicted_noise, batch_t):
    #     betas_t = self.extract(self.betas, batch_t, batch_xt.shape).to(device)
    #     sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, batch_t, batch_xt.shape)
    #     sqrt_recip_alphas_t = self.extract(self.sqrt_recip_alphas_cumprod, batch_t, batch_xt.shape)

    #     # Compute model mean (mu_theta) from predicted noise
    #     model_mean = sqrt_recip_alphas_t * (batch_xt - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)

    #     # Handle the addition of noise based on whether t > 0
    #     t_zero_index = (batch_t == 0)  # Check where t is 0 (final denoised output)
    #     predicted_image = torch.zeros_like(batch_xt)
        
    #     # Add noise if t > 0
    #     posterior_variance_t = self.extract(self.posterior_variance, batch_t, batch_xt.shape)
    #     noise = torch.randn_like(batch_xt)
    #     predicted_image[~t_zero_index] = model_mean[~t_zero_index] + torch.sqrt(posterior_variance_t[~t_zero_index]) * noise[~t_zero_index]
        
    #     # If t == 0, no noise is added
    #     predicted_image[t_zero_index] = model_mean[t_zero_index]

    #     return predicted_image

    # # Sampling function: generates denoised images from pure noise
    # @torch.no_grad()
    # def sampling(self, shape):
    #     device = self.betas.device  # Get device from registered buffers
    #     batch_xt = torch.randn(shape, device=device)
        
    #     # Initialize the timestep tensor to the highest timestep
    #     batch_t = torch.full((shape[0],), self.num_timesteps - 1, dtype=torch.int64, device=device)
        
    #     imgs = []
    #     for t in tqdm(reversed(range(self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
    #         batch_t.fill_(t)  # Set all timesteps to the current timestep `t`
    #         predicted_noise = self.denoise_fn(batch_xt, batch_t)
    #         batch_xt = self.p_sample(batch_xt, predicted_noise, batch_t)
    #         imgs.append(batch_xt.cpu())
        
    #     return imgs


    def forward(self, x, *args, **kwargs):
        b, c, h, w, device = *x.shape, x.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x, t, *args, **kwargs)

