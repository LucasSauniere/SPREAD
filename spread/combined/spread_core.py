import torch
import torch.nn as nn
from tqdm.auto import tqdm

class GaussianDiffusion(nn.Module):
    def __init__(self, 
                denoiser=None,
                constants_dict=None, 
                num_timesteps = 1000 ,
                device = 'cuda'
                ):
        """
        Initialize the GaussianDiffusion class.

        Args:
            model: The UNet model or other diffusion model.
            constants_dict: Dictionary of diffusion constants (betas, alphas, etc.).
            device: Device to run the model on (CPU or GPU).
            num_timesteps: Number of timesteps for the diffusion process.
        """
        super(GaussianDiffusion,self).__init__()
        self.denoiser = denoiser
        self.constants_dict = constants_dict
        self.num_timesteps = num_timesteps
        self.device = device

    @staticmethod
    def extract(constants, batch_t, x_shape):
        """
        Extract values for the given batch_t from the constants.

        Args:
            constants: Tensor of constants (e.g., betas, alphas).
            batch_t: Tensor of timesteps.
            x_shape: Shape of the input tensor.

        Returns:
            Extracted tensor of constants corresponding to batch_t.
        """
        batch_size = batch_t.shape[0]
        out = constants.gather(-1, batch_t.cpu())
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(batch_t.device)

    def q_sample(self, batch_x0, batch_t, noise=None):
        """
        Perform forward diffusion to add noise to the input.

        Args:
            batch_x0: Original (clean) images.
            batch_t: Timesteps for the batch.
            noise: Optional noise tensor. If None, randomly generated.

        Returns:
            Noisy images.
        """
        if noise is None:
            noise = torch.randn_like(batch_x0)

        sqrt_alphas_cumprod_t = self.extract(
            self.constants_dict['sqrt_alphas_cumprod'], batch_t, batch_x0.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self.extract(
            self.constants_dict['sqrt_one_minus_alphas_cumprod'], batch_t, batch_x0.shape
        )

        return sqrt_alphas_cumprod_t * batch_x0 + sqrt_one_minus_alphas_cumprod_t * noise

    @torch.no_grad()
    def p_sample(self, batch_xt, predicted_noise, batch_t):
        """
        Perform reverse diffusion (denoising) step.

        Args:
            batch_xt: Noisy input tensor at time t.
            predicted_noise: Noise predicted by the model.
            batch_t: Current timestep.

        Returns:
            Denoised image tensor for the next timestep.
        """
        betas_t = self.extract(self.constants_dict['betas'], batch_t, batch_xt.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(
            self.constants_dict['sqrt_one_minus_alphas_cumprod'], batch_t, batch_xt.shape
        )
        sqrt_recip_alphas_t = self.extract(
            self.constants_dict['sqrt_recip_alphas'], batch_t, batch_xt.shape
        )

        model_mean = sqrt_recip_alphas_t * (
            batch_xt - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        posterior_variance_t = self.extract(
            self.constants_dict['posterior_variance'], batch_t, batch_xt.shape
        )

        noise = torch.randn_like(batch_xt)
        predicted_image = model_mean.clone()
        t_zero_index = (batch_t == 0)

        predicted_image[~t_zero_index] = model_mean[~t_zero_index] + (
            torch.sqrt(posterior_variance_t[~t_zero_index]) * noise[~t_zero_index]
        )

        return predicted_image


    @torch.no_grad()
    def denoise(self, batch_xt, batch_t):
        """
        Denoise a given noisy image batch_xt at the specified timestep `batch_t`.
        If `batch_t` is a tensor of constant values, the denoising is performed globally for all timesteps.

        Args:
            batch_xt (torch.Tensor): Noisy images of shape [batch_size, channels, height, width].
            batch_t (torch.Tensor): Timesteps of shape [batch_size].

        Returns:
            torch.Tensor: Denoised images of shape [batch_size, channels, height, width].
        """
        batch_t_copy = batch_t.clone()  # Clone batch_t to avoid modifying the original tensor
        # Save initial predicted_noise : 
        predicted_noise = self.denoiser(batch_xt, batch_t_copy,return_features=False)
        
        if torch.all(batch_t == batch_t[0]):  # Check if all timesteps are the same
            # Classical loop for constant timesteps
            constant_timestep = batch_t[0].item()
            for t in tqdm(reversed(range(0, constant_timestep)), desc='Sampling loop (constant timestep)', total=constant_timestep):
                predicted_noise = self.denoiser(batch_xt, batch_t_copy,return_features=False)
                batch_xt = self.p_sample(batch_xt, predicted_noise, batch_t_copy)
                batch_t_copy -= 1
        else:
            # Loop individually over decreasing values for each timestep
            max_timestep = batch_t_copy.max().item()
            for t in tqdm(reversed(range(0, max_timestep)), desc='Sampling loop (variable timesteps)', total=max_timestep):
                batch_t_copy = batch_t.clone()
                # Identify which elements in the batch need processing at this timestep
                active_mask = batch_t_copy > 0
                if not torch.any(active_mask):  # If all timesteps are processed, exit early
                    break
                
                # Process only active samples
                batch_t_active = batch_t_copy[active_mask]
                batch_xt_active = batch_xt[active_mask]
                
                predicted_noise = self.denoiser(batch_xt_active, batch_t_active,return_features=False)
                batch_xt_active = self.p_sample(batch_xt_active, predicted_noise, batch_t_active)
                
                # Update active samples in the original batch
                batch_xt[active_mask] = batch_xt_active
                batch_t_copy[active_mask] -= 1
        
        return batch_xt 

    @torch.no_grad()
    def ddpm_sampling(self, batch_xt, batch_t):
        self.denoiser.eval()
        batch_xt_copy = batch_xt.clone()  # Clone batch_xt to avoid modifying the original tensor
        batch_t_copy = batch_t.clone()  # Clone batch_t to avoid modifying the original tensor
        # Loop individually over decreasing values for each timestep
        max_timestep = batch_t_copy.max().item()
        for t in tqdm(reversed(range(0, max_timestep)), desc='DDPM sampling loop (variable timesteps)', total=max_timestep):
            # batch_t_copy = batch_t.clone()
            # Identify which elements in the batch need processing at this timestep
            active_mask = batch_t_copy > 0
            if not torch.any(active_mask):  # If all timesteps are processed, exit early
                break
            
            # Process only active samples
            batch_t_active = batch_t_copy[active_mask]
            batch_xt_active = batch_xt_copy[active_mask]
            
            predicted_noise = self.denoiser(batch_xt_active, batch_t_active,return_features=False)
            batch_xt_active = self.p_sample(batch_xt_active, predicted_noise, batch_t_active)
            
            # Update active samples in the original batch
            batch_xt_copy[active_mask] = batch_xt_active
            batch_t_copy[active_mask] -= 1

        return batch_xt_copy 

    @torch.no_grad()
    def ddim_sampling(self, batch_xt, batch_t):
        self.denoiser.eval()
        raise ValueError(f"Method ddim_sampling not implemented yet.")
