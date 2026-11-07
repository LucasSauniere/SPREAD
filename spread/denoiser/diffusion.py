
import torch
import torch.nn as nn
from tqdm.auto import tqdm
import numpy as np 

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
                
                # # **Clip the intermediate outputs to [-1, 1]**
                # batch_xt_active = torch.clamp(batch_xt_active, -1.0, 1.0)

                # Update active samples in the original batch
                batch_xt[active_mask] = batch_xt_active
                batch_t_copy[active_mask] -= 1
        
        return batch_xt 

    @torch.no_grad()
    def ddpm_sampling(self, batch_xt, batch_t,clip_denoised=False):
        self.denoiser.eval()
        batch_xt_copy = batch_xt.clone()  # Clone batch_xt to avoid modifying the original tensor
        batch_t_copy = batch_t.clone()  # Clone batch_t to avoid modifying the original tensor
        # Schedule index k holds x_{k+1}, and p_sample at index k maps x_{k+1} to x_k. A sample at index
        # k therefore needs k + 1 reverse steps, the last one at index 0 (noise-free, x_1 -> x_0).
        # Before D-22 the loop stopped after index 1 and returned x_1.
        max_timestep = batch_t_copy.max().item()
        for t in tqdm(reversed(range(0, max_timestep + 1)), desc='DDPM sampling loop (variable timesteps)', total=max_timestep + 1):
            # batch_t_copy = batch_t.clone()
            # Identify which elements in the batch need processing at this timestep
            active_mask = batch_t_copy >= 0
            if not torch.any(active_mask):  # If all timesteps are processed, exit early
                break
            
            # Process only active samples
            batch_t_active = batch_t_copy[active_mask]
            batch_xt_active = batch_xt_copy[active_mask]
            
            predicted_noise = self.denoiser(batch_xt_active, batch_t_active,return_features=False)
            batch_xt_active = self.p_sample(batch_xt_active, predicted_noise, batch_t_active)

            # **Clip the intermediate outputs to [-1, 1]**
            if clip_denoised:
                batch_xt_active = torch.clamp(batch_xt_active, -1.0, 1.0)
            
            # Update active samples in the original batch
            batch_xt_copy[active_mask] = batch_xt_active
            batch_t_copy[active_mask] -= 1

        return batch_xt_copy 


    @torch.no_grad()
    def ddim_sampling(
            self,
            batch_xt: torch.Tensor,
            batch_t: torch.Tensor,
            steps: int = 50,
            method: str = "linear",
            eta: float = 0.0,
            only_return_x_0: bool = True,
            interval: int = 1,
            clip_denoised: bool = False,
        ) -> torch.Tensor:
        """
        Perform DDIM-based accelerated sampling starting from partially noised images.
        This method is analogous to your DDPM sampling but makes use of the DDIM update rule.

        Args:
            batch_xt: Noisy input tensor at various timesteps. 
                      Shape: (batch_size, channels, height, width).
            batch_t: A tensor containing the current time step for each image in the batch.
            steps: Number of DDIM sampling steps to perform.
            method: The scheduling method to choose timesteps ("linear" or "quadratic").
            eta: Controls the stochasticity in the update (η = 0 gives a deterministic DDIM update).
            only_return_x_0: If True, only the final denoised image is returned.
            interval: When only_return_x_0 is False, save intermediate images every `interval` steps.
            clip_denoised: Whether to clip intermediate outputs to the range [-1, 1].

        Returns:
            If only_return_x_0 is True, a tensor of shape (batch_size, channels, height, width) is returned.
            Otherwise, a tensor containing intermediate snapshots is returned,
            with shape (batch_size, num_samples, channels, height, width).
        """
        # # Create a schedule for the DDIM sampling steps.
        # if method == "linear":
        #     step_interval = self.num_timesteps // steps
        #     time_steps = np.arange(0, self.num_timesteps, step_interval)
        # elif method == "quadratic":
        #     time_steps = (np.linspace(0, np.sqrt(self.num_timesteps * 0.8), steps) ** 2).astype(np.int32)
        # else:
        #     raise NotImplementedError(f"Sampling method {method} is not implemented!")

        time_steps = timesteps_true

        # Adjust schedule: add 1 so that timesteps align with the cumulative product indexing.
        time_steps = time_steps + 1  
        # Create the "previous" timetable. For the first step, the previous time is 0.
        time_steps_prev = np.concatenate(([0], time_steps[:-1]))
        num_steps = len(time_steps)

        # Clone inputs so that originals are not modified.
        batch_xt_copy = batch_xt.clone()
        batch_t_copy = batch_t.clone()

        if not only_return_x_0:
            intermediates = [torch.clamp(batch_xt_copy, -1.0, 1.0)]

        # Loop over the scheduled timesteps in reverse order.
        for i in tqdm(reversed(range(num_steps)), desc="DDIM sampling loop", total=num_steps):
            current_step = int(time_steps[i])
            prev_step = int(time_steps_prev[i])

            # Identify samples whose current timestep is at or above the scheduled current_step.
            active_mask = batch_t_copy >= current_step
            if torch.any(active_mask):
                x_active = batch_xt_copy[active_mask]
                # Create a time tensor for the active samples.
                t_tensor = torch.full((x_active.shape[0],), current_step, device=x_active.device, dtype=torch.long)

                # Predict the noise using the denoiser.
                predicted_noise = self.denoiser(x_active, t_tensor)

                # Extract cumulative product values for current and previous timesteps.
                alpha_t = self.extract(self.constants_dict['sqrt_alphas_cumprod'],t_tensor, x_active.shape)
                t_prev_tensor = torch.full((x_active.shape[0],), prev_step, device=x_active.device, dtype=torch.long)
                alpha_t_prev = self.extract(self.constants_dict['sqrt_alphas_cumprod'],t_prev_tensor, x_active.shape)

                # Compute sigma_t as defined in the DDIM paper.
                sigma_t = eta * torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))

                # Sample random noise.
                epsilon_t = torch.randn_like(x_active)

                # Apply the DDIM update rule.
                x_prev = (
                    torch.sqrt(alpha_t_prev / alpha_t) * x_active +
                    (torch.sqrt(1 - alpha_t_prev - sigma_t ** 2) -
                     torch.sqrt((alpha_t_prev * (1 - alpha_t)) / alpha_t)) * predicted_noise +
                    sigma_t * epsilon_t
                )

                if clip_denoised:
                    x_prev = torch.clamp(x_prev, -1.0, 1.0)

                # Update the active samples.
                batch_xt_copy[active_mask] = x_prev
                # Update their corresponding timesteps to the previous step.
                batch_t_copy[active_mask] = prev_step

                if not only_return_x_0 and ((i % interval) == 0 or i == 0):
                    intermediates.append(torch.clamp(batch_xt_copy, -1.0, 1.0))

        if only_return_x_0:
            return batch_xt_copy  # Final denoised output.
        else:
            return torch.stack(intermediates, dim=1)  # Stack intermediate outputs along a new dimension.