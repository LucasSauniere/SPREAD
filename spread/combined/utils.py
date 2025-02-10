import numpy as np
import torch

def SNR_to_t(SNR,s=8e-3):
    s_tens = torch.tensor(s)
    a = torch.cos(torch.pi/(2*(1+1/s_tens)))
    return 2*(1+s_tens)*torch.acos(a*torch.sqrt(SNR/(1+SNR)))/torch.pi - s_tens

def generate_SNR_sampling(min_snr = 1 , max_snr = 1e4, num_timesteps = 1000, num_samples = 128):
    """
    Generate a batch of SNRs and corresponding timesteps for diffusion sampling.
    Idea is to generate a batch of SNRs in decreasing order using logspace sampling, and then convert them to timesteps.
    """
    log_bounds = (np.log10(min_snr), np.log10(max_snr))
    batch_snrs = torch.pow(torch.tensor(float(10)),torch.linspace(log_bounds[0], log_bounds[1], steps=num_samples))
    batch_snrs = batch_snrs.flip(0) # Flip so that timestep is in increasing order
    
    batch_timesteps = SNR_to_t(batch_snrs)*num_timesteps
    batch_timesteps = batch_timesteps.long()
    batch_timesteps[batch_timesteps == num_timesteps] = num_timesteps - 1

    return batch_snrs,batch_timesteps


