
import torch 
import numpy as np

def create_batch_t(sample_size, num_timesteps, device, approach="exponential", scale=1.0, p=0.01):
    """
    Create a batch_t tensor with different approaches for generating decreasing frequency distributions.
    
    Args:
        sample_size (int): Number of samples in the batch.
        num_timesteps (int): Maximum value of t (exclusive).
        device (torch.device): Device to create the tensor on.
        approach (str): Method to generate the distribution ("exponential", "geometric", "custom").
        scale (float): Scale factor for the exponential distribution (used if approach="exponential").
        p (float): Probability parameter for the geometric distribution (used if approach="geometric").
    
    Returns:
        torch.Tensor: A tensor of shape (sample_size,) with values in range [0, num_timesteps-1].
    """
    if approach == "linear":
        # Linear decay: frequency decreases linearly as t increases
        batch_t = torch.arange(num_timesteps - 1, 0, -num_timesteps / sample_size).to(device).long()
    elif approach == "exponential":
        # Exponential decay: smaller values are more frequent, larger values are less frequent
        exp_samples = torch.empty(sample_size).exponential_() * scale # Scale the samples
        alpha = 1
        exp_samples = exp_samples + torch.sqrt(alpha * exp_samples) # Scale the samples
        exp_samples = exp_samples / exp_samples.max()  # Normalize to [0, 1]
        batch_t = (exp_samples * (num_timesteps - 1)).to(device).long()  # Scale to [0, T-1]
    
    elif approach == "geometric":
        # Geometric distribution: similar to exponential, but in discrete steps
        geom_samples = torch.distributions.Geometric(p).sample((sample_size,)).to(device)
        batch_t = torch.clamp(geom_samples - 1, min=0, max=num_timesteps - 1).long()  # Clamp to [0, T-1]

    elif approach == "sqrt":
        # Inverse square root decay: frequency decreases as the square root of t
        probs = np.array([1 / np.sqrt(t + 1) for t in range(num_timesteps)])  # Inverse square root decay
        probs = probs / probs.sum()  # Normalize to make it a valid probability distribution
        batch_t = np.random.choice(range(num_timesteps), size=sample_size, p=probs)
        batch_t = torch.tensor(batch_t, device=device, dtype=torch.long)
    
    elif approach == "custom":
        # Custom quadratic decay: frequency decreases quadratically as t increases
        probs = np.array([(num_timesteps - t) ** 2 for t in range(num_timesteps)])  # Quadratic decay
        probs = probs / probs.sum()  # Normalize to make it a valid probability distribution
        batch_t = np.random.choice(range(num_timesteps), size=sample_size, p=probs)
        batch_t = torch.tensor(batch_t, device=device, dtype=torch.long)
    
    else:
        raise ValueError(f"Unknown approach: {approach}. Choose from 'exponential', 'sqrt', 'geometric', or 'custom'.")
    
    return batch_t



def SNR_to_t(SNR,s=8e-3):
    """Continuous diffusion time t in [0, 1] of the cosine schedule for a given S/N (paper Eq. snr_to_t_final)."""
    s_tens = torch.tensor(s, dtype=SNR.dtype)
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
    
    # Schedule array index k holds diffusion time k + 1 (alphas_cumprod[k] = f((k+1)/T) / f(0)), so the
    # continuous index of time t*T is t*T - 1 (D-22). It is rounded down, as predict_spread rounds down
    # StepNet's continuous estimate: index = floor(t*T) - 1, so the image S/N is at or above the
    # requested S/N (median ratio 1.012, max 1.58 at S/N 1e4). Computed in float64 so the rounding does
    # not depend on float32 rounding of acos. Before D-22 the index was floor(t*T), one step too late:
    # the image S/N was below the requested S/N (median ratio 0.987, worst 0.717).
    batch_timesteps = SNR_to_t(batch_snrs.double())*num_timesteps
    batch_timesteps = torch.floor(batch_timesteps).long() - 1
    batch_timesteps = batch_timesteps.clamp(0, num_timesteps - 1)

    return batch_snrs,batch_timesteps