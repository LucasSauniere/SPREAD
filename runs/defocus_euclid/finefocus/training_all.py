import torch
import spread

from spread.psfcraft.constants import STELLAR_TEMPERATURES_MEAN


def normalize_psfs(self, psfs):
    import numpy as np
    # Instead of normalizing all PSFs to the max of the whole set, we normalize each PSF to its own max
    # Reshape to (N, -1) to find max per PSF, then reshape back
    original_shape = psfs.shape
    psfs_reshaped = psfs.reshape(psfs.shape[0], -1)
    psfs_max = psfs_reshaped.max(axis=-1, keepdims=True)
    normalized = psfs_reshaped / (psfs_max + 1e-10)
    return normalized.reshape(original_shape)

def normalize_coefficients(self, coefficients):
    """
    coefficients: np.ndarray of shape (..., N) in meters (~1e-9)
    self.wfe_budget: array of N budgets in nanometers, e.g. [0,100,100,50,50]
    """
    import numpy as np
    # Convert budgets (nm -> m), skipping piston term
    budgets_m = np.array(self.wfe_budget[1:]) * 1e-9
    # print(budgets_m)
    budgets_m[2] = budgets_m[1]  # Set defocus budget equal to astigmatism budget
    # print(budgets_m)

    # Copy coefficients to avoid modifying in-place
    y_scaled = coefficients.copy()

    y_scaled[:,:3] = budgets_m.max() * y_scaled[:,:3] / budgets_m[:3]

    y_scaled[:,2] *= 10

    # Compute summary stats
    self.dict_min_max_mean_std["Y"] = {
        "min": float(y_scaled.min()),
        "max": float(y_scaled.max()),
        "mean": float(y_scaled.mean()),
        "std": float(y_scaled.std())
    }

    y_scaled /= np.abs(y_scaled).max()

    return y_scaled

def train_for_temperature(temperature, device):
    """
    Train models for a specific stellar temperature.
    
    Args:
        temperature: Stellar temperature in Kelvin
        device: torch device (CPU or CUDA)
    """
    print(f"\n{'='*80}")
    print(f"Training models for temperature: {temperature} K")
    print(f"{'='*80}\n")
    
    use_absolution, full_absolution_even = True, True 
    type_focus = 'fine'
    mask_absolution = None

    # Load in the data using the PSF_Reader class
    psf_reader = spread.PSF_Reader(
        oversampled=False, 
        use_absolution=use_absolution,
        full_absolution_even=full_absolution_even,
        mask_absolution=mask_absolution,
        optics_name="NewtonianTelescope",
        optics_version='2',
        psf_size=16, 
        num_psfs="1e4", 
        N_orders=10,
        sampling=10 if type_focus == 'raw' else 11,
        chromatism='poly',
        filter_param='Y',
        temperature=temperature,
    )


    # from spread.euclid.utils import normalize_coefficients

    psf_reader.normalize_coefficients = normalize_coefficients.__get__(psf_reader)
    psf_reader.normalize_psfs = normalize_psfs.__get__(psf_reader)

    batch_size = 64
    proportions = [0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
        batch_size=batch_size,
        proportions=proportions,
        noise_level=None,
        shuffle=True
    )

    img_size = psf_reader.psf_size

    from spread import Trainer_Spread, get_default_task_configs

    train_w_noise = True
    if train_w_noise:
        models_names = ["Diffusion", "StepNet", "ZerNet"]
    else:
        models_names = ["Diffusion", "StepNet", "ZerNet0"]

    task_configs = get_default_task_configs(
        psf_reader, 
        task_names=models_names,
        device=device
    )

    from spread.classifier import ZerNetMini
    classifier = ZerNetMini(
        num_classes=psf_reader.N_orders, 
        img_size=img_size,
    ).to(device)

    from spread.pytorch_utils import init_weights
    classifier.apply(init_weights)

    classifier_criterion = torch.nn.SmoothL1Loss()
    classifier_optimizer = torch.optim.AdamW(classifier.parameters(), lr=2e-4, weight_decay=1e-4)

    classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        classifier_optimizer, mode="min", factor=0.5, patience=15, verbose=True, min_lr=1e-6
    )

    task_configs[models_names[2]] = {
        'model': classifier,
        'criterion': classifier_criterion,
        'optimizer': classifier_optimizer,
        'scheduler': classifier_scheduler,
        'num_epochs': 300,
        'enable_early_stopping': False,
        'early_stopping_patience': 30,
        'early_stopping_delta': 1e-5
    }

    task_configs['Diffusion']['num_epochs'] = 0
    task_configs['StepNet']['num_epochs'] = 0

    from spread.plot_utils import plot_hist
    from spread.euclid.utils import generate_residual_timesteps
    
    res_T = 5
    half_gaussian = generate_residual_timesteps(psf_reader=psf_reader, res_T=res_T)
    plot_hist(half_gaussian)

    task_configs['ZerNet']['all_timesteps'] = half_gaussian

    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)

    trainer.train()

    # Plot losses
    path_euclid_losses = "/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/spread/euclid/training/"
    trainer.plot_losses(path_euclid_losses + f'plot_losses_{temperature}K_{type_focus}.png')

    # Save models with temperature identifier
    trainer.save_models(psf_reader)
    
    print(f"\n{'='*80}")
    print(f"Finished training for temperature: {temperature} K")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # Reproducibility
    spread.set_deterministic(seed=42)

    # Device will determine whether to run the training on GPU or CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Loop over all stellar temperatures
    print(f"\nAvailable temperatures: {STELLAR_TEMPERATURES_MEAN}")
    print(f"Total number of temperatures to process: {len(STELLAR_TEMPERATURES_MEAN)}\n")
    
    for idx, temperature in enumerate(STELLAR_TEMPERATURES_MEAN, 1):
        print(f"\n>>> Processing temperature {idx}/{len(STELLAR_TEMPERATURES_MEAN)}: {temperature} K")
        try:
            train_for_temperature(temperature, device)
        except Exception as e:
            print(f"\n!!! Error training for temperature {temperature} K: {e}")
            print("Continuing with next temperature...\n")
            continue
    
    print("\n" + "="*80)
    print("All temperature trainings completed!")
    print("="*80)