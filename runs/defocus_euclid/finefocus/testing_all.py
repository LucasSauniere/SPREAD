import torch
import numpy as np
import spread
import os

from spread.psfcraft.constants import STELLAR_TEMPERATURES_MEAN

def normalize_image(image):
    """Normalize a single image to [0, 1] range."""
    min_val = np.min(image)
    max_val = np.max(image)
    normalized = (image - min_val) / (max_val - min_val)
    return normalized


def load_model_for_temperature(temperature, device):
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
    type_focus = 'finefocus'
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
        sampling=10 if type_focus == 'focus' else 11,
        chromatism='poly',
        filter_param='Y',
        temperature=temperature,
    )

    from spread.euclid.utils import normalize_coefficients
    psf_reader.normalize_coefficients = normalize_coefficients.__get__(psf_reader)
    # psf_reader.normalize_psfs = normalize_psfs.__get__(psf_reader)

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
    
    res_T = 20
    half_gaussian = generate_residual_timesteps(psf_reader=psf_reader, res_T=res_T)
    plot_hist(half_gaussian)

    task_configs['ZerNet']['all_timesteps'] = half_gaussian

    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)

    # trainer.train()

    # # Plot losses
    # path_euclid_losses = "/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/spread/euclid/training/"
    # trainer.plot_losses(path_euclid_losses + f'plot_losses_{temperature}K_{type_focus}.png')

    # # Save models with temperature identifier
    # trainer.save_models(psf_reader)
    
    trainer.load_models(psf_reader)

    model = trainer.task_configs['ZerNet']['model']
    model.eval()

    return model, psf_reader


def find_closest_temperature(teff, available_temps):
    """
    Find the closest available temperature to the given effective temperature.
    
    Args:
        teff: Target effective temperature
        available_temps: List of available temperatures
    
    Returns:
        Closest temperature from the available list
    """
    return min(available_temps, key=lambda x: abs(x - teff))


def test_nids_position(nids_pos, models_dict, device, type_focus='focus'):
    """
    Test models on star crops for a specific NIDS position.
    
    Args:
        nids_pos: NIDS position identifier (e.g., '11', '12', etc.)
        models_dict: Dictionary mapping temperatures to loaded models
        device: torch device
        type_focus: Type of focus data ('focus' or 'finefocus')
    """
    print(f"\n{'='*80}")
    print(f"Processing NIDS position: {nids_pos}")
    print(f"{'='*80}\n")
    
    # Load the data
    filename = f'/datadec/cppm/sauniere/data_euclid/star_crops/finefocus/star_crops_nidspos_{nids_pos}_{type_focus}.npz'
    
    if not os.path.exists(filename):
        print(f"Warning: File not found: {filename}")
        return
    
    with np.load(filename, allow_pickle=True) as npz:
        print("NPZ keys:", list(npz.keys()))
        data = {k: npz[k] for k in npz.files}
    
    # Extract star crops and effective temperatures
    star_crops = np.array(data['star_crops'].tolist())
    teff_closest = data.get('teff_closest', None)
    
    print(f"Loaded {len(star_crops)} star crops")
    print(f"Star crops shape: {star_crops.shape}")
    
    if teff_closest is not None:
        print(f"Effective temperatures shape: {teff_closest.shape}")
    else:
        print("Warning: No effective temperatures found in data")
        return
    
    # Normalize the star crops
    star_crops_normalized = np.array([normalize_image(img) for img in star_crops])
    
    # Prepare tensors
    star_crops_tensor = torch.from_numpy(star_crops_normalized).float().to(device)
    star_crops_tensor = star_crops_tensor.unsqueeze(1)  # Add channel dimension
    
    print(f"Star crops tensor shape: {star_crops_tensor.shape}")
    
    # Group star crops by their closest temperature
    # Create a dictionary to store predictions for each temperature
    predictions_by_temp = {}
    indices_by_temp = {}
    
    available_temps = list(models_dict.keys())
    
    # Map each star crop to its closest available temperature
    for idx, teff in enumerate(teff_closest):
        closest_temp = find_closest_temperature(teff, available_temps)
        
        if closest_temp not in predictions_by_temp:
            predictions_by_temp[closest_temp] = []
            indices_by_temp[closest_temp] = []
        
        indices_by_temp[closest_temp].append(idx)
    
    print(f"\nStar crops distribution by temperature:")
    for temp in sorted(predictions_by_temp.keys()):
        print(f"  {temp} K: {len(indices_by_temp[temp])} samples")
    
    # Run predictions for each temperature group
    all_predictions = np.zeros((len(star_crops), 9))
    
    for temp in sorted(predictions_by_temp.keys()):
        indices = indices_by_temp[temp]
        model, _ = models_dict[temp]
        
        print(f"\nPredicting with {temp} K model on {len(indices)} samples...")
        
        # Get the subset of star crops for this temperature
        subset_tensor = star_crops_tensor[indices]
        
        # Run predictions
        model.eval()
        with torch.no_grad():
            predicted_coeffs = model(subset_tensor)
        
        predicted_coeffs_np = predicted_coeffs.cpu().numpy()
        
        # Store predictions in the correct order
        for i, idx in enumerate(indices):
            all_predictions[idx] = predicted_coeffs_np[i]
    
    print(f"\nTotal predictions shape: {all_predictions.shape}")
    print(f"First sample coefficients:\n{all_predictions[0]}")
    
    # Save predictions to a .npz file
    output_dir = f'/datadec/cppm/sauniere/data_euclid/predictions/finefocus/'
    # output_dir = '/renoir/sauniere/Desktop/Thesis/Modules/spread/data/euclid_defocus/focus/'
    os.makedirs(output_dir, exist_ok=True)
    
    output_filename = os.path.join(output_dir, f'predicted_zernike_coeffs_nidspos_{nids_pos}_{type_focus}.npz')
    
    np.savez_compressed(
        output_filename,
        predicted_coeffs=all_predictions,
        teff_closest=teff_closest,
        star_crops_normalized=star_crops_normalized
    )
    
    print(f"Predicted coefficients saved to {output_filename}")
    
    # # Print summary statistics
    # print("\n" + "-"*80)
    # print("Prediction Summary:")
    # print(f"  Mean coefficients: {all_predictions.mean(axis=0)}")
    # print(f"  Std coefficients:  {all_predictions.std(axis=0)}")
    # print("-"*80)


if __name__ == "__main__":
    # Reproducibility
    spread.set_deterministic(seed=42)

    # Device will determine whether to run the training on GPU or CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load all models for all temperatures
    print(f"\n{'='*80}")
    print("Loading models for all temperatures")
    print(f"{'='*80}\n")
    
    models_dict = {}
    failed_temps = []
    
    for temperature in STELLAR_TEMPERATURES_MEAN:
        try:
            model, psf_reader = load_model_for_temperature(temperature, device)
            models_dict[temperature] = (model, psf_reader)
            print(f"✓ Successfully loaded model for {temperature} K\n")
        except Exception as e:
            print(f"✗ Failed to load model for {temperature} K: {e}\n")
            failed_temps.append(temperature)
    
    print(f"\nSuccessfully loaded {len(models_dict)}/{len(STELLAR_TEMPERATURES_MEAN)} models")
    if failed_temps:
        print(f"Failed temperatures: {failed_temps}")
    
    if not models_dict:
        print("Error: No models were loaded successfully. Exiting.")
        exit(1)
    
    # NIDS positions to process
    nids_positions = ['11', '12', '13', '14',\
                      '21', '22', '23', '24',\
                      '31', '32', '33', '34',\
                      '41', '42', '43', '44']

    print(f"\n{'='*80}")
    print(f"Testing on {len(nids_positions)} NIDS positions")
    print(f"{'='*80}\n")
    
    # Test on all NIDS positions
    type_focus = 'finefocus'
    
    for idx, nids_pos in enumerate(nids_positions, 1):
        print(f"\n>>> Processing NIDS position {idx}/{len(nids_positions)}: {nids_pos}")
        try:
            test_nids_position(nids_pos, models_dict, device, type_focus)
        except Exception as e:
            print(f"\n!!! Error processing NIDS position {nids_pos}: {e}")
            import traceback
            traceback.print_exc()
            print("Continuing with next position...\n")
            continue
    
    print("\n" + "="*80)
    print("All NIDS positions processed!")
    print("="*80)
