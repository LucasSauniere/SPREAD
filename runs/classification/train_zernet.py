import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm
import spread
from spread.plot_utils import show_images
import json
import os
import gc
import numpy as np

def clear_memory():
    # Clear memory in case a previous run left behind unnecessary objects
    torch.cuda.empty_cache()
    gc.collect()

# Main training function
def main(use_absolution, full_absolution_even, optics_version, wavelength='1000'):
    # Set device to GPU if available or CPU otherwise
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    clear_memory()

    # Load data using the PSF_Reader class from spread
    psf_reader = spread.PSF_Reader(
        wavelength=wavelength,
        optics_version=optics_version,
        oversampled=False,
        scale=0.1,
        use_absolution=use_absolution,
        full_absolution_even=full_absolution_even,
        N_orders=28,
    )

    batch_size = 128
    proportions = [0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
        batch_size=batch_size,
        proportions=proportions,
        noise_level=None,
        shuffle=True
    )

    img_size = psf_reader.psf_size

    ####################################################################################
    ######################## Classifier Setup ########################################
    ####################################################################################
    from spread.combined import ZerNet

    classifier = ZerNet(num_classes=psf_reader.N_orders).to(device)
    classifier_criterion = nn.MSELoss()
    classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        classifier_optimizer, mode='min', factor=0.5, patience=5,
    )

    task_configs = {
        "ZerNet": {
            "model": classifier,
            "optimizer": classifier_optimizer,
            "scheduler": classifier_scheduler,
            "criterion": classifier_criterion,
            "num_epochs": 10,
            "enable_early_stopping": True,
            "early_stopping_patience": 40,
            "early_stopping_delta": 2e-5,
        },
    }

    from spread.combined import UnifiedTrainer
    trainer = UnifiedTrainer(task_configs, train_loader, val_loader, device=device)

    # Train the model(s)
    trainer.train()

    # Save models
    example_task_name = list(task_configs.keys())[0]
    plot_path = psf_reader.get_model_path(example_task_name).replace(
        "/" + example_task_name, "/" + "Losses_"
    ).replace("pth", "png")
    # trainer.plot_losses(save_path=plot_path)
    trainer.save_models(psf_reader)

    # --- Run predictions on the test set ---
    results = trainer.predict_all_at_once(test_loader)
    true_images, true_coefs, pred_coefs = results

    # Optionally log a summary of the predictions
    print("Prediction complete.")
    print("Number of test images:", len(true_images))

    # Compute test_loss: mean squared error between true coefficients and predicted coefficients
    test_loss = classifier_criterion(torch.tensor(pred_coefs), torch.tensor(true_coefs)).item()
    print("Test loss (MSE):", test_loss)

    # --- Save a summary metric for later aggregation ---
    # Save the test_loss instead of final_val_loss
    result_data = {
        "optics_version": optics_version,
        "use_absolution": use_absolution,
        "full_absolution_even": full_absolution_even,
        "wavelength": wavelength,
        "test_loss": test_loss,
    }
    os.makedirs('results', exist_ok=True)
    result_filename = os.path.join('results', f"result_{optics_version}_{use_absolution}_{full_absolution_even}_{wavelength}.json")
    with open(result_filename, 'w') as f:
        json.dump(result_data, f)

if __name__ == "__main__":
    import sys

    # Minimal argument check: expected arguments are <use_absolution> <full_absolution_even> <optics_version> <wavelength>
    if len(sys.argv) < 5:
        print("Usage: python train_zernet.py <use_absolution> <full_absolution_even> <optics_version> <wavelength>")
        sys.exit(1)

    # Parse arguments from the command line
    use_absolution = sys.argv[1].lower() == "true"
    full_absolution_even = sys.argv[2].lower() == "true"
    optics_version = sys.argv[3]
    wavelength = sys.argv[4]

    main(use_absolution, full_absolution_even, optics_version, wavelength=wavelength)