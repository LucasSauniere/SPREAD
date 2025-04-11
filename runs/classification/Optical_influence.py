import torch
import os
import json
# Reproductibility
torch.manual_seed(1)

import spread
from spread.pytorch_utils import RMSELoss

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define configurations
configurations = [
    (False, False),  # NoSym
    (True, False),   # PartSym
    (True, True),    # FullSym
]


def main(use_absolution, full_absolution_even, optics_version, wavelength='1000'):

    # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.
    psf_reader = spread.PSF_Reader(oversampled=False, 
                use_absolution=use_absolution,  # Use the passed parameter
                full_absolution_even=full_absolution_even,  # Use the passed parameter
                # N_orders=6,num_psfs = "1e4",
                # scale= 1,
                N_orders=28,
                scale=0.1,
                )

    batch_size = 128 ; proportions=[0.8, 0.1, 0.1]
    train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions,
                                                        noise_level=None, shuffle=True
                                                        )

    img_size = psf_reader.psf_size

    from spread import Trainer_Spread, get_default_task_configs
    task_configs = get_default_task_configs(psf_reader, task_names=["ZerNet_0"], device="cuda", load_models_only=True)
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")


    def predict_all_at_once(self, data_loader):
        """
        Perform classification on the entire dataset at once, with optional sorting.

        Args:
            data_loader: Torch DataLoader containing the dataset.

        Returns:
            A tuple of tensors:
            - all_true_images: Original input images
            - all_true_coefficients: True classification coefficients
            - all_pred_coefficients: Predicted coefficients
        """
        model_class = self.task_configs["ZerNet_0"]["model"]
        model_class.eval()

        # Concatenate all data from the data loader into tensors
        all_images = []
        all_coefficients = []
        for batch in data_loader:
            all_images.append(batch[0])  # Append images
            all_coefficients.append(batch[1])  # Append coefficients
        
        # Combine all data into single tensors
        all_images = torch.cat(all_images, dim=0).to(self.device)  # Shape: [N, C, H, W]
        all_coefficients = torch.cat(all_coefficients, dim=0).to(self.device)  # Shape: [N, ...]

        # Sample timesteps for the entire dataset
        num_samples = all_images.shape[0]  # Total number of samples

        # Forward pass through the classifier to predict coefficients
        predicted_coefficients = model_class(all_images)

        return (
            all_images,           # Original images
            all_coefficients,     # True classification coefficients
            predicted_coefficients,  # Predicted coefficients
        )

    # Add the method to the Trainer class
    Trainer_Spread.predict_all_at_once = predict_all_at_once

    # --- Run predictions on the test set ---
    results = trainer.predict_all_at_once(test_loader)
    true_images, true_coefs, pred_coefs = results

    print("Prediction complete.")

    # Compute test_loss: root mean squared error between true coefficients and predicted coefficients
    rmse = RMSELoss()
    test_loss = rmse(torch.tensor(pred_coefs), torch.tensor(true_coefs)).item()
    print("Test loss (RMSE):", test_loss)

    # --- Save a summary metric for later aggregation ---
    # Save the test_loss instead of final_val_loss
    result_data = {
        "optics_version": optics_version,
        "use_absolution": use_absolution,
        "full_absolution_even": full_absolution_even,
        "wavelength": wavelength,
        "test_loss": test_loss,
    }
    path_all_results = "/renoir/sauniere/Desktop/Thesis/Modules/spread/runs/classification"
    os.makedirs(os.path.join(path_all_results,'results_RMSE'), exist_ok=True)
    result_filename = os.path.join(path_all_results, 'results_RMSE', f"result_{optics_version}_{use_absolution}_{full_absolution_even}_{wavelength}.json")
    with open(result_filename, 'w') as f:
        json.dump(result_data, f)


if __name__ == "__main__":
    for optics_version in [f"1_{i}" for i in range(0, 8)]:
        for use_absolution, full_absolution_even in configurations:
            for wl in ["200", "400", "600", "800", "1000"]:
                print("\n=====================================================================================================")
                print(f"Running with optics_version={optics_version}, use_absolution={use_absolution}, full_absolution_even={full_absolution_even}, wavelength={wl}")
                # Fixed: Using wl instead of undefined wavelength
                main(use_absolution, full_absolution_even, optics_version, wavelength=wl)