import os

from tqdm.auto import tqdm
import torch
from torch import nn
from torchvision import transforms
import matplotlib.pyplot as plt

import h5py 
from spread.pytorch_utils import RMSELoss

import kornia.augmentation as K_aug


class Trainer_Spread(nn.Module):
    def __init__(
        self, task_configs, train_loader, val_loader=None, device="cuda", verbose=False, 
        default_early_stopping_patience=10, default_early_stopping_delta=1e-4
    ):
        """
        Unified trainer for handling multiple tasks like diffusion and classification.

        Args:
            task_configs (dict): A dictionary containing configurations for each task.
            train_loader (DataLoader): The training data loader.
            val_loader (DataLoader, optional): The validation data loader. Default is None.
            device (str): Device to run the models on. Default is "cuda".
            verbose (bool): If True, show detailed progress for each epoch. If False, show global progress only.
            default_early_stopping_patience (int): Default patience for early stopping if not specified in task configs.
            default_early_stopping_delta (float): Default delta for early stopping if not specified in task configs.
        """
        super(Trainer_Spread, self).__init__()
        self.task_configs = task_configs
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.verbose = verbose

        # Default early stopping parameters
        self.default_early_stopping_patience = default_early_stopping_patience
        self.default_early_stopping_delta = default_early_stopping_delta

        # Move all models to the specified device
        for task_name, config in self.task_configs.items():
            model = self.get_model(task_name, config)
            model.to(self.device)

        # Store training history for each task
        self.history = {task: {"train_loss": [], "val_loss": []} for task in task_configs}

        # Early stopping and best loss tracking
        self.best_losses = {task: float("inf") for task in task_configs}
        self.early_stopping_counters = {task: 0 for task in task_configs}

    @staticmethod
    def get_model(task_name, config):
        """
        Extract the correct model based on the task.
        """
        return config["model"].denoiser if task_name == "Diffusion" else config["model"]

    def train_one_epoch(self, task_name, epoch):
        """
        Train a specific task for one epoch.
        """
        config = self.task_configs[task_name]
        model = self.get_model(task_name, config)

        optimizer = config.get("optimizer")
        if optimizer is None:
            raise KeyError(f"Optimizer not found in {task_name} config")
        criterion = config.get("criterion")
        if criterion is None:
            raise KeyError(f"Criterion not found in {task_name} config")

        model.train()

        running_loss = 0.0
        loop = tqdm(self.train_loader, desc=f"[{task_name}] Epoch {epoch + 1}", leave=False) if self.verbose else self.train_loader

        # # Define data augmentation for the diffusion task
        # augmentation = transforms.Compose([
        #     transforms.RandomHorizontalFlip(p=0.5),
        #     transforms.RandomVerticalFlip(p=0.5),
        #     transforms.RandomRotation(degrees=15),
        #     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        # ])

        # Define a batch augmentation module:
        batch_augmentation = K_aug.AugmentationSequential(
            K_aug.RandomHorizontalFlip(p=0.5),
            K_aug.RandomVerticalFlip(p=0.5),
            K_aug.RandomRotation(degrees=15),
            # K_aug.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            data_keys=["input"]
        ).to(self.device)  # Send augmentation to GPU

        for batch in loop:
            optimizer.zero_grad()

            # Load batch data
            batch_image = batch[0].to(self.device)
            batch_target = batch[1].to(self.device)

            if task_name == "Diffusion":
                # Apply data augmentation only to the diffusion task
                # augmented_image = torch.stack([augmentation(img.cpu()).to(self.device) for img in batch_image])

                # Now apply augmentation in a batched way directly on GPU:
                augmented_image = batch_augmentation(batch_image)

                # augmented_image = batch_image.clone()
                # Use num_timesteps from the model
                batch_timesteps = torch.randint(
                    0, config["model"].num_timesteps,  # Access num_timesteps directly from the model
                    (augmented_image.size(0),),
                    device=self.device,
                )
                noise = torch.randn_like(augmented_image)
                noisy_images = config["model"].q_sample(augmented_image, batch_timesteps, noise=noise)
                predicted_noise = model(noisy_images, batch_timesteps)
                loss = criterion(predicted_noise, noise)

            elif task_name == "ZerNet0":
                predicted_coefficients = model(batch_image)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "ZerNet":
                all_timesteps = config["all_timesteps"]

                random_indexes = torch.randint(0,all_timesteps.shape[0],(batch_image.size(0),), device=all_timesteps.device)
                batch_timesteps = all_timesteps[random_indexes]

                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["Diffusion"]["model"].q_sample(batch_image, \
                                                                    batch_timesteps.to(self.device), noise=noise)
                predicted_coefficients = model(noisy_images)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "ZerNet_eps":
                all_timesteps = config["all_timesteps"]

                random_indexes = torch.randint(0,all_timesteps.shape[0],(batch_image.size(0),), device=all_timesteps.device)
                batch_timesteps = all_timesteps[random_indexes]

                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["Diffusion"]["model"].q_sample(batch_image, \
                                                                    batch_timesteps.to(self.device), noise=noise)
                predicted_coefficients = model(noisy_images)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "StepNet":

                num_timesteps = config["diffusion"].num_timesteps
                # Generate noisy images and normalized timesteps
                batch_timesteps = torch.randint(
                    0, num_timesteps,
                    (batch_image.size(0),),
                    device=self.device,
                )
                batch_t_copy = batch_timesteps.clone()
                noise = torch.randn_like(batch_image)
                # Now apply augmentation in a batched way directly on GPU:
                augmented_image = batch_augmentation(batch_image)
                noisy_images = config["diffusion"].q_sample(augmented_image, batch_timesteps, noise=noise)

                # Predict normalized timesteps
                predicted_timesteps = model(noisy_images)

                # Normalize timesteps by dividing by num_timesteps
                normalized_timestep = batch_t_copy / num_timesteps

                # Compute regression loss
                loss = criterion(predicted_timesteps, normalized_timestep)

            else:
                raise ValueError(f"Unknown task: {task_name}")

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if self.verbose:
                loop.set_postfix(loss=f"{loss.item():.4e}")

        avg_loss = running_loss / len(self.train_loader)
        return avg_loss

    @torch.no_grad()
    def validate_one_epoch(self, task_name):
        """
        Validate a specific task for one epoch.
        """
        config = self.task_configs[task_name]
        model = self.get_model(task_name, config)
        criterion = config.get("criterion")
        if criterion is None:
            raise KeyError(f"Criterion not found in {task_name} config")
        model.eval()

        # Define a batch augmentation module:
        batch_augmentation = K_aug.AugmentationSequential(
            K_aug.RandomHorizontalFlip(p=0.5),
            K_aug.RandomVerticalFlip(p=0.5),
            K_aug.RandomRotation(degrees=15),
            # K_aug.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            data_keys=["input"]
        ).to(self.device)  # Send augmentation to GPU

        running_loss = 0.0
        for batch in self.val_loader:
            batch_image = batch[0].to(self.device)
            batch_target = batch[1].to(self.device)

            if task_name == "Diffusion":
                # Apply data augmentation only to the diffusion task
                # augmented_image = torch.stack([augmentation(img.cpu()).to(self.device) for img in batch_image])

                # Now apply augmentation in a batched way directly on GPU:
                augmented_image = batch_augmentation(batch_image)

                # augmented_image = batch_image.clone()
                # Use num_timesteps from the model
                batch_timesteps = torch.randint(
                    0, config["model"].num_timesteps,  # Access num_timesteps directly from the model
                    (augmented_image.size(0),),
                    device=self.device,
                )
                noise = torch.randn_like(augmented_image)
                noisy_images = config["model"].q_sample(augmented_image, batch_timesteps, noise=noise)
                predicted_noise = model(noisy_images, batch_timesteps)
                loss = criterion(predicted_noise, noise)

            elif task_name == "ZerNet0":
                predicted_coefficients = model(batch_image)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "ZerNet":
                all_timesteps = config["all_timesteps"]

                random_indexes = torch.randint(0,all_timesteps.shape[0],(batch_image.size(0),), device=all_timesteps.device)
                batch_timesteps = all_timesteps[random_indexes]

                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["Diffusion"]["model"].q_sample(batch_image, \
                                                                    batch_timesteps.to(self.device), noise=noise)
                predicted_coefficients = model(noisy_images)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "ZerNet_eps":
                all_timesteps = config["all_timesteps"]

                random_indexes = torch.randint(0,all_timesteps.shape[0],(batch_image.size(0),), device=all_timesteps.device)
                batch_timesteps = all_timesteps[random_indexes]

                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["Diffusion"]["model"].q_sample(batch_image, \
                                                                    batch_timesteps.to(self.device), noise=noise)
                predicted_coefficients = model(noisy_images)
                loss = criterion(predicted_coefficients, batch_target)


            elif task_name == "StepNet":

                num_timesteps = config["diffusion"].num_timesteps
                # Generate noisy images and normalized timesteps
                batch_timesteps = torch.randint(
                    0, num_timesteps,
                    (batch_image.size(0),),
                    device=self.device,
                )
                batch_t_copy = batch_timesteps.clone()
                noise = torch.randn_like(batch_image)
                # Now apply augmentation in a batched way directly on GPU:
                augmented_image = batch_augmentation(batch_image)
                noisy_images = config["diffusion"].q_sample(augmented_image, batch_timesteps, noise=noise)

                # Predict normalized timesteps
                predicted_timesteps = model(noisy_images)

                # Normalize timesteps by dividing by num_timesteps
                normalized_timestep = batch_t_copy / num_timesteps

                # Compute regression loss
                loss = criterion(predicted_timesteps, normalized_timestep)

            else:
                raise ValueError(f"Unknown task: {task_name}")

            running_loss += loss.item()

        avg_loss = running_loss / len(self.val_loader)
        return avg_loss

    def train(self):
        """
        Train all tasks defined in `task_configs`.
        """
        for task_name, config in self.task_configs.items():
            print("\n")
            # print(f"Training task: {task_name}")

            if config["num_epochs"] == 0:  # Check if num_epochs is 0
                print(f"Skipping task {task_name} as num_epochs is set to 0.")
                continue  # Skip to the next task

            # Early stopping parameters
            enable_early_stopping = config.get("enable_early_stopping", False)
            patience = config.get("early_stopping_patience", self.default_early_stopping_patience)
            delta = config.get("early_stopping_delta", self.default_early_stopping_delta)

            # Use a global progress bar if verbose is False
            if not self.verbose:
                epoch_bar = tqdm(range(config["num_epochs"]), desc=f"[{task_name}] Global Progress", leave=True)
            else:
                epoch_bar = range(config["num_epochs"])

            for epoch in epoch_bar:
                train_loss = self.train_one_epoch(task_name, epoch)
                val_loss = self.validate_one_epoch(task_name) if self.val_loader else None

                # Save losses
                self.history[task_name]["train_loss"].append(train_loss)
                if val_loss is not None:
                    self.history[task_name]["val_loss"].append(val_loss)

                # Update progress bar with losses
                if not self.verbose:
                    epoch_bar.set_postfix(train_loss=f"{train_loss:.4e}", val_loss=f"{val_loss:.4e}" if val_loss else "N/A")

                # Learning rate scheduling (optional)
                scheduler = config.get("scheduler", None)
                if scheduler:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(val_loss if val_loss is not None else train_loss)
                    else:
                        scheduler.step()

                # Early stopping logic
                if enable_early_stopping:
                    if val_loss is not None and val_loss < self.best_losses[task_name] - delta:
                        self.best_losses[task_name] = val_loss
                        self.early_stopping_counters[task_name] = 0
                    else:
                        self.early_stopping_counters[task_name] += 1

                    # Stop training if early stopping criteria are met
                    if self.early_stopping_counters[task_name] >= patience:
                        print(f"Early stopping triggered for {task_name}. Stopping training.")
                        break


    ############################
    # MODEL SAVING AND LOADING #
    ############################

    def save_model(self,task_name,psf_reader):
        config = self.task_configs[task_name]
        model = self.get_model(task_name, config)
        # optimizer = config["optimizer"]
        # criterion = config["criterion"]
        model.eval()

        model_path = psf_reader.get_model_path(task_name)

        # Save the model
        torch.save({
            f"{task_name}_state_dict": model.state_dict(),
            # "optimizer_state_dict": optimizer.state_dict(),
            # "criterion_name": criterion.__class__.__name__,
            # "criterion_state_dict": criterion.state_dict(),
            "config": config,
        }, model_path)

        print(task_name,"saved at : ",model_path)


    def save_models(self, psf_reader):
        """
        Saves the GaussianDiffusion model (denoiser, constants_dict, etc.), classifier, their optimizers, 
        and the criterion names.

        Args:
            psf_reader: Object that provides the `get_model_path(modelname)` function to generate save paths.
        """
        print("\nSaving models...")

        for task_name in self.task_configs.keys():
            if self.task_configs[task_name]["num_epochs"] > 0:
                self.save_model(task_name,psf_reader)
        

    def load_model(self, task_name, psf_reader):
        """Load weights for a specific task from checkpoint"""
        config = self.task_configs[task_name]
        model = self.get_model(task_name, config)
        # optimizer = config["optimizer"]
        # criterion = config["criterion"]
        
        model_path = psf_reader.get_model_path(task_name)
        
        try : 
            checkpoint = torch.load(model_path, map_location=self.device)
        except FileNotFoundError:
            print(f"Checkpoint not found for {task_name} at {model_path}")
            return None
        
        # Load model state
        model.load_state_dict(checkpoint[f"{task_name}_state_dict"])
        
        # # Load optimizer state
        # optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # # Load criterion state if available
        # if hasattr(criterion, "load_state_dict"):
        #     criterion.load_state_dict(checkpoint["criterion_state_dict"])
        
        print(f"Loaded {task_name} from {model_path}")

    def load_models(self, psf_reader):
        """Load weights for all tasks from their respective checkpoints"""
        print("Loading models...")
        for task_name in self.task_configs.keys():
            self.load_model(task_name, psf_reader)

    def plot_losses(self,save_path=None):
        """
        Plot training and validation losses for all tasks in a single figure with subplots.
        Each column corresponds to a task.
        """
        import matplotlib.pyplot as plt

        # Filter tasks to include only those with num_epochs > 0
        filtered_history = {task_name: losses for task_name, losses in self.history.items()
                        if len(losses["train_loss"]) > 0}

        num_tasks = len(filtered_history)
        
        fig, axes = plt.subplots(1, num_tasks, figsize=(6 * num_tasks, 5), sharey=True)

        if num_tasks == 0:  # Handle the case where no tasks have training data
            print("No tasks with training data to plot.")
            return

        # If there's only one task, wrap the single axis in a list for consistent indexing
        if num_tasks == 1:
            axes = [axes]

        # for ax, (task_name, losses) in zip(axes, self.history.items()):
        for ax, (task_name, losses) in zip(axes, filtered_history.items()):
            num_epochs = len(losses["train_loss"])
            markersize = 10/(num_epochs**(1/3))
            ax.plot(range(num_epochs),losses["train_loss"], label="Train Loss", 
                            marker="d",
                            markersize=markersize,
                            color="red")
            if losses["val_loss"]:
                ax.plot(range(num_epochs),losses["val_loss"], label="Val Loss", 
                                marker="o",
                                markersize=markersize,
                                color="orange")
            ax.set_yscale("log")  # Use logarithmic scale for better visualization
            if task_name == "ZerNet_eps":
                ax.set_title(r"$\text{ZerNet}_{\epsilon}$ Loss")
            elif task_name == "ZerNet0":
                ax.set_title(r"$\text{ZerNet}_0$ Loss")
            elif task_name == "ZerNet":
                ax.set_title(r"$\text{ZerNet}$ Loss")
            else:
                ax.set_title(f"{task_name.capitalize()} Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            # ax.grid(True)
            # Add grid for small x-axis values
            ax.grid(True, which="both", axis="both", linestyle="--")

        plt.tight_layout()
        if save_path : 
            plt.savefig(save_path, dpi=300, bbox_inches="tight",
                    # transparent=True
                    )
        plt.show()

    #####################
    # MODEL PREDICTIONS #
    #####################

    def predict_all_at_once(self, data_loader, model_name="ZerNet0"):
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
        model_class = self.task_configs[model_name]["model"]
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
            all_images,          # Original images
            all_coefficients,    # True classification coefficients
            predicted_coefficients, # Predicted coefficients
        )


    def predict_spread(self,data_loader,batch_t = None, sampling_method = 'ddpm',clip_denoised = False,psf_reader = None,reconstruction=True):
        
        gaussian_diffusion = self.task_configs["Diffusion"]["model"]
        zernet_classifier = self.task_configs["ZerNet"]["model"]
        timestep_estimator = self.task_configs["StepNet"]["model"]
        
        for task_name in ["Diffusion", "ZerNet","StepNet"]:
            config = self.task_configs[task_name]
            model = self.get_model(task_name, self.task_configs[task_name])
            model.eval()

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
        num_timesteps = gaussian_diffusion.num_timesteps

        # Add noise to the images
        noise = torch.randn_like(all_images)  # Random noise

        batch_t_copy = batch_t.clone().to(self.device)
        noisy_images = gaussian_diffusion.q_sample(all_images, batch_t_copy, noise=noise)  # Forward diffusion

        # Use the timestep estimator to predict the timesteps
        predicted_timesteps = timestep_estimator(noisy_images) * num_timesteps
        # StepNet regresses index/T (training target batch_t / num_timesteps), so the estimate times T is a
        # continuous schedule index; it is rounded down by .long() below. Clamp to the last index T - 1, as
        # generate_SNR_sampling does: index T does not exist (R-28; before, the clamp was [0, T] and an
        # estimate >= T crashed the sampler).
        predicted_timesteps = torch.clamp(predicted_timesteps, 0, num_timesteps - 1)
        predicted_timesteps_copy = predicted_timesteps.clone()

        print("\n1st processing step : Denoising PSFs")
        if sampling_method == 'ddpm':
            # Perform DDPM sampling on the entire noisy dataset
            print("True timestep sampling : ")
            psfs_den_true = gaussian_diffusion.ddpm_sampling(noisy_images, batch_t_copy.long(),clip_denoised=clip_denoised)  # Reverse diffusion (denoising)
            print("Estimated timestep sampling : ")
            psfs_den_pred = gaussian_diffusion.ddpm_sampling(noisy_images, predicted_timesteps_copy.long(),clip_denoised=clip_denoised)  # Reverse diffusion (denoising)

        elif sampling_method == 'ddim':
            # Perform DDIM sampling on the entire noisy dataset
            print("True timestep sampling : ")
            psfs_den_true = gaussian_diffusion.ddim_sampling(noisy_images, batch_t_copy.long(),eta=1)  # Reverse diffusion (denoising)
            print("Estimated timestep sampling : ")
            psfs_den_pred = gaussian_diffusion.ddim_sampling(noisy_images, predicted_timesteps_copy.long(),eta=1)  # Reverse diffusion (denoising)

        else : 
            raise ValueError('Unknown sampling method')

        print("\n2nd processing step : Estimating coefficients")

        # Forward pass through the classifier to predict coefficients
        coefs_clean_pred = zernet_classifier(all_images).detach()
        coefs_den_true = zernet_classifier(psfs_den_true).detach()
        coefs_den_pred = zernet_classifier(psfs_den_pred).detach()

        if reconstruction :
            print("\n3rd processing step : Reconstructing PSFs")
            # Compute the progressive reconstructed psfs
            from spread.psfcraft import PSF_Reconstruction
            reconstruction = PSF_Reconstruction(psf_reader)
            
            psfs_rec_clean, psfs_rec_true, psfs_rec_pred = reconstruction.progressive_reconstructions(
                                                                        [coefs_clean_pred, coefs_den_true, coefs_den_pred]
                                                                    )
        else :
            psfs_rec_clean = torch.zeros(all_images.shape)
            psfs_rec_true = torch.zeros(all_images.shape)
            psfs_rec_pred = torch.zeros(all_images.shape)
        return (
            all_images,
            noisy_images,
            psfs_den_true,
            psfs_den_pred,

            psfs_rec_clean, 
            psfs_rec_true, 
            psfs_rec_pred,

            all_coefficients,
            coefs_clean_pred,
            coefs_den_true,
            coefs_den_pred,

            batch_t,
            predicted_timesteps.detach()
        )
    

    def process_and_save_estimations(self,rec_path,data_loader,batch_t,snrs_true, \
                        sampling_method = 'ddpm',return_values=False,psf_reader = None,reconstruction=True):
        """
        This functions goes from original images to estimated coefficients based on all kinds of images.
        """

        psfs_true, psfs_noisy, psfs_den_true, psfs_den_pred, \
            psfs_rec_clean, psfs_rec_true, psfs_rec_pred, \
                coefs_true, coefs_clean_pred, coefs_den_true, coefs_den_pred, \
                    timesteps_true, timesteps_pred = self.predict_spread(data_loader,\
                                                    batch_t = batch_t, sampling_method = sampling_method,psf_reader = psf_reader,reconstruction=reconstruction)

        from .utils import to_numpy

        # Open an HDF5 file to write the results.
        with h5py.File(rec_path, 'w') as f:
            # Save each tensor or array into its own dataset.
            f.create_dataset('psfs_true', data=to_numpy(psfs_true))
            f.create_dataset('psfs_noisy', data=to_numpy(psfs_noisy))
            f.create_dataset('psfs_den_true', data=to_numpy(psfs_den_true))
            f.create_dataset('psfs_den_pred', data=to_numpy(psfs_den_pred))

            f.create_dataset('psfs_rec_clean', data=to_numpy(psfs_rec_clean))
            f.create_dataset('psfs_rec_true', data=to_numpy(psfs_rec_true))
            f.create_dataset('psfs_rec_pred', data=to_numpy(psfs_rec_pred))

            f.create_dataset('coefs_true', data=to_numpy(coefs_true))
            f.create_dataset('coefs_clean_pred', data=to_numpy(coefs_clean_pred))
            f.create_dataset('coefs_den_true', data=to_numpy(coefs_den_true))
            f.create_dataset('coefs_den_pred', data=to_numpy(coefs_den_pred))

            f.create_dataset('timesteps_true', data=to_numpy(timesteps_true))
            f.create_dataset('timesteps_pred', data=to_numpy(timesteps_pred))
            f.create_dataset('snrs_true', data=to_numpy(snrs_true))

        print(f"Saved all tensors to {rec_path}")

        if return_values:
            return (
                psfs_true,
                psfs_noisy,
                psfs_den_true,
                psfs_den_pred,

                psfs_rec_clean,
                psfs_rec_true,
                psfs_rec_pred,

                coefs_true,
                coefs_clean_pred,
                coefs_den_true,
                coefs_den_pred,

                timesteps_true,
                timesteps_pred
            )

    def load_estimations(self,rec_path):
        """
        Load the reconstructions from the file saved by `process_and_save_reconstructions`.
        """
        if not os.path.exists(rec_path):
            print(f"Reconstruction file not found at {rec_path}")
            return None
        else : 
            print(f"Loading reconstructions from {rec_path}")

        with h5py.File(rec_path, 'r') as f:
            # Load each dataset from the file.
            psfs_true = f['psfs_true'][:]
            psfs_noisy = f['psfs_noisy'][:]
            psfs_den_true = f['psfs_den_true'][:]
            psfs_den_pred = f['psfs_den_pred'][:]

            try : # If not processed yet.
                psfs_rec_clean = f['psfs_rec_clean'][:]
                psfs_rec_true = f['psfs_rec_true'][:]
                psfs_rec_pred = f['psfs_rec_pred'][:]
            except KeyError:
                psfs_rec_clean = None
                psfs_rec_true = None
                psfs_rec_pred = None

            coefs_true = f['coefs_true'][:]
            coefs_clean_pred = f['coefs_clean_pred'][:]
            coefs_den_true = f['coefs_den_true'][:]
            coefs_den_pred = f['coefs_den_pred'][:]

            timesteps_true = f['timesteps_true'][:]
            timesteps_pred = f['timesteps_pred'][:]
            snrs_true = f['snrs_true'][:]

        dict_data = {
            'metadata': {
                'snrs' : {
                    'array' : snrs_true,
                    'notation': r'SNR'
                },
                'timesteps_true' :{
                    'array' : timesteps_true,
                    'notation' : r'$t$'
                },
                'timesteps_pred' : {
                    'array' : timesteps_pred,
                    'notation' : r'$\hat{t}$'
                }
            }, 
            'psfs' : {
                'array_true' : {
                    'array' : psfs_true,
                    'notation' : r'$x_0$'
                },
                'array_noisy' : {
                    'array' : psfs_noisy,
                    'notation' : r'$x_t$'
                },
                'array_denoised_true' : {
                    'array' : psfs_den_true,
                    'notation' : r'$\hat{x}_0^{(t)}$'
                },
                'array_denoised_pred' : {
                    'array' : psfs_den_pred,
                    'notation' : r'$\hat{x}_0^{(\hat{t})}$'
                },

                'array_recons_clean' : {
                    'array' : psfs_rec_clean,
                    'notation' : r'$\tilde{x}_0$'
                },
                'array_recons_true' : {
                    'array' : psfs_rec_true,
                    'notation' : r'$\tilde{x}_0^{(t)}$'
                },
                'array_recons_pred' : {
                    'array' : psfs_rec_pred,
                    'notation' : r'$\tilde{x}_0^{(\hat{t})}$'
                },
            },
            'coefs': {
                'array_true' : {
                    'array' : coefs_true,
                    'notation' : r'$\alpha$'
                },
                'array_clean_pred' : {
                    'array' : coefs_clean_pred,
                    'notation' : r'$\hat{\alpha}$'
                },
                'array_denoised_true' : {
                    'array' : coefs_den_true,
                    'notation' : r'$\hat{\alpha}^{(t)}$'
                },
                'array_denoised_pred' : {
                    'array' : coefs_den_pred,
                    'notation' : r'$\hat{\alpha}^{(\hat{t})}$'
                },
            },
        }
        return dict_data



def get_default_task_configs(psf_reader, task_names=None, device="cuda", load_models_only=False):
    """
    Get the default task configurations for specified tasks.

    Args:
        psf_reader: The PSF reader object.
        task_names: A list of task names to configure. If None, configures all.
        device: The device to use for models.
        load_models_only: If True, only returns the models, otherwise returns the full configuration.
    """

    if task_names is None:
        task_names = ["StepNet", "ZerNet0", "ZerNet", "ZerNet_eps", "Diffusion"]  # Default tasks if none specified

    img_size = psf_reader.psf_size if not psf_reader.oversampled else psf_reader.PSF_wo_aberration.shape[0]
    num_timesteps = 1000

    task_configs = {}

    if "Diffusion" in task_names or "StepNet" in task_names:
        from spread.denoiser import build_beta_schedule, GaussianDiffusion, UNet
        schedule_dict = build_beta_schedule(timesteps=num_timesteps, type='cosine')
        channels = 1
        unet = UNet(
            dim=img_size, init_dim=None, out_dim=channels, dim_mults=(1, 2, 4,),
            channels=channels, with_time_emb=True, convnext_mult=2, return_features=False
        ).to(device)
        gaussian_diffusion = GaussianDiffusion(denoiser=unet, constants_dict=schedule_dict,
                                            num_timesteps=num_timesteps, device=device)

    if "Diffusion" in task_names:
        if load_models_only:
            task_configs["Diffusion"] = {"model": gaussian_diffusion}
        else:
            optimizer = torch.optim.Adam(list(unet.parameters()), lr=1e-3) # Create optimizer ONCE
            # criterion = torch.nn.MSELoss()
            criterion = torch.nn.SmoothL1Loss()
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5) # Reuse optimizer
            task_configs["Diffusion"] = {
                "model": gaussian_diffusion,
                "optimizer": optimizer,  # Assign the created optimizer
                "scheduler": scheduler,  # Assign the scheduler using the correct optimizer
                "criterion": criterion,
                "num_epochs": 80,
                "enable_early_stopping": True,
                "early_stopping_patience": 70,
                "early_stopping_delta": 1e-5,
            }


    if "ZerNet" in task_names or "ZerNet_eps" in task_names or "ZerNet0" in task_names:
        from spread.classifier import ZerNet

    if "ZerNet0" in task_names:
        classifier_0 = ZerNet(num_classes=psf_reader.N_orders,img_size = img_size).to(device)

        lr_dict = {True: 1e-4, False: 1e-3}
        classifier_optimizer_0 = torch.optim.Adam(classifier_0.parameters(), lr=lr_dict[psf_reader.oversampled])
        classifier_scheduler_0 = torch.optim.lr_scheduler.ReduceLROnPlateau(classifier_optimizer_0, mode='min', factor=0.5, patience=5, )   
        # criterion_0 = torch.nn.MSELoss()
        # Paper-era loss and epochs (D-21, as at 1d5c0c3): RMSE, 100 epochs.
        from spread.pytorch_utils import RMSELoss
        criterion_0 = RMSELoss()

        task_configs["ZerNet0"] = {"model": classifier_0} if load_models_only else { # Conditional config
            "model": classifier_0,
            "optimizer": classifier_optimizer_0, # Include optimizer if not load_models_only
            "scheduler": classifier_scheduler_0,
            "criterion": criterion_0,
            "num_epochs": 100, # ... and other training parameters
            "enable_early_stopping": True,
            "early_stopping_patience": 30,
            "early_stopping_delta": 2e-5,
        }

    if "ZerNet" in task_names:
        classifier = ZerNet(num_classes=psf_reader.N_orders,img_size = img_size).to(device)

        classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
        classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(classifier_optimizer, mode='min', factor=0.5, patience=5, )   
        # criterion_0 = torch.nn.MSELoss()
        from spread.pytorch_utils import RMSELoss
        criterion = RMSELoss()

        # Train ZerNet to be robust for mistakes in the timesteps estimation.
        # Paper-era range (D-21, as at 1d5c0c3): residual timesteps 0..49.
        all_timesteps_residuals = torch.rand(psf_reader.num_samples_train) * 50
        all_timesteps_residuals = all_timesteps_residuals.long()

        task_configs["ZerNet"] = {"model": classifier} if load_models_only else { # Conditional config
            "model": classifier,
            "all_timesteps": all_timesteps_residuals,
            "optimizer": classifier_optimizer, # Include optimizer if not load_models_only
            "scheduler": classifier_scheduler,
            "criterion": criterion,
            "num_epochs": 100, # ... and other training parameters
            "enable_early_stopping": True,
            "early_stopping_patience": 30,
            "early_stopping_delta": 2e-5,
        }

    if "ZerNet_eps" in task_names:
        classifier_eps = ZerNet(num_classes=psf_reader.N_orders,img_size = img_size).to(device)
        
        classifier_optimizer_eps = torch.optim.Adam(classifier_eps.parameters(), lr=1e-3)
        classifier_scheduler_eps = torch.optim.lr_scheduler.ReduceLROnPlateau(classifier_optimizer_eps, mode='min', factor=0.5, patience=5, )
        # criterion_eps = torch.nn.MSELoss()
        from spread.pytorch_utils import RMSELoss
        criterion_eps = RMSELoss()
        from spread.denoiser.utils import generate_SNR_sampling
        min_snr, max_snr = 1e0, 1e4
        _, all_timesteps = generate_SNR_sampling(min_snr=min_snr, max_snr=max_snr,
                                                num_timesteps=num_timesteps, num_samples=psf_reader.num_samples_train)

        task_configs["ZerNet_eps"] = {
            "model": classifier_eps,
            "all_timesteps": all_timesteps,
            "optimizer": classifier_optimizer_eps,
            "scheduler": classifier_scheduler_eps,
            "criterion": criterion_eps, # Using the same as ZerNet
            "num_epochs": 200,
            "enable_early_stopping": True,
            "early_stopping_patience": 30,
            "early_stopping_delta": 2e-5,
        }

    # if "ZerNet0" in task_names :
    #     classifier = ZerNet(num_classes=psf_reader.N_orders,img_size = img_size).to(device)

    #     classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-4)
    #     classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(classifier_optimizer, mode='min', factor=0.5, patience=5, )   
    #     from spread.pytorch_utils import RMSELoss
    #     criterion = torch.nn.MSELoss()
    #     # criterion = RMSELoss()

    #     task_configs["ZerNet0"] = {"model": classifier} if load_models_only else { # Conditional config
    #         "model": classifier,
    #         "optimizer": classifier_optimizer, # Include optimizer if not load_models_only
    #         "scheduler": classifier_scheduler,
    #         "criterion": criterion,
    #         "num_epochs": 200, # ... and other training parameters
    #         "enable_early_stopping": True,
    #         "early_stopping_patience": 20,
    #         "early_stopping_delta": 2e-5,
    #     }

    if "StepNet" in task_names:
        from spread.denoiser import StepNet
        timestep_estimator = StepNet(image_size=img_size).to(device)
        if load_models_only:
            task_configs["StepNet"] = {"model": timestep_estimator, "diffusion": gaussian_diffusion}
        else:
            from spread.pytorch_utils import RMSELoss
            optimizer = torch.optim.Adam(timestep_estimator.parameters(), lr=1e-3) # Create optimizer ONCE
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5) # Reuse optimizer
            task_configs["StepNet"] = {
                "model": timestep_estimator,
                "diffusion": gaussian_diffusion,
                "optimizer": optimizer,  # Assign the created optimizer
                "scheduler": scheduler,  # Assign the scheduler using the correct optimizer
                "criterion": RMSELoss(),
                "num_epochs": 30,
                "enable_early_stopping": False,
                "early_stopping_patience": 20,
                "early_stopping_delta": 1e-5,
            }

    # # Reorder the dictionary if "diffusion" is present
    # if "diffusion" in task_configs:
    #     ordered_config = {"diffusion": task_configs.pop("diffusion")}  # Extract and put 'diffusion' first
    #     ordered_config.update(task_configs)  # Add the remaining items
    #     task_configs["StepNet"] = ordered_config
    # else:
    #     task_configs["StepNet"] = task_configs # Original config if no diffusion

    return task_configs

# def display_task_configs(config):
#     # Show the task configurations with the model names
