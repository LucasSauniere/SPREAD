from tqdm.auto import tqdm
import torch
from torch import nn
import matplotlib.pyplot as plt


class UnifiedTrainer(nn.Module):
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
        super(UnifiedTrainer,self).__init__()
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
        return config["model"].denoiser if task_name == "diffusion" else config["model"]

    def train_one_epoch(self, task_name, epoch):
        """
        Train a specific task for one epoch.
        """
        config = self.task_configs[task_name]
        model = self.get_model(task_name, config)
        optimizer = config["optimizer"]
        criterion = config["criterion"]
        model.train()

        running_loss = 0.0
        loop = tqdm(self.train_loader, desc=f"[{task_name}] Epoch {epoch + 1}", leave=False) if self.verbose else self.train_loader

        for batch in loop:
            optimizer.zero_grad()

            # Load batch data
            batch_image = batch[0].to(self.device)
            batch_target = batch[1].to(self.device)

            if task_name == "diffusion":
                # Use num_timesteps from the model
                batch_timesteps = torch.randint(
                    0, config["model"].num_timesteps,  # Access num_timesteps directly from the model
                    (batch_image.size(0),),
                    device=self.device,
                )
                noise = torch.randn_like(batch_image)
                noisy_images = config["model"].q_sample(batch_image, batch_timesteps, noise=noise)
                predicted_noise = model(noisy_images, batch_timesteps)
                loss = criterion(predicted_noise, noise)

            elif task_name == "classification":
                predicted_coefficients = model(batch_image)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "noise2timestep":
                # Generate noisy images and normalized timesteps
                batch_timesteps = torch.randint(
                    0, self.task_configs["diffusion"]["model"].num_timesteps,
                    (batch_image.size(0),),
                    device=self.device,
                )
                batch_t_copy = batch_timesteps.clone()
                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["diffusion"]["model"].q_sample(batch_image, batch_timesteps, noise=noise)

                # Predict normalized timesteps
                predicted_timesteps = model(noisy_images)

                # Normalize timesteps by dividing by num_timesteps
                normalized_timestep = batch_t_copy / self.task_configs["diffusion"]["model"].num_timesteps

                # Compute regression loss (MSELoss)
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
        criterion = config["criterion"]
        model.eval()

        running_loss = 0.0
        for batch in self.val_loader:
            batch_image = batch[0].to(self.device)
            batch_target = batch[1].to(self.device)

            if task_name == "diffusion":
                batch_timesteps = torch.randint(
                    0, config["model"].num_timesteps,
                    (batch_image.size(0),),
                    device=self.device,
                )
                noise = torch.randn_like(batch_image)
                noisy_images = config["model"].q_sample(batch_image, batch_timesteps, noise=noise)
                predicted_noise = model(noisy_images, batch_timesteps)
                loss = criterion(predicted_noise, noise)

            elif task_name == "classification":
                predicted_coefficients = model(batch_image)
                loss = criterion(predicted_coefficients, batch_target)

            elif task_name == "noise2timestep":
                batch_timesteps = torch.randint(
                    0, self.task_configs["diffusion"]["model"].num_timesteps,
                    (batch_image.size(0),),
                    device=self.device,
                )
                batch_t_copy = batch_timesteps.clone()
                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["diffusion"]["model"].q_sample(batch_image, batch_timesteps, noise=noise)

                # Predict normalized timesteps
                predicted_timesteps = model(noisy_images)

                # Normalize timesteps by dividing by num_timesteps
                normalized_timestep = batch_t_copy / self.task_configs["diffusion"]["model"].num_timesteps

                # Compute regression loss (MSELoss)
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

    def plot_losses(self):
        """
        Plot training and validation losses for all tasks in a single figure with subplots.
        Each column corresponds to a task.
        """
        import matplotlib.pyplot as plt

        num_tasks = len(self.history)
        fig, axes = plt.subplots(1, num_tasks, figsize=(6 * num_tasks, 5), sharey=True)

        # If there's only one task, wrap the single axis in a list for consistent indexing
        if num_tasks == 1:
            axes = [axes]

        for ax, (task_name, losses) in zip(axes, self.history.items()):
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
            ax.set_title(f"{task_name.capitalize()} Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            # ax.grid(True)
            # Add grid for small x-axis values
            ax.grid(True, which="both", axis="both", linestyle="--")

        plt.tight_layout()
        plt.show()

    def predict_all_at_once(self, data_loader):
        """
        Perform denoising and classification on the entire dataset at once, with optional sorting.

        Args:
            data_loader: Torch DataLoader containing the dataset.

        Returns:
            A tuple of tensors:
            - all_true_images: Original input images
            - all_true_coefficients: True classification coefficients
            - all_pred_coefficients: Predicted coefficients
        """
        model_class = self.task_configs["classification"]["model"]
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