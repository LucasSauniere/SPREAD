import torch
from tqdm.auto import tqdm
# from torch.amp import autocast, GradScaler


# class Trainer_Classifier:
#     def __init__(self, model, optimizer, loss_fn, train_loader, device, scheduler=None, num_epochs=10):
#         self.model = model
#         self.optimizer = optimizer
#         self.loss_fn = loss_fn
#         self.train_loader = train_loader
#         self.device = device
#         self.num_epochs = num_epochs
#         self.scaler = GradScaler(device)
#         self.scheduler = scheduler
#         self.dict_losses = {}

#     def train(self):
#         for epoch in range(self.num_epochs):
#             self.model.train()
#             train_loss = 0.0
            
#             with tqdm(self.train_loader, unit="batch") as tepoch:
#                 for images, labels in tepoch:
#                     tepoch.set_description(f"Epoch {epoch+1}")
                    
#                     images = images.to(self.device)
#                     labels = labels.to(self.device)
                    
#                     self.optimizer.zero_grad()
                    
#                     with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
#                         predicted_coeffs = self.model(images)
#                         coeff_loss = self.loss_fn(predicted_coeffs, labels)
#                         total_loss = coeff_loss
                    
#                     self.scaler.scale(total_loss).backward()
#                     self.scaler.step(self.optimizer)
#                     self.scaler.update()
                    
#                     train_loss += total_loss.item()
#                     tepoch.set_postfix(loss=total_loss.item())
            
#             # Step the scheduler if it is defined
#             if self.scheduler:
#                 self.scheduler.step()

#             avg_train_loss = train_loss / len(self.train_loader)
#             self.dict_losses[epoch] = avg_train_loss
#             print(f"Epoch [{epoch+1}/{self.num_epochs}], Train Loss: {avg_train_loss:.4e}")

#         return self._get_history()

#     def _get_history(self):
#         return {
#             "epochs": list(self.dict_losses.keys()),
#             "train_loss": [self.dict_losses[epoch] for epoch in self.dict_losses]
#         }

#     def plot_losses(self,
#                     PLOTS_PATH=None, FILENAME_PSFS=None,transparent=False,
#                     ):
#         history = self._get_history()
#         import matplotlib.pyplot as plt
#         plt.figure(figsize=(14, 5))
#         plt.plot(history["epochs"], history["train_loss"], label="Train Loss")
#         # Set logarithmic scale for better visualization
#         plt.yscale('log')  # Use logarithmic scale for better visualization of convergence
#         # Add grid
#         plt.grid(True, which='both', linestyle='--', linewidth=0.5)
#         plt.xlabel("Epochs")
#         plt.ylabel("Loss")
#         plt.legend(loc="upper right")
#         if (PLOTS_PATH!=None) and (FILENAME_PSFS!=None):
#             save_name = FILENAME_PSFS.replace('.hdf5','.png')
#             # plt.savefig(PLOTS_PATH+'Metrics_'+str(noise_level)+"_"+save_name, dpi=300, transparent=transparent)
#             plt.savefig(PLOTS_PATH+'Metrics_'+save_name, dpi=300, transparent=transparent)
#         plt.show()

#     def save(self, path):
#         torch.save(self.model.state_dict(), path)

#     def test(self, test_loader):
#         pass

from ..trainer import Trainer_Spread

class Trainer_ZerNet_Eps(Trainer_Spread):
    def __init__(
        self, task_configs, train_loader, val_loader=None, device="cuda", verbose=False,
        default_early_stopping_patience=5,  # Modified default value
        default_early_stopping_delta=1e-5   # Modified default value
    ):
        super().__init__(
            task_configs, train_loader, val_loader, device, verbose,
            default_early_stopping_patience, default_early_stopping_delta  # Pass to parent
        )

    def train_one_epoch(self, task_name, epoch, all_timesteps):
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

            if task_name == "ZerNet":

                # _,batch_timesteps = generate_SNR_sampling(min_snr = 1e0 , max_snr = 1e6, \
                #     num_timesteps = num_timesteps, num_samples = batch_image.shape[0])
                random_indexes = torch.randint(0,all_timesteps.shape[0],(batch_image.size(0),), device=all_timesteps.device)
                batch_timesteps = all_timesteps[random_indexes]

                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["Diffusion"]["model"].q_sample(batch_image, \
                                                                    batch_timesteps.to(self.device), noise=noise)
                predicted_coefficients = model(noisy_images)
                loss = criterion(predicted_coefficients, batch_target)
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
    def validate_one_epoch(self, task_name, all_timesteps):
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

            if task_name == "ZerNet":

                # _,batch_timesteps = generate_SNR_sampling(min_snr = 1e0 , max_snr = 1e6, \
                #     num_timesteps = num_timesteps, num_samples = batch_image.shape[0])
                random_indexes = torch.randint(0,all_timesteps.shape[0],(batch_image.size(0),), device=all_timesteps.device)
                batch_timesteps = all_timesteps[random_indexes]

                noise = torch.randn_like(batch_image)
                noisy_images = self.task_configs["Diffusion"]["model"].q_sample(batch_image, \
                                                                    batch_timesteps.to(self.device), noise=noise)
                predicted_coefficients = model(noisy_images)
                loss = criterion(predicted_coefficients, batch_target)
            else:
                raise ValueError(f"Unknown task: {task_name}")

            running_loss += loss.item()

        avg_loss = running_loss / len(self.val_loader)
        return avg_loss


    def train(self,all_timesteps):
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
                train_loss = self.train_one_epoch(task_name, epoch,all_timesteps = all_timesteps)
                val_loss = self.validate_one_epoch(task_name,all_timesteps = all_timesteps) if self.val_loader else None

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
