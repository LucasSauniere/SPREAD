# import torch
# from torch import nn
# from tqdm.auto import tqdm

# class Trainer:
#     def __init__(self, model, diffusion, optimizer, criterion, device, train_loader, model_path, num_epochs):
#         self.model = model
#         self.diffusion = diffusion
#         self.optimizer = optimizer
#         self.criterion = criterion
#         self.device = device
#         self.train_loader = train_loader
#         self.model_path = model_path
#         self.num_epochs = num_epochs
#         self.dict_losses = {}

#     def train_one_epoch(self, epoch):
#         self.model.train()
#         loop = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
#         total_loss = 0.0
        
#         for batch in loop:
#             self.optimizer.zero_grad()
#             batch_size_iter = batch[0].shape[0]
#             batch_image = batch[0].to(self.device)

#             # Sample random timesteps for each image in the batch
#             batch_t = torch.randint(0, self.diffusion.num_timesteps, (batch_size_iter,), device=self.device).long()
            
#             # Generate random noise
#             noise = torch.randn_like(batch_image)
            
#             # Generate noisy images for the given timesteps
#             x_noisy = self.diffusion.q_sample(batch_image, batch_t, noise=noise)
            
#             # Predict noise using the denoise function
#             predicted_noise = self.diffusion.denoise_fn(x_noisy, batch_t)
            
#             # Calculate the loss
#             loss = self.criterion(noise, predicted_noise)

#             # Update the loop's display and perform backpropagation
#             loop.set_postfix(loss=loss.item())
#             loss.backward()
#             self.optimizer.step()

#             total_loss += loss.item()
        
#         avg_loss = total_loss / len(self.train_loader)
#         self.train_loss = avg_loss
#         self.dict_losses[epoch] = self.train_loss
        
#         print(f"Epoch {epoch+1} completed with loss: {round(loss.item(), 4)}")

#     def train(self):
#         for epoch in range(self.num_epochs):
#             self.train_one_epoch(epoch)
#             # self.save_checkpoint(epoch)

#     def evaluate(self, data_loader):
#         self.model.eval()
#         total_loss = 0.0
#         with torch.no_grad():
#             for batch in tqdm(data_loader, desc="Evaluating"):
#                 batch_size_iter = batch[0].shape[0]
#                 batch_image = batch[0].to(self.device)
                
#                 batch_t = torch.randint(0, self.diffusion.num_timesteps, (batch_size_iter,), device=self.device).long()
#                 noise = torch.randn_like(batch_image)
#                 x_noisy = self.diffusion.q_sample(batch_image, batch_t, noise=noise)
#                 predicted_noise = self.diffusion.denoise_fn(x_noisy, batch_t)
                
#                 loss = self.criterion(noise, predicted_noise)
#                 total_loss += loss.item()
        
#         avg_loss = total_loss / len(data_loader)
#         print(f"Evaluation loss: {avg_loss}")
#         return avg_loss

#     def save_checkpoint(self, epoch):
#         checkpoint = {
#             'model_state_dict': self.model.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'epoch': epoch
#         }
#         torch.save(checkpoint, self.model_path)
#         print("Model saved successfully at epoch:", epoch + 1)

#     def load_checkpoint(self):
#         checkpoint = torch.load(self.model_path, map_location=self.device)
#         self.model.load_state_dict(checkpoint['model_state_dict'])
#         self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#         start_epoch = checkpoint['epoch'] + 1
#         print("Model loaded successfully from checkpoint.")
#         return start_epoch

#     def set_mode(self, mode="train"):
#         if mode == "train":
#             self.model.train()
#         elif mode == "eval":
#             self.model.eval()
#         else:
#             raise ValueError("Mode should be either 'train' or 'eval'.")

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
#             plt.savefig(PLOTS_PATH+'Metrics_'+str(noise_level)+"_"+save_name, dpi=300, transparent=transparent)
#         plt.show()
