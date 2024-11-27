import torch
from tqdm.auto import tqdm
from torch.amp import autocast, GradScaler

class Trainer_Classifier:
    def __init__(self, model, optimizer, loss_fn, train_loader, device, scheduler=None, num_epochs=10):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.device = device
        self.num_epochs = num_epochs
        self.scaler = GradScaler(device)
        self.scheduler = scheduler
        self.dict_losses = {}

    def train(self):
        for epoch in range(self.num_epochs):
            self.model.train()
            train_loss = 0.0
            
            with tqdm(self.train_loader, unit="batch") as tepoch:
                for images, labels in tepoch:
                    tepoch.set_description(f"Epoch {epoch+1}")
                    
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    self.optimizer.zero_grad()
                    
                    with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                        predicted_coeffs = self.model(images)
                        coeff_loss = self.loss_fn(predicted_coeffs, labels)
                        total_loss = coeff_loss
                    
                    self.scaler.scale(total_loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    
                    train_loss += total_loss.item()
                    tepoch.set_postfix(loss=total_loss.item())
            
            # Step the scheduler if it is defined
            if self.scheduler:
                self.scheduler.step()

            avg_train_loss = train_loss / len(self.train_loader)
            self.dict_losses[epoch] = avg_train_loss
            print(f"Epoch [{epoch+1}/{self.num_epochs}], Train Loss: {avg_train_loss:.4e}")

        return self._get_history()

    def _get_history(self):
        return {
            "epochs": list(self.dict_losses.keys()),
            "train_loss": [self.dict_losses[epoch] for epoch in self.dict_losses]
        }

    def plot_losses(self,
                    PLOTS_PATH=None, FILENAME_PSFS=None,transparent=False,
                    ):
        history = self._get_history()
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14, 5))
        plt.plot(history["epochs"], history["train_loss"], label="Train Loss")
        # Set logarithmic scale for better visualization
        plt.yscale('log')  # Use logarithmic scale for better visualization of convergence
        # Add grid
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")
        if (PLOTS_PATH!=None) and (FILENAME_PSFS!=None):
            save_name = FILENAME_PSFS.replace('.hdf5','.png')
            # plt.savefig(PLOTS_PATH+'Metrics_'+str(noise_level)+"_"+save_name, dpi=300, transparent=transparent)
            plt.savefig(PLOTS_PATH+'Metrics_'+save_name, dpi=300, transparent=transparent)
        plt.show()

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def test(self, test_loader):
        pass


def plot_metrics(history_dict,
                #  noise_level,
                 ):

    


    


    

    
    
    # Show the plot
    plt.show()