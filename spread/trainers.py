

class Trainer(nn.Module):
    def __init__(self, model, optimizer, loss_fn, train_loader, device, scheduler=None, num_epochs=10):
        super(Trainer, self).__init__()
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.device = device
        self.num_epochs = num_epochs
        self.scaler = GradScaler()
        self.scheduler = scheduler
        self.dict_losses = {}

    def train(self):
        pass

    def _get_history(self):
        return {
            "epochs": list(self.dict_losses.keys()),
            "train_loss": [self.dict_losses[epoch] for epoch in self.dict_losses]
        }

    def plot_losses(self,
                    PLOTS_PATH=None, FILENAME_PSFS=None,transparent=False,
                    ):
        history = self._get_history()



# class Trainer_Spread:
#     def __init__(self, model, optimizer, loss_fn, train_loader, device, scheduler=None, num_epochs=10):
#         self.model = model
#         self.optimizer = optimizer
#         self.loss_fn = loss_fn
#         self.train_loader = train_loader
#         self.device = device
#         self.num_epochs = num_epochs
#         self.scaler = GradScaler()
#         self.scheduler = scheduler
#         self.dict_losses = {}

#     def train(self):
#         pass