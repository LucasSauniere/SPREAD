# Load in relevant libraries, and alias where appropriate
import torch
import torch.nn as nn
import spread

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


from spread import PSF_Reader
from spread.classifier import LeNet5

for optics_version in ["1_0","1_1","1_2","1_3","1_4","1_5","1_6","1_7"]:
    # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.

    psf_reader = PSF_Reader(optics_version=optics_version,N_orders = 28,oversampled= False, scale= 1,
                                                       use_absolution = True,full_absolution_even = False
                                                       )
    batch_size = 128 ; test_size = 0.1
    train_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=[1-test_size,test_size,0], \
                                                        noise_level=None, shuffle=True,
                                                        )

    filename_psfs = psf_reader.filename_psfs


    model = LeNet5(num_classes=psf_reader.N_orders).to(device)

    #Setting the loss function
    loss_fn = nn.MSELoss()
    learning_rate = 0.001
    #Setting the optimizer with the model parameters and learning rate
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)


    from spread.classifier import Trainer_Classifier
    trainer = Trainer_Classifier(model, optimizer, loss_fn, train_loader, device, scheduler=scheduler, num_epochs=30)
    history = trainer.train()

    PLOTS_PATH = "/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/classification/part_sym/PartSym_"

    trainer.plot_losses(PLOTS_PATH=PLOTS_PATH, FILENAME_PSFS=filename_psfs,transparent=False)

    from spread.plot_utils import Predictions
    pred = Predictions(model, device, test_loader, noise_level = 0, PLOTS_PATH=PLOTS_PATH, FILENAME_PSFS=filename_psfs)
    pred.plot_correlation_matrix(correlation_type='pearson', transparent=False)

    # Additionnal plots
    # All the information is contained within a single plot
    pred.display_predictions_single(transparent=False)
    wfe_budget = psf_reader.wfe_budget
    pred.display_predictions_radial(wfe_budget=wfe_budget,transparent=False)
