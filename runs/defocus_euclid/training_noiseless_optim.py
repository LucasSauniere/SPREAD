import torch
import optuna
import numpy as np

import spread
# Reproductibility
spread.set_deterministic(seed=42)

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

use_absolution, full_absolution_even = False, False 
temperature = "3300"
type_focus = 'raw'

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
    N_orders=10 if type_focus=='raw' else 21,
    sampling=10 if type_focus=='raw' else 20,
    chromatism='poly',
    filter_param='Y',
    temperature=temperature,
)

def normalize_coefficients(self, coefficients):
    """
    coefficients: np.ndarray of shape (..., N) in meters (~1e-9)
    self.wfe_budget: array of N budgets in nanometers, e.g. [0,100,100,50,50]
    """
    # Convert budgets (nm -> m)
    budgets_m = np.array(self.wfe_budget[1:]) * 1e-9  # skip piston term if [0,...]
    
    # Reference (largest) budget in meters
    bmax_m = budgets_m.max()
    
    # Compute sqrt-based scaling weights
    weights = np.sqrt(bmax_m / budgets_m)  # dimensionless multipliers
    
    # Apply normalization
    y_scaled = coefficients * weights  # each coefficient scaled accordingly

    # Compute summary stats
    self.dict_min_max_mean_std["Y"] = {
        "min": float(y_scaled.min()),
        "max": float(y_scaled.max()),
        "mean": float(y_scaled.mean()),
        "std": float(y_scaled.std())
    }

    # Optional: normalize globally to [-1, 1] scale
    y_scaled /= np.abs(y_scaled).max()

    return y_scaled

# Overwrite the method in the psf_reader instance
psf_reader.normalize_coefficients = normalize_coefficients.__get__(psf_reader)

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
from spread.classifier import ZerNetMini
from spread.pytorch_utils import init_weights

models_names = ["Diffusion", "StepNet", "ZerNet0"]

# Define the objective function for Optuna
def objective(trial):
    # Set seed for reproducibility within each trial
    spread.set_deterministic(seed=42)
    
    # Suggest hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    scheduler_factor = trial.suggest_float("scheduler_factor", 0.3, 0.7)
    scheduler_patience = trial.suggest_int("scheduler_patience", 10, 25)
    early_stopping_patience = trial.suggest_int("early_stopping_patience", 20, 40)
    
    # Get default task configs
    task_configs = get_default_task_configs(
        psf_reader, 
        task_names=models_names,
        device=device
    )
    
    # Create classifier with suggested architecture parameters
    classifier = ZerNetMini(
        num_classes=psf_reader.N_orders,
        img_size=img_size,
    ).to(device)
    
    classifier.apply(init_weights)
    
    # Setup training components with suggested hyperparameters
    classifier_criterion = torch.nn.SmoothL1Loss()
    classifier_optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    
    classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        classifier_optimizer,
        mode="min",
        factor=scheduler_factor,
        patience=scheduler_patience,
        verbose=False,  # Set to False during optimization
        min_lr=1e-6
    )
    
    # Configure ZerNet task
    task_configs[models_names[2]] = {
        'model': classifier,
        'criterion': classifier_criterion,
        'optimizer': classifier_optimizer,
        'scheduler': classifier_scheduler,
        'num_epochs': 300,
        'enable_early_stopping': True,
        'early_stopping_patience': early_stopping_patience,
        'early_stopping_delta': 1e-5
    }
    
    # Disable other tasks
    task_configs['Diffusion']['num_epochs'] = 0
    task_configs['StepNet']['num_epochs'] = 0
    
    # Train
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)
    trainer.train()
    
    # Get validation loss for ZerNet (the metric to minimize)
    # Assuming the trainer stores losses in a way we can access
    # Adjust this based on your actual Trainer_Spread implementation
    val_loss = min(trainer.history[models_names[2]]['val_loss'])
    
    return val_loss


# Create and run the study
study = optuna.create_study(
    direction="minimize",
    study_name="zernet_optimization",
    sampler=optuna.samplers.TPESampler(seed=42)
)

# Run optimization
n_trials = 50  # Adjust based on your computational budget
study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

# Print results
print("\n" + "="*50)
print("OPTIMIZATION RESULTS")
print("="*50)
print(f"\nBest trial: {study.best_trial.number}")
print(f"Best validation loss: {study.best_trial.value:.6f}")
print("\nBest hyperparameters:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

# Train final model with best parameters
print("\n" + "="*50)
print("TRAINING FINAL MODEL WITH BEST PARAMETERS")
print("="*50)

best_params = study.best_params
task_configs = get_default_task_configs(
    psf_reader, 
    task_names=models_names,
    device=device
)

classifier = ZerNetMini(
    num_classes=psf_reader.N_orders,
    img_size=img_size,
).to(device)

classifier.apply(init_weights)

classifier_criterion = torch.nn.SmoothL1Loss()
classifier_optimizer = torch.optim.AdamW(
    classifier.parameters(),
    lr=best_params['lr'],
    weight_decay=best_params['weight_decay']
)

classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    classifier_optimizer,
    mode="min",
    factor=best_params['scheduler_factor'],
    patience=best_params['scheduler_patience'],
    verbose=True,
    min_lr=1e-6
)

task_configs[models_names[2]] = {
    'model': classifier,
    'criterion': classifier_criterion,
    'optimizer': classifier_optimizer,
    'scheduler': classifier_scheduler,
    'num_epochs': 300,
    'enable_early_stopping': True,
    'early_stopping_patience': best_params['early_stopping_patience'],
    'early_stopping_delta': 1e-5
}

task_configs['Diffusion']['num_epochs'] = 0
task_configs['StepNet']['num_epochs'] = 0

trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)
trainer.train()

# Plot losses
path_euclid_losses = "/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/spread/euclid/training/"
trainer.plot_losses()

# Optionally save the study results
import pickle
with open('optuna_study.pkl', 'wb') as f:
    pickle.dump(study, f)

# Visualize optimization history (optional)
try:
    import plotly
    fig = optuna.visualization.plot_optimization_history(study)
    fig.write_html('optimization_history.html')
    
    fig = optuna.visualization.plot_param_importances(study)
    fig.write_html('param_importances.html')
    
    fig = optuna.visualization.plot_parallel_coordinate(study)
    fig.write_html('parallel_coordinate.html')
    
    print("\nVisualization plots saved as HTML files.")
except ImportError:
    print("\nInstall plotly for visualization: pip install plotly")