import torch
import optuna
import numpy as np
from copy import deepcopy

# Reproductibility
torch.manual_seed(1)

import spread
from spread.plot_utils import display_predictions_single
from torch import nn

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load in the data using the PSF_Reader class
psf_reader = spread.PSF_Reader(oversampled=False, 
            use_absolution=False, full_absolution_even=False,
            optics_name="NewtonianTelescope", optics_version='2',
            psf_size=16, num_psfs="1e4", N_orders="21",
            chromatism='poly',
            filter_param='Y', sampling=5, temperature="40000",
)

batch_size = 128
proportions = [0.8, 0.1, 0.1]
train_loader, val_loader, test_loader = psf_reader.get_dataloaders(
    batch_size=batch_size, proportions=proportions, 
    noise_level=None, shuffle=True
)

img_size = psf_reader.psf_size*6 if psf_reader.oversampled else psf_reader.psf_size

def objective(trial):
    """Optuna objective function to optimize hyperparameters"""
    
    # Suggest hyperparameters
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    scheduler_patience = trial.suggest_int('scheduler_patience', 3, 10)
    scheduler_factor = trial.suggest_float('scheduler_factor', 0.3, 0.8)
    
    # Loss function choice
    loss_type = trial.suggest_categorical('loss_type', ['MSE', 'SmoothL1', 'Huber'])
    
    # Early stopping parameters
    early_stopping_patience = trial.suggest_int('early_stopping_patience', 20, 100)
    early_stopping_delta = trial.suggest_float('early_stopping_delta', 1e-6, 1e-4, log=True)
    
    # Optimizer choice
    optimizer_type = trial.suggest_categorical('optimizer_type', ['Adam', 'AdamW', 'RMSprop'])
    
    try:
        from spread.classifier import ZerNet
        classifier = ZerNet(
            num_classes=psf_reader.N_orders,
            img_size=img_size,
        ).to(device)
        
        # Create loss function
        if loss_type == 'MSE':
            classifier_criterion = nn.MSELoss()
        elif loss_type == 'SmoothL1':
            classifier_criterion = nn.SmoothL1Loss()
        else:  # Huber
            classifier_criterion = nn.HuberLoss()
        
        # Create optimizer
        if optimizer_type == 'Adam':
            classifier_optimizer = torch.optim.Adam(
                classifier.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_type == 'AdamW':
            classifier_optimizer = torch.optim.AdamW(
                classifier.parameters(), lr=lr, weight_decay=weight_decay
            )
        else:  # RMSprop
            classifier_optimizer = torch.optim.RMSprop(
                classifier.parameters(), lr=lr, weight_decay=weight_decay
            )
        
        # Create scheduler
        classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            classifier_optimizer, mode='min', factor=scheduler_factor, 
            patience=scheduler_patience
        )
        
        # Configure training with reduced epochs for hyperparameter search
        task_configs = {   
            "ZerNet0": {
                "model": classifier,
                "optimizer": classifier_optimizer,
                "scheduler": classifier_scheduler,
                "criterion": classifier_criterion,
                "num_epochs": 50,  # Reduced for faster hyperparameter search
                "enable_early_stopping": True,
                "early_stopping_patience": early_stopping_patience,
                "early_stopping_delta": early_stopping_delta,
            },
        }
        
        # Train the model
        from spread import Trainer_Spread
        trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)
        trainer.train()
        
        # Get the best validation loss
        val_losses = trainer.history['ZerNet0']['val_loss']
        best_val_loss = min(val_losses)
        
        # Report intermediate values for pruning
        for epoch, loss in enumerate(val_losses):
            trial.report(loss, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
        
        return best_val_loss
        
    except Exception as e:
        print(f"Trial failed with error: {e}")
        return float('inf')

def run_hyperparameter_optimization():
    """Run the hyperparameter optimization"""
    
    # Create study
    study = optuna.create_study(
        direction='minimize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    # Optimize
    print("Starting hyperparameter optimization...")
    study.optimize(objective, n_trials=100, timeout=36000)  # 10 hour timeout
    
    # Print results
    print("\nOptimization completed!")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best validation loss: {study.best_value:.6f}")
    print("Best parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    return study

def train_best_model(best_params):
    """Train the final model with the best hyperparameters"""
    
    print("\nTraining final model with best hyperparameters...")
    
    from spread.classifier import ZerNet
    classifier = ZerNet(
        num_classes=psf_reader.N_orders,
        img_size=img_size,
    ).to(device)
    
    # Create loss function
    if best_params['loss_type'] == 'MSE':
        classifier_criterion = nn.MSELoss()
    elif best_params['loss_type'] == 'SmoothL1':
        classifier_criterion = nn.SmoothL1Loss()
    else:  # Huber
        classifier_criterion = nn.HuberLoss()
    
    # Create optimizer
    if best_params['optimizer_type'] == 'Adam':
        classifier_optimizer = torch.optim.Adam(
            classifier.parameters(), 
            lr=best_params['lr'], 
            weight_decay=best_params['weight_decay']
        )
    elif best_params['optimizer_type'] == 'AdamW':
        classifier_optimizer = torch.optim.AdamW(
            classifier.parameters(), 
            lr=best_params['lr'], 
            weight_decay=best_params['weight_decay']
        )
    else:  # RMSprop
        classifier_optimizer = torch.optim.RMSprop(
            classifier.parameters(), 
            lr=best_params['lr'], 
            weight_decay=best_params['weight_decay']
        )
    
    classifier_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        classifier_optimizer, mode='min', 
        factor=best_params['scheduler_factor'], 
        patience=best_params['scheduler_patience']
    )
    
    # Full training configuration
    task_configs = {   
        "ZerNet0": {
            "model": classifier,
            "optimizer": classifier_optimizer,
            "scheduler": classifier_scheduler,
            "criterion": classifier_criterion,
            "num_epochs": 200,  # Full training epochs
            "enable_early_stopping": True,
            "early_stopping_patience": best_params['early_stopping_patience'],
            "early_stopping_delta": best_params['early_stopping_delta'],
        },
    }
    
    from spread import Trainer_Spread
    trainer = Trainer_Spread(task_configs, train_loader, val_loader, device=device)
    trainer.train()
    trainer.save_models(psf_reader)

    # Plot losses
    trainer.plot_losses(save_path='/renoir/sauniere/Desktop/Thesis/Modules/spread/runs/classification/polychromatic/best_losses_plot.png')
    
    # Evaluate on test set
    results = trainer.predict_all_at_once(test_loader)
    true_images, true_coefs, pred_coefs = results
    display_predictions_single(true_coefs, pred_coefs, err_type='rmse')
    
    return trainer

if __name__ == "__main__":
    # Run hyperparameter optimization
    study = run_hyperparameter_optimization()
    
    # Train final model with best parameters
    final_trainer = train_best_model(study.best_params)
    
    # Optionally save the study results
    import joblib
    joblib.dump(study, 'optuna_study.pkl')
    print("\nStudy saved to 'optuna_study.pkl'")
    
    # You can also visualize the optimization process
    try:
        import optuna.visualization as vis
        import plotly.io as pio
        
        # Plot optimization history
        fig1 = vis.plot_optimization_history(study)
        pio.write_html(fig1, 'optimization_history.html')
        
        # Plot parameter importances
        fig2 = vis.plot_param_importances(study)
        pio.write_html(fig2, 'param_importances.html')
        
        print("Visualization plots saved as HTML files")
        
    except ImportError:
        print("Install plotly for visualization: pip install plotly")