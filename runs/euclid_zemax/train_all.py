# Load in relevant libraries, and alias where appropriate
import torch
import torch.nn as nn
import spread
import numpy as np
import gc  # For garbage collection

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Clear CUDA cache at the start
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"Initial GPU memory: {torch.cuda.memory_allocated()/1024**3:.2f} GB / {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

# Memory management settings
ENABLE_MEMORY_EFFICIENT_MODE = False  # Set to True if experiencing memory issues
MEMORY_EFFICIENT_BATCH_SIZE = 16  # Smaller batch size for memory-constrained situations

# from spread import PSF_Reader
from spread.classifier import ZerNet,LeNet5

sources_array = np.array( [
    1.5513, 1.6058, 1.6604, 1.7149, 1.7695, 1.824, 1.8786, 1.9332, 1.9877,
    1.1918, 1.2355, 1.2792, 1.3228, 1.3665, 1.4102, 1.4538, 1.4975, 1.5412,
    0.9653, 0.994, 1.0227, 1.0513, 1.08, 1.1087, 1.1373, 1.166, 1.1947
])* 1e-6

configurations = [
    (False, False),  # NoSym
    (True, False),   # PartSym
    (True, True),    # FullSym
]

max_j = 6
# max_j = 10
# max_j = 15
# max_j = 21

psf_size = 16  # Size of the PSF images

for source in sources_array:
    # source = str(int(float(source)*1e9))  # Convert to microns
    # source = str(int(source*1e9))  # Convert to microns
    source = str(int(round(source * 1e9)))
    
    print(f"\n{'='*60}")
    print(f"Processing wavelength: {source} nm")
    print(f"{'='*60}")

    for oversampled in [False, True]:
    # for oversampled in [True]:
        print(f"\nProcessing oversampled={oversampled}")
        
        # Load in the data using the PSF_Reader class. This class will load in the data, and split it into training and testing sets.   
        for use_absolution, full_absolution_even in configurations:
            config_name = "NoSym" if not use_absolution else ("PartSym" if not full_absolution_even else "FullSym")
            print(f"  Configuration: {config_name} (use_absolution={use_absolution}, full_absolution_even={full_absolution_even})")
            
            try:
                # Monitor memory before starting training
                if torch.cuda.is_available():
                    start_memory = torch.cuda.memory_allocated() / 1024**3
                    print(f"    Starting memory: {start_memory:.2f} GB")
                
                psf_reader = spread.PSF_Reader(
                    optics_name="NewtonianTelescope", optics_version="2",
                        psf_size=psf_size, num_psfs="1e4", N_orders=max_j, 
                        chromatism="M", wavelength=source,
                        oversampled=oversampled, scale=1,
                        use_absolution=use_absolution,full_absolution_even = full_absolution_even
                        )

                batch_size = MEMORY_EFFICIENT_BATCH_SIZE if ENABLE_MEMORY_EFFICIENT_MODE else 32
                proportions=[0.8, 0.1, 0.1]
                train_loader, val_loader, test_loader = psf_reader.get_dataloaders(batch_size=batch_size,proportions=proportions, \
                                                                    noise_level=None, shuffle=True
                                                                    )

                filename_psfs = psf_reader.filename_psfs

                from spread import Trainer_Spread,get_default_task_configs
                task_configs = get_default_task_configs(psf_reader, 
                                        task_names=["ZerNet0"], 
                                        device=device) 
                trainer = Trainer_Spread(task_configs, train_loader, val_loader, device="cuda")
                trainer.train()
                trainer.save_models(psf_reader)
                
                # Memory cleanup after each training session
                del trainer, train_loader, val_loader, test_loader, psf_reader
                # del classifier_optimizer, classifier_scheduler, classifier_criterion
                gc.collect()  # Force garbage collection
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # Clear CUDA cache
                    torch.cuda.synchronize()  # Ensure all operations are complete
                    current_memory = torch.cuda.memory_allocated() / 1024**3
                    max_memory = torch.cuda.max_memory_allocated() / 1024**3
                    print(f"GPU memory after cleanup: {current_memory:.2f} GB / {max_memory:.2f} GB")
                    
                    # Reset peak memory stats for next iteration
                    torch.cuda.reset_peak_memory_stats()
                    
            except torch.cuda.OutOfMemoryError as e:
                print(f"CUDA Out of Memory Error for {config_name}: {e}")
                print("Attempting emergency cleanup...")
                
                # Emergency cleanup
                if 'trainer' in locals():
                    del trainer
                # if 'classifier' in locals():
                #     del classifier
                if 'train_loader' in locals():
                    del train_loader, val_loader, test_loader
                if 'psf_reader' in locals():
                    del psf_reader
                    
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    
                print("Emergency cleanup completed. Continuing to next configuration...")
                continue
                
            except Exception as e:
                print(f"Unexpected error for {config_name}: {e}")
                print("Continuing to next configuration...")
                continue

    #     break
    # break
