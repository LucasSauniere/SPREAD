

import numpy as np

import multiprocessing

import logging
# Set numexpr logger to warning level to suppress info messages
logging.getLogger('numexpr').setLevel(logging.WARNING)
import os
# Set NumExpr max threads before importing libraries that might use it
os.environ["NUMEXPR_MAX_THREADS"] = "32"  # Set to the number you want to use


# class PSF_Reconstruction:
#     """
#     This class requires to have psfcraft module installed.
#     It works only if reader is using default normalization.
#     """
#     def __init__(self, reader):
#         self.reader = reader
#         # func_obj = getattr(psfcraft_core, reader.optics_name)
#         from .generator import PSF_Generator as generator_class
        
#         OPTICS_NAME_DEFAULT = reader.optics_name
#         OPTICS_VERSION_DEFAULT = reader.optics_version

#         OPTICS_PRIMARY_RADIUS = 0.5 # Meters
#         OPTICS_SECONDARY_RADIUS = 0.1 # Meters

#         SIZE_PSF = reader.size_psf
#         N_PSFS = reader.n_psfs
#         WFE_BUDGET = [0.] * reader.n_orders

#         SOURCE_DEFAULT = reader.source
#         CHROMATISM = 'mono'
        
#         FILTER_DEFAULT = None
#         SAMPLING_WL_DEFAULT = None

#         gen = generator_class(optics_name = OPTICS_NAME_DEFAULT,
#                                     optics_version = OPTICS_VERSION_DEFAULT,
#                                     optics_primary_radius = OPTICS_PRIMARY_RADIUS,
#                                     optics_secondary_radius = OPTICS_SECONDARY_RADIUS,

#                                     size_psf = SIZE_PSF,
#                                     N_psfs = N_PSFS,
#                                     wfe_budget = WFE_BUDGET,
                                    
#                                     source = SOURCE_DEFAULT, 
#                                     chromatism = CHROMATISM,

#                                     filter = FILTER_DEFAULT, 
#                                     sampling_wl = SAMPLING_WL_DEFAULT 
#                                     )
        
#         gen.optical_system_initiator()
#         self.generator = gen

#     def normalize_coefs(self,coefficients):
#         return coefficients/max(self.reader.wfe_budget)*1e9
    
#     def denormalize_coefs(self,coefficients):
#         return coefficients*max(self.reader.wfe_budget)*1e-9
    
#     def normalize_psf(self,psf,which='X'):
#         try : 
#             dict = self.reader.dict_min_max_mean_std[which]
#             mini,maxi,mean,std = dict['min'],dict['max'],dict['mean'],dict['std']
#         except :
#             raise ValueError('which must be one of the following : X , X_noisy , Y , Y_abs')
#         return (psf-mini)/(maxi-mini)
    
#     def denormalize_psf(self,psf,which='X'):
#         try : 
#             dict = self.reader.dict_min_max_mean_std[which]
#             mini,maxi,mean,std = dict['min'],dict['max'],dict['mean'],dict['std']
#         except :
#             raise ValueError('which must be one of the following : X , X_noisy , Y , Y_abs')
#         return psf*(maxi-mini)+mini
    
#     # Make a function that takes either normalize_coefs, denormalize_coefs or normalize_psf, 
#     # denormalize_psf and makes this function work for arrays of an additionnal dimension.
#     # For example, denormalize_psfs loops on the first dimension of the array and uses denormalize_psf on each array : 
#     # STILL NEED TO BE IMPLEMENTED 

#     def reconstruct_psf(self, coefficients,oversampled=False,maximum_index=None):
#         """
#         Single version of the reconstruction, produces a normalized psf using normalized coefficients.
#         """
#         denormalized_coefficients = self.denormalize_coefs(coefficients)
#         if maximum_index != None:
#             denormalized_coefficients = denormalized_coefficients[:maximum_index]
#         # Insert a 0 at the beginning of the coefficients as the normalized coefficients don't contain any piston coefficient (equal to 0).
#         denormalized_coefficients = np.insert(denormalized_coefficients,0,0)
#         # Set a maximum index for reconstruction
#         maximum_index = maximum_index if maximum_index is not None else self.reader.max_J
#         _ , oversampled_psf , sampled_psf = self.generator.simulate_single_psf(wfe_budget=denormalized_coefficients,
#                                                                                source = self.reader.source,
#                                                                             #    sampling_wl=self.reader.sampling_wl
#                                                                                )
#         return oversampled_psf if oversampled else sampled_psf

#     def reconstruct_psfs(self, coefficients,oversampled=False,maximum_index=None):
#         if isinstance(coefficients, list):
#             # Loop on the list and call the function on each element
#             pass
#         else:
#             # Call the function on the array
#             pass



######################################################################################################################################################################################



class PSF_Reconstruction:
    """
    This class requires to have psfcraft module installed.
    It works only if reader is using default normalization.
    """
    def __init__(self, reader):
        self.reader = reader
        # func_obj = getattr(psfcraft_core, reader.optics_name)
        from .generator import PSF_Generator as generator_class
        
        OPTICS_NAME_DEFAULT = reader.optics_name
        OPTICS_VERSION_DEFAULT = reader.optics_version

        OPTICS_PRIMARY_RADIUS = 0.5 # Meters
        OPTICS_SECONDARY_RADIUS = 0.1 # Meters

        SIZE_PSF = reader.size_psf
        N_PSFS = reader.n_psfs
        WFE_BUDGET = [0.] * reader.n_orders

        SOURCE_DEFAULT = reader.source
        CHROMATISM = 'mono'
        
        FILTER_DEFAULT = None
        SAMPLING_WL_DEFAULT = None

        gen = generator_class(optics_name = OPTICS_NAME_DEFAULT,
                                    optics_version = OPTICS_VERSION_DEFAULT,
                                    optics_primary_radius = OPTICS_PRIMARY_RADIUS,
                                    optics_secondary_radius = OPTICS_SECONDARY_RADIUS,

                                    size_psf = SIZE_PSF,
                                    N_psfs = N_PSFS,
                                    wfe_budget = WFE_BUDGET,
                                    
                                    source = SOURCE_DEFAULT, 
                                    chromatism = CHROMATISM,

                                    filter = FILTER_DEFAULT, 
                                    sampling_wl = SAMPLING_WL_DEFAULT 
                                    )
        
        gen.optical_system_initiator()
        self.generator = gen

    def normalize_coefs(self, coefficients):
        return coefficients/max(self.reader.wfe_budget)*1e9
    
    def denormalize_coefs(self, coefficients):
        return coefficients*max(self.reader.wfe_budget)*1e-9
    
    def normalize_psf(self, psf, which='X'):
        try : 
            dict = self.reader.dict_min_max_mean_std[which]
            mini,maxi,mean,std = dict['min'],dict['max'],dict['mean'],dict['std']
        except :
            raise ValueError('which must be one of the following : X , X_noisy , Y , Y_abs')
        return (psf-mini)/(maxi-mini)
    
    def denormalize_psf(self, psf, which='X'):
        try : 
            dict = self.reader.dict_min_max_mean_std[which]
            mini,maxi,mean,std = dict['min'],dict['max'],dict['mean'],dict['std']
        except :
            raise ValueError('which must be one of the following : X , X_noisy , Y , Y_abs')
        return psf*(maxi-mini)+mini
    
    def _apply_to_batch(self, func, batch, *args, **kwargs):
        """
        Apply a function to each element in a batch.
        
        Args:
            func: Function to apply
            batch: Batch of data (tensor or numpy array)
            *args, **kwargs: Additional arguments to pass to the function
            
        Returns:
            List of results from applying the function to each element
        """
        import torch
        import numpy as np
        
        # Convert to numpy if it's a torch tensor
        if isinstance(batch, torch.Tensor):
            batch = batch.detach().cpu().numpy()
        
        # Apply function to each element
        results = []
        for i in range(batch.shape[0]):
            results.append(func(batch[i], *args, **kwargs))
        
        return results
    
    def normalize_psfs(self, psfs, which='X'):
        """
        Normalize a batch of PSFs.
        
        Args:
            psfs: Batch of PSFs (tensor or numpy array)
            which: Normalization type
            
        Returns:
            Normalized PSFs
        """
        return self._apply_to_batch(self.normalize_psf, psfs, which)
    
    def denormalize_psfs(self, psfs, which='X'):
        """
        Denormalize a batch of PSFs.
        
        Args:
            psfs: Batch of PSFs (tensor or numpy array)
            which: Normalization type
            
        Returns:
            Denormalized PSFs
        """
        return self._apply_to_batch(self.denormalize_psf, psfs, which)
    
    def normalize_coefs_batch(self, coefs):
        """
        Normalize a batch of coefficients.
        
        Args:
            coefs: Batch of coefficients (tensor or numpy array)
            
        Returns:
            Normalized coefficients
        """
        return self._apply_to_batch(self.normalize_coefs, coefs)
    
    def denormalize_coefs_batch(self, coefs):
        """
        Denormalize a batch of coefficients.
        
        Args:
            coefs: Batch of coefficients (tensor or numpy array)
            
        Returns:
            Denormalized coefficients
        """
        return self._apply_to_batch(self.denormalize_coefs, coefs)

    def reconstruct_psf(self, coefficients, oversampled=False, maximum_index=None):
        """
        Single version of the reconstruction, produces a normalized psf using normalized coefficients.
        
        Args:
            coefficients: Array of Zernike coefficients
            oversampled: Whether to return oversampled PSF
            maximum_index: Maximum coefficient index to use for reconstruction
            
        Returns:
            Reconstructed PSF
        """
        import numpy as np
        
        # Convert to numpy if it's a torch tensor
        if hasattr(coefficients, 'detach') and hasattr(coefficients, 'cpu'):
            coefficients = coefficients.detach().cpu().numpy()
        
        denormalized_coefficients = self.denormalize_coefs(coefficients)
        
        # Apply maximum index if specified
        if maximum_index is not None:
            denormalized_coefficients = denormalized_coefficients[:maximum_index]
        
        # Insert a 0 at the beginning of the coefficients as the normalized coefficients 
        # don't contain any piston coefficient (equal to 0)
        denormalized_coefficients = np.insert(denormalized_coefficients, 0, 0)
        
        # Set a maximum index for reconstruction if not specified
        if maximum_index is None:
            maximum_index = self.reader.max_J
        
        # Simulate the PSF
        _, oversampled_psf, sampled_psf = self.generator.simulate_single_psf(
            wfe_budget=denormalized_coefficients,
            source=self.reader.source,
            # sampling_wl=self.reader.sampling_wl
        )
        
        # Normalize the PSF
        result = oversampled_psf if oversampled else sampled_psf
        normalized_result = self.normalize_psf(result)
        
        return normalized_result

    def reconstruct_psfs(self, coefficients, oversampled=False, maximum_index=None, show_progress=True):
        """
        Reconstruct PSFs from one or more arrays of coefficients.
        
        Args:
            coefficients: List of coefficient arrays or a single coefficient array
            oversampled: Whether to return oversampled PSFs
            maximum_index: Maximum coefficient index to use for reconstruction
            show_progress: Whether to show a progress bar
            
        Returns:
            If input is a list, returns a list of reconstructed PSF arrays.
            If input is a single array, returns a single array of reconstructed PSFs.
        """
        import numpy as np
        from tqdm.auto import tqdm
        import torch
        
        if isinstance(coefficients, list):
            # Process each array in the list
            result_list = []
            
            for i, coef_array in enumerate(coefficients):
                print(f"Reconstructing PSFs for coefficient array {i+1}/{len(coefficients)}")
                
                # Convert to numpy if needed
                if isinstance(coef_array, torch.Tensor):
                    coef_array = coef_array.detach().cpu().numpy()
                
                # Process each sample in the batch
                batch_size = coef_array.shape[0]
                reconstructed_psfs = []
                
                # Setup progress bar
                iterator = tqdm(range(batch_size)) if show_progress else range(batch_size)
                
                for sample_idx in iterator:
                    # Get coefficients for this sample
                    sample_coefs = coef_array[sample_idx]
                    
                    # Reconstruct PSF
                    try:
                        recon_psf = self.reconstruct_psf(
                            sample_coefs,
                            oversampled=oversampled,
                            maximum_index=maximum_index
                        )
                        reconstructed_psfs.append(recon_psf)
                    except Exception as e:
                        print(f"Error reconstructing PSF for sample {sample_idx}: {e}")
                        # If we've already processed at least one sample, use a dummy with same shape
                        if reconstructed_psfs:
                            dummy_shape = reconstructed_psfs[0].shape
                            reconstructed_psfs.append(np.zeros(dummy_shape))
                
                # Convert to numpy array
                reconstructed_psfs = np.array(reconstructed_psfs)
                result_list.append(reconstructed_psfs)
            
            return result_list
        
        else:
            # Process a single array
            # Convert to numpy if needed
            if isinstance(coefficients, torch.Tensor):
                coefficients = coefficients.detach().cpu().numpy()
            
            # Process each sample in the batch
            batch_size = coefficients.shape[0]
            reconstructed_psfs = []
            
            # Setup progress bar
            iterator = tqdm(range(batch_size)) if show_progress else range(batch_size)
            
            for sample_idx in iterator:
                # Get coefficients for this sample
                sample_coefs = coefficients[sample_idx]
                
                # Reconstruct PSF
                try:
                    recon_psf = self.reconstruct_psf(
                        sample_coefs, 
                        oversampled=oversampled,
                        maximum_index=maximum_index
                    )
                    reconstructed_psfs.append(recon_psf)
                except Exception as e:
                    print(f"Error reconstructing PSF for sample {sample_idx}: {e}")
                    # If we've already processed at least one sample, use a dummy with same shape
                    if reconstructed_psfs:
                        dummy_shape = reconstructed_psfs[0].shape
                        reconstructed_psfs.append(np.zeros(dummy_shape))
            
            # Convert to numpy array
            reconstructed_psfs = np.array(reconstructed_psfs)
            return reconstructed_psfs
    
    def progressive_reconstruction(self, coefficients, oversampled=False):
        """
        Generates a series of PSF reconstructions with increasing numbers of Zernike coefficients.
        
        Args:
            coefficients: Array of Zernike coefficients
            oversampled: Whether to return oversampled PSFs
            
        Returns:
            Array of progressive reconstructed PSFs
        """
        import numpy as np
        
        # Convert to numpy if it's a torch tensor
        if hasattr(coefficients, 'detach') and hasattr(coefficients, 'cpu'):
            coefficients = coefficients.detach().cpu().numpy()
        
        num_coefs = coefficients.shape[0]
        progressive_psfs = []
        
        # Generate PSF for each number of coefficients (from 1 to total)
        for n_coefs in range(1, num_coefs + 1):
            # Reconstruct with limited number of coefficients
            psf = self.reconstruct_psf(
                coefficients,
                oversampled=oversampled,
                maximum_index=n_coefs
            )
            progressive_psfs.append(psf)
        
        return np.array(progressive_psfs)
    
    def progressive_reconstructions(self, coefficients, oversampled=False, show_progress=True):
        """
        Generate progressive reconstructions for a batch of coefficient arrays.
        
        Args:
            coefficients: Batch of coefficient arrays or list of batches
            oversampled: Whether to return oversampled PSFs
            show_progress: Whether to show progress bar
            
        Returns:
            If input is a list, returns a list of arrays of progressive reconstructions.
            If input is a single array, returns a single array of progressive reconstructions.
        """
        import numpy as np
        from tqdm.auto import tqdm
        import torch
        
        if isinstance(coefficients, list):
            # Process each array in the list
            result_list = []
            
            for i, coef_array in enumerate(coefficients):
                print(f"Generating progressive reconstructions for array {i+1}/{len(coefficients)}")
                
                # Convert to numpy if needed
                if isinstance(coef_array, torch.Tensor):
                    coef_array = coef_array.detach().cpu().numpy()
                
                # Process each sample in the batch
                batch_size = coef_array.shape[0]
                all_prog_psfs = []
                
                # Setup progress bar
                iterator = tqdm(range(batch_size)) if show_progress else range(batch_size)
                
                for sample_idx in iterator:
                    # Get coefficients for this sample
                    sample_coefs = coef_array[sample_idx]
                    
                    # Generate progressive reconstructions
                    try:
                        prog_psfs = self.progressive_reconstruction(
                            sample_coefs,
                            oversampled=oversampled
                        )
                        all_prog_psfs.append(prog_psfs)
                    except Exception as e:
                        print(f"Error in progressive reconstruction for sample {sample_idx}: {e}")
                        # If we've already processed at least one sample, use a dummy with same shape
                        if all_prog_psfs:
                            dummy_shape = all_prog_psfs[0].shape
                            all_prog_psfs.append(np.zeros(dummy_shape))
                
                # Convert to numpy array
                all_prog_psfs = np.array(all_prog_psfs)
                result_list.append(all_prog_psfs)
            
            return result_list
        
        else:
            # Process a single array
            # Convert to numpy if needed
            if isinstance(coefficients, torch.Tensor):
                coefficients = coefficients.detach().cpu().numpy()
            
            # Process each sample in the batch
            batch_size = coefficients.shape[0]
            all_prog_psfs = []
            
            # Setup progress bar
            iterator = tqdm(range(batch_size)) if show_progress else range(batch_size)
            
            for sample_idx in iterator:
                # Get coefficients for this sample
                sample_coefs = coefficients[sample_idx]
                
                # Generate progressive reconstructions
                try:
                    prog_psfs = self.progressive_reconstruction(
                        sample_coefs,
                        oversampled=oversampled
                    )
                    all_prog_psfs.append(prog_psfs)
                except Exception as e:
                    print(f"Error in progressive reconstruction for sample {sample_idx}: {e}")
                    # If we've already processed at least one sample, use a dummy with same shape
                    if all_prog_psfs:
                        dummy_shape = all_prog_psfs[0].shape
                        all_prog_psfs.append(np.zeros(dummy_shape))
            
            # Convert to numpy array
            all_prog_psfs = np.array(all_prog_psfs)
            return all_prog_psfs


###############################################################################################################################################









    


###################################################### PSFS RECONSTRUCTION EVALUATION ######################################################
# 1st method : pixel-wise difference
def pixel_wise_difference(psf1, psf2):
    # Assuming psf1 and psf2 are numpy arrays of the same shape
    difference = np.abs(psf1 - psf2)
    norm = np.linalg.norm(difference)
    return norm

# 2nd method : feature-based comparison
def extract_histogram(image):
    hist, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))
    return hist

def feature_based_comparison(psf1, psf2):
    hist1 = extract_histogram(psf1)
    hist2 = extract_histogram(psf2)
    distance = np.linalg.norm(hist1 - hist2)
    return distance

# 3rd method : superposition principle
def superposition_principle(psf1, psf2):
    # Implement superposition principle here
    # Combine psf1 and psf2 to create a new PSF
    # Compare the new PSF with the original PSFs
    pass


# def plot_psf_reconstruction_errors(error_data):
#     """
#     Plots the statistics of errors between reconstructed PSF images 
#     using predicted Zernike coefficients and the real PSF images.
    
#     Parameters:
#         error_data (ndarray): Array containing error values between 
#                             reconstructed and real PSF images.
#     """
#     from matplotlib import pyplot as plt 
#     from psfzernet.utils import Optical_aberration_names_short, Symmetrical_orders_indexes
#     plt.figure(figsize=(15,5))
#     ax = plt.gca()
    
#     # Plotting median and mean errors
#     median_error = np.median(error_data, axis=0)
#     plt.plot(median_error, color='blue', label='Median Error')
#     plt.fill_between(range(len(error_data[0])), np.percentile(error_data, 25, axis=0),
#                     np.percentile(error_data, 75, axis=0), alpha=0.3, color='orange', label='Interquartile Range')
#     plt.fill_between(range(len(error_data[0])), np.min(error_data, axis=0), np.max(error_data, axis=0), alpha=0.2, color='yellow', label='Min-Max Range')

#     # Adjusting x-axis ticks and labels
#     major_ticks = np.arange(0, len(error_data[0]), 1)
#     ax.set_xticks(major_ticks)
#     ax.set_xticklabels(Optical_aberration_names_short[1:error_data.shape[1]+1], rotation=60)

#     # Highlighting symmetrical orders
#     for i, line in enumerate(ax.get_xgridlines()):
#         if i+1 in Symmetrical_orders_indexes:
#             line.set_color('red')
#             line.set_linewidth(2)
#             line.set_linestyle('--')
    
#     # Setting y-axis to logarithmic scale and adding labels, title, legend, and grid
#     plt.yscale('log')
#     plt.xlabel('Optical Aberrations')
#     plt.ylabel('Error Value')
#     plt.title('Error Between Reconstructed and Real PSF Images')
#     plt.legend()
#     plt.grid(True)
#     plt.show()

def plot_psf_reconstruction_errors(error_data):
    """
    Plots the statistics of errors between reconstructed PSF images 
    using predicted Zernike coefficients and the real PSF images.
    
    Parameters:
        error_data (ndarray): Array containing error values between 
                              reconstructed and real PSF images.
    """
    from matplotlib import pyplot as plt
    from ..utils import Optical_aberration_names_short, Symmetrical_orders_indexes
    plt.figure(figsize=(18,5))
    ax = plt.gca()
    
    # Plotting median and mean errors
    median_error = np.median(error_data, axis=0)
    plt.plot(median_error, color='blue', label='Median Error')
    plt.fill_between(range(len(error_data[0])), np.percentile(error_data, 25, axis=0),
                     np.percentile(error_data, 75, axis=0), alpha=0.3, color='orange', label='Interquartile Range')
    plt.fill_between(range(len(error_data[0])), np.min(error_data, axis=0), np.max(error_data, axis=0), alpha=0.2, color='yellow', label='Min-Max Range')
    

    # Adjusting x-axis ticks and labels
    major_ticks = np.arange(0, len(error_data[0]), 1)
    ax.set_xticks(major_ticks)
    ax.set_xticklabels(Optical_aberration_names_short[1:error_data.shape[1]+1], rotation=60)
    idx = [Optical_aberration_names_short.index(name)+1 for name in Optical_aberration_names_short[1:error_data.shape[1]+1]]

    # Highlighting symmetrical orders
    for i, line in enumerate(ax.get_xgridlines()):
        if i+1 in Symmetrical_orders_indexes:
            line.set_color('red')
            line.set_linewidth(2)
            line.set_linestyle('--')
    
    # Setting y-axis to logarithmic scale and adding labels, title, legend, and grid
    plt.yscale('log')
    plt.xlabel('Optical aberrations')
    plt.ylabel('Error Value (log scale)')
    # plt.title('Error Between Reconstructed and Real PSF Images')
    plt.legend()
    plt.grid(True)
    ax2 = ax.twiny()
    ax2.set_xticks(major_ticks)
    ax2.set_xticklabels([str(e) if e!=0 else "" for e in idx], rotation=60)
    # ax2.set_xlabel(r"Max Noll index $N_{orders}$") 
    ax2.set_xlabel(r"Max Noll index $j_{max}$") 
    ax.set_xlim(0,19)
    ax2.set_xlim(ax.get_xlim())
    # plt.title('Reconstruction error of PSF for cumulative order consideration')
    plt.title('')
    plt.show()