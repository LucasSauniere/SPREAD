

import os 
import torch 

import h5py
import numpy as np
from pathlib import Path

import numpy as np 

path_zemax_psfs = "/mnt/cppm_fs_dispers/data/zemax_psfs/"
all_zemax_data = lambda : os.listdir(path_zemax_psfs)


import numpy as np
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


def generate_residual_timesteps(psf_reader,res_T):
    num_samples = psf_reader.num_samples_train

    # Sample from a normal distribution (mean=0, std=res_T/3)
    raw = torch.randn(num_samples) * res_T/3
    # plot_hist(raw)

    # Keep only positive values (half-Gaussian)
    half_gaussian = torch.abs(raw)-0.5
    # plot_hist(half_gaussian)

    # Round and clamp to [0, T]
    half_gaussian = half_gaussian.round().long()
    # half_gaussian = torch.clamp(half_gaussian, min=0, max=T)
    
    return half_gaussian

def get_dataframe():

    import pandas as pd
    import re

    # Get all zemax data files
    zemax_files = all_zemax_data()

    # Initialize lists to store extracted information
    filters = []
    wavelengths = []
    filenames = []

    # Extract filter and wavelength information from filenames
    for filename in zemax_files:
        if filename.endswith('.hdf5') and 'PSF_' in filename:
            filenames.append(filename)
            
            # Extract filter (band) - typically the letter after PSF_
            # Format: PSF_Y_W1234nm.hdf5 -> Y
            filter_match = re.search(r'PSF_([A-Z])_', filename)
            if filter_match:
                filters.append(filter_match.group(1))
            else:
                filters.append('Unknown')
            
            # Extract wavelength - typically the number after W and before nm
            # Format: PSF_Y_W1234nm.hdf5 -> 1234
            wavelength_match = re.search(r'W(\d+)nm', filename)
            if wavelength_match:
                wavelength_nm = int(wavelength_match.group(1))
                wavelengths.append(wavelength_nm)
            else:
                wavelengths.append('Unknown')

    # Create DataFrame
    df_zemax = pd.DataFrame({
        'Filename': filenames,
        'Filter/Band': filters,
        'Wavelength (nm)': wavelengths
    })

    # Sort by filter and then by wavelength
    df_zemax = df_zemax.sort_values(['Wavelength (nm)','Filter/Band'])

    # Reset index
    df_zemax = df_zemax.reset_index(drop=True)

    summary = df_zemax.groupby('Filter/Band').agg({
        'Wavelength (nm)': ['count', 'min', 'max', lambda x: list(x)]
    }).round(0)
    summary.columns = ['Count', 'Min λ (nm)', 'Max λ (nm)', 'All λ (nm)']
    # print(summary)


    return df_zemax

def get_zemax_path(wavelength):
    """
    Function to retrieve Zemax PSF data for a given wavelength.
    
    Parameters:
    wavelength (str): The wavelength for which to retrieve the PSF data.
    
    Returns:
    list: A list of Zemax PSF files for the specified wavelength.
    """
    list_files = os.listdir(path_zemax_psfs)
    
    # Filter files based on the specified wavelength
    try:
        zemax_file = [f for f in list_files if str(wavelength) in f][0]
    except IndexError:
        raise FileNotFoundError(f"No Zemax PSF file found for wavelength {wavelength} nm")

    zemax_path = os.path.join(path_zemax_psfs, zemax_file)
    
    return zemax_path


def get_zemax_data(wavelength):

    hdf5_file_path = get_zemax_path(wavelength)

    hdf5_file_path = Path(hdf5_file_path)
    if not hdf5_file_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_file_path}")
    
    data = {}
    
    with h5py.File(hdf5_file_path, 'r') as f:
        # Load PSF data
        data['psfs_binned'] = f['DATA/all_psfs'][:]
        data['psfs_oversampled'] = f['DATA/all_psfs_oversamp'][:]
        
        # Load metadata
        metadata = f['METADATA']
        data['wavelength'] = metadata['wavelength'][()]
        data['n_psfs'] = metadata['n_psfs'][()]
        data['size_psf'] = metadata['size_psf'][()]
        
        # Decode string data from bytes
        psf_positions = metadata['psf_positions'][:]
        data['psf_positions'] = np.array([pos.decode('utf-8') if isinstance(pos, bytes) else pos 
                                        for pos in psf_positions])
        
        # Extract additional info from filename
        data['filename'] = hdf5_file_path.name
        
        # Extract band from filename (PSF_Y_W1234nm.hdf5 -> Y)
        filename_parts = hdf5_file_path.stem.split('_')
        if len(filename_parts) >= 2:
            data['band'] = filename_parts[1]
        else:
            data['band'] = 'UNKNOWN'
    
    return data


def get_zemax_multidata(hdf5_directory, pattern="PSF_*.hdf5"):
    hdf5_directory = Path(hdf5_directory)
    
    if not hdf5_directory.exists():
        raise FileNotFoundError(f"Directory not found: {hdf5_directory}")
    all_data = {}
    
    for hdf5_file in hdf5_directory.glob(pattern):
        try:
            data = get_zemax_data(hdf5_file)
            key = (data['band'], data['wavelength'])
            all_data[key] = data
            print(f"Loaded {hdf5_file.name}: {data['n_psfs']} PSFs, band {data['band']}, λ={data['wavelength']:.3f}μm")
        except Exception as e:
            print(f"Error loading {hdf5_file}: {e}")
    
    return all_data


def print_psf_summary(data):
    """
    Print a summary of loaded PSF data.
    
    Parameters:
    -----------
    data : dict
        Data dictionary returned by load_psf_data
    """
    
    print(f"PSF Data Summary for {data['filename']}:")
    print(f"  Band: {data['band']}")
    print(f"  Wavelength: {data['wavelength']:.3f} μm")
    print(f"  Number of PSFs: {data['n_psfs']}")
    print(f"  Binned PSF size: {data['size_psf']} x {data['size_psf']}")
    print(f"  Oversampled PSF shape: {data['psfs_oversampled'].shape}")
    print(f"  Binned PSF shape: {data['psfs_binned'].shape}")
    print(f"  PSF positions: {data['psf_positions']}")



def correct_binned_psf_amplitude(data, method='flux_conservation', bin_factor=None):
    """
    Correct the amplitude of binned PSFs to match the oversampled PSFs.
    
    The original binning process sums pixels without normalization, which increases 
    the peak amplitude. This function corrects that by normalizing the binned PSFs.
    
    Parameters:
    -----------
    data : dict
        Dictionary containing 'psfs_binned' and 'psfs_oversampled' arrays
    method : str, default='flux_conservation'
        Method for correction:
        - 'flux_conservation': Normalize so total flux matches between binned and oversampled
        - 'peak_normalization': Normalize so peak values match
        - 'bin_factor': Divide by the square of the binning factor
    bin_factor : int, optional
        Binning factor used (e.g., 6 for 6x6 binning). If None, estimated from image sizes
        
    Returns:
    --------
    dict : Dictionary with corrected 'psfs_binned_corrected' array added
    """
    
    psfs_oversampled = data['psfs_oversampled']
    psfs_binned = data['psfs_binned']
    
    # Estimate bin factor if not provided
    if bin_factor is None:
        bin_factor = psfs_oversampled.shape[-1] // psfs_binned.shape[-1]
        print(f"Estimated bin factor: {bin_factor}")
    
    # Initialize corrected array
    psfs_binned_corrected = psfs_binned.copy()
    
    if method == 'flux_conservation':
        # Method 1: Normalize to conserve total flux
        print("Using flux conservation method...")
        
        for i in range(len(psfs_binned)):
            # Calculate total flux in both images
            flux_oversampled = np.sum(psfs_oversampled[i])
            flux_binned = np.sum(psfs_binned[i])
            
            # Normalize binned PSF to match oversampled flux
            if flux_binned > 0:
                correction_factor = flux_oversampled / flux_binned
                psfs_binned_corrected[i] = psfs_binned[i] * correction_factor
    
    elif method == 'peak_normalization':
        # Method 2: Normalize peak values
        print("Using peak normalization method...")
        
        for i in range(len(psfs_binned)):
            peak_oversampled = np.max(psfs_oversampled[i])
            peak_binned = np.max(psfs_binned[i])
            
            if peak_binned > 0:
                correction_factor = peak_oversampled / peak_binned
                psfs_binned_corrected[i] = psfs_binned[i] * correction_factor
    
    elif method == 'bin_factor':
        # Method 3: Divide by bin_factor^2 (theoretical correction)
        print(f"Using bin factor method (dividing by {bin_factor}^2 = {bin_factor**2})...")
        
        psfs_binned_corrected = psfs_binned / (bin_factor ** 2)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Add corrected PSFs to data dictionary
    data_corrected = data.copy()
    data_corrected['psfs_binned_corrected'] = psfs_binned_corrected
    
    # Print comparison statistics
    print("\nComparison statistics:")
    print(f"Original oversampled - Mean flux: {np.mean([np.sum(psf) for psf in psfs_oversampled]):.3f}, Mean peak: {np.mean([np.max(psf) for psf in psfs_oversampled]):.3f}")
    print(f"Original binned      - Mean flux: {np.mean([np.sum(psf) for psf in psfs_binned]):.3f}, Mean peak: {np.mean([np.max(psf) for psf in psfs_binned]):.3f}")
    print(f"Corrected binned     - Mean flux: {np.mean([np.sum(psf) for psf in psfs_binned_corrected]):.3f}, Mean peak: {np.mean([np.max(psf) for psf in psfs_binned_corrected]):.3f}")
    
    return data_corrected