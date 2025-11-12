import h5py 
import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import random_split
import numpy as np
# from psfcraft.utils import get_path_data

# Environment variable pointing where the datasets and models are stored.
# global_path = "/datadec/cppm/sauniere/"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
global_path = os.environ.get('GLOBAL_PATH') if not torch.cuda.is_available() else ""
# global_path = os.environ.get('GLOBAL_PATH') 
# global_path = "/renoir/sauniere/Desktop/Thesis/Modules/psfcraft/data"

get_path_data = lambda optics_name,optics_version : os.path.join(global_path,"PSFCraft",str(optics_name),'v'+str(optics_version))
get_path_model = lambda optics_name,optics_version : os.path.join(global_path,"PSFZerNet",str(optics_name),'v'+str(optics_version))

# def list_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism='', base_path=os.path.join(global_path,"PSFCraft")):
#     """
#     List all the datasets that match the given parameters. If no parameters are given, all datasets are listed.
    
#     Parameters:
#     - optics_name (str): Name of the optics, e.g., 'NewtonianTelescope'
#     - optics_version (str): Version of the dataset, e.g., 'v1_3'
#     - psf_size (str): PSF size parameter, e.g., 'N32'
#     - num_psfs (str): Number of PSFs, e.g., 'P1e5'
#     - N_orders (str): N Orders, e.g., 'J28'
#     - chromatism (str): Chromatism, e.g., 'ChM_W1000nm'
#     - base_path (str): The base path where the datasets are stored.
    
#     Returns:
#     - List of datasets that match the criteria.
#     """
    
#     # Store input parameters with their corresponding prefix
#     parameters = {
#         'optics_name': optics_name,
#         'optics_version': f'_v{optics_version}',
#         'psf_size': f'_N{psf_size}',
#         'num_psfs': f'_P{num_psfs}',
#         'N_orders': f'_J{N_orders}',
#         'chromatism': f'_ChM_W{chromatism}',
#     }
    
#     # Helper function to check if a file matches the criteria
#     def is_match(filename):
#         for key, value in parameters.items():
#             if value and value not in filename:
#                 return False
#         return True

#     # Collect all matching filenames
#     matching_files = []
#     for root, _, files in os.walk(base_path):
#         for file in files:
#             if file.endswith('.hdf5') and is_match(file):
#                 matching_files.append(os.path.join(root, file))

#     # Provide user feedback if no files are found
#     if not matching_files:
#         print('No matching datasets found with the given parameters.')
#         return []
    
#     return matching_files

import os ; import re ; from collections import defaultdict

# def display_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism='', base_path=os.path.join(global_path, "PSFCraft")):
#     """
#     Display the datasets in a nicely formatted way.
    
#     Parameters:
#     - optics_name (str): Name of the optics, e.g., 'NewtonianTelescope'
#     - optics_version (str): Version of the dataset, e.g., 'v1_3'
#     - psf_size (str): PSF size parameter, e.g., 'N32'
#     - num_psfs (str): Number of PSFs, e.g., 'P1e5'
#     - N_orders (str): N Orders, e.g., 'J28'
#     - chromatism (str): Chromatism, e.g., 'ChM_W1000nm'
#     - base_path (str): The base path where the datasets are stored.
    
#     Returns:
#     - None
#     """
    
#     datasets = list_datasets(optics_name, optics_version, psf_size, num_psfs, N_orders, chromatism, base_path)
    
#     if not datasets:
#         print('No datasets available.')
#         return
#     try : 
#         from art import tprint 
#         tprint("Available datasets")
#     except :
#         print("Available datasets")
#     print(f"{'Optics Name':<20} | {'Version':<8} | {'PSF Size':<8} | {'Num PSFs':<8} | {'N Orders':<8} | {'Chromatism':<15}")
#     print('-' * 100)
    
#     pattern = re.compile(r'(?P<optics_name>.+?)_v(?P<version>.+?)_N(?P<psf_size>.+?)_P(?P<num_psfs>.+?)_J(?P<N_orders>.+?)_ChM_W(?P<chromatism>.+?)\.hdf5')
    
#     grouped_datasets = defaultdict(list)
    
#     for dataset in datasets:
#         filename = os.path.basename(dataset)
#         match = pattern.match(filename)
#         if match:
#             key = (match.group('optics_name'), match.group('version'), match.group('psf_size'), match.group('num_psfs'), match.group('N_orders'))
#             wavelength = match.group('chromatism').replace('nm', '')
#             grouped_datasets[key].append(int(wavelength))
    
#     sorted_keys = sorted(grouped_datasets.keys())
    
#     for key in sorted_keys:
#         optics_name, version, psf_size, num_psfs, N_orders = key
#         wavelengths = sorted(grouped_datasets[key])
#         wavelengths_str = ', '.join(map(str, wavelengths))
#         print(f"{optics_name:<20} | {version:<8} | {psf_size:<8} | {num_psfs:<8} | {N_orders:<8} | {wavelengths_str:<15}")
#     print('-' * 100)

def list_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism='', filter_param='', base_path=os.path.join(global_path,"PSFCraft")):
    """
    List all the datasets that match the given parameters. If no parameters are given, all datasets are listed.
    
    Parameters:
    - optics_name (str): Name of the optics, e.g., 'NewtonianTelescope'
    - optics_version (str): Version of the dataset, e.g., 'v1_3'
    - psf_size (str): PSF size parameter, e.g., 'N32'
    - num_psfs (str): Number of PSFs, e.g., 'P1e5'
    - N_orders (str): N Orders, e.g., 'J28'
    - chromatism (str): Type of chromatism: 'poly'/'P' for polychromatic, 'mono'/'M' for monochromatic
    - filter_param (str): Filter parameter for polychromatic, e.g., 'PhotY'
    - base_path (str): The base path where the datasets are stored.
    
    Returns:
    - List of datasets that match the criteria.
    """
    
    # Store input parameters with their corresponding prefix
    parameters = {
        'optics_name': optics_name,
        'optics_version': f'_v{optics_version}' if optics_version else '',
        'psf_size': f'_N{psf_size}' if psf_size else '',
        'num_psfs': f'_P{num_psfs}' if num_psfs else '',
        'N_orders': f'_J{N_orders}' if N_orders else '',
    }
    
    # Handle chromatism type filtering
    def matches_chromatism_type(filename, chromatism_filter):
        if not chromatism_filter:
            return True  # No filter, match all
        
        # Normalize input to handle both short and long forms
        chromatism_lower = chromatism_filter.lower()
        if chromatism_lower in ['poly', 'polychromatic', 'p']:
            return '_ChP_' in filename
        elif chromatism_lower in ['mono', 'monochromatic', 'm']:
            return '_ChM_' in filename
        else:
            # Fallback: treat as literal string match for backwards compatibility
            return chromatism_filter in filename
    
    # Handle filter parameter (for polychromatic files)
    def matches_filter(filename, filter_filter):
        if not filter_filter:
            return True  # No filter, match all
        return filter_filter in filename
    
    # Helper function to check if a file matches the criteria
    def is_match(filename):
        # Check standard parameters
        for key, value in parameters.items():
            if value and value not in filename:
                return False
        
        # Check chromatism type
        if not matches_chromatism_type(filename, chromatism):
            return False
            
        # Check filter parameter
        if not matches_filter(filename, filter_param):
            return False
            
        return True

    # Collect all matching filenames
    matching_files = []
    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith('.hdf5') and is_match(file):
                matching_files.append(os.path.join(root, file))

    # Provide user feedback if no files are found
    if not matching_files:
        print('No matching datasets found with the given parameters.')
        return []
    
    return matching_files


def display_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism='', filter_param='', base_path=os.path.join(global_path, "PSFCraft")):
    """
    Display the datasets in a nicely formatted way.
    
    Parameters:
    - optics_name (str): Name of the optics, e.g., 'NewtonianTelescope'
    - optics_version (str): Version of the dataset, e.g., 'v1_3'
    - psf_size (str): PSF size parameter, e.g., 'N32'
    - num_psfs (str): Number of PSFs, e.g., 'P1e5'
    - N_orders (str): N Orders, e.g., 'J28'
    - chromatism (str): Type of chromatism: 'poly'/'P' for polychromatic, 'mono'/'M' for monochromatic
    - filter_param (str): Filter parameter, e.g., 'Phot5' or '5'
    - base_path (str): The base path where the datasets are stored.
    
    Returns:
    - None
    """
    
    datasets = list_datasets(optics_name, optics_version, psf_size, num_psfs, N_orders, chromatism, filter_param, base_path)
    
    if not datasets:
        print('No datasets available.')
        return
        
    try: 
        from art import tprint 
        tprint("Available datasets")
    except:
        print("Available datasets")
    
    print(f"{'Optics Name':<18} | {'Version':<8} | {'PSF Size':<8} | {'Num PSFs':<8} | {'N Orders':<8} | {'Type':<4} | {'Filter':<6} | {'Sampling':<8} | {'Temperatures':<20} | {'Wavelengths':<15}")
    print('-' * 140)
    
    # Updated patterns to handle both ChM and ChP
    mono_pattern = re.compile(r'(?P<optics_name>.+?)_v(?P<version>.+?)_N(?P<psf_size>.+?)_P(?P<num_psfs>.+?)_J(?P<N_orders>.+?)_ChM_W(?P<wavelength>.+?)nm\.hdf5')
    poly_pattern = re.compile(r'(?P<optics_name>.+?)_v(?P<version>.+?)_N(?P<psf_size>.+?)_P(?P<num_psfs>.+?)_J(?P<N_orders>.+?)_ChP_Phot(?P<filter>.+?)_Dw(?P<sampling>.+?)_BB(?P<temperature>.+?)K\.hdf5')
    
    all_rows = []
    
    for dataset in datasets:
        filename = os.path.basename(dataset)
        
        # Try monochromatic pattern first
        mono_match = mono_pattern.match(filename)
        if mono_match:
            row = {
                'optics_name': mono_match.group('optics_name'),
                'version': mono_match.group('version'),
                'psf_size': mono_match.group('psf_size'),
                'num_psfs': mono_match.group('num_psfs'),
                'N_orders': mono_match.group('N_orders'),
                'type': 'M',
                'filter': 'N/A',
                'sampling': 'N/A',
                'temperature': 'N/A',
                'wavelength': mono_match.group('wavelength')
            }
            all_rows.append(row)
            continue
            
        # Try polychromatic pattern
        poly_match = poly_pattern.match(filename)
        if poly_match:
            row = {
                'optics_name': poly_match.group('optics_name'),
                'version': poly_match.group('version'),
                'psf_size': poly_match.group('psf_size'),
                'num_psfs': poly_match.group('num_psfs'),
                'N_orders': poly_match.group('N_orders'),
                'type': 'P',
                'filter': poly_match.group('filter'),
                'sampling': poly_match.group('sampling'),
                'temperature': poly_match.group('temperature'),
                'wavelength': 'N/A'
            }
            all_rows.append(row)
    
    # Group monochromatic datasets by all parameters except wavelength
    mono_groups = defaultdict(list)
    # Group polychromatic datasets by all parameters except temperature
    poly_groups = defaultdict(list)
    
    for row in all_rows:
        if row['type'] == 'M':
            key = (row['optics_name'], row['version'], row['psf_size'], 
                   row['num_psfs'], row['N_orders'], row['type'])
            mono_groups[key].append(row['wavelength'])
        else:
            key = (row['optics_name'], row['version'], row['psf_size'], 
                   row['num_psfs'], row['N_orders'], row['type'], 
                   row['filter'], row['sampling'])
            poly_groups[key].append(row['temperature'])
    
    # Sort and display monochromatic datasets (grouped by wavelengths)
    for key in sorted(mono_groups.keys()):
        optics_name, version, psf_size, num_psfs, N_orders, type_val = key
        wavelengths = sorted(mono_groups[key], key=lambda x: int(x))
        wavelengths_str = ', '.join(f"{w}nm" for w in wavelengths)
        print(f"{optics_name:<18} | {version:<8} | {psf_size:<8} | {num_psfs:<8} | {N_orders:<8} | {type_val:<4} | {'N/A':<6} | {'N/A':<8} | {'N/A':<20} | {wavelengths_str:<15}")
    
    # Sort and display polychromatic datasets (grouped by temperatures)
    for key in sorted(poly_groups.keys()):
        optics_name, version, psf_size, num_psfs, N_orders, type_val, filter_val, sampling = key
        temperatures = sorted(poly_groups[key], key=lambda x: int(x))
        temperatures_str = ', '.join(f"{t}K" for t in temperatures)
        print(f"{optics_name:<18} | {version:<8} | {psf_size:<8} | {num_psfs:<8} | {N_orders:<8} | {type_val:<4} | {filter_val:<6} | {sampling:<8} | {temperatures_str:<20} | {'N/A':<15}")
    
    print('-' * 140)


# Corresponding to the number of branches holding the secondary, the lists associated state whether or not we need the absolute value 
# of the weights for convergence. Each boolean corresponds to a radial order.
dict_absolutions = {0 : [False,True,False,True,False,True],#
                    1 : [False,False,False,True,False,True],#
                    2 : [False,True,False,True,False,True],#
                    3 : [False,False,False,False,False,True],#
                    4 : [False,True,False,True,False,True],#
                    5 : [False,False,False,False,False,True],
                    6 : [False,True,False,True,False,True],
                    7 : [False,False,False,False,False,True],
                    }

def absolution_coefs(coefs, optics_version="1_0", full_absolution_even=False,mask=None):
    """
    Convert the coefficients to absolute values based on the given optics version.

    Args:
        coefs (numpy.ndarray or torch.Tensor): The coefficients to be converted.
        optics_version (str, optional): The optics version. Defaults to "1_0".
        full_absolution_even (bool, optional): Whether to use the full absolution coefficients for even indices. 
            Defaults to True.
        Full absolution means that all the even radial orders coefficients are converted to absolute values.
        Thus we take the case of the optics_version 1_0 as the reference for the full absolution.

    Returns:
        numpy.ndarray or torch.Tensor: The coefficients with absolute values.

    Raises:
        TypeError: If the input is not a NumPy array or a PyTorch tensor.
    """
    try : 
        num_supports = int(optics_version.split('_')[1])
    except :
        num_supports = 3 # If doesn't contain '_' assume 3 supports (version 1_3, 2_3, etc)
    dict_version = dict_absolutions[num_supports] if not full_absolution_even else dict_absolutions[0]
    # Mask is a conversion to get True for each coefficient that needs to be converted to absolute value.
    if mask == None:
        mask = [boo for i, boo in enumerate(dict_version) for j in range(i+2)][:(coefs.shape[-1])]
    # print(coefs)
    # print(coefs.shape)
    # print(coefs[0],coefs[1],)
    # print(mask)
    # Let's perform the conversion
    if isinstance(coefs, np.ndarray):
        coefs = np.where(mask, np.abs(coefs), coefs)
    elif isinstance(coefs, torch.Tensor):
        coefs = torch.where(torch.tensor(mask), torch.abs(coefs), coefs)
    else:
        raise TypeError("Input must be a NumPy array or a PyTorch tensor")
    return coefs


# def filemaker(optics_name="NewtonianTelescope", optics_version="1_3", 
#               psf_size="32", num_psfs="1e5", N_orders="21", 
#               chromatism="M", wavelength="1000"):
#     """
#     Create the filename based on the given parameters.

#     Args:
#         optics_name (str, optional): Name of the optics. Defaults to "NewtonianTelescope".
#         optics_version (str, optional): Version of the dataset. Defaults to "1_3".
#         psf_size (str, optional): PSF size parameter. Defaults to "32".
#         num_psfs (str, optional): Number of PSFs. Defaults to "1e5".
#         N_orders (str, optional): N Orders. Defaults to "21".
#         chromatism (str, optional): Chromatism. Defaults to "M".
#         wavelength (str, optional): Wavelength. Defaults to "1000".

#     Returns:
#         tuple: A tuple containing the dictionary of parameters and the filename.

#     Example:
#     >>> filemaker(optics_name="NewtonianTelescope", optics_version="1_3", psf_size="32", num_psfs="1e5", N_orders="21", chromatism="M", wavelength="1000")
#     ({'optics_name': 'NewtonianTelescope', 'optics_version': '1_3', 'psf_size': '32', 'num_psfs': '1e5', 'N_orders': '21', 'chromatism': 'M', 'wavelength': '1000'}, 'NewtonianTelescope_v1_3_N32_P1e5_J21_ChM_W1000nm.hdf5')    
#     """
#     dict_params = {
#         "optics_name": optics_name,
#         "optics_version": optics_version,
#         "psf_size": psf_size,
#         "num_psfs": num_psfs,
#         "N_orders": N_orders,
#         "chromatism": chromatism,
#         "wavelength": wavelength
#     }
#     filename = f"{dict_params['optics_name']}_"+\
#                f"v{dict_params['optics_version']}_"+\
#                f"N{dict_params['psf_size']}_"+\
#                f"P{dict_params['num_psfs']}_"+\
#                f"J{dict_params['N_orders']}_"+\
#                f"Ch{dict_params['chromatism']}_"+\
#                f"W{dict_params['wavelength']}nm.hdf5"
#     return dict_params,filename


def filemaker(optics_name="NewtonianTelescope", optics_version="1_3", 
              psf_size="32", num_psfs="1e5", N_orders="21", 
              chromatism="M", wavelength="1000", filter_param="Y", 
              sampling="", temperature=""):
    """
    Create the filename based on the given parameters.

    Args:
        optics_name (str, optional): Name of the optics. Defaults to "NewtonianTelescope".
        optics_version (str, optional): Version of the dataset. Defaults to "1_3".
        psf_size (str, optional): PSF size parameter. Defaults to "32".
        num_psfs (str, optional): Number of PSFs. Defaults to "1e5".
        N_orders (str, optional): N Orders. Defaults to "21".
        chromatism (str, optional): Chromatism type: 'M'/'mono' for monochromatic, 'P'/'poly' for polychromatic. Defaults to "M".
        wavelength (str, optional): Wavelength for monochromatic files. Defaults to "1000".
        filter_param (str, optional): Filter parameter for polychromatic files (e.g., "5"). Defaults to "".
        sampling (str, optional): Sampling parameter for polychromatic files (e.g., "5"). Defaults to "".
        temperature (str, optional): Temperature for polychromatic files (e.g., "10000"). Defaults to "".

    Returns:
        tuple: A tuple containing the dictionary of parameters and the filename.

    Examples:
        Monochromatic:
        >>> filemaker(optics_name="NewtonianTelescope", optics_version="1_3", psf_size="32", num_psfs="1e5", N_orders="21", chromatism="M", wavelength="1000")
        ({'optics_name': 'NewtonianTelescope', 'optics_version': '1_3', 'psf_size': '32', 'num_psfs': '1e5', 'N_orders': '21', 'chromatism': 'M', 'wavelength': '1000', 'filter_param': '', 'sampling': '', 'temperature': ''}, 'NewtonianTelescope_v1_3_N32_P1e5_J21_ChM_W1000nm.hdf5')
        
        Polychromatic:
        >>> filemaker(optics_name="NewtonianTelescope", optics_version="1_3", psf_size="32", num_psfs="1e5", N_orders="21", chromatism="P", filter_param="5", sampling="5", temperature="10000")
        ({'optics_name': 'NewtonianTelescope', 'optics_version': '1_3', 'psf_size': '32', 'num_psfs': '1e5', 'N_orders': '21', 'chromatism': 'P', 'wavelength': '', 'filter_param': '5', 'sampling': '5', 'temperature': '10000'}, 'NewtonianTelescope_v1_3_N32_P1e5_J21_ChP_Phot5_Dw5_BB10000K.hdf5')
    """
    
    # Normalize chromatism input
    chromatism_normalized = chromatism.upper()
    if chromatism.lower() in ['mono', 'monochromatic']:
        chromatism_normalized = 'M'
    elif chromatism.lower() in ['poly', 'polychromatic']:
        chromatism_normalized = 'P'
    
    dict_params = {
        "optics_name": optics_name,
        "optics_version": optics_version,
        "psf_size": psf_size,
        "num_psfs": num_psfs,
        "N_orders": N_orders,
        "chromatism": chromatism_normalized,
        "wavelength": wavelength,
        "filter_param": filter_param,
        "sampling": sampling,
        "temperature": temperature
    }
    
    # Build base filename
    base_filename = f"{dict_params['optics_name']}_" + \
                   f"v{dict_params['optics_version']}_" + \
                   f"N{dict_params['psf_size']}_" + \
                   f"P{dict_params['num_psfs']}_" + \
                   f"J{dict_params['N_orders']}_"
    
    # Add chromatism-specific parts
    if chromatism_normalized == 'M':
        # Monochromatic: ChM_W{wavelength}nm
        filename = base_filename + f"ChM_W{dict_params['wavelength']}nm.hdf5"
    elif chromatism_normalized == 'P':
        # Polychromatic: ChP_Phot{filter}_Dw{sampling}_BB{temperature}K
        filename = base_filename + f"ChP_Phot{dict_params['filter_param']}_Dw{dict_params['sampling']}_BB{dict_params['temperature']}K.hdf5"
    else:
        # Fallback for backwards compatibility
        filename = base_filename + f"Ch{dict_params['chromatism']}_W{dict_params['wavelength']}nm.hdf5"
    
    return dict_params, filename



class PSF_Reader:
    """
    Class to read the PSF datasets and prepare them for training and testing.
    """
    def __init__(self, optics_name="NewtonianTelescope", optics_version="1_3",
                 psf_size=32, num_psfs="1e5", N_orders="21", 

                 chromatism="mono", 
                 wavelength="1000",
                 filter_param=None, sampling=None, temperature=None,

                 oversampled=False, scale=1,
                 use_absolution=False,full_absolution_even = False, mask_absolution=None,
                 ):
        self.optics_name = optics_name
        self.optics_version = optics_version
        self.psf_size = psf_size
        self.num_psfs = num_psfs
        self.N_orders = N_orders

        self.chromatism = chromatism
        self.wavelength = wavelength
        self.filter_param = filter_param
        self.sampling = sampling
        self.temperature = temperature

        self.oversampled = oversampled
        self.scale = scale
        self.min_J = 1
        self.use_absolution = use_absolution
        self.full_absolution_even = full_absolution_even # S
        self.mask_absolution = mask_absolution 

        dict_params,filename_psfs = filemaker(optics_name=optics_name, optics_version=optics_version,
                                  psf_size=psf_size, num_psfs=num_psfs, N_orders=N_orders,
                                  chromatism=chromatism, wavelength=wavelength,
                                  filter_param=filter_param, sampling=sampling, temperature=temperature)
        self.dict_params = dict_params
        self.optics_name = dict_params['optics_name']
        self.optics_version = dict_params['optics_version']
        self.filename_psfs = filename_psfs
        print(f"Reading PSFs from file: {filename_psfs}")

        self.filepath = os.path.join(get_path_data(self.optics_name, self.optics_version), filename_psfs)
        if not os.path.isfile(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")

        self.load_metadata()
        self.N_orders = self.max_J - self.min_J

        self.optics_name = dict_params['optics_name']
        self.optics_version = dict_params['optics_version']

    def load_metadata(self):
        """
        Load the metadata from the HDF5 file and store it as attributes.
        """
        with h5py.File(self.filepath, 'r') as file:
            metadata_group = file['METADATA']
            for key in metadata_group.keys():
                raw_value = metadata_group[key][()]
                setattr(self, key, raw_value if not isinstance(raw_value, bytes) else raw_value.decode('utf-8'))
            if self.chromatism == 'poly':
                self.sampling_wl = metadata_group['sampling_wl'][()]
            else:
                self.source = round(metadata_group['wavelength'][()],9) # # Round the wavelength to 9 decimal places (nm)

    def get_psfs_weights(self):
        """
        Retrieve the PSFs and weights from the HDF5 file.
        """
        print('Retrieving the PSFs and weights.')
        with h5py.File(self.filepath, 'r') as file:
            step = int(1 / self.scale)  # To extract a portion of the dataset respecting the scale
            if self.oversampled:
                psfs_dataset = file['DATA']['all_psfs_oversamp'][()]
            else:
                psfs_dataset = file['DATA']['all_psfs'][()]
            weights_dataset = file['DATA']['all_weights'][()]

            psfs = psfs_dataset[::step]
            weights = weights_dataset[::step]
        return psfs, weights

    def normalize_psfs(self, psfs):
        self.dict_min_max_mean_std['X'] = {'min':psfs.min(),'max':psfs.max(),'mean':psfs.mean(),'std':psfs.std()}
        return (psfs - psfs.min()) / (psfs.max() - psfs.min())

    def normalize_coefficients(self, coefficients):
        self.dict_min_max_mean_std['Y'] = {'min':coefficients.min(),'max':coefficients.max(),'mean':coefficients.mean(),'std':coefficients.std()}
        return coefficients / coefficients.max()

    def add_noise(self, psfs, noise_level=0.1):
        """
        Adds Gaussian noise to the PSFs.
        """
        noise = np.random.normal(0, noise_level, psfs.shape)
        noisy_psfs = psfs + noise
        return np.clip(noisy_psfs, 0, 1)

    def preprocess(self, noise_level=None):
        """
        Takes as input the PSFs and weights and returns the normalized datasets.
        If noise_level is provided, noise is added to the PSFs.
        """
        clean_psfs_dataset, weights_dataset = self.get_psfs_weights()

        # Ensure PSFs are 32x32 and shaped (N, 1, 32, 32)
        clean_psf_size = self.psf_size if not self.oversampled else self.PSF_wo_aberration[:, :].shape[0]
        clean_psfs_dataset = clean_psfs_dataset.reshape((-1, 1, clean_psf_size, clean_psf_size))
        weights_dataset = weights_dataset[:, 1:]  # Remove the 0 value for all piston from weights

        # Normalize PSFs and weights
        self.dict_min_max_mean_std = {} # Save such values for later.
        clean_psfs_dataset = self.normalize_psfs(clean_psfs_dataset)
        weights_dataset = self.normalize_coefficients(weights_dataset)

        print("Data retrieved and normalized.")

        # Here the weights are optionnally absoluted if needed : 
        if self.use_absolution:
            # print("Weights shape before absolution :",weights_dataset.shape)
            weights_dataset = absolution_coefs(weights_dataset,optics_version=self.optics_version,full_absolution_even = self.full_absolution_even,mask=self.mask_absolution)

        # Add noise to the dataset if noise_level is specified
        if noise_level is not None:
            noisy_psfs_dataset = self.add_noise(clean_psfs_dataset, noise_level)
            return clean_psfs_dataset, noisy_psfs_dataset, weights_dataset

        return clean_psfs_dataset, None, weights_dataset  # Return None for noisy if no noise is added

    def get_dataset(self, noise_level=None):
        """
        Prepares and returns the training and test datasets.
        If noise_level is provided, adds noise to the entire dataset before splitting.
        Returns clean PSFs, noisy PSFs (if noise_level is provided), along with the weights.
        """
        clean_psfs_dataset, noisy_psfs_dataset, weights_dataset = self.preprocess(noise_level=noise_level)

        # Convert to PyTorch tensors
        clean_psfs_tensor = torch.tensor(clean_psfs_dataset, dtype=torch.float32)
        weights_tensor = torch.tensor(weights_dataset, dtype=torch.float32)

        if noise_level is not None:
                noisy_psfs_tensor = torch.tensor(noisy_psfs_dataset, dtype=torch.float32)
                return TensorDataset(clean_psfs_tensor, noisy_psfs_tensor, weights_tensor)

        return TensorDataset(clean_psfs_tensor, weights_tensor)

    def get_dataloaders(self, batch_size=32, proportions=[0.8, 0.2, 0], noise_level=None, shuffle=True, generator=None):
        """
        Returns DataLoader objects for training, testing, and optionally validation datasets.

        Parameters:
        - batch_size: The size of batches to be used by the DataLoader.
        - proportions: List of proportions for [train, test, validation]. If the third value is 0 or the list has 2 values,
                    only train and test DataLoaders will be returned.
        - noise_level: Adds noise to the PSF images if provided.
        - shuffle: Whether to shuffle the training data in the DataLoader.
        - generator: PyTorch Generator for reproducible random splits. If None, uses default random state.

        Returns:
        - train_loader: DataLoader for the training set.
        - test_loader: DataLoader for the test set.
        - If validation proportion > 0, also returns:
        - val_loader: DataLoader for the validation set.
        """
        # Ensure proportions sum to 1
        if sum(proportions) > 1.0:
            raise ValueError("Proportions must sum to 1 or less.")
        
        # Get the full dataset
        full_dataset = self.get_dataset(noise_level=noise_level)

        dataset_size = len(full_dataset)

        # Calculate sizes for each split
        train_size = int(proportions[0] * dataset_size)
        test_size = int(proportions[1] * dataset_size)
        val_size = int(proportions[2] * dataset_size) if len(proportions) == 3 else 0
        self.num_samples_train = train_size

        # Adjust sizes to ensure the splits add up to the dataset size
        remaining_size = dataset_size - (train_size + test_size + val_size)
        if remaining_size > 0:
            train_size += remaining_size  # Add any leftover samples to the training set

        print(f"Train size: {train_size}, Test size: {test_size}, Validation size: {val_size}")

        # Random split into datasets
        if val_size > 0:  # If validation dataset is needed
            train_dataset, test_dataset, val_dataset = random_split(
                full_dataset, [train_size, test_size, val_size], generator=generator
            )
            # Create DataLoaders
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            return train_loader, test_loader, val_loader
        else:  # Only train and test datasets
            train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size], generator=generator)
            # Create DataLoaders
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            return train_loader, test_loader

    
    def get_model_path(self,modelname = 'ZerNet'):
        use_absolution = self.use_absolution ; full_absolution_even = self.full_absolution_even

        attribute_sym = "FullSym" if full_absolution_even else ("PartSym" if use_absolution else "NoSym")
        if full_absolution_even and not use_absolution:
            raise ValueError("full_absolute_even cannot be True with use_absolution False.")
        if 'ZerNet' in modelname :
            modelname += '_' + attribute_sym
            
        # Change the model name to include the resolution of the PSF.
        modelname += f"_Res{self.psf_size}" if not self.oversampled else f"_Res{self.PSF_wo_aberration.shape[0]}"

        # Move from data location to saved models
        final_model_save = self.filepath.replace('PSFCraft','PSFZerNet')
        final_model_save = final_model_save.replace('hdf5','pth')
        # Add the model name at the very beginning of the saved model 
        final_model_save = final_model_save.replace('NewtonianTelescope_',modelname+'_NewtonianTelescope_')
        return final_model_save


    def get_predictions_path(self):
        # return self.filepath.replace("datasets", "reconstructions")
        # return self.filepath.replace("PSFCraft", "reconstructions")
        splitted = self.filepath.split("/")
        beg_path,filename = splitted[:4], splitted[-1]
        rec_path = '/'.join(beg_path+['spread','estimations']+[filename])

        use_absolution = self.use_absolution ; full_absolution_even = self.full_absolution_even
        attribute_sym = "FullSym" if full_absolution_even else ("PartSym" if use_absolution else "NoSym")
        rec_path = rec_path.replace(self.optics_name,attribute_sym+'_'+self.optics_name)
        return rec_path