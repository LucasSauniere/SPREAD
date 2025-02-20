
#   ____             _ _                                
#  |_  /___ _ _ _ _ (_) |_____   _ _  __ _ _ __  ___ ___
#   / // -_) '_| ' \| | / / -_) | ' \/ _` | '  \/ -_|_-<
#  /___\___|_| |_||_|_|_\_\___| |_||_\__,_|_|_|_\___/__/
                                                      



names = ['Piston','Tilt-X','Tilt-Y',
'Defocus','Astigmatism X','Astigmatism Y',
'Coma X','Coma Y','Trefoil X','Trefoil Y',
'Primary Spherical','Secondary Astigmatism X','Secondary Astigmatism Y','Tetrafoil X','Tetrafoil Y',
'Secondary Coma X','Secondary Coma Y',
'Secondary Trefoil X','Secondary Trefoil Y','Pentafoil X','Pentafoil Y',
'Secondary Spherical','Tertiary Coma X','Tertiary Coma Y','Tertiary Astigmatism X','Tertiary Astigmatism Y',
'Hexafoil X','Hexafoil Y','Quaternary Coma X','Quaternary Coma Y',
'Quaternary Astigmatism X','Quaternary Astigmatism Y','Tertiary Trefoil X','Tertiary Trefoil Y','Heptafoil X','Heptafoil Y']

# with open('../data/names_polynomials.txt') as f:
#     names = f.readlines()
Optical_aberration_names = [x.strip() for x in names]
Optical_aberration_names
Aberrations_abbreviations = [('Vertical','V.'),('Horizontal','H.'),('Oblique','Ob.'),
                         ('Primary','1st'),('Secondary','2nd'),('Tertiary','3rd'),('Quaternary','4th'),
                         ('Astigmatism','Astig.'),('Coma','Coma'),
                         ('Trefoil','Trefoil'),
                        #  ('Spherical','Sph.'),
                         ('Quadrafoil','Quadrafoil')]

Optical_aberration_names_short = []
for name in Optical_aberration_names:
    for old,new in Aberrations_abbreviations:
        name = name.replace(old,new)
    Optical_aberration_names_short.append(name)

Symmetrical_orders_indexes = [4, 5, 6, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, \
                        80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120]
Symmetrical_orders_indexes = [i-1 for i in Symmetrical_orders_indexes] 

#   ___                                 _       _       
#  |_ _|_ __  __ _ __ _ ___   _ __  ___| |_ _ _(_)__ ___
#   | || '  \/ _` / _` / -_) | '  \/ -_)  _| '_| / _(_-<
#  |___|_|_|_\__,_\__, \___| |_|_|_\___|\__|_| |_\__/__/
#                 |___/                                 


import torch
import numpy as np
from scipy.ndimage import center_of_mass
from scipy.interpolate import InterpolatedUnivariateSpline
import matplotlib.pyplot as plt
from torchmetrics.functional import structural_similarity_index_measure as ssim
from tqdm import tqdm  # Import tqdm for progress bars

def compute_centroid(psf):
    if psf.ndim == 3 and psf.shape[0] == 1:
        psf = psf[0]  # Select the first channel if it has one channel
    y, x = np.indices(psf.shape)
    total_intensity = psf.sum()
    centroid_x = (x * psf).sum() / total_intensity
    centroid_y = (y * psf).sum() / total_intensity
    return np.array([centroid_x, centroid_y])

def compute_centroid_shift(true_psf, predicted_psf):
    true_centroid = compute_centroid(true_psf)
    predicted_centroid = compute_centroid(predicted_psf)
    return np.linalg.norm(true_centroid - predicted_centroid)

def compute_strehl_ratio(true_psf, predicted_psf):
    true_peak = true_psf.max()
    predicted_peak = predicted_psf.max()
    return predicted_peak / true_peak

def compute_psnr(true_psf, predicted_psf):
    mse = torch.mean((true_psf - predicted_psf) ** 2)
    if mse == 0:  # MSE is zero means no noise is present in the signal.
        return float('inf')
    max_pixel = 1.0  # Assuming the pixel values are normalized to [0, 1]
    psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return psnr.item()

def compute_encircled_energy(psf, radius):
    if psf.ndim == 3 and psf.shape[0] == 1:
        psf = psf[0]  # Select the first channel if it has one channel
    y, x = np.indices(psf.shape)
    center = center_of_mass(psf)
    distance = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2)
    within_radius = distance <= radius
    return psf[within_radius].sum() / psf.sum()

def compute_intensity_profile(psf, center=None):
    if psf.ndim == 3 and psf.shape[0] == 1:
        psf = psf[0]  # Select the first channel if it has one channel
    y, x = np.indices(psf.shape)
    if center is None:
        center = center_of_mass(psf)
    radius = np.sqrt((x - center[1]) ** 2 + (y - center[0]) ** 2)
    radius = radius.astype(np.int32)  # Change np.int to np.int32
    radial_sum = np.bincount(radius.ravel(), weights=psf.ravel())
    radial_count = np.bincount(radius.ravel())
    return radial_sum / (radial_count + 1e-8)

def compute_fwhm(psf, center=None):
    profile = compute_intensity_profile(psf, center=center)
    r = np.arange(len(profile))
    half_max = profile.max() / 2.0
    spline = InterpolatedUnivariateSpline(r, profile - half_max)
    roots = spline.roots()
    if len(roots) >= 2:
        return roots[-1] - roots[0]
    return np.nan

def compute_ssim(true_psf, predicted_psf):
    """
    Compute SSIM using PyTorch's torchmetrics implementation.
    """
    # Unsqueeze the tensors to add a channel dimension (C=1)
    true_psf = true_psf.unsqueeze(0).unsqueeze(0) if true_psf.ndimension() == 2 else true_psf
    predicted_psf = predicted_psf.unsqueeze(0).unsqueeze(0) if predicted_psf.ndimension() == 2 else predicted_psf

    # Ensure tensors are 4D (BxCxHxW)
    if true_psf.ndimension() == 3:
        true_psf = true_psf.unsqueeze(1)
    if predicted_psf.ndimension() == 3:
        predicted_psf = predicted_psf.unsqueeze(1)

    # Now compute SSIM
    return ssim(predicted_psf, true_psf, data_range=true_psf.max() - true_psf.min()).item()



# Helper function: compute per-sample error over all dimensions except the first.
def compute_persample_error(true_arr, den_arr, mode):
    axes = tuple(range(1, true_arr.ndim))
    if mode == "rmse":
        error = np.sqrt(np.mean((true_arr - den_arr)**2, axis=axes))
    elif mode == "mae":
        error = np.mean(np.abs(true_arr - den_arr), axis=axes)
    elif mode == "mse":
        error = np.mean((true_arr - den_arr)**2, axis=axes)
    else:
        raise ValueError("Invalid error_mode. Choose 'rmse', 'mae' or 'mse'.")
    return error


# Helper function: convert input to a NumPy array if it is a torch.Tensor.
def to_numpy(arr):
    if isinstance(arr, torch.Tensor):
        return arr.cpu().numpy()
    return np.array(arr)