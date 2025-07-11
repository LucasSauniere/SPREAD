
from matplotlib import pyplot as plt
import numpy as np

def diff_plot_psf(psf1,psf2,titles=['PSF 1','PSF 2'],return_ax = False):
    fig,axes = plt.subplots(1,3,figsize=(15,5))
    data = [psf1,psf2,psf1-psf2]
    maximum = np.max([np.max(np.abs(d)) for d in data])
    for i,ax,d in zip(range(3),axes,data):
        title = titles[i] if i!=2 else 'Difference'
        im = ax.imshow(d,cmap='gist_stern',vmax=maximum)
        ax.set_title(title)
        fig.colorbar(im,ax=ax,fraction=0.046, pad=0.04)
    if return_ax:
        return fig,axes
    else:
        plt.show()


def diff_plot_psf_2(psf1,psf2,titles=['PSF 1','PSF 2'],return_ax = False):
    from .poppy_modif import display_psf
    fig,axes = plt.subplots(1,3,figsize=(15,5))
    for i,ax in zip(range(3),axes) :
        title = titles[i] if i!=2 else 'Difference'
        display_psf([psf1,psf2,psf1-psf2][i],ax=ax,title=title)
    if return_ax:
        return fig,axes
    else:
        plt.show()


# Function to create a symmetrical array
# The function takes an array as input and returns a new array that is symmetrical around the first element of the input array.
symmetrical_array = lambda arr: np.array([-x if arr[0]==0 else x for x in arr[1:][::-1]] + [arr[0]] + list(arr[1:]))

from .constants import DETECTOR_PIXEL_SIZE, DETECTOR_PIXEL_SCALE
from astropy import units as u
def convert_units(value, to_unit,pix_size, pix_scale):
    """
    Convert a value between pixels, microns, and arcseconds.
    
    Parameters:
        value: Quantity or float
            The input value with units (if Quantity) or assumed to be in pixels if no units
        to_unit: astropy.units.Unit or str
            The desired output unit ('pixel', 'um', or 'arcsec')
            
    Returns:
        Quantity: The converted value with the requested units
    """
    # Convert string to unit if needed
    if isinstance(to_unit, str):
        unit_map = {
            'pixel': u.pixel,
            'pixels': u.pixel,
            'pix': u.pixel,
            'um': u.um,
            'micron': u.um,
            'microns': u.um,
            'µm': u.um,
            'arcsec': u.arcsec,
            'as': u.arcsec,
            'arcsecond': u.arcsec,
            'arcseconds': u.arcsec
        }
        to_unit = unit_map.get(to_unit.lower(), to_unit)
    
    # If value is not a Quantity, assume it's in pixels
    if not isinstance(value, u.Quantity):
        value = value * u.pixel
    
    # Standardize to pixels first, then convert to requested unit
    if value.unit == u.pixel:
        pixels = value
    elif value.unit == u.um:
        pixels = value / pix_size
    elif value.unit == u.arcsec:
        pixels = value / pix_scale
    else:
        raise ValueError(f"Unsupported input unit: {value.unit}")
    
    # Convert from pixels to desired output unit
    if to_unit == u.pixel:
        return pixels
    elif to_unit == u.um:
        return pixels * pix_size
    elif to_unit == u.arcsec:
        return pixels * pix_scale
    else:
        raise ValueError(f"Unsupported output unit: {to_unit}")