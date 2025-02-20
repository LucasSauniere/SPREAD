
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


