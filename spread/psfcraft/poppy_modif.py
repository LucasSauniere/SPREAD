
from astropy.io import fits ; from astropy import units as u
import matplotlib as mpl ; from matplotlib import pyplot as plt
import numpy as np ; import poppy 

from poppy.utils import imshow_with_mouseover, measure_centroid
from poppy import radial_profile

def display_psf(hdulist_or_filename, ext=0, vmin=1e-7, vmax=1e-1,
                scale='log', cmap=None, title=None, imagecrop=None,
                adjust_for_oversampling=False, normalize='None',
                crosshairs=False, markcentroid=False, colorbar=True,
                colorbar_orientation='vertical', pixelscale='PIXELSCL',
                ax=None, return_ax=False, interpolation=None, cube_slice=None,
                angular_coordinate_unit=u.arcsec):
    """
    Display a Point Spread Function (PSF) image.

    Parameters
    ----------
    hdulist_or_filename : fits.HDUlist or str
        FITS file containing the PSF image.
    ext : int, optional
        FITS extension. Defaults to 0.
    vmin, vmax : float, optional
        Minimum and maximum values for image scaling. Defaults to 1e-7 and 1e-1.
    scale : str, optional
        Scale for image display ('linear' or 'log'). Defaults to 'log'.
    cmap : matplotlib.cm.Colormap instance or None, optional
        Colormap to use. Defaults to None.
    title : str, optional
        Title for the plot. Defaults to None.
    imagecrop : float, optional
        Size of the region to display. Defaults to None.
    adjust_for_oversampling : bool, optional
        Whether to rescale for oversampling. Defaults to False.
    normalize : str, optional
        Normalization method for the PSF image. Defaults to 'None'.
    crosshairs : bool, optional
        Whether to draw crosshairs at the image center. Defaults to False.
    markcentroid : bool, optional
        Whether to mark the centroid location. Defaults to False.
    colorbar : bool, optional
        Whether to draw a colorbar. Defaults to True.
    colorbar_orientation : str, optional
        Orientation of the colorbar ('vertical' or 'horizontal'). Defaults to 'vertical'.
    pixelscale : str or float, optional
        Pixel scale in arcsec/pixels. Defaults to 'PIXELSCL'.
    ax : matplotlib.Axes instance, optional
        Axes to display into. Defaults to None.
    return_ax : bool, optional
        Whether to return the axes. Defaults to False.
    interpolation : str, optional
        Interpolation technique for the PSF image. Defaults to None.
    cube_slice : int or None, optional
        Slice of the PSF datacube to display. Defaults to None.
    angular_coordinate_unit : astropy Unit
        Coordinate unit to use for axes display. Default is arcseconds.
    """
    if isinstance(hdulist_or_filename, str):
        hdulist = fits.open(hdulist_or_filename)
    elif isinstance(hdulist_or_filename, fits.HDUList):
        hdulist = hdulist_or_filename
    elif isinstance(hdulist_or_filename, (np.ndarray)):
        hdulist = None
    else : 
        raise ValueError("input must be a filename or FITS HDUList object")

    if hdulist is not None:
        # Get a handle on the input image
        if hdulist[ext].data.ndim == 2:
            im0 = hdulist[ext].data
            psf_array_shape = im0.shape
        elif hdulist[ext].data.ndim == 3:
            if cube_slice is None:
                raise ValueError("To display a PSF datacube, you must set cube_slice=<#>.")
            else:
                im0 = hdulist[ext].data[cube_slice]
                psf_array_shape = hdulist[ext].data.shape[1:]
        else:
            raise RuntimeError("Unsupported image dimensionality.")
        
    else : 
        im0 = hdulist_or_filename
        psf_array_shape = im0.shape

    # Normalization
    if adjust_for_oversampling:
        try:
            scalefactor = hdulist[ext].header['OVERSAMP'] ** 2
        except KeyError:
            _log.error("Could not determine oversampling scale factor; "
                       "therefore NOT rescaling fluxes.")
            scalefactor = 1
        im = im0 * scalefactor
    else:
        # don't change normalization of actual input array, work with a copy!
        im = im0.copy()

    if normalize.lower() == 'peak':
        _log.debug("Displaying image normalized to peak = 1")
        im /= im.max()
    elif normalize.lower() == 'total':
        _log.debug("Displaying image normalized to PSF total = 1")
        im /= im.sum()

    if scale == 'linear':
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    else:
        norm = mpl.colors.LogNorm(vmin=vmin, vmax=vmax)

    if hdulist is not None:
        if isinstance(pixelscale, str):
            pixelscale = hdulist[ext].header[pixelscale]
        else:
            pixelscale = float(pixelscale)
    else:
        pixelscale = 0.298 # Euclid NISP resolution by default (in arcsec/pixel)

    if angular_coordinate_unit != u.arcsec:
        coordinate_rescale = (1 * u.arcsec).to_value(angular_coordinate_unit)
        pixelscale *= coordinate_rescale
    else:
        coordinate_rescale = 1
    halffov_x = pixelscale * psf_array_shape[1] / 2.0
    halffov_y = pixelscale * psf_array_shape[0] / 2.0

    unit_label = str(angular_coordinate_unit)
    extent = [-halffov_x, halffov_x, -halffov_y, halffov_y]

    if cmap is None:
        cmap = getattr(mpl.cm, poppy.conf.cmap_sequential)
    # update and get (or create) image axes
    ax = imshow_with_mouseover(
        im,
        extent=extent,
        cmap=cmap,
        norm=norm,
        ax=ax,
        interpolation=interpolation,
        origin='lower'
    )
    ax.set_xlabel(unit_label)

    if markcentroid:
        _log.info("measuring centroid to mark on plot...")
        # ceny, cenx = measure_centroid(hdulist, ext=ext, units='arcsec', relativeto='center', boxsize=20, threshold=0.1)
        if hdulist is not None:
            pixelscale_measure,cent_of_mass = measure_centroid(hdulist, ext=ext, units='arcsec', relativeto='center', boxsize=20, threshold=0.1)
        else : 
            pixelscale_measure,cent_of_mass = measure_centroid(im, units='arcsec', relativeto='center', boxsize=20, threshold=0.1)
            
        if (pixelscale_measure == None) and (hdulist == None) :
            pass
        else : 
            cent_of_mass = tuple(np.array(cent_of_mass) * pixelscale)

        ceny, cenx = cent_of_mass

        ceny *= coordinate_rescale  # if display coordinate unit isn't arcseconds, rescale the centroid accordingly
        cenx *= coordinate_rescale
        ax.plot(cenx, ceny, 'k+', markersize=15, markeredgewidth=1)
        _log.info("centroid: (%f, %f) " % (cenx, ceny))

    if imagecrop is not None:
        halffov_x = min((imagecrop / 2.0, halffov_x))
        halffov_y = min((imagecrop / 2.0, halffov_y))
    ax.set_xbound(-halffov_x, halffov_x)
    ax.set_ybound(-halffov_y, halffov_y)
    if crosshairs:
        ax.axhline(0, ls=':', color='k')
        ax.axvline(0, ls=':', color='k')
    if title is None:
        if hdulist is not None:
            try:
                fspec = "%s, %s" % (hdulist[ext].header['INSTRUME'], hdulist[ext].header['FILTER'])
            except KeyError:
                fspec = str(hdulist_or_filename)
            title = "PSF sim for " + fspec
        else : 
            title = "PSF"
    ax.set_title(title)

    if colorbar:
        if ax.images[0].colorbar is not None:
            # Reuse existing colorbar axes (Issue #21)
            colorbar_axes = ax.images[0].colorbar.ax
            cb = plt.colorbar(
                ax.images[0],
                ax=ax,
                cax=colorbar_axes,
                orientation=colorbar_orientation,
                fraction=0.046,
                pad=0.04,
            )
        else:
            cb = plt.colorbar(
                ax.images[0],
                ax=ax,
                orientation=colorbar_orientation,
                fraction=0.046,
                pad=0.04,
            )
        if scale.lower() == 'log':
            ticks = np.logspace(np.log10(vmin), np.log10(vmax), int(np.round(np.log10(vmax / vmin) + 1)))
            if colorbar_orientation == 'horizontal' and vmax == 1e-1 and vmin == 1e-8:
                ticks = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]  # looks better
            cb.set_ticks(ticks)
            # cb.set_ticklabels(ticks)
            cb.set_ticklabels([f'{tick:.0e}' for tick in ticks])
        if normalize.lower() == 'peak':
            cb.set_label('Intensity relative to peak pixel')
        else:
            cb.set_label('Fractional intensity per pixel')

    if return_ax:
        if colorbar:
            return ax, cb
        else:
            return ax
        

def display_ee(hdulist_or_filename=None, ext=0, overplot=False, ax=None, mark_levels=True, **kwargs):
    """
    Display Encircled Energy curve for a PSF

    The azimuthally averaged encircled energy is plotted as a function of radius.

    Parameters
    ----------
    hdulist_or_filename : fits.HDUlist or string
        FITS file containing image to display encircled energy for.
    ext : bool
        FITS extension to use. Default is 0
    overplot : bool
        whether to overplot or clear and produce an new plot. Default false
    ax : matplotlib Axes instance
        axis to plot into. If not provided, current axis will be used.
    mark_levels : bool
        If set, mark and label on the plots the radii for 50%, 80%, 95% encircled energy.
        Default is True
    """
    if isinstance(hdulist_or_filename, str):
        hdu_list = fits.open(hdulist_or_filename)
    elif isinstance(hdulist_or_filename, fits.HDUList):
        hdu_list = hdulist_or_filename
    else:
        raise ValueError("input must be a filename or HDUlist")

    radius, profile, ee = radial_profile(hdu_list, ee=True, ext=ext, **kwargs)

    if not overplot:
        if ax is None:
            plt.clf()
            ax = plt.subplot(111)

    ax.plot(radius, ee)  # , nonposy='clip')
    if not overplot:
        ax.set_xlabel("Radius [arcsec]")
        ax.set_ylabel("Encircled Energy")

    if mark_levels:
        for level in [0.5, 0.8, 0.95]:
            try : # Here is the modified part, that allows to plot EE when the PSF is such that the EE90 isn't on the graph (thus np.where(ee > level) is empty)
                ee_lev = radius[np.where(ee > level)[0][0]]
                yoffset = 0 if level < 0.9 else -0.05
                ax.text(ee_lev + 0.1, level + yoffset, 'EE=%2d%% at r=%.3f"' % (level * 100, ee_lev))
            except :
                pass