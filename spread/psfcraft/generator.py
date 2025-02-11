

def psf_computation(object, wfe_budget, source, sampling_wl):
    """
    Computes the Point Spread Function (PSF) of an optical system.

    Parameters
    ----------
    object : object
        Optical system object.
    wfe_budget : list
        List of the WFE budget for each Zernike coefficient.
    source : float
        Wavelength of the source.
    sampling_wl : float or None
        Sampling wavelength for the spectra. None for monochromatic sources.

    Returns
    -------
    tuple
        Tuple containing the WFE budget, PSF for the source and PSF for the background.
    """
    object.wfe_coefficients = wfe_budget
    if sampling_wl is not None: 
        # Then polychromatic case
        psfs = [psf_sup,psf_sub] = object.calc_psf(source=source)
        pass
    else : 
        psfs = [psf_sup,psf_sub] = object.calc_psf(monochromatic=source)
    
    return wfe_budget,psf_sup.data,psf_sub.data

class PSF_Generator:
    """
    This class generates a database of Point Spread Functions (PSFs) for optical systems.

    Parameters
    ----------
    optics_name : str, optional
        Name of the optical system. Defaults to 'NewtonianTelescope'. Options: 'Euclid'.
    optics_version : str, optional
        Version of the optical system. Defaults to '0', indicating no struts.
    size_psf : int, optional
        Size of the PSFs in pixels. Defaults to 32.
    N_psfs : int, optional
        Total number of PSFs to generate for the dataset. Defaults to 1000.
    wfe_budget : list, optional
        List of the Wavefront Error (WFE) budget for each Zernike coefficient.
    source : float or list, optional
        Wavelength of the monochromatic source in nanometers or a list specifying the type of random spectral source.
    filter : None, str or list, optional
        Filter used for the PSFs. Options: None, 'VIS', 'Y', 'J', 'H', 'Ks', 'H+Ks', 'Y+J+H+Ks', or [lower_bound, upper_bound] in nm.
    sampling_wl : None, int or str, optional
        Sampling wavelength for the spectra in nanometers. Defaults to None. Can be set to "non-linear".

    Attributes
    ----------
    OPTICS_NAME_DEFAULT : str
        Default name of the optical system.
    OPTICS_VERSION_DEFAULT : str
        Default version of the optical system.
    ...

    Methods
    -------
    __init__(optics_name, optics_version, size_psf, N_psfs, wfe_budget, source, filter, sampling_wl)
        Initializes the PSF_Generator with specified parameters.
    optical_system_initiator()
        Initiates the optical system using psfcraft_core.
    simulate_single_psf(wfe_budget, source, sampling_wl)
        Simulates a single PSF.
    simulate_worst_psf()
        Returns the PSF with maximum coefficients.
    write_database_hdf5()
        Writes the generated PSFs to an HDF5 file.
    """


    OPTICS_NAME_DEFAULT = 'NewtonianTelescope'
    OPTICS_VERSION_DEFAULT = '0'

    OPTICS_PRIMARY_RADIUS = 0.5 # Meters
    OPTICS_SECONDARY_RADIUS = 0.1 # Meters

    SIZE_PSF = 32
    N_PSFS = int(1e3)
    WFE_BUDGET = [0, 100,100, 50,50,50]
    # WFE_BUDGET = [0, 100,100, 50,50,50, 35,35,35,35]

    SOURCE_DEFAULT = 1e-6
    CHROMATISM = 'mono'
    
    FILTER_DEFAULT = None
    SAMPLING_WL_DEFAULT = None


    def __init__(self, 
                optics_name = OPTICS_NAME_DEFAULT,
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
                
                ):


        self.optics_name = optics_name
        self.optics_version = optics_version
        self.optics_primary_radius = float(optics_primary_radius)
        self.optics_secondary_radius = float(optics_secondary_radius)

        from ..data_utils import get_path_data

        self.path = get_path_data(self.optics_name, self.optics_version)

        self.size_psf = int(size_psf)
        self.N_psfs = int(N_psfs)
        self.wfe_budget = wfe_budget # Should be given in nanometers
        self.N_orders = len(wfe_budget) # Number of Zernike coefficients but also the maximum order of Zernike polynomials in Noll's indexation.

        self.source = source
        self.filter = filter
        self.sampling_wl = sampling_wl # Should be given in nanometers

        self.chromatism = chromatism
        if self.chromatism == 'poly':
            self.sampling_wl = sampling_wl
        else : 
            self.source = float(self.source)

        self.obj = None
        self.optical_system_initiator()

    def optical_system_initiator(self):
        # import importlib
        from ..psfcraft import psfcraft_core
        # func_obj = importlib.import_module('psfcraft_core'+self.optics_name)
        func_obj = getattr(psfcraft_core, self.optics_name)
        self.obj = func_obj(name=self.optics_name, version=self.optics_version, 
                 primary_radius=self.optics_primary_radius,secondary_radius=self.optics_secondary_radius,
                 wfe_coefficients=[0.])

    def simulate_single_psf(self,
                            wfe_budget=[0],
                            source=1e-6,
                            sampling_wl=None,
                            ):
        wfe_budget,psf_sup,psf_sub = psf_computation(self.obj,
                                                    wfe_budget,
                                                    source,
                                                    sampling_wl)
        
        return wfe_budget,psf_sup,psf_sub

    def simulate_worst_psf(self):
        """
        Returns the PSF with all maximum coefficients.
        """
        return self.simulate_single_psf(wfe_budget=self.wfe_budget,
                                 source=self.source,
                                sampling_wl=self.sampling_wl)[1:]