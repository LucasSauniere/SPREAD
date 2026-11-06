"""Shared stages of the PSF dataset workflow: configuration, optics, coefficient draw, PSF computation.

PSFcraft and poppy are imported only inside the functions that need them, so planning and config
checks also work where they are not installed. See README.md for the workflow and its conventions.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

# Shape of a config file; every key is required and unknown keys are rejected, so a value can never
# silently fall back to a PSFcraft default.
CONFIG_KEYS = {
    'schema_version': None, 'config_id': None, 'description': None,
    'generator': {'psfcraft_repository', 'psfcraft_revision', 'poppy_version', 'historical_revision'},
    'optics': {'name', 'primary_radius_m', 'secondary_radius_m', 'strut_width_m', 'versions'},
    'detector': {'pixelscale_arcsec', 'size_px', 'oversampling'},
    'source': {'wavelengths_m'},
    'aberrations': {'wfe_budget_nm'},
    'sampling': {'n_psfs', 'base_seed'},
    'products': None,
    'acceptance': {'psf_sum_min', 'psf_sum_max', 'rebin_rel_tol', 'recompute_rel_tol', 'uniformity_alpha'},
}
PRODUCT_KEYS = {'stride', 'store_oversampled', 'configuration_id', 'in_manifest'}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    raw: dict
    text: str

    def __getattr__(self, section):
        if section in CONFIG_KEYS:
            return self.raw[section]
        raise AttributeError(section)

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode()).hexdigest()

    @property
    def fov_arcsec(self):
        return self.detector['size_px'] * self.detector['pixelscale_arcsec']


def _require_keys(where, found, expected):
    missing, unknown = expected - set(found), set(found) - expected
    if missing or unknown:
        raise ConfigError(f'{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}')


def load_config(path):
    text = Path(path).read_text()
    raw = yaml.safe_load(text)
    _require_keys('config', raw, set(CONFIG_KEYS))
    for section, keys in CONFIG_KEYS.items():
        if keys is not None:
            _require_keys(section, raw[section], keys)
    for name, product in raw['products'].items():
        _require_keys(f'products.{name}', product, PRODUCT_KEYS)
    if raw['schema_version'] != 1:
        raise ConfigError(f"unsupported schema_version {raw['schema_version']}")

    n_psfs = raw['sampling']['n_psfs']
    if not all(isinstance(w, float) for w in raw['source']['wavelengths_m']):
        raise ConfigError('wavelengths_m must be floats in metres, e.g. 1.0e-6')
    if not isinstance(n_psfs, int) or n_psfs < 1:
        raise ConfigError(f'n_psfs must be a positive integer, got {n_psfs!r}')
    for version in raw['optics']['versions']:
        if not re.fullmatch(r'1_[0-7]', version):
            raise ConfigError(f'unsupported optics version {version!r}; expected 1_0 to 1_7')
    budget = raw['aberrations']['wfe_budget_nm']
    if budget[0] != 0 or min(budget) < 0:
        raise ConfigError('wfe_budget_nm must start with piston = 0 and hold non-negative half-widths')
    for name, product in raw['products'].items():
        if product['stride'] < 1 or product['stride'] > n_psfs:
            raise ConfigError(f"products.{name}: stride {product['stride']} outside 1..{n_psfs}")
    return Config(raw=raw, text=text)


@dataclass(frozen=True)
class DatasetSpec:
    """One output file: one pupil, one wavelength, one product."""
    product: str
    version: str
    wavelength_m: float
    n_parent: int
    stride: int
    store_oversampled: bool
    seed: int
    configuration_id: str
    in_manifest: bool
    dataset_id: str
    relative_path: str

    @property
    def n_rows(self):
        return len(range(0, self.n_parent, self.stride))

    @property
    def n_supports(self):
        return int(self.version.split('_')[1])


def wavelength_nm(wavelength_m):
    return int(round(wavelength_m * 1e9))


def dataset_seed(base_seed, version, nm):
    """Seed of one (pupil, wavelength). The product is left out, so a subset holds its parent's rows."""
    entropy = [base_seed, int(version.split('_')[1]), nm]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def parent_file_stem(cfg, version, nm):
    """Stem of PSF_Generator.filename_builder, computed here so planning needs no poppy."""
    count = format(cfg.sampling['n_psfs'], '.0e').replace('+0', '').replace('+', '')
    return (f"{cfg.optics['name']}_v{version}_N{cfg.detector['size_px']}_P{count}"
            f"_J{len(cfg.aberrations['wfe_budget_nm'])}_ChM_W{nm}nm")


def plan(cfg, products=None, select=None):
    """Expand a config into DatasetSpecs. `select` is a set of (version, nm) pairs."""
    unknown = set(products or ()) - set(cfg.products)
    if unknown:
        raise ConfigError(f'unknown products {sorted(unknown)}; config has {sorted(cfg.products)}')
    specs = []
    for name, product in cfg.products.items():
        if products and name not in products:
            continue
        for wavelength_m in cfg.source['wavelengths_m']:
            for version in cfg.optics['versions']:
                nm = wavelength_nm(wavelength_m)
                if select and (version, nm) not in select:
                    continue
                configuration_id = product['configuration_id'].format(
                    version=version, size=cfg.detector['size_px'],
                    j=len(cfg.aberrations['wfe_budget_nm']), nm=nm)
                stem = parent_file_stem(cfg, version, nm)
                if product['stride'] > 1:
                    stem += f"_stride{product['stride']}"
                specs.append(DatasetSpec(
                    product=name, version=version, wavelength_m=wavelength_m,
                    n_parent=cfg.sampling['n_psfs'], stride=product['stride'],
                    store_oversampled=product['store_oversampled'],
                    seed=dataset_seed(cfg.sampling['base_seed'], version, nm),
                    configuration_id=configuration_id, in_manifest=product['in_manifest'],
                    dataset_id=f"{configuration_id}+{cfg.config_id}.seed{cfg.sampling['base_seed']}",
                    relative_path=f"{name}/PSFCraft/{cfg.optics['name']}/v{version}/{stem}.hdf5"))
    if select and not specs:
        raise ConfigError(f'selection {sorted(select)} matches nothing in {cfg.config_id}')
    return specs


def estimated_bytes(cfg, spec):
    size = cfg.detector['size_px']
    row = size ** 2 + len(cfg.aberrations['wfe_budget_nm']) + 1  # PSF, coefficients, parent_row
    if spec.store_oversampled:
        row += (size * cfg.detector['oversampling']) ** 2
    return spec.n_rows * row * 8


def build_generator(cfg, version, wavelength_m, *, pixelscale_arcsec=None):
    """PSF_Generator holding the configured optics. Only the D-11 control passes a pixel scale."""
    from psfcraft.utils import PSF_Generator
    pixelscale = cfg.detector['pixelscale_arcsec'] if pixelscale_arcsec is None else pixelscale_arcsec
    generator = PSF_Generator(
        optics_name=cfg.optics['name'], optics_version=version,
        optics_primary_radius=cfg.optics['primary_radius_m'],
        optics_secondary_radius=cfg.optics['secondary_radius_m'],
        size_psf=cfg.detector['size_px'], N_psfs=cfg.sampling['n_psfs'],
        wfe_budget=cfg.aberrations['wfe_budget_nm'], source=float(wavelength_m),
        detector_oversampling=cfg.detector['oversampling'],
        fov_arcsec=cfg.detector['size_px'] * pixelscale)
    # NewtonianTelescope.__init__ hard-sets pixelscale and has no argument for it. It is a public
    # instance attribute, and optical_system_initiator() resets it, so set it last.
    generator.obj.pixelscale = pixelscale
    return generator


def compute_psf(generator, coefficients):
    """Return (oversampled PSF, detector PSF) for coefficients in metres, in Noll order."""
    from psfcraft.utils import psf_computation
    _, oversampled, detector = psf_computation(generator.obj, coefficients)
    return oversampled, detector


def draw_coefficients(cfg, spec):
    """All parent rows of a dataset, in metres, from PSFcraft's own sampler on the legacy numpy RNG.

    The legacy RandomState stream is frozen by numpy's compatibility policy. Drawing every parent row
    first keeps row i identical whatever the stride.
    """
    from psfcraft.utils import generate_coefficients
    np.random.seed(spec.seed)
    return np.stack([generate_coefficients(cfg.aberrations['wfe_budget_nm'], sec_factor=1.0)
                     for _ in range(spec.n_parent)])


def check_pins(cfg):
    """Raise unless the running PSFcraft and poppy are the configured ones. Returns what was found."""
    from importlib.metadata import distribution, version
    found = {'poppy_version': version('poppy'), 'psfcraft_version': version('psfcraft')}
    direct_url = distribution('psfcraft').read_text('direct_url.json')
    found['psfcraft_revision'] = json.loads(direct_url or '{}').get('vcs_info', {}).get('commit_id')
    wanted = {'poppy_version': cfg.generator['poppy_version'],
              'psfcraft_revision': cfg.generator['psfcraft_revision']}
    wrong = {k: (found[k], v) for k, v in wanted.items() if found[k] != v}
    if wrong:
        raise RuntimeError(f'environment does not match the config pins (found, wanted): {wrong}. '
                           'Run inside the locked environment: pixi run --manifest-path '
                           'dataset_generation/pixi.toml ...')
    return found


def check_optics(cfg, generator):
    """Read the built optics back and return the values. Raise if they differ from the config.

    This also guards against aberrations being dropped silently, which is what happens if PSFcraft's
    _get_optical_system override stops being called (poppy >= 1.1.2).
    """
    wanted_scale = cfg.detector['pixelscale_arcsec']
    oversampling = cfg.detector['oversampling']
    size = cfg.detector['size_px']
    hdus = generator.obj.calc_psf(monochromatic=generator.source, oversample=oversampling)
    pixelscale = float(hdus[1].header['PIXELSCL'])
    if not np.isclose(pixelscale, wanted_scale, rtol=1e-12):
        raise RuntimeError(f'detector pixel scale is {pixelscale}, config says {wanted_scale}')
    if hdus[1].data.shape != (size, size) or hdus[0].data.shape != (size * oversampling,) * 2:
        raise RuntimeError(f'PSF shapes {hdus[0].data.shape}, {hdus[1].data.shape} do not match the config')

    primary, *secondary = generator.obj.pupil.opticslist
    obscuration = secondary[0]
    readback = {'pixelscale_arcsec': pixelscale, 'fov_arcsec': generator.fov_arcsec,
                'primary_radius_m': float(primary.radius.to_value('m')),
                'secondary_radius_m': float(obscuration.secondary_radius.to_value('m')),
                'normalize': hdus[1].header['NORMALIZ']}
    # poppy zips angles with widths, so the shorter list sets the struts that exist (Q-07).
    if hasattr(obscuration, 'support_angle'):
        widths = np.atleast_1d(obscuration.support_width.to_value('m'))
        readback['strut_widths_m'] = widths.tolist()
        readback['strut_angles_deg'] = [float(a) for a, _ in zip(obscuration.support_angle, widths)]
    else:
        readback['strut_widths_m'], readback['strut_angles_deg'] = [], []
    version_supports = int(generator.optics_version.split('_')[1])
    if (not np.isclose(readback['primary_radius_m'], cfg.optics['primary_radius_m'])
            or not np.isclose(readback['secondary_radius_m'], cfg.optics['secondary_radius_m'])
            or len(readback['strut_widths_m']) != version_supports
            or not np.allclose(readback['strut_widths_m'], cfg.optics['strut_width_m'])):
        raise RuntimeError(f'pupil read-back {readback} does not match the config')
    if readback['normalize'] != 'first':
        raise RuntimeError(f"PSF normalization is {readback['normalize']!r}, expected 'first'")

    _, unaberrated = compute_psf(generator, [0.])
    _, aberrated = compute_psf(generator, 1e-9 * np.asarray(cfg.aberrations['wfe_budget_nm'], float))
    if np.array_equal(unaberrated, aberrated):
        raise RuntimeError('Zernike coefficients do not change the PSF, so aberrations are being '
                           f"dropped. Check the poppy pin ({cfg.generator['poppy_version']}).")
    return readback


def content_sha256(dataset, block_rows=1000):
    """SHA-256 of rows as little-endian float64 in C order, the definition in release/tools/h5inspect.py."""
    digest = hashlib.sha256()
    for start in range(0, dataset.shape[0], block_rows):
        digest.update(np.asarray(dataset[start:start + block_rows], dtype='<f8').tobytes())
    return digest.hexdigest()


def relative_difference(new, reference):
    """Differences of two PSFs, relative to the reference peak (max) and to its norm (rms)."""
    difference = new - reference
    return {'max_abs': float(np.abs(difference).max()),
            'max_rel_to_peak': float(np.abs(difference).max() / reference.max()),
            'rms_rel': float(np.sqrt((difference ** 2).sum() / (reference ** 2).sum()))}
