#!/usr/bin/env python3
"""D-11 equivalence test: recompute PSFs from coefficients stored in the 2024 files and compare them.

    compare_with_parents.py CONFIG --data-root DIR [--case VERSION NM ROW,ROW]... [-o report.json]

DIR contains PSFCraft/NewtonianTelescope/. The default cases read row 0 of every parent file and four
more rows of v1_3 at 1000 nm. Only those rows are read; files are opened read-only and never copied or
hashed. A pass shows that a file agrees with this workflow's optics. It cannot show that a file is the
copy the training runs read (Q-01).
"""
import argparse
import json
import platform
from importlib.metadata import version as package_version
from pathlib import Path

import h5py
import numpy as np

import workflow

EXTRA_ROWS = ('1_3', 1000, [10, 12340, 50000, 99990])
CONTROL_CASE = ('1_3', 1000, 10)
WRONG_PIXELSCALE = 0.298  # current PSFcraft default


def stored_row(f, row):
    return f['DATA/all_psfs'][row], f['DATA/all_psfs_oversamp'][row], f['DATA/all_weights'][row]


def compare_row(cfg, generator, f, name, row):
    psf, oversampled, weights = stored_row(f, row)
    new_oversampled, new = workflow.compute_psf(generator, weights)
    result = {'file': name, 'row': row,
              'detector': workflow.relative_difference(new, psf),
              'oversampled': workflow.relative_difference(new_oversampled, oversampled),
              'bit_identical': bool(np.array_equal(new, psf) and np.array_equal(new_oversampled, oversampled))}
    print(f"{name} row {row}: {result['detector']['max_rel_to_peak']:.2e} of peak", flush=True)
    return result


def controls(cfg, data_root):
    """Deliberately wrong inputs. Each must differ from the stored PSF by far more than the tolerance."""
    version, nm, row = CONTROL_CASE
    with h5py.File(parent_path(cfg, data_root, version, nm), 'r') as f:
        psf, _, weights = stored_row(f, row)
        other_weights = f['DATA/all_weights'][row + 10]
        wavelength_m = float(f['METADATA/wavelength'][()])
    generator = workflow.build_generator(cfg, version, wavelength_m)

    def difference(generator_used, coefficients):
        return workflow.relative_difference(workflow.compute_psf(generator_used, coefficients)[1], psf)

    perturbed = weights.copy()
    perturbed[-1] += 1e-9
    tiny = weights.copy()
    tiny[-1] += 1e-12
    return {
        'coefficients_of_another_row': difference(generator, other_weights),
        'no_aberrations (what poppy >= 1.1.2 computes)': difference(generator, [0.]),
        'other_supports_v1_2': difference(workflow.build_generator(cfg, '1_2', wavelength_m), weights),
        'other_wavelength_800nm': difference(workflow.build_generator(cfg, version, 8e-7), weights),
        f'pixelscale_{WRONG_PIXELSCALE}': difference(
            workflow.build_generator(cfg, version, wavelength_m, pixelscale_arcsec=WRONG_PIXELSCALE), weights),
        'j28_plus_1nm': difference(generator, perturbed),
        'j28_plus_1pm': difference(generator, tiny),
    }


def parent_path(cfg, data_root, version, nm):
    stem = workflow.parent_file_stem(cfg, version, nm)
    return data_root / 'PSFCraft' / cfg.optics['name'] / f'v{version}' / f'{stem}.hdf5'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--case', nargs=3, action='append', metavar=('VERSION', 'NM', 'ROWS'))
    parser.add_argument('-o', '--report', type=Path)
    args = parser.parse_args()

    cfg = workflow.load_config(args.config)
    pins = workflow.check_pins(cfg)
    if args.case:
        cases = [(version, int(nm), [int(r) for r in rows.split(',')]) for version, nm, rows in args.case]
    else:
        cases = [(version, workflow.wavelength_nm(wavelength), [0])
                 for wavelength in cfg.source['wavelengths_m'] for version in cfg.optics['versions']]
        cases.append(EXTRA_ROWS)

    results, metadata_mismatch, unaberrated = [], [], []
    for version, nm, rows in cases:
        path = parent_path(cfg, args.data_root, version, nm)
        with h5py.File(path, 'r') as f:
            wavelength_m = float(f['METADATA/wavelength'][()])
            if (wavelength_m not in cfg.source['wavelengths_m']
                    or not np.array_equal(f['METADATA/wfe_budget'][()], cfg.aberrations['wfe_budget_nm'])):
                metadata_mismatch.append(path.name)
            generator = workflow.build_generator(cfg, version, wavelength_m)
            workflow.check_optics(cfg, generator)
            for row in rows:
                results.append(compare_row(cfg, generator, f, path.name, row))
            stored = f['METADATA/PSF_wo_aberration'][()]
            new = workflow.compute_psf(generator, [0.])[0].astype(np.float32)
            unaberrated.append(float(np.abs(new - stored).max() / stored.max()))

    tolerance = cfg.acceptance['recompute_rel_tol']
    worst = {key: max(r[key]['max_rel_to_peak'] for r in results) for key in ('detector', 'oversampled')}
    worst_rms = max(r['detector']['rms_rel'] for r in results)
    control_results = controls(cfg, args.data_root) if not args.case else {}
    for name, value in control_results.items():
        print(f"control {name}: {value['max_rel_to_peak']:.2e} of peak", flush=True)
    report = {
        'test': 'D-11, PSFs recomputed from stored all_weights rows compared with stored all_psfs rows',
        'passed': max(worst.values()) <= tolerance and not metadata_mismatch,
        'tolerance_max_rel_to_peak': tolerance,
        'n_rows': len(results), 'n_files': len({r['file'] for r in results}),
        'worst_max_rel_to_peak': worst,
        'worst_detector_rms_rel': worst_rms,
        'worst_max_abs_detector': max(r['detector']['max_abs'] for r in results),
        'n_bit_identical': sum(r['bit_identical'] for r in results),
        'unaberrated_float32_worst_rel_to_peak': max(unaberrated),
        'metadata_mismatch': metadata_mismatch,
        'controls': control_results,
        'environment': {'python': platform.python_version(), 'host': platform.node(), 'machine': platform.machine(),
                        **{p: package_version(p) for p in ('poppy', 'numpy', 'scipy', 'astropy', 'h5py')}},
        'pins': pins,
        'config': {'id': cfg.config_id, 'sha256': cfg.sha256},
        'results': results,
    }
    print(json.dumps({k: report[k] for k in ('passed', 'worst_max_rel_to_peak', 'worst_detector_rms_rel', 'n_bit_identical', 'unaberrated_float32_worst_rel_to_peak')}, indent=1))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + '\n')
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
