#!/usr/bin/env python3
"""Validate generated PSF datasets against their config. Read-only; exit status 1 if any check fails.

    validate.py CONFIG --output-dir DIR [--product NAME]... [--select VERSION:NM]... [--recompute-rows K] [-o report.json]

Checks schema, counts, finite values, PSF normalization, coefficient bounds and uniformity, the
recorded seed, checksums, and PSFs recomputed from the stored coefficients. See README.md.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import stats

import workflow

BLOCK_ROWS = 1000


def _check(checks, name, passed, **detail):
    checks[name] = {'passed': bool(passed), **detail}


def expected_shapes(cfg, spec):
    size, n_terms = cfg.detector['size_px'], len(cfg.aberrations['wfe_budget_nm'])
    side = size * cfg.detector['oversampling']
    shapes = {'DATA/all_psfs': (spec.n_rows, size, size), 'DATA/all_weights': (spec.n_rows, n_terms),
              'DATA/parent_row': (spec.n_rows,), 'METADATA/PSF_wo_aberration': (side, side)}
    if spec.store_oversampled:
        shapes['DATA/all_psfs_oversamp'] = (spec.n_rows, side, side)
    return shapes


def check_schema(f, cfg, spec, checks):
    shapes = expected_shapes(cfg, spec)
    found = {}
    f.visititems(lambda name, obj: found.__setitem__(name, obj.shape) if isinstance(obj, h5py.Dataset) else None)
    wrong = {k: found.get(k) for k, v in shapes.items() if found.get(k) != v}
    extra_data = sorted(k for k in found if k.startswith('DATA/') and k not in shapes)
    float64 = all(f[k].dtype == np.float64 for k in shapes if k.startswith('DATA/') and k != 'DATA/parent_row')
    _check(checks, 'schema', not wrong and not extra_data and float64,
           wrong_shapes={k: str(v) for k, v in wrong.items()}, unexpected=extra_data, float64=float64)


def check_metadata(f, cfg, spec, checks):
    meta = f['METADATA']
    expected = {
        'size_psf': cfg.detector['size_px'], 'n_psfs': spec.n_rows, 'parent_n_psfs': spec.n_parent,
        'stride': spec.stride, 'max_J': len(cfg.aberrations['wfe_budget_nm']), 'seed': spec.seed,
        'wavelength': spec.wavelength_m, 'pixelscale': cfg.detector['pixelscale_arcsec'],
        'optics_primary_radius': cfg.optics['primary_radius_m'], 'n_supports': spec.n_supports,
        'optics_secondary_radius': cfg.optics['secondary_radius_m'],
        'detector_oversampling': cfg.detector['oversampling'],
    }
    wrong = {k: (float(meta[k][()]), v) for k, v in expected.items() if meta[k][()] != v}
    budget_ok = np.array_equal(meta['wfe_budget'][()], cfg.aberrations['wfe_budget_nm'])
    ids_ok = meta['dataset_id'][()].decode() == spec.dataset_id and meta['config_sha256'][()].decode() == cfg.sha256
    unit_ok = meta['wavelength'].attrs['unit'] == 'm'
    _check(checks, 'metadata', not wrong and budget_ok and ids_ok and unit_ok,
           wrong=wrong, budget_matches=budget_ok, ids_match=ids_ok, wavelength_unit_is_metres=unit_ok)


def check_counts(f, spec, checks):
    expected = np.arange(0, spec.n_parent, spec.stride)
    _check(checks, 'sample_counts', f['DATA/all_psfs'].shape[0] == spec.n_rows == len(expected)
           and np.array_equal(f['DATA/parent_row'][()], expected), n_rows=spec.n_rows)


def check_psfs(f, cfg, spec, checks):
    """Finite, non-negative, flux below the first-plane total, and oversampled rebins to detector."""
    psfs, oversampled = f['DATA/all_psfs'], f['DATA/all_psfs_oversamp'] if spec.store_oversampled else None
    factor = cfg.detector['oversampling']
    size = cfg.detector['size_px']
    finite, non_negative = True, True
    sum_min, sum_max, rebin_max, first_row_repeats = np.inf, -np.inf, 0.0, 0
    first = psfs[0]
    for start in range(0, spec.n_rows, BLOCK_ROWS):
        block = psfs[start:start + BLOCK_ROWS]
        finite &= bool(np.isfinite(block).all())
        non_negative &= bool((block >= 0).all())
        sums = block.sum(axis=(1, 2))
        sum_min, sum_max = min(sum_min, sums.min()), max(sum_max, sums.max())
        first_row_repeats += int(sum(np.array_equal(row, first) for row in block)) - (start == 0)
        if oversampled is not None:
            fine = oversampled[start:start + BLOCK_ROWS]
            finite &= bool(np.isfinite(fine).all())
            non_negative &= bool((fine >= 0).all())
            binned = fine.reshape(-1, size, factor, size, factor).sum(axis=(2, 4))
            peaks = block.max(axis=(1, 2))
            rebin_max = max(rebin_max, float((np.abs(binned - block).max(axis=(1, 2)) / peaks).max()))
    acceptance = cfg.acceptance
    _check(checks, 'finite_values', finite)
    _check(checks, 'non_negative_psfs', non_negative)
    _check(checks, 'psf_normalization', acceptance['psf_sum_min'] <= sum_min and sum_max <= acceptance['psf_sum_max'],
           sum_min=float(sum_min), sum_max=float(sum_max), bounds=[acceptance['psf_sum_min'], acceptance['psf_sum_max']])
    if oversampled is not None:
        _check(checks, 'oversampled_rebins_to_detector', rebin_max <= acceptance['rebin_rel_tol'], max_rel_to_peak=rebin_max)
    # Dropped aberrations made every PSF identical while all other checks passed (poppy >= 1.1.2).
    unaberrated = f['METADATA/PSF_wo_aberration'][()].reshape(size, factor, size, factor).sum(axis=(1, 3))
    differs = not np.allclose(first, unaberrated, rtol=1e-5, atol=0)
    _check(checks, 'psfs_depend_on_coefficients', first_row_repeats == 0 and differs,
           rows_identical_to_first=first_row_repeats, first_row_differs_from_unaberrated=differs)


def check_coefficients(f, cfg, spec, checks):
    """Bounds and uniformity of each mode, and agreement with a fresh draw from the recorded seed."""
    weights = f['DATA/all_weights'][()]
    half_widths = 1e-9 * np.asarray(cfg.aberrations['wfe_budget_nm'], dtype=float)
    active = half_widths > 0
    _check(checks, 'coefficient_bounds', (np.abs(weights) <= half_widths).all() and (weights[:, ~active] == 0).all(),
           max_fraction_of_bound=float((np.abs(weights[:, active]) / half_widths[active]).max()))
    p_values = [float(stats.kstest(weights[:, j], stats.uniform(-half_widths[j], 2 * half_widths[j]).cdf).pvalue)
                for j in np.flatnonzero(active)]
    threshold = cfg.acceptance['uniformity_alpha'] / len(p_values)  # Bonferroni over modes
    _check(checks, 'coefficient_uniformity', min(p_values) > threshold, min_ks_p_value=min(p_values),
           threshold=threshold, n_samples=spec.n_rows)
    redrawn = workflow.draw_coefficients(cfg, spec)[::spec.stride]
    _check(checks, 'coefficients_match_recorded_seed', np.array_equal(redrawn, weights), seed=spec.seed)


def check_recomputed(f, cfg, spec, rows, checks, generator=None):
    """PSFs recomputed from the stored coefficients must match the stored PSFs."""
    generator = generator or workflow.build_generator(cfg, spec.version, spec.wavelength_m)
    tolerance = cfg.acceptance['recompute_rel_tol']
    worst = 0.0
    for row in rows:
        _, psf = workflow.compute_psf(generator, f['DATA/all_weights'][row])
        worst = max(worst, workflow.relative_difference(psf, f['DATA/all_psfs'][row])['max_rel_to_peak'])
    _check(checks, 'psfs_recomputed_from_coefficients', worst <= tolerance, rows=[int(r) for r in rows],
           max_rel_to_peak=worst, tolerance=tolerance)


def validate_dataset(path, cfg, spec, recompute_rows=2, generator=None):
    checks = {}
    with h5py.File(path, 'r') as f:
        check_schema(f, cfg, spec, checks)
        if not checks['schema']['passed']:
            return {'passed': False, 'checks': checks}
        check_metadata(f, cfg, spec, checks)
        check_counts(f, spec, checks)
        check_psfs(f, cfg, spec, checks)
        check_coefficients(f, cfg, spec, checks)
        if recompute_rows:
            rows = np.linspace(0, spec.n_rows - 1, min(recompute_rows, spec.n_rows), dtype=int)
            check_recomputed(f, cfg, spec, rows, checks, generator)
    return {'passed': all(check['passed'] for check in checks.values()), 'checks': checks}


def check_checksums(path, spec):
    """Compare a file with the checksums recorded in its provenance sidecar."""
    from generate import checksums, sidecars
    recorded = json.loads(sidecars(path)[0].read_text())['checksums']
    return {'passed': checksums(path, spec) == recorded, 'file_sha256': recorded['file_sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--product', action='append')
    parser.add_argument('--select', action='append', metavar='VERSION:NM', help='only this pupil and wavelength')
    parser.add_argument('--recompute-rows', type=int, default=2)
    parser.add_argument('-o', '--report', type=Path)
    args = parser.parse_args()

    from generate import parse_selection
    cfg = workflow.load_config(args.config)
    workflow.check_pins(cfg)
    report, passed = {}, True
    for spec in workflow.plan(cfg, args.product, parse_selection(args.select)):
        path = args.output_dir / spec.relative_path
        if not path.exists():
            report[spec.dataset_id] = {'passed': False, 'error': f'missing {spec.relative_path}'}
            passed = False
            print(f'MISSING {spec.relative_path}')
            continue
        result = validate_dataset(path, cfg, spec, recompute_rows=args.recompute_rows)
        result['checks']['checksums_match_provenance'] = check_checksums(path, spec)
        result['passed'] = result['passed'] and result['checks']['checksums_match_provenance']['passed']
        report[spec.dataset_id] = result
        passed &= result['passed']
        failed = [k for k, v in result['checks'].items() if not v['passed']]
        print(f"{'ok  ' if result['passed'] else 'FAIL'} {spec.dataset_id}" + (f'  failed: {failed}' if failed else ''))
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + '\n')
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
