#!/usr/bin/env python3
"""Generate PSF datasets from a versioned config. Existing outputs are never overwritten.

    generate.py CONFIG --output-dir DIR [--product NAME]... [--select VERSION:NM]...
                [--workers N] [--dry-run] [--skip-existing]

Each dataset produces FILE.hdf5, FILE.hdf5.provenance.json and FILE.hdf5.sha256 (sha256sum format).
See README.md.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

# OpenBLAS results change in the last bit with its thread count (up to 4e-16 of the PSF peak on a
# 56-core Xeon E5-2680 v4), so every process, workers included, uses one BLAS thread. Output then does
# not depend on --workers. This must run before numpy is imported.
BLAS_THREADS = '1'
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = BLAS_THREADS

import h5py
import numpy as np

import workflow
from validate import validate_dataset


def sidecars(path):
    return Path(f'{path}.provenance.json'), Path(f'{path}.sha256')


def repository_state():
    """Commit of the repository holding this workflow, and whether its working tree is modified."""
    here = Path(__file__).resolve().parent
    def git(*args):
        return subprocess.run(['git', '-C', str(here), *args], capture_output=True, text=True, check=True).stdout
    try:
        return {'revision': git('rev-parse', 'HEAD').strip(),
                'modified': bool(git('status', '--porcelain', '--', '.').strip())}
    except (OSError, subprocess.CalledProcessError):
        return {'revision': 'unknown', 'modified': None}


def environment():
    import poppy
    from poppy import accel_math
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'host': platform.node(),
        'blas_threads': int(BLAS_THREADS),
        'packages': sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()),
        'poppy_conf': {key: getattr(poppy.conf, key) for key in ('use_fftw', 'use_mkl', 'use_numexpr', 'double_precision')},
        'poppy_active_backends': {name: getattr(accel_math, f'_USE_{name}') for name in ('FFTW', 'MKL', 'NUMEXPR', 'CUPY', 'OPENCL')},
    }


_worker_generator = None


def _init_worker(cfg, version, wavelength_m):
    global _worker_generator
    _worker_generator = workflow.build_generator(cfg, version, wavelength_m)


def _compute_row(coefficients):
    return workflow.compute_psf(_worker_generator, coefficients)


def psf_rows(cfg, spec, coefficients, workers):
    """Yield (oversampled, detector) in row order. PSFs are computed from the coefficients alone."""
    if workers <= 1:
        _init_worker(cfg, spec.version, spec.wavelength_m)
        yield from map(_compute_row, coefficients)
        return
    # Workers inherit the one-BLAS-thread environment set above; on 12 threads this was also about 30%
    # faster than threaded BLAS. spawn, so that workers inherit no other state, whatever the platform default.
    context = multiprocessing.get_context('spawn')
    with context.Pool(workers, _init_worker, (cfg, spec.version, spec.wavelength_m)) as pool:
        yield from pool.imap(_compute_row, coefficients, chunksize=8)


def _scalar(group, name, value, unit=None):
    dataset = group.create_dataset(name, data=value)
    if unit:
        dataset.attrs['unit'] = unit


def write_dataset(path, cfg, spec, generator, coefficients, workers):
    """Write one HDF5 file row by row. Holds only one row at a time, unlike write_database_hdf5."""
    size, oversampling = cfg.detector['size_px'], cfg.detector['oversampling']
    budget = cfg.aberrations['wfe_budget_nm']
    unaberrated, _ = workflow.compute_psf(generator, [0.])

    with h5py.File(path, 'w') as f:
        meta = f.create_group('METADATA')
        # Fields of the 2024 and PSFcraft files, so that existing readers keep working (flat, no subgroup).
        meta.create_dataset('PSF_wo_aberration', data=unaberrated.astype(np.float32))
        _scalar(meta, 'size_psf', size, 'pixels')
        _scalar(meta, 'n_orders', len(budget), 'Noll index')
        _scalar(meta, 'max_J', len(budget), 'Noll index')
        _scalar(meta, 'n_psfs', spec.n_rows)
        _scalar(meta, 'wfe_budget', budget, 'nanometers')
        _scalar(meta, 'chromatism', 'mono')
        _scalar(meta, 'wavelength', spec.wavelength_m, 'm')  # the 2024 files say 'nanometers' (R-11)
        _scalar(meta, 'optics_name', cfg.optics['name'], 'str')
        _scalar(meta, 'optics_version', spec.version, 'str')
        _scalar(meta, 'optics_primary_radius', cfg.optics['primary_radius_m'], 'm')
        _scalar(meta, 'optics_secondary_radius', cfg.optics['secondary_radius_m'], 'm')
        # Fields the 2024 files lack (R-11). Values are stable for a given config and environment.
        _scalar(meta, 'n_supports', spec.n_supports)
        _scalar(meta, 'strut_width', cfg.optics['strut_width_m'], 'm')
        _scalar(meta, 'pixelscale', cfg.detector['pixelscale_arcsec'], 'arcsec/pixel')
        _scalar(meta, 'fov', cfg.fov_arcsec, 'arcsec')
        _scalar(meta, 'detector_oversampling', oversampling)
        _scalar(meta, 'parent_n_psfs', spec.n_parent)
        _scalar(meta, 'stride', spec.stride)
        _scalar(meta, 'seed', spec.seed)
        _scalar(meta, 'base_seed', cfg.sampling['base_seed'])
        _scalar(meta, 'dataset_id', spec.dataset_id)
        _scalar(meta, 'configuration_id', spec.configuration_id)
        _scalar(meta, 'config_id', cfg.config_id)
        _scalar(meta, 'config_sha256', cfg.sha256)
        _scalar(meta, 'psfcraft_revision', cfg.generator['psfcraft_revision'])
        _scalar(meta, 'poppy_version', cfg.generator['poppy_version'])

        data = f.create_group('DATA')
        weights = data.create_dataset('all_weights', data=coefficients)
        weights.attrs['unit'] = 'm'
        weights.attrs['convention'] = 'Noll, column k is j = k + 1'
        data.create_dataset('parent_row', data=np.arange(0, spec.n_parent, spec.stride, dtype=np.int64))
        psfs = data.create_dataset('all_psfs', shape=(spec.n_rows, size, size), dtype='f8')
        psfs.attrs['unit'] = 'fraction of the total intensity at the first optical plane'
        oversampled = None
        if spec.store_oversampled:
            side = size * oversampling
            oversampled = data.create_dataset('all_psfs_oversamp', shape=(spec.n_rows, side, side), dtype='f8')
            oversampled.attrs['unit'] = psfs.attrs['unit']

        report_every = max(1, spec.n_rows // 20)
        start = time.perf_counter()
        for row, (psf_oversampled, psf) in enumerate(psf_rows(cfg, spec, coefficients, workers)):
            psfs[row] = psf
            if oversampled is not None:
                oversampled[row] = psf_oversampled
            if (row + 1) % report_every == 0:
                print(f'  {row + 1}/{spec.n_rows} rows, {time.perf_counter() - start:.0f} s', flush=True)
        return time.perf_counter() - start


def describe_schema(path):
    schema = {}
    with h5py.File(path, 'r') as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                schema[name] = {'shape': list(obj.shape), 'dtype': str(obj.dtype), 'attrs': {k: str(v) for k, v in obj.attrs.items()}}
        f.visititems(visit)
    return schema


def checksums(path, spec):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(2 ** 24):
            digest.update(block)
    result = {'file_sha256': digest.hexdigest(), 'size_bytes': os.path.getsize(path)}
    with h5py.File(path, 'r') as f:
        names = ['all_psfs', 'all_weights'] + (['all_psfs_oversamp'] if spec.store_oversampled else [])
        result['content_sha256'] = {name: workflow.content_sha256(f['DATA'][name]) for name in names}
    return result


def generate_one(cfg, spec, output_dir, pins, workers, recompute_rows, arguments):
    final = output_dir / spec.relative_path
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(f'{final.name}.partial-{os.getpid()}')
    print(f'{spec.dataset_id}: {spec.n_rows} rows, seed {spec.seed}', flush=True)

    generator = workflow.build_generator(cfg, spec.version, spec.wavelength_m)
    readback = workflow.check_optics(cfg, generator)
    coefficients = workflow.draw_coefficients(cfg, spec)[::spec.stride]
    started = datetime.now(timezone.utc)
    try:
        elapsed = write_dataset(partial, cfg, spec, generator, coefficients, workers)
        validation = validate_dataset(partial, cfg, spec, recompute_rows=recompute_rows, generator=generator)
        if not validation['passed']:
            failed = [k for k, v in validation['checks'].items() if not v['passed']]
            raise RuntimeError(f'validation failed: {failed}')
        sums = checksums(partial, spec)
        schema = describe_schema(partial)
        # link() fails if the target exists, so even a concurrent run cannot be overwritten.
        os.link(partial, final)
    finally:
        partial.unlink(missing_ok=True)

    provenance_path, sha_path = sidecars(final)
    provenance = {
        'dataset_id': spec.dataset_id,
        'configuration_id': spec.configuration_id,
        'configuration_in_manifest': spec.in_manifest,
        'relation_to_manifest': ('same configuration as the manifest entry, with new seeded samples; '
                                 'not the 2024 samples' if spec.in_manifest else 'not a manifest dataset'),
        'file': final.name,
        'relative_path': spec.relative_path,
        'product': spec.product,
        'optics_version': spec.version,
        'wavelength_m': spec.wavelength_m,
        'n_rows': spec.n_rows,
        'n_parent': spec.n_parent,
        'stride': spec.stride,
        'seed_policy': {'base_seed': cfg.sampling['base_seed'], 'dataset_seed': spec.seed,
                        'derivation': 'SeedSequence([base_seed, n_supports, wavelength_nm]).generate_state(1)[0]',
                        'generator': 'numpy legacy RandomState via psfcraft.utils.generate_coefficients',
                        'determinism': 'PSF bytes verified repeatable on one machine only; see README.md'},
        'config': {'id': cfg.config_id, 'sha256': cfg.sha256, 'text': cfg.text},
        'code': {'psfcraft': pins, 'psfcraft_repository': cfg.generator['psfcraft_repository'],
                 'historical_revision_of_2024_run': cfg.generator['historical_revision'],
                 'workflow': repository_state()},
        'environment': environment(),
        'optics_readback': readback,
        'schema': schema,
        'checksums': sums,
        'validation': validation,
        'run': {'started_utc': started.isoformat(timespec='seconds'),
                'psf_seconds': round(elapsed, 2), 'workers': workers,
                'arguments': arguments},
    }
    with open(provenance_path, 'x') as f:
        json.dump(provenance, f, indent=1)
        f.write('\n')
    with open(sha_path, 'x') as f:
        f.write(f"{sums['file_sha256']}  {final.name}\n")
    print(f'  wrote {spec.relative_path}: {sums["size_bytes"]} B in {elapsed:.1f} s', flush=True)


def existing_outputs(output_dir, spec):
    final = output_dir / spec.relative_path
    return [p for p in (final, *sidecars(final)) if p.exists()]


def parse_selection(values):
    selection = set()
    for value in values or ():
        version, _, nm = value.partition(':')
        if not nm.isdigit():
            raise workflow.ConfigError(f'--select expects VERSION:NM, e.g. 1_3:1000, got {value!r}')
        selection.add((version, int(nm)))
    return selection or None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--product', action='append', help='product name from the config (default: all)')
    parser.add_argument('--select', action='append', metavar='VERSION:NM', help='only this pupil and wavelength')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--recompute-rows', type=int, default=2, help='PSF rows recomputed from stored coefficients as a check')
    parser.add_argument('--dry-run', action='store_true', help='print the plan; touch nothing and need no PSFcraft')
    parser.add_argument('--skip-existing', action='store_true', help='leave complete existing datasets alone instead of stopping')
    args = parser.parse_args()

    try:
        cfg = workflow.load_config(args.config)
        specs = workflow.plan(cfg, args.product, parse_selection(args.select))
    except workflow.ConfigError as error:
        parser.exit(2, f'config error: {error}\n')

    pending, conflicts = [], []
    for spec in specs:
        existing = existing_outputs(args.output_dir, spec)
        if len(existing) == 3 and args.skip_existing:
            print(f'skip existing {spec.relative_path}')
        elif existing:
            conflicts.extend(existing)
        else:
            pending.append(spec)

    total = sum(workflow.estimated_bytes(cfg, spec) for spec in pending)
    print(f'{cfg.config_id} ({cfg.sha256[:12]}): {len(pending)} of {len(specs)} datasets to generate, '
          f'about {total / 1e9:.3g} GB of arrays, in {args.output_dir}')
    if args.dry_run:
        for spec in pending:
            print(f'  {spec.dataset_id}  rows={spec.n_rows}  seed={spec.seed}  oversampled={spec.store_oversampled}  {spec.relative_path}')
    if conflicts:
        listing = '\n  '.join(str(path) for path in conflicts)
        parser.exit(3, f'refusing to overwrite (nothing was changed):\n  {listing}\n')
    if args.dry_run:
        return

    # Recorded in provenance, so without the output path, which may be personal.
    arguments = {'config': args.config.name, 'product': args.product, 'select': args.select, 'workers': args.workers,
                 'recompute_rows': args.recompute_rows, 'skip_existing': args.skip_existing}
    pins = workflow.check_pins(cfg)
    for spec in pending:
        generate_one(cfg, spec, args.output_dir, pins, args.workers, args.recompute_rows, arguments)


if __name__ == '__main__':
    main()
