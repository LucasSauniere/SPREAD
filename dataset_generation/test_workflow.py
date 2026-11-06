"""Behaviour tests of the generation workflow. Run: pixi run pytest (about one minute on a laptop).

The module fixture runs the real command line on configs/smoke.yaml. Set SPREAD_RELEASE_MANIFEST to
release/datasets/manifest.yaml to also check the dataset IDs against the manifest.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# As in generate.py: one BLAS thread, so that the upstream writer run in this process gives the same
# bytes as generate.py (OpenBLAS rounding depends on its thread count). Must precede the numpy import.
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'

import h5py
import numpy as np
import pytest
import yaml
from scipy import special

import validate
import workflow

HERE = Path(__file__).resolve().parent
PAPER = HERE / 'configs' / 'paper_v1.yaml'
SMOKE = HERE / 'configs' / 'smoke.yaml'
PAPER_BUDGET = [0] + [100] * 2 + [50] * 3 + [36] * 4 + [18] * 5 + [9] * 6 + [5] * 7


def run_cli(script, *args):
    return subprocess.run([sys.executable, '-W', 'ignore', str(HERE / script), *map(str, args)],
                          capture_output=True, text=True)


@pytest.fixture(scope='module')
def smoke_cfg():
    return workflow.load_config(SMOKE)


@pytest.fixture(scope='module')
def paper_cfg():
    return workflow.load_config(PAPER)


@pytest.fixture(scope='module')
def smoke_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp('smoke')
    done = run_cli('generate.py', SMOKE, '--output-dir', out, '--workers', 2)
    assert done.returncode == 0, done.stderr
    return out


def spec_of(cfg, product, version='1_3'):
    return next(s for s in workflow.plan(cfg, [product]) if s.version == version)


# ── configuration ────────────────────────────────────────────────────────────

def test_paper_config_holds_the_d11_values(paper_cfg):
    assert paper_cfg.detector == {'pixelscale_arcsec': 0.05, 'size_px': 32, 'oversampling': 4}
    assert paper_cfg.optics['primary_radius_m'] == 0.5 and paper_cfg.optics['secondary_radius_m'] == 0.1
    assert paper_cfg.optics['versions'] == [f'1_{n}' for n in range(8)]
    assert paper_cfg.source['wavelengths_m'] == [2e-7, 4e-7, 6e-7, 8e-7, 1e-6]  # exact stored floats
    assert paper_cfg.aberrations['wfe_budget_nm'] == PAPER_BUDGET
    assert paper_cfg.sampling['n_psfs'] == 100000


def test_plan_maps_every_config_to_its_manifest_id_scheme(paper_cfg):
    specs = workflow.plan(paper_cfg)
    assert len(specs) == 80 and len({s.dataset_id for s in specs}) == 80
    parent = spec_of(paper_cfg, 'parent')
    assert parent.n_rows == 100000 and parent.store_oversampled
    assert parent.relative_path.endswith('v1_3/NewtonianTelescope_v1_3_N32_P1e5_J28_ChM_W200nm.hdf5')
    assert parent.configuration_id == 'psfcraft-nt-v1_3-n32-j28-w200nm-p1e5'
    subset = spec_of(paper_cfg, 'release-subset')
    assert subset.n_rows == 10000 and not subset.store_oversampled
    assert subset.configuration_id == 'spread-nt-v1_3-n32-j28-w200nm-s10k'
    assert subset.seed == parent.seed
    assert '+paper_v1.seed' in subset.dataset_id  # a regeneration never takes the bare ID of the 2024 data


@pytest.mark.skipif('SPREAD_RELEASE_MANIFEST' not in os.environ, reason='manifest lives in the coordination workspace')
def test_configuration_ids_exist_in_manifest(paper_cfg):
    manifest = yaml.safe_load(Path(os.environ['SPREAD_RELEASE_MANIFEST']).read_text())
    released = {a['id'] for a in manifest['artifacts']}
    parents = {a['parent']['id'] for a in manifest['artifacts']}
    assert {s.configuration_id for s in workflow.plan(paper_cfg, ['release-subset'])} == released
    assert {s.configuration_id for s in workflow.plan(paper_cfg, ['parent'])} == parents


def test_seeds_differ_between_datasets(paper_cfg):
    seeds = {s.seed for s in workflow.plan(paper_cfg, ['parent'])}
    assert len(seeds) == 40


@pytest.mark.parametrize('edit, message', [
    (lambda c: c['detector'].pop('pixelscale_arcsec'), 'missing keys'),
    (lambda c: c['detector'].update(pixel_scale=0.05), 'unknown keys'),
    (lambda c: c['source'].update(wavelengths_m=[1000]), 'floats in metres'),
    (lambda c: c['optics'].update(versions=['2']), 'unsupported optics version'),
    (lambda c: c['products']['parent'].update(stride=0), 'stride'),
    (lambda c: c.update(extra=1), 'unknown keys'),
])
def test_bad_configs_are_rejected(tmp_path, edit, message):
    raw = yaml.safe_load(SMOKE.read_text())
    edit(raw)
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(workflow.ConfigError, match=message):
        workflow.load_config(path)


# ── optics and pupil geometry ───────────────────────────────────────────────

def test_filename_matches_upstream_builder(smoke_cfg):
    generator = workflow.build_generator(smoke_cfg, '1_3', 1e-6)
    generator.filename_builder('.hdf5')
    assert generator.filename_psfs == f"{workflow.parent_file_stem(smoke_cfg, '1_3', 1000)}.hdf5"


@pytest.mark.parametrize('version', [f'1_{n}' for n in range(8)])
def test_optics_read_back_for_every_pupil(paper_cfg, version):
    readback = workflow.check_optics(paper_cfg, workflow.build_generator(paper_cfg, version, 1e-6))
    assert readback['pixelscale_arcsec'] == pytest.approx(0.05)
    assert len(readback['strut_widths_m']) == int(version[-1])


def test_pupil_v1_7_has_seven_struts_with_the_historical_gap(paper_cfg):
    """Q-07: the poppy input holds 8 angles, 7 widths. Rendered: 7 struts and one 54 degree gap."""
    readback = workflow.check_optics(paper_cfg, workflow.build_generator(paper_cfg, '1_7', 1e-6))
    assert readback['strut_angles_deg'] == [0, 51, 102, 153, 204, 255, 306]


def test_guard_refuses_a_wrong_pixel_scale(paper_cfg):
    generator = workflow.build_generator(paper_cfg, '1_3', 1e-6)
    generator.obj.pixelscale = 0.298
    with pytest.raises(RuntimeError, match='pixel scale'):
        workflow.check_optics(paper_cfg, generator)


def test_guard_refuses_dropped_aberrations(paper_cfg, monkeypatch):
    generator = workflow.build_generator(paper_cfg, '1_3', 1e-6)
    constant = workflow.compute_psf(generator, [0.])
    monkeypatch.setattr(workflow, 'compute_psf', lambda *_: constant)
    with pytest.raises(RuntimeError, match='dropped'):
        workflow.check_optics(paper_cfg, generator)


def test_coefficients_change_the_psf_as_a_function_of_their_sign(paper_cfg):
    """Regression of poppy >= 1.1.2: odd modes must break the PSF symmetry, and flip with their sign."""
    generator = workflow.build_generator(paper_cfg, '1_0', 1e-6)
    coma = np.zeros(28)
    coma[7] = 50e-9  # Noll j = 8
    plus = workflow.compute_psf(generator, coma)[1]
    minus = workflow.compute_psf(generator, -coma)[1]
    flat = workflow.compute_psf(generator, [0.])[1]
    assert np.abs(plus - flat).max() > 0.01 * flat.max()
    assert np.abs(plus - minus).max() > 0.01 * flat.max()


@pytest.mark.parametrize('wavelength_m', [2e-7, 1e-6])
def test_unaberrated_psf_matches_the_analytic_annular_aperture(paper_cfg, wavelength_m):
    """Diffraction theory with no free parameter: tests pixel scale, wavelength, radii and flux units.

    Normalized to unit energy at the pupil, the per-pixel intensity is
    (pi/4) D^2 (1 - e^2) (pixel/lambda)^2 [(A(x) - e^2 A(e x)) / (1 - e^2)]^2, A(x) = 2 J1(x) / x.
    The tolerance covers the discretized pupil (measured 7e-4 of the peak).
    """
    generator = workflow.build_generator(paper_cfg, '1_0', wavelength_m)
    oversampled = workflow.compute_psf(generator, [0.])[0]
    diameter = 2 * paper_cfg.optics['primary_radius_m']
    obscuration = paper_cfg.optics['secondary_radius_m'] / paper_cfg.optics['primary_radius_m']
    pixel = np.deg2rad(paper_cfg.detector['pixelscale_arcsec'] / paper_cfg.detector['oversampling'] / 3600)
    side = oversampled.shape[0]
    centres = (np.arange(side) + 0.5 - side / 2) * pixel
    x = np.pi * diameter * np.hypot(*np.meshgrid(centres, centres)) / wavelength_m
    airy = lambda y: 2 * special.j1(y) / y
    amplitude = (airy(x) - obscuration ** 2 * airy(obscuration * x)) / (1 - obscuration ** 2)
    expected = np.pi / 4 * diameter ** 2 * (1 - obscuration ** 2) * (pixel / wavelength_m) ** 2 * amplitude ** 2
    assert np.abs(oversampled - expected).max() <= 2e-3 * expected.max()


def test_flux_is_conserved_by_detector_rebinning(paper_cfg):
    generator = workflow.build_generator(paper_cfg, '1_3', 1e-6)
    oversampled, detector = workflow.compute_psf(generator, 1e-9 * np.array(PAPER_BUDGET, float))
    assert oversampled.reshape(32, 4, 32, 4).sum(axis=(1, 3)) == pytest.approx(detector, rel=1e-12)
    assert 0.8 < detector.sum() < 1


def test_reproduces_a_stored_2024_row(paper_cfg):
    """D-11 regression without the data mount. The full test is compare_with_parents.py."""
    fixture = json.loads((HERE / 'fixtures' / 'parent_row_v1_3_w1000nm_row10.json').read_text())
    generator = workflow.build_generator(paper_cfg, fixture['optics_version'], fixture['wavelength_m'])
    psf = workflow.compute_psf(generator, np.array(fixture['coefficients_m']))[1]
    start, stop = fixture['central_slice']
    tolerance = paper_cfg.acceptance['recompute_rel_tol'] * fixture['peak']
    assert np.abs(psf[start:stop, start:stop] - np.array(fixture['central_pixels'])).max() <= tolerance
    assert abs(psf.max() - fixture['peak']) <= tolerance
    assert abs(psf.sum() - fixture['sum']) <= 32 * tolerance


# ── draws and determinism ───────────────────────────────────────────────────

def test_draws_are_seeded_and_a_shorter_run_is_a_prefix(smoke_cfg, paper_cfg):
    spec = spec_of(smoke_cfg, 'parent')
    first = workflow.draw_coefficients(smoke_cfg, spec)
    assert np.array_equal(first, workflow.draw_coefficients(smoke_cfg, spec))
    other = spec_of(smoke_cfg, 'parent', '1_7')
    assert not np.array_equal(first, workflow.draw_coefficients(smoke_cfg, other))
    longer = workflow.draw_coefficients(smoke_cfg, type(spec)(**{**spec.__dict__, 'n_parent': 40}))
    assert np.array_equal(first, longer[:20])


def test_draw_stream_is_pinned_to_known_values(smoke_cfg):
    """numpy keeps the legacy stream frozen. A change here means new draws differ from recorded runs."""
    spec = spec_of(smoke_cfg, 'parent')
    assert spec.seed == 14155013
    row = workflow.draw_coefficients(smoke_cfg, spec)[0]
    assert row[0] == 0
    assert row[1] == 2.313370910268041e-09



def test_generation_is_byte_identical_for_any_worker_count(tmp_path, smoke_dir, smoke_cfg):
    args = ('--select', '1_3:1000', '--product', 'parent')
    assert run_cli('generate.py', SMOKE, '--output-dir', tmp_path / 'one', '--workers', 1, *args).returncode == 0
    relative = spec_of(smoke_cfg, 'parent').relative_path
    assert (tmp_path / 'one' / relative).read_bytes() == (smoke_dir / relative).read_bytes()


def test_subset_rows_are_identical_to_parent_rows(smoke_dir, smoke_cfg):
    parent, subset = spec_of(smoke_cfg, 'parent'), spec_of(smoke_cfg, 'release-subset')
    with h5py.File(smoke_dir / parent.relative_path) as p, h5py.File(smoke_dir / subset.relative_path) as s:
        rows = s['DATA/parent_row'][()]
        assert rows.tolist() == [0, 5, 10, 15]
        assert np.array_equal(p['DATA/all_psfs'][rows], s['DATA/all_psfs'][()])
        assert np.array_equal(p['DATA/all_weights'][rows], s['DATA/all_weights'][()])
        assert 'all_psfs_oversamp' not in s['DATA']


def test_output_arrays_match_the_upstream_writer(tmp_path, smoke_dir, smoke_cfg):
    """Our writer must hold what PSF_Generator.write_database_hdf5 writes for the same seed."""
    spec = spec_of(smoke_cfg, 'parent')
    generator = workflow.build_generator(smoke_cfg, spec.version, spec.wavelength_m)
    generator.path = str(tmp_path)  # only touches this empty directory: the upstream writer deletes existing files
    np.random.seed(spec.seed)
    generator.write_database_hdf5()
    with h5py.File(tmp_path / generator.filename_psfs) as up, h5py.File(smoke_dir / spec.relative_path) as ours:
        for name in ('DATA/all_psfs', 'DATA/all_psfs_oversamp', 'DATA/all_weights', 'METADATA/PSF_wo_aberration',
                     'METADATA/wfe_budget', 'METADATA/wavelength', 'METADATA/size_psf', 'METADATA/n_psfs'):
            assert np.array_equal(up[name][()], ours[name][()]), name
        assert set(up['METADATA']) <= set(ours['METADATA'])
        assert not isinstance(ours['METADATA'].get('wavelength'), h5py.Group)


def test_output_is_readable_by_upstream_psf_reader(smoke_dir, smoke_cfg):
    """PSF_Reader loops over METADATA with [()], the same access as SPREAD's data_utils.py."""
    code = ("from psfcraft.utils import PSF_Reader;"
            f"r = PSF_Reader('{Path(spec_of(smoke_cfg, 'parent').relative_path).name}');"
            "p, w = r.get_psfs_weights(); print(p.shape, w.shape, r.chromatism)")
    env = {**os.environ, 'PSFCRAFT_DATA_DIR': str(smoke_dir / 'parent')}
    done = subprocess.run([sys.executable, '-W', 'ignore', '-c', code], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    assert '(20, 32, 32) (20, 28)' in done.stdout


# ── outputs and provenance ──────────────────────────────────────────────────

def test_provenance_records_what_produced_the_file(smoke_dir, smoke_cfg):
    spec = spec_of(smoke_cfg, 'parent')
    path = smoke_dir / spec.relative_path
    provenance = json.loads(Path(f'{path}.provenance.json').read_text())
    assert provenance['seed_policy']['dataset_seed'] == spec.seed
    assert provenance['config']['text'] == SMOKE.read_text()
    assert provenance['code']['psfcraft']['psfcraft_revision'] == smoke_cfg.generator['psfcraft_revision']
    assert any(p == 'poppy==1.1.1' for p in provenance['environment']['packages'])
    assert provenance['environment']['host']
    assert provenance['optics_readback']['pixelscale_arcsec'] == pytest.approx(0.05)
    assert provenance['validation']['passed']
    assert str(smoke_dir) not in json.dumps(provenance)  # no personal or machine-specific output path
    assert Path(f'{path}.sha256').read_text().split() == [provenance['checksums']['file_sha256'], path.name]


def test_content_hash_matches_the_manifest_definition(smoke_dir, smoke_cfg):
    spec = spec_of(smoke_cfg, 'parent')
    with h5py.File(smoke_dir / spec.relative_path) as f:
        expected = __import__('hashlib').sha256(f['DATA/all_weights'][()].astype('<f8').tobytes()).hexdigest()
        assert workflow.content_sha256(f['DATA/all_weights'], block_rows=3) == expected


def test_existing_outputs_are_never_overwritten(tmp_path, smoke_cfg):
    spec = spec_of(smoke_cfg, 'parent')
    target = tmp_path / spec.relative_path
    target.parent.mkdir(parents=True)
    target.write_bytes(b'precious')
    done = run_cli('generate.py', SMOKE, '--output-dir', tmp_path, '--select', '1_3:1000', '--product', 'parent')
    assert done.returncode == 3
    assert 'refusing to overwrite' in done.stderr
    assert target.read_bytes() == b'precious'
    # Three files make a complete dataset; a lone file also stops --skip-existing.
    skipped = run_cli('generate.py', SMOKE, '--output-dir', tmp_path, '--select', '1_3:1000', '--product', 'parent', '--skip-existing')
    assert skipped.returncode == 3 and target.read_bytes() == b'precious'


def test_validate_select_checks_only_the_selected_datasets(tmp_path):
    args = ('--select', '1_3:1000', '--product', 'release-subset')
    assert run_cli('generate.py', SMOKE, '--output-dir', tmp_path, *args).returncode == 0
    assert run_cli('validate.py', SMOKE, '--output-dir', tmp_path).returncode == 1  # the rest is missing
    done = run_cli('validate.py', SMOKE, '--output-dir', tmp_path, *args)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count('ok  ') == 1 and 'MISSING' not in done.stdout


def test_rerun_with_skip_existing_leaves_complete_datasets_alone(smoke_dir):
    before = {p: p.stat().st_mtime_ns for p in smoke_dir.rglob('*') if p.is_file()}
    done = run_cli('generate.py', SMOKE, '--output-dir', smoke_dir, '--skip-existing')
    assert done.returncode == 0, done.stderr
    assert before == {p: p.stat().st_mtime_ns for p in smoke_dir.rglob('*') if p.is_file()}


def test_dry_run_touches_nothing_and_output_dir_is_required(tmp_path):
    out = tmp_path / 'not-created'
    done = run_cli('generate.py', PAPER, '--output-dir', out, '--dry-run')
    assert done.returncode == 0, done.stderr
    assert not out.exists()
    assert '80 of 80 datasets' in done.stdout
    assert run_cli('generate.py', PAPER, '--dry-run').returncode == 2


def test_partial_file_is_not_left_behind(smoke_dir):
    assert not list(smoke_dir.rglob('*.partial-*'))


# ── the validator must catch real defects ───────────────────────────────────

def corrupt_and_validate(smoke_dir, tmp_path, cfg, edit, product='parent'):
    spec = spec_of(cfg, product)
    copy = tmp_path / 'copy.hdf5'
    shutil.copy(smoke_dir / spec.relative_path, copy)
    with h5py.File(copy, 'r+') as f:
        edit(f)
    return validate.validate_dataset(copy, cfg, spec, recompute_rows=2)


def failing(result):
    return {name for name, check in result['checks'].items() if not check['passed']}


def test_validator_passes_untouched_output(smoke_dir, tmp_path, smoke_cfg):
    assert corrupt_and_validate(smoke_dir, tmp_path, smoke_cfg, lambda f: None)['passed']


def _set(f, name, row, value):
    data = f[name][()]
    data[row] = value
    f[name][...] = data


@pytest.mark.parametrize('edit, expected', [
    (lambda f: _set(f, 'DATA/all_psfs', 3, np.nan), 'finite_values'),
    (lambda f: f['DATA/all_psfs'].write_direct(-f['DATA/all_psfs'][()]), 'non_negative_psfs'),
    (lambda f: f['DATA/all_psfs'].write_direct(2 * f['DATA/all_psfs'][()]), 'psf_normalization'),
    (lambda f: f['DATA/all_psfs'].write_direct(0.5 * f['DATA/all_psfs'][()]), 'psf_normalization'),
    (lambda f: _set(f, 'DATA/all_psfs', 0, f['DATA/all_psfs'][1]), 'psfs_recomputed_from_coefficients'),
    (lambda f: _set(f, 'DATA/all_psfs', 1, f['DATA/all_psfs'][0]), 'psfs_depend_on_coefficients'),
    (lambda f: _set(f, 'DATA/all_psfs_oversamp', 2, 0), 'oversampled_rebins_to_detector'),
    (lambda f: _set(f, 'DATA/all_weights', 4, 1e-6), 'coefficient_bounds'),
    (lambda f: f['DATA/all_weights'].write_direct(np.roll(f['DATA/all_weights'][()], 1, axis=0)), 'coefficients_match_recorded_seed'),
    (lambda f: f['METADATA/pixelscale'].write_direct(np.array(0.298)), 'metadata'),
    (lambda f: f['METADATA/wfe_budget'].write_direct(np.zeros(28, dtype=np.int64)), 'metadata'),
    (lambda f: _set(f, 'DATA/parent_row', 1, 7), 'sample_counts'),
])
def test_validator_catches(smoke_dir, tmp_path, smoke_cfg, edit, expected):
    assert expected in failing(corrupt_and_validate(smoke_dir, tmp_path, smoke_cfg, edit))


def uniformity_of(weights, cfg, spec):
    checks = {}
    with h5py.File('in-memory.hdf5', 'w', driver='core', backing_store=False) as f:
        f['DATA/all_weights'] = weights
        validate.check_coefficients(f, cfg, spec, checks)
    return checks['coefficient_uniformity']['passed'], checks['coefficient_bounds']['passed']


def test_uniformity_check_has_power_at_a_real_sample_size(smoke_cfg):
    """At N = 2000 the check separates U(-B, +B) from in-bound non-uniform draws. At N = 20 it cannot."""
    base = spec_of(smoke_cfg, 'parent')
    spec = type(base)(**{**base.__dict__, 'n_parent': 2000})
    good = workflow.draw_coefficients(smoke_cfg, spec)
    assert uniformity_of(good, smoke_cfg, spec) == (True, True)
    assert uniformity_of(0.9 * good, smoke_cfg, spec) == (False, True)
    triangular = np.sign(good) * np.abs(good) ** 2 / (1e-9 * np.maximum(smoke_cfg.aberrations['wfe_budget_nm'], 1))
    assert uniformity_of(triangular, smoke_cfg, spec) == (False, True)


def test_validator_catches_all_psfs_identical(smoke_dir, tmp_path, smoke_cfg):
    """What a dataset looks like when aberrations are dropped: every row is the unaberrated PSF."""
    def make_unaberrated(f):
        fine = f['METADATA/PSF_wo_aberration'][()].astype(float)
        f['DATA/all_psfs'][...] = fine.reshape(32, 4, 32, 4).sum(axis=(1, 3))
        f['DATA/all_psfs_oversamp'][...] = fine
    assert 'psfs_depend_on_coefficients' in failing(corrupt_and_validate(smoke_dir, tmp_path, smoke_cfg, make_unaberrated))


def test_validator_catches_a_wrong_row_count(smoke_dir, tmp_path, smoke_cfg):
    def shrink(f):
        data = f['DATA/all_psfs'][:-1]
        del f['DATA/all_psfs']
        f['DATA'].create_dataset('all_psfs', data=data)
    assert 'schema' in failing(corrupt_and_validate(smoke_dir, tmp_path, smoke_cfg, shrink))


def test_validate_cli_detects_a_modified_file(tmp_path, smoke_dir, smoke_cfg):
    out = tmp_path / 'copy'
    shutil.copytree(smoke_dir, out)
    assert run_cli('validate.py', SMOKE, '--output-dir', out).returncode == 0
    target = out / spec_of(smoke_cfg, 'parent').relative_path
    with h5py.File(target, 'r+') as f:
        f['METADATA'].create_dataset('note', data='edited')
    done = run_cli('validate.py', SMOKE, '--output-dir', out)
    assert done.returncode == 1 and 'checksums_match_provenance' in done.stdout
