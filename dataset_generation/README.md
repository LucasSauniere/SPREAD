# PSF dataset generation

Generates the monochromatic Newtonian-telescope PSF datasets used by SPREAD, from a versioned config, with PSFcraft as a pinned dependency.

**A run makes new samples.** The 2024 datasets were drawn without a seed, so their samples cannot be regenerated. This workflow reproduces their *configuration*: same optics, same distribution, and the same PSF for the same coefficients. The published dataset remains rows of the surviving 2024 files.

## Quick start

Requires [pixi](https://pixi.sh). The environment is locked in `pixi.lock` and runs on CPU only. It is separate from the SPREAD environment because PSFcraft needs Python ≥ 3.11 and SPREAD uses Python 3.10. Run from the repository root:

```bash
RUN="pixi run --manifest-path dataset_generation/pixi.toml"

# Tests (about 1.5 minutes)
$RUN pytest -q -W ignore dataset_generation/test_workflow.py

# Tiny smoke run: 20 PSFs, 2 pupils (about 1 minute)
$RUN python -W ignore dataset_generation/generate.py dataset_generation/configs/smoke.yaml --output-dir /tmp/psf-smoke
$RUN python -W ignore dataset_generation/validate.py dataset_generation/configs/smoke.yaml --output-dir /tmp/psf-smoke

# See what a production config would do, without writing anything
$RUN python dataset_generation/generate.py dataset_generation/configs/paper_v1.yaml --output-dir /data/psf --dry-run
```

`-W ignore` hides `SyntaxWarning`s printed by poppy 1.1.1 on Python 3.12. They are harmless.

To generate one dataset, or all of them:

```bash
CONFIG=dataset_generation/configs/paper_v1.yaml
$RUN python -W ignore dataset_generation/generate.py $CONFIG --output-dir /data/psf --product release-subset --select 1_3:1000
$RUN python -W ignore dataset_generation/generate.py $CONFIG --output-dir /data/psf --product parent --skip-existing
```

Options: `--product` and `--select VERSION:NM` can be repeated, and `validate.py` takes the same two, so it can check a partial run. `--workers N` defaults to CPUs − 1. `--skip-existing` continues an interrupted sweep.

## Cost

Measured rates:

- 56-core Xeon E5-2680 v4 server, 48 workers: one 10,000-PSF `release-subset` file in 354 s, about 28 PSF/s;
- 6-core, 12-thread laptop CPU (i5-11500H), 11 workers: 1000 PSFs at about 7 PSF/s.

Everything else in the table is extrapolated from these rates. No 100,000-PSF run has been done with this workflow. The 2024 run took 2.3–2.9 h per parent file on an unrecorded host.

| Product | PSFs | Arrays | One file, server / laptop | All 40 files, one server |
|---|---|---|---|---|
| `release-subset` | 10,000 | 84 MB | 6 min (measured) / about 25 min | 3.4 GB, about 4 h |
| `parent` | 100,000 | 13.9 GB | about 1 h / about 4 h | 558 GB, about 40 h |

The writer streams rows to disk, so memory use does not grow with the array sizes.

## What is pinned

| Item | Value | Where |
|---|---|---|
| PSFcraft | `09b6cee` (`main`, package version 1.0.0) | `pixi.toml`, config; checked at run time |
| poppy | **1.1.1** | `pixi.toml`, config; checked at run time |
| Everything else | exact versions | `pixi.toml`, `pixi.lock` |

**Do not raise the poppy pin.** From poppy 1.1.2, `Instrument.calc_psf` calls `get_optical_system()`. PSFcraft overrides only the older `_get_optical_system()`, so the Zernike term never joins the optical system. Every PSF then equals the unaberrated PSF, regardless of its coefficients, and nothing raises an error. `workflow.check_optics` refuses to run in that state. This was reproduced with poppy 1.1.2 (numpy 1.26 and 2.4) and 1.2.0 (numpy 2.5).

`09b6cee` differs from tag `v1.0.0` in one package line, a `matplotlib.cm.get_cmap` call removed from recent matplotlib, so `v1.0.0` needs an older matplotlib to import.

## Configuration

`configs/paper_v1.yaml` holds every physical value. All keys are required and unknown keys are rejected, so nothing falls back to a PSFcraft default.

| Value | How it reaches PSFcraft |
|---|---|
| radii, optics version, PSF size, N, budget, wavelength, oversampling | `PSF_Generator` arguments |
| field of view | `PSF_Generator(fov_arcsec=size × pixel scale)` |
| pixel scale | `generator.obj.pixelscale`, a public attribute. There is no argument for it and `NewtonianTelescope.__init__` sets 0.298, so it is set after construction. Checked against `PIXELSCL` in the output header. |
| strut width | **Cannot be set through `PSF_Generator`.** The config records the expected value, which is checked against the built pupil. |

`v1_7` keeps its historical geometry: 7 struts at 0°, 51°, …, 306°, leaving one 54° gap. It is not 7-fold symmetric, and it must stay this way to match the 2024 data.

### Dataset IDs

Each config entry maps to a manifest ID. A run's own ID adds the config and seed, so new samples never carry the bare ID of the 2024 data:

| Product | Configuration ID (in `release/datasets/manifest.yaml`) | ID of a run |
|---|---|---|
| `parent` | `psfcraft-nt-v1_3-n32-j28-w1000nm-p1e5` | `psfcraft-nt-v1_3-n32-j28-w1000nm-p1e5+paper_v1.seed20240326` |
| `release-subset` | `spread-nt-v1_3-n32-j28-w1000nm-s10k` | `spread-nt-v1_3-n32-j28-w1000nm-s10k+paper_v1.seed20240326` |

The subset is every 10th parent row, without the oversampled array. Both products use the same seed, so a subset holds exactly rows `0::10` of the parent from the same config. It does not need the parent to be generated first.

## Seeds and determinism

- Dataset seed: `SeedSequence([base_seed, n_supports, wavelength_nm]).generate_state(1)[0]`.
- Coefficients come from PSFcraft's `generate_coefficients` on numpy's legacy global RNG, seeded in the parent process. numpy keeps that stream frozen.
- PSFs are a deterministic function of the coefficients and use no RNG.

Verified here: on one machine, 1 and 2 workers give byte-identical HDF5 files, as do repeated runs with 11 workers (laptop i5-11500H and mardec node Xeon E5-2680 v4). This needs one OpenBLAS thread per process, which `generate.py` enforces: with threaded BLAS the PSFs change by up to 4e-16 of peak with the thread count. Across machines, the same config gives byte-identical coefficients, and PSFs within 1.8e-15 of peak (smoke config, laptop i5-11500H vs Xeon E5-2680 v4). Not promised: identical PSF bytes on other hardware or library versions, where PSFs differ by rounding (next section). Provenance sidecars change between runs because they hold timestamps and the host name.

## Outputs

```text
OUTPUT_DIR/<product>/PSFCraft/NewtonianTelescope/v1_3/<name>.hdf5
                                                      <name>.hdf5.provenance.json
                                                      <name>.hdf5.sha256
```

Setting SPREAD's data root to `OUTPUT_DIR/parent` gives the directory layout its loader expects (read from `spread/data_utils.py`; tested with PSFcraft's own `PSF_Reader`, not yet with SPREAD's). `<name>` follows PSFcraft (`NewtonianTelescope_v1_3_N32_P1e5_J28_ChM_W1000nm`). Subsets add `_stride10`.

The run stops before computing anything if any planned output already exists, and output is first written to a temporary name and linked into place only after validation. It never calls `PSF_Generator.write_database_hdf5`, which deletes existing files without asking.

**HDF5 layout.** The 2024 layout is kept, so existing readers work, with these additions:

| Path | Shape, type | Notes |
|---|---|---|
| `DATA/all_psfs` | (N, 32, 32) f8 | fraction of the total intensity at the first optical plane |
| `DATA/all_psfs_oversamp` | (N, 128, 128) f8 | `parent` only |
| `DATA/all_weights` | (N, 28) f8 | metres of OPD; column k is Noll j = k + 1 |
| `DATA/parent_row` | (N,) i8 | **new**; row index in the parent draw |
| `METADATA/PSF_wo_aberration` | (128, 128) f4 | oversampled, aberration-free |
| `METADATA/wavelength` | scalar f8 | **unit attribute corrected to `m`**; the value was always in metres |
| `METADATA/{size_psf, n_orders, max_J, n_psfs, wfe_budget, chromatism}` | | as in 2024 |
| `METADATA/{optics_name, optics_version, optics_primary_radius, optics_secondary_radius}` | | as in PSFcraft files from 2024-05 |
| `METADATA/{n_supports, strut_width, pixelscale, fov, detector_oversampling, parent_n_psfs, stride, seed, base_seed, dataset_id, configuration_id, config_id, config_sha256, psfcraft_revision, poppy_version}` | | **new** |

The provenance sidecar records the full config text, seed derivation, PSFcraft and workflow revisions, all package versions, poppy backends, host, optics read-back, schema, checksums and validation results. Content hashes use the definition in `release/tools/h5inspect.py`: SHA-256 of rows as little-endian float64, independent of the HDF5 layout.

## Validation

`generate.py` validates each file before publishing it, and `validate.py` repeats this later:

| Check | Fails when |
|---|---|
| `schema`, `metadata`, `sample_counts` | arrays, shapes, dtypes, config values or parent rows differ from the plan |
| `finite_values`, `non_negative_psfs` | any pixel is NaN, infinite or negative |
| `psf_normalization` | a PSF sum leaves [0.80, 1.0] (2024 files: 0.850–0.989) |
| `oversampled_rebins_to_detector` | binning the oversampled PSF does not give the detector PSF |
| `psfs_depend_on_coefficients` | rows are identical, or equal the unaberrated PSF |
| `coefficient_bounds` | \|w_j\| > B_j, or piston ≠ 0 |
| `coefficient_uniformity` | per-mode Kolmogorov–Smirnov test rejects U(−B_j, +B_j) at α = 10⁻³, Bonferroni-corrected. **It has little power at smoke sizes**; meaningful from about 1000 samples. |
| `coefficients_match_recorded_seed` | a fresh draw from the stored seed differs from the stored coefficients |
| `psfs_recomputed_from_coefficients` | a recomputed PSF differs by more than the tolerance |
| `checksums_match_provenance` (`validate.py` only) | the file changed after generation |

## Equivalence with the 2024 data (D-11)

`compare_with_parents.py` recomputes PSFs from coefficients stored in the original files and compares them with the PSFs stored next to them. It reads only those rows.

```bash
$RUN python -W ignore dataset_generation/compare_with_parents.py dataset_generation/configs/paper_v1.yaml --data-root DIR -o report.json
```

A small fixture from a stored row also covers this in the tests, without the data files.
