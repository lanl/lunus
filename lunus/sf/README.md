# lunus.sf — differentiable structure factors and diffuse scattering

A PyTorch implementation of a **gemmi-like** engine: place atomic Gaussian
density onto a real-space grid → symmetrize → FFT → extract F(hkl), made
differentiable with respect to atomic fractional coordinates.

Gemmi-like rather than a clone — the density cutoff is tapered smoothly rather
than truncated hard, so that gradients are well behaved. See
[docs/design.md](docs/design.md) for what matches gemmi and what deliberately
does not.

The point is the gradients. On CPU, gemmi is faster per core (see
[docs/performance.md](docs/performance.md)); what this buys you is
`loss.backward()` reaching every atom in every configuration. Scaling the
result against experimental Bragg amplitudes is `scaling_torch.BraggScaler`,
the R-factor tool's scale fit as a library class; see
[docs/scaling-design.md](docs/scaling-design.md).

## Installing

`lunus.sf` installs as an ordinary Python package — **no cctbx build
required**. The repository root's `pyproject.toml` packages the pure-Python
tree (`lunus`, `lunus.sf`, `lunus.md`, `lunus.command_line`); the C library,
the command-line tools and the `lunus_ext` Boost extension are built
separately by SCons or libtbx and are unaffected by it.

```bash
pip install -e ".[sf]"        # numpy + torch + gemmi
pip install -e ".[sf,xtraj]"  # adds mdtraj, scipy, h5py for the MD pipeline
```

With **pixi**, the conda-forge stack supplies pytorch/gemmi/cctbx/mdtraj/mpi4py
and the project is installed on top of it — `[tool.pixi]` tables are already in
`pyproject.toml`, in a single environment so a plain `pixi run` works:

```bash
pixi install
pixi run test                    # the lunus.sf test suite
pixi run compare                 # both engines end to end, then compare
pixi shell                       # then: python -c "import lunus.sf"

cd lunus/sf/examples/compare_gemmi
pixi run bash run_xtraj.sh torch
```

cctbx is deliberately not a PyPI dependency: it installs far more reliably
from conda-forge, and `elements.py` needs only one of gemmi *or* cctbx.

### What needs what

numpy and torch for the core; **cctbx only for `xtraj.py` and the comparison
tools**; gemmi (or cctbx) for the scattering coefficients, and gemmi for the
parity checks. `lunus/__init__.py` loads the `lunus_ext` Boost extension
only when one of its names is first used, inside a `try/except`, precisely so
this stays true — code that genuinely needs `Process` or `LunusDIFFIMAGE`
still fails loudly, at first use. `import lunus` therefore never loads cctbx,
and gemmi may be imported before or after it (see `docs/bugfixes.md`).

## Importing

The public API is available from the package root, resolved lazily so a bare
`import lunus.sf` costs ~15 ms and does not import torch at all:

```python
from lunus.sf import structure_factors_batch, mean_and_diffuse
```

Submodules work too, if you prefer to be explicit:

```python
from lunus.sf.kernel_torch import build_element_kernels_torch
```

Working from a clone without installing also works, with the repository root
on `sys.path` — which a cctbx module build arranges for you, and which
`tests/conftest.py` does for the test suite.

## Quickstart

```bash
cd lunus/sf
python -m pytest tests/ -q                     # 222 passed, 4 skipped

PYTHONPATH=<repo root> python examples/example_usage.py       # forward + backward
mpirun -n 4 python examples/example_mpi_training.py           # MPI training step

cd examples/compare_gemmi                      # end-to-end vs gemmi
./run_xtraj.sh gemmi && ./run_xtraj.sh torch
python ../../tools/compare_icalc_mtz.py icalc_gemmi.mtz icalc_torch.mtz
# expect correlation 1.000000, R-factor 0.00002  (7FPV cell, d_min 0.9, cutoff 1e-4;
# measured 2026-10-30 on CPU, 10 frames, with the taper beginning at the threshold)
```

## Layout

### Library

| module | role |
|---|---|
| `elements.py` | Reads IT92 neutral-atom Cromer-Mann coefficients from gemmi or cctbx at run time. Stores no table of its own, so any element those libraries know works without a code change. |
| `kernel.py` | The real-space density kernel: reciprocal-space coefficients + effective B → the 5-Gaussian real-space form, derived from the closed-form Fourier transform of the Cromer-Mann sum (derivation in the module docstring). Also the per-atom (batched) variants. |
| `atom_order.py` | `selection_in_file_order()`: an iotbx atom selection as a mask in file order, the order `xray_structure_simple()`'s scatterers and an MD trajectory's rows are in. iotbx's hierarchy groups altlocs within a residue, so its own mask lands on the wrong atoms of a file whose altlocs are interleaved. numpy only; the iotbx object is passed in. Used by `xtraj.py` and the tools. |
| `nearest_waters.py` | The waters nearest a solute, for `xtraj.py`'s `nearest_waters=`: in each frame keep the same *number* of waters, the closest ones, rather than the same molecules. `min_distances()` is a cell-list search — the box is cut into cells no narrower than the search radius, so each water is tested only against the solute atoms in its own cell and the 26 around it, in the trajectory's periodic box (triclinic included) or with no periodicity; `nearest_points()` takes the n closest, widening the radius if it starts too small. On the 135,834-atom example (17,230 waters, 43,664 non-hydrogen solute atoms) it finds the same waters as `mdtraj.compute_neighbors` in 25 ms at 3.5 A, against 462 ms. The solute defaults to the protein (`protein_atom_mask()`, by mdtraj's residue names), so free ions do not draw waters. `water_tables()` turns an mdtraj topology and a selection mask into the index tables the frame loop gathers from. numpy only; the topology is passed in. |
| `cell_utils.py` | Orthogonalization matrix, 1/d², grid-size-from-resolution (matches gemmi's `requested_grid_spacing() = d_min / (2*rate)`). |
| `density_torch.py` | The differentiable density calculation. Grouped by element, batched by atom-voxel PAIRS, restricted to the cutoff sphere rather than its bounding cube, with the hot blocks factored for `torch.compile` fusion. |
| `kernel_torch.py` | Builds per-element or per-atom (A, lam, radius) as torch tensors. Not differentiated — B and blur are fixed hyperparameters. |
| `symmetry_torch.py` | Space group → validated integer **grid** operations, applied differentiably. Also `adjust_grid_for_symmetry()` for the grid-size constraints those operations impose. |
| `structure_factor_torch.py` | FFT + Miller-index extraction: `ifftn(...) * volume`, which is already the standard F(hkl) = ∫ρ exp(+2πi h·r) convention that gemmi's and cctbx's direct summations use, plus the optional blur-undo. When the density is symmetry-expanded on the grid (a deposited model), the per-atom `occ` must be cctbx's symmetry weight, occupancy × multiplicity / order_z, not the deposited occupancy, or an atom on a special position is counted order_z / multiplicity times; `tools/fit_solvent_rfactor.py`'s `read_model` makes that conversion (`special_position_weights=False`, or `--no-special-position-weights`, keeps the deposited occupancies, coordinates and ANISOU instead, with no atom moved onto a symmetry element: for a complete cell that is placed once, or expanded as a fold with every copy of the asymmetric unit its own). `structure_factors_batch()` runs N configurations in one call with gradients to all N (optionally gradient-checkpointed, so memory stays flat in N), and `mean_and_diffuse()` does the `<F>` / `<\|F\|²> − \|<F>\|²` ensemble reduction. `occ` may be `(n_atoms,)` or `(N, n_atoms)` for per-configuration occupancies, differentiable either way — see docs/solvent-design.md for what the occupancy gradient omits when `detach_mask=True`. |
| `aniso.py` | Isotropic-background removal — the anisotropic component of a diffuse map. Shell-averages in reciprocal space, fits a not-a-knot cubic spline through the shell means and subtracts it. `subtract_isotropic()` is the one-shot (masked data supported); `spline_basis()` exposes the operation as the fixed linear map it is, for callers evaluating it repeatedly on one reflection list. No crystallography library needed — `xtraj.py`'s `to_aniso()` is now a cctbx-shaped wrapper around this. `AnisoOperator` is the whole of `to_aniso()` precomputed and batched — background subtraction plus an average over a fixed partition of the reflections (`segment_average()`, which reproduces a cctbx Laue merge and map-back bit for bit once the grouping is supplied). Built for leave-one-out sweeps, where `to_aniso()` would otherwise re-solve the spline and re-derive the merge mapping thousands of times. |
| `aniso_torch.py` | `IsotropicBackground`, the differentiable form of the above: builds the linear operator once, then each evaluation is a scatter-add and one small matmul. Gradients reach the intensities, which is what lets the anisotropic component be scored as a guidance target. |
| `solvent_torch.py` | Flat/mask bulk solvent: a smooth threshold mask, its transform, and `F_total = k_overall·exp(−h·U·h)·[F_protein + k_sol·exp(−b_sol·s²/4)·F_mask]`. Opt in with `solvent=SolventModel(...)` on either entry point above; `solvent=None`, the default, runs none of it. The mask is cut from soft spheres built from the atoms, told once with `set_atoms(elements, atom_names, residue_names, residue_ids)` (`mask_source="auto"`, the default since 2026-11-18: united-atom radii with names, element radii with elements only (since 2026-11-22; the atom-presence field before), an error with neither), from an atom-presence field (`mask_source="atoms"`), or from the electron density with a probe-radius blur (`mask_source="density"`). `cutoff=None` is the sphere field's measured fixed level, `mask_spheres.sphere_level`: 1.0 without hydrogens, 1.0 + 0.75 h with them for united-atom radii (explicit hydrogens typed by the heavy atom they are bonded to: polar σ 1.0 Å, C–H 2.42 Å) and 1.0 + 1.17 h for element radii (h the hydrogen fraction); the atom field and the density need `calibrate()` (`mask_field()` places the field it calibrates on). `mask_occupancy()` is the check that the model is doing anything at all. See `docs/solvent-design.md`. |
| `scaling_torch.py` | Bragg scaling against observed amplitudes, cctbx-free: `\|F_model\| = k_bin·exp(−¼ s·B_cart·s)·\|F_protein + k_mask·F_mask\|`, with one scale per resolution bin (mmtbx's log bins by default, or equal-count, or one), an isotropic or anisotropic B, and one solvent scale per bin (as mmtbx) or k_sol·exp(−b_sol·s²/4). The arithmetic of `tools/fit_solvent_rfactor.py`, moved here so a pip install can import it, which the tool imports back: `fit_scales`, the bins, the model and R. `BraggScaler` holds one reflection list's state: `fit` once (coarse scan + LBFGS, or `warm=True` from the current values), `refit("bins")` per step in closed form, `apply()` differentiable in F_protein and F_mask, `r_factors()`. `structure_factors_one_config`/`_batch(..., return_parts=True)` give the F_protein and F_mask it takes. See `docs/scaling-design.md`. |
| `mask_spheres.py` | soft-sphere kernels for the solvent mask's source: OPLS united-atom Lennard-Jones radii by residue and atom name (element fallback), a flat-top sphere per atom fitted by five Gaussians (precomputed per radius in `SPHERE_FIT_TABLE`) so the density placement and its gradients carry it unchanged. The radii come from plain name columns (`sphere_radii_from_names`), or from cctbx labels (`sphere_radii`, through `names_from_cctbx_labels`); explicit hydrogens are typed by the heavy atom they are bonded to (`hydrogen_classes`: by name, then by geometry) and sized by class (`H_SIGMA`). `sphere_level` is the field's fixed level from the hydrogen fraction, for either radius table. The R-factor tool's default mask source, and `SolventModel`'s whenever it is told the atoms. |
| `tune.py` | Sizes `max_pairs_per_batch` from the grid, the atom count and what the device reports about itself -- to the CUDA L2 rather than the CPU cache the 4M default was fitted to, capped against free memory -- and warns when the estimated peak approaches it. Every rule traces to a measurement in `docs/performance.md` or to a hardware query; where a number would have to be guessed it keeps the measured default and says so. `torch_compile` is deliberately left alone: its break-even is a frame count, and the one measured on one machine did not transfer (2.8 frames on GB10 against ~210 on a faster card). No torch import at module scope. |
| `training_mpi.py` | MPI-distributed training step. Configurations split across ranks with no `torch.distributed`: one small `Allreduce` on the aggregate sums, a tiny shared graph to produce the upstream gradient, then each rank finishes its own backward locally. No per-atom gradient communication, since each configuration's atoms belong to one rank alone. |

### tests/

`python -m pytest tests/ -q`. Thresholds come from measured values, recorded in
each test's docstring. Characterization tests carry two-sided bounds so
behaviour changing in either direction trips them.

| file | what it pins |
|---|---|
| `test_numpy_reference.py` | density+FFT vs a closed-form single-atom F(hkl), values and gradients. The NumPy ground truth the torch code is a translation of. |
| `test_torch_pipeline.py` | torch reproduces the NumPy reference; autograd matches a finite difference of the analytic formula. |
| `test_multiatom.py` | multi-element superposition, and that chunk size changes nothing (chunking is a pure memory optimization). |
| `test_sphere_mask.py` | restricting the box to the cutoff sphere is lossless, and actually discards ~37% of the cube. |
| `test_exact_cutoff.py` | the exact cutoff mask against the margin-padded one; asserts it can only *remove* density. |
| `test_per_atom_b.py` | per-atom B end to end (see the caveat in docs/design.md). |
| `test_taper.py` | the tapered gradient converges monotonically as eps shrinks, unlike a hard cutoff. |
| `test_symmetry.py` | parity against gemmi's own `symmetrize_sum()` across P1/P4₃/P2₁2₁2₁/P6₁/I23, fast path vs gather path, orbit invariance, autograd, and grid adjustment. |
| `test_gradient_seeding.py` | the MPI reduce-then-seed scheme is identical to one combined backward pass. |
| `test_aniso.py` | isotropic-background removal against a verbatim copy of the loop that used to live in `xtraj.to_aniso()`, asserted as exact equality — plus the torch operator's agreement with it, its linearity, and its gradients. |
| `test_aniso_operator.py` | `AnisoOperator` against `to_aniso()`: the segment average exactly, against a copy of cctbx's `merge_equivalents_real` summation order; the whole operator to ~1e-9, which is what the basis form costs. Includes the batched forms, the fixed mask, the torch `SegmentAverage`, and — where cctbx is present — parity with the live `to_aniso()` and `symmetry_average()`. |
| `test_xtraj_optimizer.py` | the frame-selection optimizer end to end: the whole greedy selection run through `sweep_candidates()`/`correlator()` and through a naive reference sharing none of their shortcuts, asserting the same frames in the same order — which covers the expanded diffuse expression, the blocking, complex64 storage, the reduced operator and the segment-weighted correlation at once. cctbx-gated. |
| `test_xtraj_smoke.py` | does xtraj still run — one two-frame calculation per engine (`cctbx`, `gemmi`, `torch`; `sfall` needs CCP4) on the tracked `examples/xtraj/` data, driven through the real command line, plus one `do_opt` run using the calculation's own diffuse map as the data so the answer is knowable. Smoke only: the cross-engine threshold is a correlation of 0.95, loose by design. Needs cctbx, mdtraj, h5py and gemmi. |
| `test_nearest_waters.py` | the cell-list search against a full distance matrix over the periodic images: orthorhombic, triclinic and open boxes, a solute lying across the box boundary, unwrapped coordinates, the pair budget, the radius that widens, and the refusals. Plus the water index tables on a small mdtraj topology. |
| `test_xtraj_nearest_waters.py` | `nearest_waters=` through the real command line. A peptide, an ion and 60 waters that move every frame; the test builds, by brute force, the reduced trajectory holding each frame's nearest waters, runs xtraj on both and requires the same structure factors and diffuse map. Covers the up-front shell count, `nearest_waters_ref=`, a selection without hydrogens, and the torch engine's per-atom B following the chosen waters. Needs cctbx, mdtraj, h5py and gemmi. |

`conftest.py` puts the repository root on `sys.path` and skips on missing
torch/cctbx/gemmi/mpi4py, so a partial environment skips rather than errors.

### tools/ and examples/

| | |
|---|---|
| `tools/bench_density.py` | density benchmark, gemmi vs torch, CPU/MPS/CUDA. The thing to re-run rather than trusting docs/performance.md. |
| `tools/compare_three_way.py` | one model, \|F\| three ways: cctbx direct summation (exact), gemmi, and lunus.sf hard and tapered, same grid and reflection list, R by shell per cutoff. `--radii` compares gemmi's cutoff radius with lunus.sf's. |
| `tools/compare_icalc_mtz.py` | two Icalc MTZs → correlation and R-factor, overall and by resolution shell. |
| `tools/fit_solvent_rfactor.py` | fits `k_sol`/`b_sol`/overall scale against deposited amplitudes and reports R and R-free by shell, with and without solvent. The bulk-solvent model's only test against measurements; `--reference` prints what mmtbx reaches on the same model, which is the number to judge it by. Its main fit is binned by default since 2026-11-17 (`--scale-bins log`, one scale and one solvent scale per cctbx log bin, as mmtbx scales), with the single-scale fit made and reported alongside; `--scale-bins 0` (`--single-scale`) makes the single scale the main fit, as before, with the binned fit as an extra row (`--also-scale-bins`). The binned fit is the model `--write-mtz PATH` writes as synthetic data: FP/SIGFP (the scaled model's amplitude with the observed sigmas), FreeR_flag (the free set as read, written in the CCP4 convention: test 0, work 1..N-1) and PHIC, with the fit in the MTZ history; `--mtz-complete` adds FMODEL/PHIFMODEL to d_min with the free set extended, `--mtz-components` the unscaled F_protein and F_mask, `--mtz-observed` the observations. See docs/solvent-design.md. |
| `tools/fit_sphere_table.py` | regenerates `mask_spheres.SPHERE_FIT_TABLE` (the five-Gaussian fit of the soft sphere for every default radius). |
| `tools/pdb_rfactor.py` | R and R-free for a deposited entry by PDB ID: fetches `<ID>.pdb` and `<ID>-sf.cif` from the wwPDB (cached in `--dir`), then runs `fit_solvent_rfactor.py` (`--method torch`), `mmtbx.f_model` on the same amplitudes and free set (`--method mmtbx`), or both (the default) and tabulates them side by side. `--select "not element H"` restricts the model to an iotbx atom selection for both methods at once, with the mask taken in file order so interleaved altlocs are kept straight. Beside the single-scale torch row, a second torch row fits one scale per resolution bin on mmtbx's own logarithmic bins (`--binned-row log`, the default since 2026-11-09; since 2026-11-17 it is the torch fit's main fit, with the same rows printed, and `--single-scale` makes the single scale the main fit again); `--binned-row 20` gives the 20 equal-count bins every earlier binned number, including the 40-entry sampleworks report, was measured with. Options after a bare `--` pass through to the torch fit. The torch grid is d_min/3 voxels (rate 1.5), the grid of every earlier number (which were measured with the calibration target on that grid, `--target-spacing same`); `--max-voxel` caps the voxel edge and `--rate` overrides (a 0.7 A cap was the default for part of 2026-11-10; with the reference-grid target below it changes nothing for the threshold mask, while `--mask gemmi` still wants it beyond ~2.1 A). The mask's calibration target, gemmi's occupancy, is measured on a fixed 0.7 A reference grid (`--target-spacing`; `same` for the working grid, as before 2026-11-10), and the mask is cut from soft spheres of half each atom's OPLS united-atom Lennard-Jones sigma (`--mask-source spheres`, the default since 2026-11-10, `mask_spheres.py`); `atoms`, an atom-presence field, and `density`, every run before, remain. The sphere field is cut at a fixed level with no gemmi target at all (`--mask-level auto`): 1.0 sphere overlaps for a model without hydrogens (the default since 2026-11-10), 1.0 + 0.75 h for one with them (h the hydrogen fraction; since 2026-11-22, calibrated before; its hydrogens typed by the heavy atom they are bonded to since 2026-12-02, polar σ 1.0 Å and C–H 2.42 Å, with `--h-sigma-polar`/`--h-sigma-ch` for experiments, which auto calibrates), and 1.0 + 1.17 h with `--sphere-radii element`; a sphere field built off its default offset, edge, blur or taper is still calibrated, and `--mask-level calibrate` calibrates every model; a number cuts the sphere field at that many overlaps, or the atom field (`--mask-source atoms`, whose `auto` still calibrates) at that many atoms/A^3. |
| `tools/study_taper.py` | what the taper buys an optimizer, measured on a real crystal over a sweep of taper widths and density cutoffs: autograd against finite differences (`fidelity`), the loss and its derivative along a sub-voxel walk of the whole structure (`roughness`), and Adam and L-BFGS recovery from a displaced start (`optimize`). Targets from the model's own kernels or from cctbx direct summation. Writes JSON. |
| `tools/compare_density.py` | two real-space density grids (needs `save_density=True`). |
| `tools/make_random_bfacs.py` | writes a PDB with a random B per residue, for exercising the per-atom-B path. Seeded. |
| `tools/analyze_trace.py` | a `torch.profiler` Chrome trace (from `torch_profile_frames=N`) → GPU busy vs idle, the gap size distribution, what each large gap was blocked in, and a test for cgroup CPU-throttling. Standard library only. |
| `examples/example_usage.py` | several configurations → `<F>`/diffuse → scalar loss → `backward()` → gradients on every atom. |
| `examples/example_mpi_training.py` | the same under `mpirun`, via `training_mpi.py`. |
| `examples/demo_taper_gradient.py` | how far the autograd gradient of a hard-truncated density departs from the finite-difference one, and that the taper closes the gap. |
| `examples/compare_gemmi/` | end-to-end torch-vs-gemmi run, with its tracked input data. |

`examples/compare_gemmi/` carries `top_bfac.pdb.gz` (135,834 atoms) and
`traj.xtc` — the system every measured number in docs/ was taken on, kept in the
repo so those numbers stay reproducible. Both `iotbx.pdb` and `mdtraj` read
`.pdb.gz` directly. Its outputs are gitignored.

## Further reading

- **[docs/design.md](docs/design.md)** — what matches gemmi exactly and what
  deliberately does not, the assumptions inherited from `xtraj.py`, per-atom
  B-factors, the three-iteration history behind density-space symmetry
  expansion, and measured agreement with gemmi.
- **[docs/performance.md](docs/performance.md)** — benchmarks (all labelled with
  the configuration they were measured on), Apple MPS and NVIDIA CUDA, where
  the per-frame time actually goes, how the in-loop density-calculation discrepancy turned
  out to be CPU throttling, how to
  measure this pipeline without fooling yourself, and the tuning knobs.
- **[docs/bugfixes.md](docs/bugfixes.md)** — bugs found and fixed, several of
  which produced wrong numbers rather than a traceback. Kept because the
  reasoning that exposed them is worth more than the diffs.

## Not yet built

- **Tune `structure_factors_batch()` for speed within a memory budget.**
  `use_checkpoint` is currently all-or-nothing: retain every member's density
  intermediates (fastest, memory linear in N) or recompute all of them
  (memory flat in N, 1.8-2.6x slower). It was built to make large N *possible*,
  not fast, so it takes the memory-minimising extreme whenever N does not fit.

  The optimum is in between: retain as many members as the device can hold and
  checkpoint only the remainder. Memory then scales with the retained count
  rather than N, and the recompute penalty falls to roughly the fraction
  checkpointed — at N=16 on a device with room for 8, that is half the penalty
  for the same peak. A `max_retained` (or a byte budget queried from
  `torch.cuda.mem_get_info()`) would let it pick automatically instead of
  making the caller choose between two extremes.

  Worth measuring first: the per-member cost is dominated by the density calculation, and the
  recompute penalty (2.6x at N=8, 1.8x at N=16; docs/performance.md) was
  measured once each on one CPU configuration, so calibrate
  against real timings rather than assuming it holds generally.
- **Fuse the batched density calculation into a single kernel.** `structure_factors_batch()`
  currently shares setup across members and loops the density calculation; fusing the N
  density placements into one launch would help GPU throughput for small systems, where
  per-launch overhead is significant. It would not help memory — the
  checkpointing path already makes that flat in N — and it would touch the
  carefully tuned `_density_core` / `_scatter_core` fast path, so it is worth
  doing only if profiling shows launch overhead actually dominating.
- **Port the MPI reduction to `torch.distributed`** for multi-GPU
  data-parallelism over configurations.
- **Wire up a real loss** against experimental diffuse data; `example_usage.py`
  currently has a placeholder.
- **Wire anisotropic ADPs into `xtraj.py`.** The kernel, the density calculation and
  `tools/fit_solvent_rfactor.py --aniso-adp` support them; the trajectory
  driver does not yet. The hard part is done: on 7FPV this takes R-work from
  0.1810 to 0.1322 against a 0.1298 reference, closing what was the pipeline's
  largest single error, at 2.37x on the density calculation. See docs/design.md.
- **A frozen-mask mode.** `detach_mask=True` is the correct gradient of a model
  where the mask is held fixed and refreshed per macro-cycle, which is what
  Phenix and REFMAC do; nothing can pin a mask across calls here, so the
  pipeline currently has the forward of the live model and the backward of the
  frozen one. Freezing is better conditioned (it removes the thin-shell
  `1/w` term from the derivative), subsumes the per-quantity detachment this
  used to ask for (`∂mask/∂B = 0` by construction), and is cheaper per step.
  It must be per ensemble member, never shared — a mask with zero variance
  contributes nothing to diffuse. See docs/solvent-design.md.
- **Halve `mask_blur`'s cost by reusing the transform `compute_fcalc` already
  computes.** For real input `fftn(d) = N·conj(ifftn(d))`, so the blur's forward
  FFT is recoverable from work already done — one FFT rather than two. Measured
  motivation: on CUDA the blur costs only ~0.4 ms but **+113 MB of peak device
  memory**, and memory is the binding constraint for ensembles. It needs
  `compute_fcalc` to hand back its grid, which complicates the checkpointing
  contract, so it is described in docs/solvent-design.md and not done.
- **A grid-refinement convergence check** in `test_per_atom_b.py`; see
  docs/design.md.
