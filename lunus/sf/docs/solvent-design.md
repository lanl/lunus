# Design note: bulk solvent for lunus.sf

Status: **stages 1-3 implemented** — `solvent_torch.py`, `solvent=` on both entry
points in `structure_factor_torch.py`, `tests/test_solvent.py`, gemmi parity in
`tests/test_solvent_gemmi.py`, and the diffuse discretization study in
`tools/study_diffuse_solvent.py` (findings in the two sections named "What the
... test found" below). Symmetry coverage is in
`tests/test_solvent_symmetry.py`, the degenerate-mask check is wired into
`SolventModel`, and float32 is measured (below). The scaling fit and
shell-resolved R against experimental amplitudes are done —
`tools/fit_solvent_rfactor.py`, findings under "What the R-factor found". The
recommendation they produced, `mask_blur`, is now implemented and on by
default, and per-configuration occupancies are implemented and differentiable
(see "Per-configuration occupancies" below). `detach_mask` now defaults to
False, measured in "What detaching the mask costs". Still to do: a numerical
test of `u_aniso` inside the test suite rather than only in the validation
tool, and a FROZEN-mask mode, which subsumes the per-quantity detachment this
note used to ask for. The diffuse convergence study has been re-run against the
smoothed mask and its recommendation changed ("What the diffuse study found"),
and `mask_blur`'s cost is now measured on CUDA ("At production scale") — it is
cheap in time and costs ~1.5x peak device memory. The atomic density cutoff
xtraj defaults to is now measured against the same R factors, and exposed as
`--density-cutoff` ("What the density cutoff costs"). The tool also places the
protein density with the extra B xtraj's `recommended_blur` prescribes and
removes it from F_protein (`--protein-blur`, default auto, 2026-11-10): on the
d_min/3 grid an atom at B ~ 1-2 A^2 aliased, and so did 7FPV's B = 10 atoms
once the data were cut to 3 A. The tool's grid is d_min/3 voxels
(rate 1.5), the grid every earlier number was measured on; `--max-voxel` caps
the voxel edge and `--rate` overrides. On 2026-11-10 the default was briefly a
plain rate 2 and then a 0.7 A cap, because a finer grid closed about 60% of
the low-resolution gap to mmtbx; the gain turned out to come entirely through
the calibration target (next paragraph), and with the target on its own
reference grid the d_min/3 grid gives the same R as the capped one in every
band (40 benchmark entries, no entry moving by more than 0.0011; this holds
for the threshold mask, while `--mask gemmi` builds gemmi's mask on the working
grid and still needs `--max-voxel 0.7` beyond ~2.1 A) with 16% less torch time
at 2.6-3.0 A (median per-entry ratio, 0.43x the voxels) and 7% less at
2.2-2.6 A, so the default went back the same day. A finer grid at higher resolution had changed nothing and cost
~0.0003 and 20-30% time; mmtbx's own mask sits on a fixed ~0.6 A step. A sweep of 0.6, 0.7 and 0.8 A over
40 benchmark entries does not tell the three apart: at 2.6-3.0 A the median
gap is +0.0109, +0.0105 and +0.0114 against +0.0258 uncapped, with per-entry
differences smaller than the ~0.003 grid noise; 0.7 A was chosen as the middle
value, nearest mmtbx's step, while the cap was the default. That gain, measured
with the target on the working grid, began at about 2.5 A (two entries at
2.49-2.50 A improved by 0.004 and 0.013); at 1.8-2.4 A the entries moved within
noise, and at 1.8-2.2 A only 0.6 A binds. On SW40 a 0.7 A cap binds on 3IAC
and 4OLE only; every R is unchanged from the d_min/3 grid except 4OLE's
R-free, by 0.0001. Since the same day the calibration target, gemmi's occupancy, is
measured on a fixed 0.7 A reference grid (`--target-spacing`) rather than on
the working grid: gemmi's occupancy steps with the voxel size where its shrink
stencil gains neighbours, at r_shrink/sqrt(k) (0.8 and 0.57 A for the Refmac
radii; 7FPV at 3 A: 0.19 on 1 A voxels, 0.26-0.28 between 0.8 and 0.57 A;
3I7M 0.297 to 0.316), and holding the target showed that the grid changes
above had acted almost entirely through it. 0.7 A sits inside the Refmac
plateau, the regime of mmtbx's fixed 0.6 A step with its 0.9 A shrink; the
tool prints the actual reference spacing and warns near a step. With the reference target
the d_min/3 grid reaches the same R as the capped one on the low-resolution
entries, and the target sits at 0.98 of mmtbx's mask occupancy (0.88 on a
1.0 A reference, which costs 0.017 at low resolution; 0.99 on 0.5 A, slightly
worse at both ends).

Written 2026-08-15, revised the same day against the current code — the API
assumptions below were checked, the cost estimate was replaced with a
measurement, and three constraints were added (symmetry ordering, B-factor
differentiation, and the explicit/bulk boundary).

Scope, decided: the model is **explicit ordered waters plus a mask for the
disordered remainder**, and it is aimed at **ensemble models** — N
configurations sharing one atom array, in which the hydration is free to differ
between members and that difference is part of what is being modelled — rather
than at MD trajectories, where a frozen explicit water dissociates into the bulk
that the mask already represents. Solvent **is** applied to the diffuse
observable, `per_conformer`.

lunus.sf currently computes `F_protein` only. Fitting experimental amplitudes —
and matching what SFcalculator, Phenix and REFMAC produce — needs a bulk-solvent
contribution. This note proposes the model, where it plugs into the existing
pipeline, and the two design constraints that make it non-trivial here.

## The model

The flat / mask-based bulk solvent model (Jiang & Brünger 1994), which is what
every refinement program implements:

```
F_total(h) = k_overall · exp(-h·U_aniso·h) · [ F_protein(h) + k_sol · exp(-B_sol·s²/4) · F_mask(h) ]
```

`F_mask` is the Fourier transform of a real-space solvent mask. Conventional
defaults are `k_sol ≈ 0.35 e/Å³` and `B_sol ≈ 46 Å²` (Phenix; confirm against a
current reference before pinning). `s² = 1/d²` already comes from
`structure_factor_torch.reciprocal_inv_d2()`.

Everything outside `F_mask` is arithmetic on quantities the pipeline already has.

## Building the mask: threshold the density we already compute

Two families are in use:

- **Geometric (Phenix / REFMAC).** Solvent is everything beyond `vdW radius +
  r_probe` from any atom center, then eroded by `r_shrink`. Conventional and
  accurate, but a distance transform is awkward on GPU and unpleasant to
  differentiate.
- **Density threshold.** Solvent is wherever the protein density falls below a
  cutoff. This is what SFC_Torch does.

**Recommendation: density threshold.** `compute_density()` already produces exactly
that grid, and `compute_fcalc()` already FFTs and extracts Miller indices from an
arbitrary grid — so `F_mask` is one call to existing code, and the mask inherits
the same symmetry expansion and grid conventions as the protein density.

Two details, both checked against the current code:

**The units work out with no new normalization.** `compute_fcalc` computes
`ifftn(grid) · cell_volume`, so for a dimensionless mask,
`k_sol · compute_fcalc(mask, …)` is in electrons — `e/Å³ · Å³`. And its existing
blur term is `exp(blur · 0.25 · inv_d2)`, the same convention as
`exp(−B_sol·s²/4)`, so `f_total` and `compute_fcalc` cannot disagree by a factor
of four.

**Mask the density AFTER symmetry expansion.** `symmetrize_sum` *sums* over the
orbit. Build the mask from the pre-symmetrization grid and sum it, and the
result reaches |orbit| rather than 1 and means nothing. The natural insertion
point is right after the `if grid_ops:` line in `structure_factors_one_config`,
which is correct — but this is a silent wrong answer, not an exception, so it is
pinned in `tests/test_solvent_symmetry.py`.

Measured there, on P4₃, the error is not distributed the way one would guess.
The summed mask is roughly `(|orbit| − 1) +` the correct mask, and a constant
offset lands **entirely in F(000)** — 4.3× too large against an orbit of 4.
What survives for `h ≠ 0` is only the structure where orbit copies overlap:
22% on that system, and less on a sparser one. So the reliable detector is the
**grid**, not the transform: a mask whose values exceed 1 is wrong whatever its
`F_mask` happens to look like. `mask_occupancy()` sees this immediately.

**A known limitation, for the parity test's sake.** A density threshold is not
invariant to grid spacing, B-factors or `taper_width`, and a geometric mask is
invariant to all three. The same structure at `d_min` 0.9 and 1.8 gives
different solvent regions, and with per-atom B up to 100 a high-B surface atom
can fall below cutoff and be labelled solvent. That is acceptable for a
self-consistent reward function and it is a real difference from
Phenix/REFMAC — expect the gemmi parity check to show it, and do not read it as
a bug.

## Constraint 1: the mask must not kill gradients

A binary mask `rho < cutoff` has zero gradient almost everywhere and an undefined
one at the boundary. This is the same problem the density cutoff had, solved once
already with `taper_factor()` — see `examples/demo_taper_gradient.py` for why the
hard version is unusable.

Reuse that function, not just its shape. `taper_factor(r, R, w)` returns 1 for
`r ≤ R−w` and 0 for `r ≥ R`, so the mask is literally

```python
mask = taper_factor(density, cutoff, width)   # 1 in solvent, 0 in protein
```

with no rearrangement, and it inherits the C¹ guarantee and `tests/test_taper.py`
along with it.

**`width` is in density units (e/Å³), not Å.** Structurally it is the same class
of hyperparameter as `taper_width`; numerically it is nothing like it, and a
value copied across from the 0.1 Å atomic taper would be meaningless.

**Choose the width from the shell, not from forward accuracy.**
`∂mask/∂ρ = (π/2w)·sin(πx)`, so the gradient scales as **1/w** and is nonzero
only in the thin shell where `cutoff−w < ρ < cutoff`. Narrow width means a large
gradient carried by few voxels, which is grid-discretization sensitive: which
voxels land in the shell changes with grid spacing, so `dF/dparam` can be
unstable across `d_min` even where the forward `F` is not. The shell should span
**at least 2–3 voxels**, which is directly checkable — count voxels with
`0 < mask < 1` and compare against the boundary area divided by the voxel
spacing squared. Assert it in the test.

Note this tension is much sharper than for the atomic taper. There the taper is
per-atom and the gradient is a sum over ~10⁵ atoms, which averages; here it is a
single global level set with nothing to average against.

### Two mistakes not to inherit from SFC_Torch

Both are documented in sampleworks'
`core/rewards/structure_factor.py::_compute_ensemble_ftotal`, observed in
SFC_Torch 0.3.3's `rsgrid2realmask`:

1. **Not permutation-invariant over an ensemble.** Its batch path takes the
   quantile cutoff from batch element 0 and applies it to every configuration.
2. **Nondeterministic above ~5M voxels per configuration.** The cutoff is then a
   quantile of an *unseeded* `torch.randperm` subsample, so the mask and its
   gradients vary run to run.

Both disappear by deriving the cutoff from an absolute density scale rather than
a per-batch quantile. That also makes the mask independent of ensemble
composition — a property worth having when the ensemble is the thing being
refined.

## Constraint 2: ensemble semantics are a choice, not a detail

The mask operator is nonlinear, so `mask(⟨ρ⟩) ≠ ⟨mask(ρ)⟩`:

- **One mask from the summed density** — the ensemble is one averaged structure
  with one solvent region.
- **Mean of per-configuration masks** — each configuration carries its own
  solvent region, averaged after masking.

These are different physical models. sampleworks already exposes exactly this
distinction as `bulk_solvent="combined"` vs `"per_conformer"`. Make it a named
argument in `structure_factors_batch`, not an accident of where the sum lands.

### The diffuse observable: compute it, and only per conformer

`mean_and_diffuse` computes `⟨|F|²⟩ − |⟨F⟩|²`, which is what lunus exists for,
and solvent belongs in it. **Decision: compute it, `per_conformer`.**

The physics is the excluded volume. The mask fluctuation is *anti-correlated*
with the protein's — where an atom moves out, solvent moves in — so per-conformer
solvent does not add diffuse near the surface so much as **cancel** part of it.
Diffuse computed from `F_protein` alone overestimates the contrast at low
resolution, and this is the correction.

Note that `combined` is not a weaker version of this: one mask shared by all
configurations has zero variance and contributes **exactly nothing** to diffuse
while still changing Bragg. The `combined` / `per_conformer` choice is the
difference between having the effect and not having it.

**What the mask cannot give back.** A static mask fluctuates only where the
protein boundary moves. Explicit water additionally produces water–water
correlated scattering — the diffuse water ring near ~3.5 Å, and low-angle
solvent density fluctuations — which are real, measurable components of a
crystal's diffuse signal. Replacing waters with a mask removes that
contribution rather than approximating it. For the diffuse observable an
all-atom model is therefore *more* physical than the hybrid; the hybrid's
justification is cost, or a trajectory whose far-field solvent is not
trustworthy. Say which claim is being made, because a low-resolution diffuse
comparison will show the difference.

### Diffuse is a variance, so mask noise biases it upward

This is the constraint that should drive the parameter choices. In the Bragg
average, per-configuration numerical jitter in the mask averages out. In
`⟨|F|²⟩ − |⟨F⟩|²` it does not: **variance of noise adds**, so any
frame-to-frame jitter that is not physics becomes a systematic *positive bias*
in the diffuse signal, not a random error.

The source is **level-set discretization**: the mask is sampled on a grid, and
as atoms move, voxels flip across the taper shell partly discretely.

*Measured since* — see "What the diffuse study found" below. The effect is real
(the mask raises the pipeline's grid sensitivity about sevenfold) but the taper
width barely controls it: a 16× wider shell buys ~25% less noise, because what
dominates is where the sampled density crosses the cutoff rather than how
smoothly it crosses. Grid spacing is a lever, with the noise falling as roughly
its square, and `mask_blur` turned out to be a better one -- it attacks the
bandlimiting directly rather than sampling a step function more finely. The
"wider taper for diffuse" instinct is directionally right and quantitatively
almost irrelevant.

Note this is about *numerical* noise. Genuine variation between configurations —
including which waters are associated and at what occupancy — is signal, not
bias; see "The array must correspond; the hydration may vary" below.

And the existing precision floor gets worse exactly where solvent matters:
`docs/performance.md` records diffuse reproducing to 2e-4 on CUDA against 4e-5
for Icalc, because it is a difference of two large nearly-equal numbers. The
cancellation above shrinks the low-resolution diffuse signal further, so the
same absolute noise is a larger relative error in the shells the solvent model
was added for. Re-measure that floor with solvent on — two identical CUDA runs —
before trusting low-resolution diffuse; float64 for the mask FFT is the
fallback.

Finally, `k_overall` and `exp(−h·U·h)` are Bragg scaling parameters. Applied per
conformer they scale diffuse by their square. That is probably what is wanted
for comparison, but it should be explicit rather than incidental.

## The explicit/bulk boundary: ordered waters stay explicit

The intended model is the crystallographic one: **ordered waters are explicit
atoms, and the mask covers the disordered remainder** — what Phenix and REFMAC
do. The density-threshold mask suits this better than a geometric one, because
it does not care which atoms produced the density: explicit waters raise the
density where they sit and so exclude themselves from the solvent region, with
no special handling of the boundary between the two models.

**Do not police this with the atom selection.** "Water is selected" is not the
failure; a fully solvated box is. Check the mask instead, once, at setup:

```python
occupancy = mask.mean()        # or the fraction of voxels above 0.5
```

| occupancy | meaning |
|---|---|
| ~0.3–0.7 | a plausible crystal solvent content; the hybrid is working |
| ≈ 0 | the selected atoms already fill the cell — `F_mask ≈ 0` and the feature is a **silent no-op** |
| ≈ 1 | cutoff too high, or almost nothing was selected |

The middle row is the one that matters. `xtraj.py`'s `selection` defaults to
`all`, and the tracked example system is 38.1% explicit water (51,690 of 135,834
atoms), so the default path on a solvated trajectory produces an empty mask, no
error, and the conclusion that bulk solvent does not matter.

**Implemented**: `SolventModel` measures the mask once, on the first
configuration, and raises `SolventMaskWarning` outside [0.05, 0.99] — a band
deliberately much wider than a real crystal's 0.3–0.7, since the point is to
catch a model doing *nothing* rather than to second-guess an unusual one. The
measurement is kept in `last_occupancy` / `last_shell_voxels` for callers that
would rather report than be warned, `check_occupancy=False` disables it, and
`warnings.simplefilter("error", SolventMaskWarning)` turns it into a failure —
worth doing in a pipeline, since both degenerate cases otherwise produce
numbers rather than exceptions. It costs one reduction per run, not per
configuration, because reading the scalars back synchronises the device.

### The array must correspond; the hydration may vary

Whatever waters are explicit sit at the **same positions in the coordinate array
in every configuration**, with the same count. That is a **mechanical**
requirement: kernels are built once from a fixed element and B list, and
`xtraj.py`'s `xray.structure` bypass resolves the selection, occupancies and
element indices once at setup. A per-configuration *selection* would not be
slow, it would be **silently ignored**, with the setup-time set used for every
configuration.

**It is not a claim that the hydration must be identical across
configurations.** The opposite: an ensemble model is exactly where which waters
are associated with the protein, and how strongly, is *meant* to differ between
members. That variation is part of the model being fitted, and its contribution
to the diffuse term is signal — the surface disorder the ensemble exists to
represent. Express it as **coordinates and occupancies differing between
configurations within a fixed array layout**, rather than as atoms entering and
leaving the array.

The density-threshold mask handles that gracefully, which is a second point in
its favour here: as an explicit water's occupancy falls, the density where it
sits falls with it, and the threshold hands that region back to the bulk. The
explicit and bulk contributions stay continuous across the transition instead of
double-counting at one end and leaving a hole at the other. How completely the
bulk takes over is then set by `k_sol` and the cutoff, which makes it a modelling
knob rather than an accident.

**Two things that genuinely are artifacts**, and should not be confused with the
above:

- **A per-configuration selection rule.** Re-picking "waters within X Å of the
  protein" per configuration makes membership a property of the rule and the
  grid rather than of the model, and it is silently ignored anyway for the
  mechanical reason above.
- **A frozen explicit subset of an MD trajectory.** Waters wander: a first-shell
  water at frame 0 is in the bulk a few hundred frames later, and keeping it
  explicit there both double-counts against the region the mask represents and
  injects one molecule's diffusion into the surface diffuse. For MD, use all
  atoms and no mask, or protein only and a mask. Do not try to freeze a
  hydration shell out of a diffusing solvent.

### Per-configuration occupancies, and what their gradient leaves out

**Implemented.** `structure_factors_batch` takes `occ` as `(n_atoms,)` — shared,
exactly as before — or `(N, n_atoms)`, one row per configuration. That is how
varying hydration is expressed: the array layout is fixed, so a water
associated in one member and dissolved in another is one slot at two
occupancies rather than an atom entering and leaving.

Occupancies were **already differentiable** and nobody had noticed, because the
batch entry point could not express per-member values. `_density_core` ends in
`dens * occ_e[:, None]` and the per-element gather is plain indexing, so the
gradient existed the whole time; only the shape stood in the way. Verified
against a finite difference to 7e-11, identical with and without
checkpointing, and with no leakage between members.

**But the occupancy gradient is incomplete when the mask is detached, and
not slightly.** `detach_mask` now defaults to `False`, so the default path is
the complete one; what follows describes what `detach_mask=True` costs.

The forward model is continuous across a water dissolving — its density falls,
the threshold hands that region back to the bulk, and `F_mask` grows to replace
what `F_protein` lost. That continuity is one of the reasons a density
threshold was chosen over a geometric mask. The *gradient* is not continuous in
the same way, because `detach_mask=True` builds the mask from a detached
density (it is not the default; see above): `d(F_total)/d(occ)` carries the protein term and not the bulk term
that cancels part of it.

Measured, 300 atoms, mask calibrated to 0.5 occupancy with a live taper shell:

| | Σ\|d\|F\|²/d occ\| |
|---|---|
| `detach_mask=True`, `mask_blur=0` | 3.80e5 |
| `detach_mask=False` (default) | **2.18e5** |
| `detach_mask=True`, `mask_blur=100` | 7.78e5 |
| `detach_mask=False` | **6.81e5** |

The live gradient is ~40% smaller, which is the right direction — the bulk
filling in cancels part of what the protein loses. With the blur on, the
per-atom differences *exceed* the gradient itself, so some components change
**sign**. Refining occupancies against the detached gradient is not a slightly
noisy version of the right thing.

**The default is not obviously wrong, and it is not obviously right either.**
`detach_mask` was argued in Constraint 3, and that argument is entirely about
B-factors: raising B should not grow the solvent region, because the envelope
is a property of the molecular boundary and not of thermal motion. **That
reasoning does not transfer to occupancy.** Lowering an occupancy genuinely
removes matter and bulk solvent genuinely fills the space — that is physics the
model is supposed to have, not a shortcut for an optimizer to exploit.

The flag cannot distinguish them: it is one switch over the whole mask, so it
governs coordinates, occupancies and (one day) B together. Refining occupancies
therefore wants `detach_mask=False`, which simultaneously re-enables the
coordinate path through the mask, and there is no way to ask for one and not
the other today. Splitting it — per-quantity control, or a mask built from a
density in which B is detached and occupancy is not — is the real fix and has
not been done.

**Until then: keep the default `detach_mask=False` when occupancies are being
refined**, and read Constraint 3 before overriding it if B is differentiable by
that point.
`tests/test_solvent.py` pins the size of the effect so it cannot change
silently.

## Constraint 3: what a threshold mask does to ∂/∂B

Today `b_per_atom` reaches `build_atom_kernels_torch` as a numpy array and the
kernels are built once at setup, so **B is not in the autograd graph** and
`∂mask/∂B = 0`. That is not a property of the mask; it is a property of nobody
differentiating B yet. The day `kernel_torch` becomes differentiable in B — a
change with no diff in `solvent_torch.py` and no failing test — the solvent
envelope silently becomes a function of thermal parameters. This section exists
so that decision is made deliberately, while it still costs one keyword.

**The derivative has the wrong sign structure.** Raising B spreads an atom's
density and lowers it near the surface, pushing fringe voxels below cutoff, so
the solvent region *grows into the protein* as B increases. But the bulk-solvent
envelope is a property of the molecular boundary: a larger B means an atom's
position is less well determined, not that there is more disordered solvent
there. Phenix and REFMAC define the mask from vdW radii plus a probe precisely so
that it carries no thermal dependence, and recompute it per macro-cycle rather
than per gradient step — the mask is deliberately held constant while
gradients flow.

**It opens a cheap and wrong route for the optimizer.** `k_sol · F_mask` is
large at low resolution and partly cancels `F_protein` there. With a
B-differentiable mask, low-resolution amplitudes can be moved by inflating
surface B — growing the solvent region — without moving any atom. B refinement
is already the worst-conditioned part of low-resolution refinement; this couples
it to the solvent model and the refined B values stop meaning what B means.

**It is asymmetric between surface and core.** With per-atom B, `∂mask/∂B_i` is
nonzero only for atoms whose density crosses the cutoff, i.e. surface atoms.
Buried atoms get exactly zero. The solvent term therefore changes B refinement
only where B is already least constrained by the data.

**Recommendation: the mask should not see B by default.** Make the mask's
density source explicit rather than implicitly "the grid `F_protein` used", and
default to a detached grid (or one computed at a fixed reference B):

```python
def solvent_mask(density, cutoff, taper_width):
    """... The mask carries whatever gradients `density` carries. Passing the
    same grid used for F_protein makes the solvent envelope a function of every
    parameter that grid depends on -- including B, once B is differentiable."""
```

That gives `∂F_mask/∂B = 0`, matching geometric-mask semantics and what
refinement programs do in practice, and leaves B-refinement conditioning
identical to the no-solvent case. Keep the fully differentiable path behind a
flag, with the shell-thickness check above attached to it, for anyone who wants
to experiment.

The cheap version of this is free *today*: passing the shared density already
gives coordinate gradients and no B gradient, because B is not in the graph. The
flag is what stops that from changing behind your back.

### A related trap for whoever makes B differentiable

`build_atom_kernels_torch` sizes each element's offset candidate list from the
**maximum B among that element's atoms, at setup**. Refine B upward past that
envelope and the density is truncated at the candidate-box boundary — and
non-smoothly, since the taper was sized for the old radius, so the very
discontinuity the taper exists to remove comes back. Either recompute the
offsets per B update (discrete, and not cheap) or size the envelope for a
maximum allowed B and clamp to it. Same future change, same day.

## Proposed API

A new `lunus/sf/solvent_torch.py`, mirroring `structure_factor_torch.py`:

```python
def solvent_mask(density, cutoff, taper_width):
    """(Nu,Nv,Nw) density → smooth solvent mask, differentiable in density.
    Thin wrapper over density_torch.taper_factor(density, cutoff, taper_width).
    Carries whatever gradients `density` carries -- see Constraint 3."""

def f_solvent(mask, cell_volume, hkl, orth_matrix):
    """Mask grid → (n_refl,) complex. Wraps compute_fcalc."""

def f_total(F_protein, F_mask, inv_d2, *, k_sol=0.35, b_sol=46.0,
            k_overall=1.0, u_aniso=None):
    """Combine per the equation above."""
```

The pipeline should take the mask's density source as an argument
(`mask_density=None` → detached copy of the protein grid), so that "does the
solvent envelope depend on B" is a visible choice rather than a consequence of
what `kernel_torch` happens to differentiate.

`structure_factors_one_config` / `structure_factors_batch` grow an optional
`solvent=` argument; `solvent=None` must leave today's numerical behaviour
bit-for-bit unchanged.

Keep `k_sol` / `b_sol` / `k_overall` as plain tensors so they can later carry
`requires_grad` and be refined, but ship them fixed. Fixed, unrefined scales are
what the sampleworks structure-factor reward already assumes, so the two stay
comparable.

## Validation

- ~~**Parity against gemmi's solvent masking**~~ **done** —
  `tests/test_solvent_gemmi.py`. See "What the parity test found" below.
- ~~**R-factor against experimental amplitudes**~~ **done** —
  `tools/fit_solvent_rfactor.py`. See **"What the R-factor found"** below: it
  passes, but only after a change to how the mask is built, and it overturns
  the parity test's conclusion about how close the threshold mask is to a
  geometric one. Bulk solvent mostly affects low resolution, so a
  shell-resolved comparison below ~5 Å is where a wrong model shows up.

  **The data is now in the tree**: `examples/compare_gemmi/7FPV-sf.cif`, the
  deposited structure factors for the crystal `7FPV.pdb` describes, with
  `7FPV_map_coeffs.mtz` alongside (map coefficients, derived — the R-factor
  work does not need it).

  **For any other entry**, `tools/pdb_rfactor.py <ID>` fetches the model and
  the deposited structure factors and runs the same fit, next to
  `mmtbx.f_model` on the same amplitudes and free set, so the comparison
  below can be repeated on a crystal of your choosing without hand-wiring
  the downloads. It reads the free set from either encoding the archive
  uses, `pdbx_r_free_flag` integers or `_refln.status` strings, and takes the
  refinement data from the first block of a multi-block file (1VME deposits
  its unmerged per-dataset intensities alongside, without a space group).

  What it holds, and the reading path, verified:

  ```python
  from iotbx.reflection_file_reader import any_reflection_file
  arrays = any_reflection_file(file_name="7FPV-sf.cif").as_miller_arrays()
  I    = [a for a in arrays if a.is_xray_intensity_array()][0]   # 142,372, anomalous
  free = [a for a in arrays if "r_free_flag" in a.info().label_string()][0]
  F    = I.merge_equivalents().array().average_bijvoet_mates().french_wilson()
  # -> 74,301 amplitudes, 1.04-41.4 A, with 3,716 free reflections (5.0%)
  ```

  The observations are **intensities, not amplitudes** — anomalous pairs with
  sigmas — so they need merging and a French-Wilson conversion, or the
  comparison should be done in intensities against `|F_calc|²`. French-Wilson
  rejects 218 reflections and is chatty; `log=None` does **not** silence it,
  so redirect stdout if the output matters.

  **The R-free flags are not boolean.** They are CCP4-convention bins 0–19 and
  the test set is bin 0 — the 3,716 above, 5.0%, matching the 5.010% in
  REMARK 3. Treating the column as a boolean silently puts 95% of the data in
  the test set, and the resulting R-free looks plausible.

  **The nominal target**: 7FPV was refined to **R = 0.126, R-free = 0.145** at
  1.04 Å (REMARK 3 of the PDB entry), with a 5.0% free set — which is the same
  free set as the flags in the cif, so the comparison is like-for-like.

  **The real target is 0.179 / 0.194**, and it had to be measured rather than
  assumed — see "What the R-factor found". Running mmtbx's own bulk solvent and
  scaling on the deposited model reproduces 0.130 / 0.151; running it on the
  same model converted to **isotropic** ADPs, which is all `lunus.sf` can
  represent, gives 0.179 / 0.194. That 0.049 gap is the missing anisotropic
  kernel and nothing to do with solvent, so it is the floor this harness works
  against.

  Do not expect to reproduce the deposited numbers. They come from a refined model with
  refined individual B-factors, anisotropic scaling and an optimised solvent;
  the goal here is far weaker and still worth having: **R should fall
  substantially when the solvent term is switched on**, most of it below 5 Å,
  and the fitted `k_sol`/`b_sol` should land near the conventional 0.35 / 46
  rather than somewhere unphysical. If they do not, the mask model is wrong in
  a way none of the internal checks can see.

  Two gotchas specific to this pipeline. `density_scale` must be 1 for a
  single-cell model like `7FPV.pdb` and the fold factor for anything folded
  from a supercell — getting it wrong changes `k_sol`'s meaning by that
  factor. And `expand_symmetry=True` is correct here, because `7FPV.pdb` is one
  asymmetric unit and the other three copies genuinely need generating; that is
  the opposite of the trajectory's setting.

  **This criterion conflicts with shipping fixed scales.** A published refined R
  comes from refined `k_sol`, `b_sol`, `k_overall` *and* anisotropic scaling.
  With those pinned at 0.35 / 46 / 1 and `u_aniso=None` it will not be
  reproduced, and the gap will not distinguish a wrong mask from missing
  scaling. Either fit those two or three parameters by least squares **in the
  validation harness** — standard practice, and cheap, while the shipped default
  stays fixed — or restate the acceptance criterion as "R improves by X against
  no solvent, shell-resolved below 5 Å", which is measurable without any
  scaling. The first is worth the ~20 lines; without it the R number does not
  mean much.
- **Gradient check** in the style of `tests/test_torch_pipeline.py`: autograd
  through the mask against a finite difference.

- **Mask occupancy**, asserted to be in a plausible range on the example
  configuration, so the silent-no-op case above fails loudly in CI rather than
  in someone's results.

- ~~**Diffuse null test / convergence study.**~~ **done** —
  `tools/study_diffuse_solvent.py`, findings below. Note the null test as
  originally proposed does not exist: replicating one configuration gives a
  diffuse that is zero by construction and measures nothing, and the sub-voxel
  translation that replaces it is not a null either, because the grid pipeline
  does not commute with translation.

  **Still open**, and now better targeted: the study run so far varies the width
  and the grid on a water-free cluster. With explicit ordered waters the density
  in the hydration region is intermediate between protein and bulk, so where the
  level set falls depends on how many were kept — vary the **number of explicit
  waters** as the second axis (the width having turned out to be the weak one).
  If the diffuse does not change smoothly in it, the cutoff is sitting inside
  the hydration shell rather than outside it.

## What the R-factor found

**Which scale fit is the main one (2026-11-17).** `fit_solvent_rfactor.py`'s
main fit is binned by default since 2026-11-17 (`--scale-bins log`, one
overall scale per cctbx log bin with a solvent scale per bin, as mmtbx
scales), which is the method write-up's scaling. Every number in this note
before that date was measured with a single-scale main fit and, from
2026-11-09, the binned fit as an extra row (`--also-scale-bins`). The tool
still makes and reports both, and `pdb_rfactor.py` prints the same rows with
the same labels and order ("torch" single-scale, "torch, N scale bins"
binned): changing which one is the main fit moved no number (8VPW and 2YL0
before and after, to the printed digits; the default `--write-mtz` file has
the same columns and values, and only its history line now names the model
"main fit" rather than "binned row"). What did change is the fit tool's own
detail sections (fitted parameters, the no-solvent/with-solvent change, the
shell tables), which now
describe the binned fit; `--scale-bins 0` (`--single-scale`) restores the
single-scale main fit and every line printed from it. Old command lines keep
their meaning: `--also-scale-bins N` (or 0) given without `--scale-bins` still
means a single-scale main fit with that row (or none), and the timing labels
keep theirs ("fit, no solvent" and "fit, with solvent" the single-scale fits,
"fit, binned row" the binned fit with solvent; a binned main fit's no-solvent
fit is timed as "fit, binned no solvent"). One old command line prints more
than it did: `pdb_rfactor.py ... -- --scale-bins N` with a binned N (log, or
a number of bins) now shows the single-scale "torch, no solvent" and "torch"
rows beside the binned main fit, where before the no-solvent row was the
binned no-solvent fit and there was no "torch" row; with N = 0 it prints
what it did.

`tools/fit_solvent_rfactor.py`, on 7FPV: 74,301 amplitudes over 41.4–1.04 Å,
3,716 free, against the deposited coordinates as one asymmetric unit
(`expand_symmetry=True`, `density_scale=1`, deposited occupancies, isotropic
equivalents of the ADPs), grid 100 × 144 × 288, cutoff calibrated to gemmi's
Refmac mask occupancy of 0.2982.

**It passes — but only with a change to how the mask is built, and the reason
is the substantive finding.**

| mask | k_sol | b_sol | R-work | R-free |
|---|---|---|---|---|
| threshold, `mask_blur=0` (as shipped *before* this work) | 0.554 | 199 | 0.1983 | 0.2085 |
| threshold, `mask_blur=100` — **the shipped default now** | 0.388 | 48.9 | 0.1894 | 0.2056 |
| …and anisotropic overall scale | 0.388 | 49.1 | **0.1810** | **0.1947** |
| gemmi's geometric mask, through the identical fit | 0.386 | 40.0 | 0.1874 | 0.1996 |
| *mmtbx on the same isotropic model (the target)* | *0.340* | *13.3* | *0.1789* | *0.1936* |
| conventional values | 0.35 | 46 | — | — |

Read the first row against the last two. As shipped, the threshold mask fits
`k_sol = 0.554` and `b_sol = 199` — half again the conventional solvent density
and a B four times too large. That is the "somewhere unphysical" this criterion
was written to catch, and nothing inside the pipeline can see it.

Worth being precise about `b_sol = 199`, because the obvious dismissal is that
the scan hit its boundary: it does not. The scan runs to 400 and the subsequent
LBFGS moves the value freely; 199 is a genuine optimum, which makes it a
statement about the mask rather than an artifact of the search.

**The fit machinery is not what is wrong.** Handed gemmi's geometric mask and
changed in no other way, the same code returns `k_sol = 0.386, b_sol = 40.0` —
the conventional values, and close to what mmtbx independently fits on this
data (0.38 / 27 on the deposited model). So the fit recovers the right answer
when the mask is right, which is what makes the first row attributable to the
mask.

### A density threshold has no probe radius, and at 1 Å it shows

Compared voxel for voxel against gemmi's mask **at matched occupancy**:

| | ours vs gemmi Refmac |
|---|---|
| binarised voxel agreement | **0.864** |
| `\|F_mask\|` ratio, d > 2 Å | 1.0–1.2 |
| `\|F_mask\|` ratio, d < 2 Å | **~1.5** |
| `\|F_mask\|` correlation, d < 2 Å | **0.02–0.10** |

The threshold mask carries about half again as much high-resolution amplitude
as the geometric one, and that excess is *uncorrelated* with it — it is
structure, but not the geometric mask's structure. The cause is
straightforward: a geometric mask is built from vdW radius **+ probe** and then
**shrunk**, and those two steps exist precisely to smooth the boundary and
close the crevices between neighbouring atoms. A density threshold has no
equivalent and follows every one of them. The fit responds by driving `b_sol`
to 199, which is the model doing the only thing it can to suppress content it
cannot use.

**Smoothing the density before thresholding is the missing step**, and it is
one FFT pair on a periodic grid, exact and differentiable. Sweeping it:

| blur B (Å²) | σ (Å) | k_sol | b_sol | R-work | voxel agreement | `\|F_mask\|`/gemmi, d < 2 Å |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.554 | 199 | 0.1983 | 0.864 | 1.55 |
| 25 | 0.56 | 0.476 | 116 | 0.1928 | 0.900 | 1.16 |
| 50 | 0.80 | 0.439 | 79.9 | 0.1907 | 0.921 | 0.92 |
| **100** | **1.13** | **0.388** | **48.9** | **0.1894** | **0.939** | 0.56 |
| 200 | 1.59 | 0.366 | 37.2 | 0.1915 | 0.933 | 0.27 |

Everything moves monotonically toward the geometric-mask answer and R-work
turns over near B = 100 Å². That σ is **1.13 Å**, which is the size of a water
probe — the parameter arrives at the right physical value without being told
what it is, which is the strongest evidence here that the diagnosis is right
rather than merely a fitted improvement.

R-free bottoms out earlier, at B ≈ 50 (0.2042 against 0.2056 at B = 100), so
**B = 50–100 Å²** is the defensible range and the difference between them is
not resolved by this one structure.

### Where the improvement falls, which is the other half of the criterion

Solvent contribution is `|k_sol·exp(−b_sol·s²/4)·F_mask| / |F_protein|`:

| d (Å) | n | R-work no/with | ΔR-work | solvent term |
|---|---|---|---|---|
| 41.4 – 8 | 195 | 0.7287 / 0.2959 | −0.4328 | 177% |
| 8 – 5 | 548 | 0.2921 / 0.1938 | −0.0984 | 60% |
| 5 – 4 | 674 | 0.2331 / 0.1375 | −0.0956 | 17% |
| 4 – 3 | 1,805 | 0.2370 / 0.1590 | −0.0780 | 9.5% |
| 3 – 2 | 7,245 | 0.1787 / 0.1595 | −0.0192 | 3.0% |

The improvement tracks the size of the solvent term over nearly two orders of
magnitude, which is what says the term is doing solvent's job rather than
absorbing some other error. (The 177% is an amplitude ratio and legitimately
exceeds 100%: at very low resolution the solvent term is larger than
`F_protein` and largely cancels it. That cancellation is the effect the model
exists to represent, not a runaway scale.)

**A trap in reading the per-shell table.** Equal-count shells over a 1.04 Å
dataset show the *largest* ΔR in the highest-resolution shells — −0.38 at
1.04 Å, where the solvent term is 0.0% of `F_protein` and `exp(−b_sol·s²/4)` is
about 10⁻²¹. Bulk solvent is not working at 1 Å. The no-solvent column is not a
clean baseline: with no solvent term to absorb the low-resolution deficit, the
overall B compensates (it refines to −5.0 Å²) and throws off every shell,
including those solvent never reaches. What the solvent restores there is the
*scaling*. This is why the tool prints the solvent-contribution column next to
ΔR, and why the fixed low-resolution bands above are the ones to read.

### What this changes upstream

**The parity test's conclusion does not transfer, and should not be relied on
for a real structure.** It reports 0.995 voxel agreement and `|F_mask|`
correlating at 0.9998, which reads as "the mask model barely matters". Both
numbers were measured on 200 clustered carbons in a 30 Å cell and, for the
transform, over low-resolution reflections only. The same comparison on a real
crystal at 1.04 Å gives **0.864** and a correlation of **0.02** beyond 2 Å. The
earlier numbers are not wrong; they are a sparse fixture at low resolution, and
the discrepancy is the same "sparse model has genuine vacuum, a real one has
only overlapping tails" effect that already overturned the fixed-fraction
cutoff recommendation. Two conclusions from that fixture have now been reversed
by a real structure, which is worth treating as a pattern rather than as two
accidents.

### `mask_blur`, and why it is a constant when the cutoff is not

**Implemented**: `SolventModel(mask_blur=...)`, defaulting to
`MASK_BLUR_DEFAULT = 100 Å²` for the density and the atom-presence field
(0 for the sphere field, whose edge is its own smoothing), applied before
`solvent_mask`.
`mask_blur=0.0` restores the unsmoothed threshold and every number measured
before it existed. The shipped model is now the second row of the table above,
not the first.

The cutoff is a calibration and this is not, which is worth being precise
about because the two look alike. The cutoff is a **density**, so it moves with
the B convention, the grid and how tightly the model packs — hence
`calibrate_cutoff`. `mask_blur` is a **length** expressed as a B factor, so the
same value means the same physical smoothing on any grid, of any structure, at
any resolution. That is what makes it shippable.

Three independent lines say 100 Å² (σ = 1.13 Å) is the right value, and none of
them was told the answer:

| | |
|---|---|
| R-work on 7FPV against deposited amplitudes | turns over at B = 100 |
| voxel agreement with gemmi's mask, 7FPV | 0.864 → **0.939**, peak at B = 100 |
| voxel agreement with gemmi's mask, 4WOR (P4₁, unrelated crystal) | 0.912 → **0.952**, peak at B = 100 |

Both crystals peak at the same value and fall away by σ = 1.4 Å, and σ = 1.13 Å
is essentially Phenix's `solvent_radius` of 1.11 Å. A probe radius is a
property of the solvent rather than of the crystal, so agreement between two
unrelated structures is what should be expected if the interpretation is right
— and it is the check that stops this from being a default calibrated on one
dataset, which is the mistake this note has already recorded twice.

R-free on 7FPV bottoms out slightly earlier (B ≈ 50), so 50–100 is the
defensible band and the default sits at the end of it that two structures and
the R-work curve agree on.

**Cost: it is not free, and on CPU it is not cheap.** The blur is an FFT pair
on the full grid. Measured on 7FPV, 100 × 144 × 288, float32, CPU:

| | mask_blur = 0 | mask_blur = 100 |
|---|---|---|
| build the mask | 2.0 ms | 53.8 ms |
| whole `apply()` | 22.5 ms | 61.6 ms |
| whole configuration | 84.8 ms | 124.2 ms |

So the solvent path costs about 2.7× what it did on CPU. On CUDA it is 1.6×
and ~0.4 ms per configuration, measured — see "At production scale" below,
where the finding is that the blur's real cost on GPU is peak memory (+113 MB,
~1.5×) rather than time.

**One optimization is available and not taken.** `compute_fcalc` already
computes `ifftn(density)` for `F_protein`, and for real input
`fftn(d) = N·conj(ifftn(d))`, so the blur's forward transform is recoverable
from work already done — one FFT instead of two. It needs `compute_fcalc` to
hand back its grid, which complicates the checkpointing contract, so it is
recorded rather than done.

## The mask's source: atoms, not electrons

The last part of the low-resolution gap to mmtbx that survived the grid and
calibration work of 2026-11-10 (a median +0.0105 in binned R-free on 20
entries at 2.6-3.0 Å, against -0.0015 for gemmi's geometric mask on the same
grid, so a ceiling of about 0.012) turned out to be *what the threshold is cut
from*. A geometric mask is built from positions and radii and does not care
that a sulfur has 16 electrons and a carbon 6, nor what each atom's B is. The
electron density does both, and at 3 Å with B of 100-200 the boundary a
threshold draws through it is far from the geometric one.

Four candidates were tested one at a time on those 20 entries (and the
smoothing width on the same set): the smoothing width itself (50, 150, 200 Å²
against the shipped 100: no gain, +0.004, +0.009), a differentiable closing
after the threshold to give the mask a shrink step (`close_mask`; every
setting of width and level made it worse by 0.003-0.011, for the same reason
a wider blur does — more smoothing of the boundary is the wrong direction),
hydrogens left out of the source as gemmi's masker leaves them (+0.001), and
a source placed with one B for every atom: electron-weighted, half the gain
(-0.002 to -0.006 for B 10-60); **unit-weighted**, every atom its element's
IT92 shape divided by its electron count, +0.0105 → +0.0046 at B 20, every
one of the 20 entries better, and +0.0062 → +0.0017 on 20 entries at
1.8-2.6 Å. The width that matters is the total, B plus `mask_blur`: totals
of 70-110 Å² measure alike at low resolution (+0.0041 to +0.0042), 120 gives
+0.0046 and 130 +0.0051, while SW40 prefers 120 (−0.0005) to 70 (−0.0001), so
B = 20 with the shipped 100 Å² is a compromise rather than an optimum. Scaling each
atom's width by its van der Waals radius squared changes nothing (+0.0044
against +0.0046), as the radii of C, N, O and S differ by under 20%. The
hydrogen question was carried by only two of the 20 entries, since the rest
deposit none; on those two, leaving hydrogens out of the field hurt. That is
the R-factor tool's default mask source now (`--mask-source atoms`, against
`density`, every run before); in the library it is what `set_atoms(elements)`
gives under the default source since 2026-11-18 (or `source_b=` with
hand-built kernels and `mask_source_weights`). The field is a second density
placement from the same coordinates with uniform-B kernels, which
`structure_factors_one_config` takes as `mask_kernels=` and places alongside
the density; F_protein is untouched. On 7FPV cut to 3 Å the binned R-free
goes from 0.1921 to 0.1845 against mmtbx's 0.1811. SW40, the gate that
nothing at high resolution may move: median gap +0.0010 → -0.0005, better on
35 of 39 entries, one worse by 0.0012 (2YL0 at 0.9 Å), so the source is a
gain at every resolution and the first change that puts the median SW40
entry ahead of mmtbx.

## Soft spheres of the Lennard-Jones radius

The atom-presence field still drew its boundary at a density LEVEL, which
depends on how crowded the neighbourhood is, and gave every element the same
width. The next source (`lunus/sf/mask_spheres.py`, the R-factor tool's
default since 2026-11-10) puts each atom down as a flat-top sphere of radius
sigma/2, sigma its OPLS united-atom Lennard-Jones diameter (Jorgensen and
Tirado-Rives 1988, as Tinker's `params/oplsua.prm` distributes it), with a
0.5 Å Fermi edge and no further smoothing. The united-atom types carry their
hydrogens implicitly, which is how a model without hydrogens gets a methyl
carbon (3.905-3.91 Å) larger than a carbonyl carbon (3.75) or a ring carbon
(3.55); ligands, ions and unknown names fall back to gemmi's van der Waals
radius on the same scale. The sphere is five Gaussians fitted once per
radius (`SPHERE_FIT_TABLE`, precomputed for every radius the table and the
fallback produce), so the placement and its gradients are the density's and
the setup costs nothing.

Binned R-free gap to mmtbx, medians, same entries as above:

| set | atom-presence field | spheres | better on | element radii instead |
|---|---|---|---|---|
| 20 entries, 2.6-3.0 Å | +0.0046 | −0.0003 | 19/20 | +0.0015 |
| 20 entries, 1.8-2.6 Å | +0.0017 | −0.0017 | 19/20 | |
| SW40, 39 entries | −0.0005 | −0.0018 | 38/39 | |

gemmi's geometric mask reaches −0.0015 on the first set, so the spheres sit
at the ceiling. The united-atom radii beat element radii on 18 of 20
low-resolution entries (median 0.0022). What else was measured on the low-
resolution set: the usual 100 Å² smoothing on top of the spheres (+0.013,
the edge and the smoothing stack), 25 Å² (+0.0025), radius offsets of −0.2,
+0.2 and +0.4 Å (−0.0013, +0.0005, +0.0030) and a 0.4 Å edge (−0.0013).
Those sweeps used a first radius table written from memory (alpha and
aromatic carbons, Arg CZ and water off by up to 1.5 Å in sigma); on the
published table the offset was re-checked (−0.2 / 0 / +0.2 Å: −0.0007 /
−0.0003 / +0.0000), so the default sits in a flat optimum, and the table
above was re-measured after two later fixes (charged atoms such as O1- had
fallen back to the generic element; one hydrogen anywhere had switched the
whole model to explicit-hydrogen radii, now decided per residue). In the library: the default since 2026-11-18,
whenever the model knows the atoms' names; see "In the library: the mask
source follows the atoms" below.

### A fixed level instead of a calibration

With spheres the calibrated cutoff lands near one sphere overlap on every
model without hydrogens (median 0.93-0.95 across the three sets, range
0.86-1.09), which is where a sum of sigma/2 spheres should be cut: an
isolated sphere reaches 1 only at its centre, so the level set at 1 runs
through the region where neighbouring spheres overlap. So the tool's default
since 2026-11-10 (`--mask-level auto`) cuts the field of a model WITHOUT
hydrogens at 1.0 overlaps, with no gemmi target and no search, and until
2026-11-22 calibrated a model WITH any (since then those have a fixed level
too; see "Hydrogens: a level from the hydrogen fraction" below). Binned R-free
gap to mmtbx, medians, same entries:

| set | calibrated | 0.8 | 0.9 | 1.0 | 1.1 | auto as of 2026-11-10 (1.0, calibrated if H) | that auto vs calibrated, per entry |
|---|---|---|---|---|---|---|---|
| 20 entries, 2.6-3.0 Å (2 with H) | −0.0003 | +0.0035 | +0.0002 | −0.0009 | −0.0007 | −0.0010 | 13 better, 1 worse by > 0.001 |
| 20 entries, 1.8-2.6 Å (2 with H) | −0.0017 | +0.0003 | −0.0012 | −0.0020 | −0.0013 | −0.0020 | 9 better, none worse by > 0.001 |
| SW40, 39 entries (12 with H) | −0.0018 | −0.0008 | −0.0013 | −0.0014 | −0.0011 | −0.0016 | 7 better, none worse by > 0.001; median change 0 |

The last column counts the hydrogen entries, which that auto left calibrated.
On the entries it does change, those without hydrogens, the fixed level
against calibration is 13 better / 3 worse at 2.6-3.0 Å (median −0.0006),
9 / 7 at 1.8-2.6 Å (median 0) and 7 better / 14 worse / 6 equal on SW40
(median +0.0001, none by more than 0.001): a gain at low resolution, a wash
in the middle, and a slight loss on SW40 that the SW40 median shows as
−0.0018 to −0.0016. 0.9 would disturb SW40 least (median −0.0017, 13 of 39
better) but leaves six low-resolution entries worse by more than 0.001,
against one at 1.0; 1.0 is that trade.

Hydrogens are why 1.0 does not serve every model. A residue that carries
them has its sp3 carbons bare and a sphere per hydrogen, which packs the field
deeper, and its calibrated level runs from 1.12 to 1.46 with the hydrogen
fraction; cut at 1.0, the four low- and mid-resolution entries with hydrogens
lost 0.006-0.011. Typing those models united-atom with the hydrogens left out
of the field brings their calibrated level back to 0.93 (0.79-1.04) and at
1.0 recovers the loss at 1.8-3.0 Å (median of the four +0.0020 against
calibrated +0.0023), but costs SW40's twelve hydrogen entries 0.0009
(−0.0014 against −0.0023), so it was not adopted; the level rule below was.
The hydrogen count is taken after `--select`: a model whose hydrogens are
selected away is cut at 1.0 like any model without them, so a
with/without-hydrogens comparison that wants one mask rule for both arms
should pass `--mask-level calibrate`. Not measured: the fixed level's
dependence on the field's absolute scale, which calibration absorbed, for
models with many partially occupied atoms.

The time saved is the 62 thresholds of the search and gemmi's reference-grid
mask: on these sets mask and gemmi time fell from 6.3 / 6.1 / 30.9 s to 1.2 /
2.5 / 10.6 s, 7-10% of the torch total on one CPU at 4 threads. On the
1,000-entry GPU run the threshold step was 27% of torch time. `--mask-level
calibrate` restores the old behaviour for every model, and a number sets the
level by hand. auto also calibrates whenever the sphere field is built off
the settings the level was measured with (`--sphere-offset`, `--sphere-edge`,
`--mask-blur`, `--taper-frac`), since each of those moves where the field
crosses it. `--sphere-radii element` was on that list until 2026-11-22; it
now has a fixed level of its own (below).

The atom-presence field (`--mask-source atoms`) takes a level by hand too,
in its own unit, atoms/A^3 on the field as built (`--mask-source-b`,
`--mask-blur`, `--taper-frac` as given, and `--protein-blur` where it
exceeds `--mask-blur`; each atom weighted by its occupancy, its kernel
truncated at `--density-cutoff`), through the same path: no gemmi target,
no search. Its `auto` still calibrates: a fixed level was measured for it
(below) but not adopted. The density source takes no level (`--mask-level
calibrate`), nor does `--mask gemmi`.

#### Hydrogens: typed by their heavy atom, and a level from the hydrogen fraction

Since 2026-11-22 a model with hydrogens has a fixed level too, and since
2026-12-02 its hydrogens are sized by what they are bonded to. Each explicit
H or D is typed by its heavy atom (`mask_spheres.hydrogen_classes`): by name
in the standard residues and water (backbone H/HN on N; otherwise the H's
name is matched to the residue's heavy-atom locants, HD21 → ND2 in Asn or
CD2 in Leu, HG1 → OG1, HH11 → NH1, HA3 → CA, HXT → OXT), and by geometry for
the rest (the nearest heavy atom within 1.2 Å: ligands, unusual residues).
A hydrogen on N, O or S is **polar** and gets σ 1.0 Å; one on carbon,
aromatic or aliphatic, gets 2.42 Å (OPLS-UA's aromatic H); one neither route
types keeps 2.42 Å (`mask_spheres.H_SIGMA`). The heavy atoms are as before:
the sp3 carbons of a residue that carries hydrogens go bare. On the 132
hydrogen models below (R-free statistics on 131: 7P6M has no free set), the
names type 99.0% of 446,895 hydrogens, geometry 1.0%, and 2 are left untyped; where both apply they disagree on 0.13%,
mostly where altlocs confuse the geometry.

On models with hydrogens the calibrated level climbs with the hydrogen
fraction h = (H + D atoms) / (all atoms, waters and ligands included, after
`--select`), at a different slope for each radius table. Held at 1.0 at
h = 0 (so a model without hydrogens is cut exactly where it was), each slope
was fitted on 92 models with hydrogens (SW40, and the clean TR1000 entries at
2.6-3.0 and 1.8-2.6 Å) and tested on a hold-out of 39 at 1.5-1.8 Å that
played no part in the fit. Binned R-free gap to mmtbx, medians; "worse" is
worse than calibration by more than 0.001; the taper is half the level:

| rule | fitted set (92) | worse | hold-out (39) | worse |
|---|---|---|---|---|
| united-atom radii, hydrogens typed, 1.0 + 0.75 h | −0.0028 (calibrated −0.0028) | 7 | −0.0039 (calibrated −0.0042) | 2 |
| element radii, 1.0 + 1.17 h | −0.0006 (calibrated −0.0011) | 11 | −0.0023 (calibrated −0.0025) | 1 |

How the typed sizes and the 0.75 slope were chosen (2026-12-02). The sizes
were screened at the calibrated level, and that screen saw the hold-out too:
polar σ 0 (no sphere) against 1.0 on all 131 models (fitted −0.0022 against
−0.0028; held out −0.0042 both, 1.0 ahead on counts, 1 model worse than the
uniform-hydrogen rule by more than 0.001 against 4); C–H σ 2.42 against 2.5
on the hold-out only (−0.0042 against −0.0040; 2.5 dropped as a tie, the
current value kept); C–H 2.8 and 3.1 on the fitted set, both worse (−0.0017,
−0.0010). The slope was then swept at 0.55-0.95 on the fitted set alone:
0.75 was best (0.65 −0.0025, 0.85 −0.0026, 0.95 −0.0023, the four within
0.0005), and the hold-out tested that slope without having informed it. At
a flat 1.0, without the h term, typed hydrogens lose (16 of 39 hold-out
models worse than the uniform-hydrogen rule by more than 0.001): typing them
takes about a fifth of the h dependence away, not all of it. A level that follows the *local* hydrogen field instead
of the whole model's h — equivalently, hydrogen spheres weighted w < 1 at a
level of 1.0 — was measured at w = 0.1-0.7 and lost to the global slope
(best −0.0016 at w = 0.3, 19 fitted models worse than the uniform-hydrogen
rule by more than 0.001). Against the uniform 2.42 Å hydrogens
and 1.0 + 0.89 h it replaced, the typed rule is better on 78 of 92 fitted
models and 24 of 39 held out, worse by more than 0.001 on 1 and 0.

Element radii need the steeper slope: at a united-atom slope they lose on
the fitted set and at a flat 1.0 they lose badly (+0.0047, 74 worse). Their
level also drifts a little with resolution (the fully protonated median is
1.56 at 1.8-2.6 Å, 1.48 at 1.5-1.8 Å), which is why their rule is the looser
of the two. Calibrated, element spheres trail united-atom spheres on
hydrogen models as they do without. Almost every measured model is either
nearly without hydrogens (h below 0.06: a few on ligands) or fully protonated
(h 0.44-0.51). **Only four are partly protonated**, all in the fitted set
(gap; level):

| entry | h | ua rule | ua calibrated | element: rule − calibrated gap |
|---|---|---|---|---|
| 5O76 | 0.171 | −0.0082 (1.128) | −0.0065 (0.968) | −0.0008 |
| 9L5U | 0.267 | +0.0007 (1.200) | +0.0009 (1.091) | −0.0001 |
| 2YL0 | 0.313 | +0.0009 (1.234) | +0.0004 (1.102) | +0.0003 |
| 5MHX | 0.416 | −0.0030 (1.312) | −0.0035 (1.111) | +0.0005 |

On all four the straight line in h sits 0.11-0.20 above the calibrated level
(their calibrated levels sit near 1.1, not on the line), and the cost is no
more than the rule's usual spread. Four models are thin evidence for that
range; a partly protonated model is where the rule is least tested. The
level is `mask_spheres.sphere_level`, which the tool and `SolventModel` both
call.

Which radius table counts: "united-atom" is the table chosen by atom and
residue names (`--sphere-radii ua`, or `set_atoms` with names), and atoms the
table does not cover (ions, unusual ligands) fall back to element radii inside
it. Those models are what the 0.75 slope was measured on, so it applies to the
whole model. The 1.17 slope is for element radii on every atom, hydrogens
included and untyped. Other hydrogen sizes (`--h-sigma-polar`,
`--h-sigma-ch`, `h_sigmas=`) are for experiments: auto calibrates them, and
`SolventModel(cutoff=None)` refuses them.

#### Element spheres without hydrogens, and what was not adopted

Element-radius spheres need no calibration without hydrogens either: their
calibrated level sits at 1.0, and at 1.0 they beat the calibrated
atom-presence field (SW40 −0.0012 against −0.0003; 2.6-3.0 Å +0.0018 against
+0.0050; 1.8-2.6 Å +0.0003 against +0.0023; the atom field was not run at
1.5-1.8 Å). They trail united-atom spheres by 0.001-0.0025, and by 0.0009 at
1.5-1.8 Å, where 134 of 310 entries are worse than united-atom by more than
0.001: the fallback for a model known only by its elements, not a rival. On
the 1.5-1.8 Å hold-out united-atom spheres at 1.0 match calibration as
elsewhere (310 entries without hydrogens, −0.0012 at both, 5 worse; 31 of 480
worse at 1.8-2.6 Å).

Two candidates were measured and set aside:

- **The atom-presence field at a fixed level.** 0.024 atoms/Å³ (on the field
  at `--mask-source-b` 20 and `--mask-blur` 100) ties calibration on 598
  models without hydrogens (39 worse; 0.023 has 48), but its calibrated level
  drifts from 0.0247 at 1.8-2.0 Å to 0.0230 at 2.4-2.6 Å and 0.0228 at
  2.6-3.0 Å, tracking the water fraction (R² 0.62; d_min adds nothing): the
  Gaussian tails of a water-rich surface sum and swell the field. Element
  spheres at 1.0 beat it without the drift.
- **A union of spheres.** Each sphere's profile s replaced by −log(1 − 0.98 s),
  so that the summed field cut at L is the union 1 − Π(1 − 0.98 s_i) cut at
  1 − exp(−L). On hydrogen models it is the best field measured (hold-out
  −0.0042 calibrated, −0.0040 at its own rule 0.78 + 1.105 h), but without
  hydrogens it loses to the sum (2.6-3.0 Å: 47 of 91 worse at 1.0; 1.8-2.6 Å:
  203 of 480): counting overlaps acts like the geometric mask's probe-and-shrink,
  which a union does not. Adopting it would mean a second field for hydrogen
  models.

The data are kept outside the repository with the runs' scripts and job
lists: `ATOM_LEVEL_SWEEP_2026-11-19.txt` and `atom_level_logs_2026-11-19/`
(the atom field), `mask_field_holdout_hi349_2026-11-22/` (the 1.5-1.8 Å
hold-out, united-atom, union and element spheres) and
`mask_field_el_H_2026-11-22/` (element and united-atom spheres on the 131
hydrogen models), and `mask_h_radii_2026-12-02/` (typed hydrogens: the sizes,
the slope sweep, the hydrogen weights, the hold-out and the default as
shipped).

### In the library: the mask source follows the atoms

Since 2026-11-18 `SolventModel` defaults to `mask_source="auto"`, which uses
the best field the model can build from what it has been told about the
atoms, in the order the measurements above rank them (h the hydrogen fraction
of the atoms `set_atoms` was told). Until 2026-11-22 `set_atoms(elements)`
gave the atom-presence field and a model with hydrogens needed `calibrate()`:

| told | field | cutoff=None |
|---|---|---|
| `set_atoms(elements, atom_names, residue_names, residue_ids, coordinates=)` | soft spheres, united-atom radii, hydrogens typed by heavy atom | 1.0 + 0.75 h (1.0 without hydrogens), taper half the level |
| `set_atoms(elements)` | soft spheres, element radii | 1.0 + 1.17 h (1.0 without hydrogens), taper half the level |
| `mask_source="atoms"`, `set_atoms(elements)` | atom-presence field, B = 20 Å² | an error until `calibrate()` |
| nothing | an error naming both fixes | — |
| `mask_source="density"` | the electron density, as before | an error: give the cutoff in e/Å³, or `calibrate()` |

`set_atoms` takes plain per-atom sequences, so no structure library is
needed: from a biotite `AtomArray` `aa` it is
`set_atoms(aa.element, atom_names=aa.atom_name, residue_names=aa.res_name,
residue_ids=list(zip(aa.chain_id, aa.res_id, aa.ins_code)))`, which gives
the radii cctbx labels give bit for bit on every atom of 8VPW, 2YL0 and 7FPV,
hydrogens included; from cctbx, `mask_spheres.names_from_cctbx_labels`
splits the labels into the same columns. Without `residue_ids` the
per-residue hydrogen rule above has nothing to group by, and one hydrogen
anywhere makes the whole model explicit-hydrogen. The kernels are built on
first use, for the grid, cell, device and dtype of the call, and cached;
`structure_factors_one_config` and `_batch` use them whenever no
`mask_kernels=` is passed, and an explicit `mask_kernels=` still wins.
"auto" decides from `set_atoms` alone, never from the kernels passed, so
that `calibrate()` and the structure-factor call cannot read one field two
ways: kernels built by hand without `set_atoms` go with an explicit
`mask_source="spheres"` or `"atoms"`, as `spheres=True` and `source_b=`
always required. `mask_field()` places the field for `calibrate()`.

Given the R-factor tool's inputs (coordinates, cctbx symmetry weights as
occupancies, grid, cell, symmetry operations, reflections), this default --
`SolventModel()`, `set_atoms` with names, `cutoff=None`, through
`structure_factors_one_config(..., return_parts=True)` -- gives the tool's
mask and F_mask bit for bit, on 3I7M (no hydrogens, level 1.0) and 2YL0
(hydrogens kept, level 1.278), at 3 Å in `tests/test_mask_parity.py` (which
skips unless `pdb_rfactor.py` has fetched those two entries into
`examples/compare_gemmi`) and at
full resolution when measured (2026-11-22), whatever `blur=` is passed for
the protein. That is with the density cores uncompiled, as the tool places
the field; the compiled CPU core agrees to 1e-15 in a process without cctbx,
but on branches without master's fix for cctbx's OpenMP stub (fbaf33f) it
is wrong once cctbx is loaded.

Knowing nothing is an error rather than a fall back to the density, which
measured worst of the three, so that no caller gets the weakest mask without
asking for it: code written before 2026-11-18 that relied on the density
default now raises until it says `mask_source="density"` or calls
`set_atoms`. The fixed level is used only where it was measured: spheres from
`set_atoms` (the default offset and edge), no `mask_blur`, taper half the
level. Sphere kernels passed by hand may have been built with any settings,
so `cutoff=None` raises with them, `set_atoms` or not. A model with
hydrogens told its names without `residue_ids` raises too: without them every
residue is typed explicit-hydrogen, not per residue as the level was measured. `spheres=True` and
`source_b=B` remain, as `mask_source="spheres"` and `"atoms"` at B; an
explicit `mask_source="spheres"` takes elements alone as element radii, like
"auto".

## What the density cutoff costs

The R-factor above was measured at an atomic density cutoff of 0.01 e/A^3 --
what `xtraj.py` then defaulted `gemmi_cutoff` to, and what this tool hardcoded
until `--density-cutoff` was added. It was not gemmi's default, which is 1e-5,
nor `kernel_torch.py`'s, which is also 1e-5: only xtraj loosened it, and it
loosened it a thousandfold.

**That default has since moved to 1e-4**, on the evidence in this section
together with the engine-parity and direct-summation results in
`docs/design.md` ("Of those two terms, the cutoff dominates" and "Settled
against exact direct summation"): parity with gemmi over 1,496,008
reflections at `d_min` 1.2 improves from mean R 0.0534 to 0.0020, and against
exact cctbx direct summation gemmi reaches R 0.000564 and torch 0.001651. The
numbers immediately below are therefore the *old* default against the new
one, and the second row is now what a default run gives.

Re-run on 7FPV with nothing else changed (`--aniso`, same grid, same
calibration):

| cutoff | R-work | R-free | k_sol | b_sol | R-work, no solvent |
|---|---|---|---|---|---|
| **0.01** (xtraj default, and what the row above used) | 0.1810 | 0.1947 | 0.388 | 49.1 | 0.2654 |
| 0.001 | 0.1802 | 0.1940 | 0.402 | 47.3 | 0.2706 |
| 0.0001 | **0.1802** | **0.1939** | 0.404 | 47.4 | 0.2715 |
| 0.00001 (gemmi's default) | 0.1802 | 0.1939 | 0.404 | 47.5 | 0.2716 |
| *mmtbx on the same isotropic model (the target)* | *0.1789* | *0.1936* | *0.340* | *13.3* | — |

Tightening buys 0.0008 in both R-work and R-free, and converges by 1e-4. That
is small, and the headline conclusion of the section above -- that the mask
model is sound -- does not depend on it. Two details are worth more than the
headline:

**It closes about a third of the residual.** The gap to the mmtbx target goes
from 0.0021/0.0011 to 0.0013/0.0003; R-free ends up within 0.0003. That
residual was attributed to the missing anisotropic kernel, and part of it was
density truncation instead.

**The solvent scales move toward the conventional values** -- k_sol 0.388 ->
0.404, b_sol 49.1 -> 47.4 -- which is this harness's own criterion for a model
being physical. And note the NO-SOLVENT R-work climbing, 0.2654 -> 0.2716,
while the with-solvent R falls: the truncated density was flattering the
unmodelled-solvent case. Both say the truncation was being absorbed into the
fitted parameters rather than showing up as R, which is exactly the failure
mode this gate exists to catch, in miniature.

### What it costs in time, and what it does not

Measured elsewhere, on the diffuse side:

- gemmi's density calculator, CPU, 2 frames: 1.16x at d_min 1.5, 1.47x at 3.0.
- the torch density calculation, CUDA, 2501 frames at d_min 1.8: 176 s -> 310 s, **1.76x**.
  The density calculation's work goes as the cutoff radius cubed, so it pays more than gemmi
  does; take the 1.76x, not the 1.16x, when budgeting a torch run.

On the diffuse correlation against data it moved the third decimal place -- the
same order as the R factors here.

So 0.01 is defensible as a DEFAULT: it is nearly 2x faster on the torch path
for a difference exploratory work will not see, and it is why the default has
not been changed. For a production number -- an R factor, a published
correlation -- use 1e-4. Nothing beyond 1e-4 is measurable.

NOTE THE B FACTORS when reading any of this. The effect depends strongly on
them, because the cutoff is an ABSOLUTE density and a large B flattens atoms
and lowers their peak, so more of each falls below it. `test_xtraj_smoke.py`
measures 0.9148 correlation against cctbx at B=180 against 0.9744 at B=45, for
the same cutoff of 0.01. 7FPV's refined isotropic Bs and the diffuse runs'
blur-dominated ones are both in the gentle regime; a coarse `d_min` is not,
since xtraj sets `b_iso = 20*d_min^2` when it is not reading B from the model.

## The FFT-artifact blur is the same operation as `mask_blur`

Atoms can be placed on the grid with an extra B and the spread removed afterwards with
`exp(+blur·s²/4)` — `compute_fcalc`'s `blur=`, which gemmi does by default.
In exact arithmetic it cancels; what it buys is that a sharp Gaussian sampled
on a finite grid is badly represented and a spread one is not.

**It is literally the same operation as `mask_blur`.** Adding B to an atomic
form factor convolves that atom with a Gaussian, density is a linear sum of
atoms, and convolution is linear — so placing density with `blur=B` is exactly
convolving the grid by B. Verified to 1e-4 of peak, the residual being the
real-space taper truncation.

Two consequences, and they point in opposite directions.

**Do not un-blur `F_mask`.** `f_solvent` passes `blur=0.0` and that is correct:
the mask is a 0/1 function, not a blurred density, so multiplying it by
`exp(+blur·s²/4)` would amplify its high-resolution content for no reason. It
has no B to undo.

**But do subtract the pipeline blur from `mask_blur`,** because the density the
mask is thresholded from *does* carry it, and the two smoothings add. A run
with `blur=40` and the default `mask_blur=100` would hand the mask 140 Å² —
1.4× the probe radius calibrated against two crystals, varying with a knob
that is supposed to cancel out of the answer entirely. `mask_blur` is therefore
a **total**: `SolventModel.build_mask(..., pipeline_blur=B)` applies only the
remainder, `structure_factors_one_config` passes its own `blur` through
automatically, and the mask a structure gets is invariant to the trick. A
pipeline blur exceeding `mask_blur` warns, since nothing downstream can sharpen
a density back.

### How much blur, and why not "always the same amount"

Measured against **exact direct summation** (cctbx, no grid) by a saved
script, rerun 2026-11-15: 7FPV at `d_min` 2.0 with hydrogens dropped, 1,814
atoms, every atom at the one B of the row, 10,992 reflections, grid
54×72×150 (voxels 0.63-0.66 Å), density threshold 1e-4 with the 0.1 Å taper;
R on amplitudes over all reflections, after one overall scale:

| B_iso | blur 0 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| **2** | **0.186** | 0.0046 | 0.0003 | 0.0003 | 0.0028 |
| 10 | 0.0080 | 0.0004 | 0.0002 | 0.0004 | 0.0033 |
| 30 | 0.0002 | 0.0002 | 0.0003 | 0.0008 | **0.0054** |

(The earlier, unscripted version of this table, which predates the current
threshold and taper, had the same R = 0.186 at B = 2 with no blur but a much
milder blur-80 column: 0.0006 / 0.0007 / 0.0012.)

The top-left number is the case that matters: **R = 0.186 at B = 2 with no
blur**, which is 37× this pipeline's entire disagreement with gemmi, and
per-atom B from a topology file routinely goes that low. Without the trick,
`use_top_bfacs=True` on a low-B model is not slightly degraded, it is wrong.

The bottom-right number is why "always blur generously" is also wrong. The
un-blur multiplies by `exp(+blur·s²/4)` — at `d_min` 2 Å and blur 80 that is a
factor of 148 — applied to whatever error is present, so at B = 30 an 80 Å²
blur is **34× worse than none** on the unrounded R (27× from the rounded
table entries; 36× without the scale).

`cell_utils.recommended_blur(b_min, grid_shape, orth_matrix)` returns the
smallest blur that reaches the floor and no more. The target comes from
sampling: σ = √(B/8π²) must be resolved by the voxel, the floor above is
reached at σ ≈ 0.85 voxels, so `B_target ≈ 57 h²` with `h` the largest voxel
dimension. It returns **0** whenever the model's own B already clears it —
which is the case for the published compare_gemmi configuration and for 7FPV at
`d_min` 1.04, so nothing already measured moves. `xtraj.py`'s torch engine
takes `torch_blur=auto` (default), a number, or 0.

## What detaching the mask costs, and why freezing it is the better answer

`detach_mask` cuts the autograd edge from the mask back to the density. It
changes no forward value — `detach()` is an identity on data — so it can only
change what `backward()` returns.

**The default is now `False`.** The forward pass rebuilds the mask from the
current density on every call, so a backward pass that treats it as constant is
the gradient of a *different model* than the one being evaluated. Measured on
7FPV, 3,341 atoms, 11,011 reflections to 2.0 Å, coordinates displaced 0.296 Å
and refined against a known target with Adam (learning rate swept for each, so
neither is penalised for gradient magnitude):

| | best loss / start | mean displacement |
|---|---|---|
| `detach_mask=True` | 0.00787 | 0.265 Å |
| `detach_mask=False` | **0.00163** | **0.213 Å** |

4.8× lower loss, and 2.5× more of the displacement recovered. The live gradient
costs ~25% more per step, since the mask FFT joins the backward graph.

**A synthetic fixture got this badly wrong, and the way it did is the useful
part.** On 100 random carbons in a 25 Å cell the same measurement gives
`cos(detached, live) = −0.5`, and refinement *diverges* with the detached
gradient — the loss ends 169× worse. On 7FPV the cosine is **+0.77** and both
settings converge. The mechanism: a sparse model's calibrated cutoff sits far
down the density tail, so the taper shell is thin, and `∂mask/∂ρ ∝ 1/w`
amplifies the solvent term until it dominates and reverses the sign. A packed
crystal never enters that regime. This is the fifth conclusion in this note
that a sparse fixture got wrong — see also the fixed-fraction cutoff, the
parity voxel agreement, `mask_blur`'s benefit, and the saturated-mask gradient
test.

### Why the long-term answer is a frozen mask, not a live one

`detach_mask=True` is not simply a worse gradient. It is the *correct* gradient
of the model in which the mask is **held fixed** — which is what Phenix and
REFMAC actually do, recomputing the mask once per macro-cycle and holding it
constant while gradients flow. Today's pipeline implements neither cleanly: it
has the forward of the live model and the backward of the frozen one. Both
alternatives are coherent; freezing is the better one, for four reasons.

**It removes the worst-conditioned term from the gradient.**
`∂mask/∂ρ = (π/2w)·sin(πx)` is nonzero *only* inside the taper shell, so the
gradient is carried by a thin set of voxels whose membership changes discretely
as atoms move. That makes `∂F/∂x` depend partly on grid alignment rather than
on the structure — Constraint 1's argument, and the same discretization
sensitivity the diffuse study measured. Freezing keeps the mask in the forward
model and takes it out of the derivative.

**It generalises to B, where per-quantity detachment is only a patch.** With
B differentiable, a live mask grows into the protein as B rises — backwards,
since the envelope is a property of the molecular boundary, not of thermal
motion (Constraint 3). A frozen mask gives `∂mask/∂B = 0` *by construction*,
which is exactly geometric-mask semantics, with no need to detach quantities
selectively.

**It is cheaper where cost actually binds.** A pinned mask is not rebuilt each
step: no taper evaluation, no `mask_blur` FFT pair, and no mask transform in
the backward graph. On CUDA that is ~0.4 ms and, more importantly, the +113 MB
of peak memory the blur costs — amortised over a whole macro-cycle instead of
paid per step, against a constraint the ensemble path is already bounded by.

**It makes the inner problem consistent.** Within a macro-cycle, forward and
backward agree on one fixed mask, so the optimizer descends a genuine
objective; the mask update becomes an outer fixed-point iteration. That is a
cleaner object than one non-convex objective with a moving level set inside it.

**One thing freezing must not do: share a mask across ensemble members.** A mask
held fixed across configurations has zero variance and contributes *exactly
nothing* to `⟨|F|²⟩ − |⟨F⟩|²`. Freezing is across optimizer steps, per member —
never across the ensemble. See "The diffuse observable" above.

**Not implemented**, because nothing can pin a mask across calls today:
`SolventModel` rebuilds it inside `apply()`. It needs a way to compute a mask,
hold it, use it for both forward and backward, and refresh on demand — at which
point `detach_mask` stops being a choice between a right and a wrong gradient
and becomes a choice between two models.

## What the parity test found

`tests/test_solvent_gemmi.py`, on 200 carbons clustered in a 30 Å cell at 0.625 Å
grid spacing, cutoff calibrated so both models call the same fraction of the
cell solvent (0.886).

**The convention matches.** gemmi's mask is 1 in solvent and 0 in the molecule,
same as `solvent_mask`. Asserted by sampling at atom centres, since a flipped
mask is the easiest catastrophic error to make here and would otherwise show up
only as a strange `F_mask`.

**Agreement is inside the spread of gemmi's own conventions**, which is the
only defensible yardstick for comparing two different models:

| | binarised voxel agreement |
|---|---|
| ours vs gemmi `Cctbx` | **0.995** |
| gemmi `Refmac` vs `Cctbx` | 0.987 |
| gemmi `VanDerWaals` vs `Cctbx` | 0.985 |

`|F_mask|` correlates at 0.9998 with R = 0.036 over the low-resolution
reflections where bulk solvent contributes at all. So the threshold mask is a
defensible stand-in — the model difference is smaller than the disagreement the
field already tolerates between radii sets.

### But matching gemmi exactly forces a nearly hard threshold

**Retracted twice over — read the two notes below before the numbers.**
Everything in this subsection was measured while the density taper reached
zero AT the cutoff threshold, an error corrected on 2026-10-30: the taper
now begins at the threshold, so the density inside the cutoff radius is
identical to a hard cutoff's (see `kernel_torch.py`'s module docstring). On
this fixture, at its density cutoff of 0.01 e/Å³, the gemmi-matched mask
level of 1.45e-3 of peak was 0.0027 e/Å³, BELOW the density cutoff — i.e.
inside the shell the old taper had already suppressed — so the level set was
artificially steep and the "nearly hard threshold" was the density taper,
not the mask. Re-measured with the taper beginning at the threshold: the
matched level is 0.7% of peak (0.0129 e/Å³), the shell
is 411 voxels rather than 31, and widening to 1% of peak gives 908 shell
voxels (2.2×, not 19×) at agreement 0.9953 → 0.9958. The same fixture at a
1e-4 density cutoff gives 0.018 e/Å³ and 423 voxels, which is how we know the
old figure was the taper. `tests/test_solvent_gemmi.py` carries the new
numbers; its name is historical.

The original text follows. Matching gemmi's boundary puts the cutoff far out
in the density tail (1.45e-3 of peak here, with the old taper), where the
density falls through the taper's range in well under a voxel. The taper width cannot rescue it: `mask = 1` requires
`ρ ≤ cutoff − width`, so a width approaching the cutoff eliminates the fully
solvent region altogether (measured: width = 4× cutoff drops occupancy from
0.83 to 0.12).

The result is a mask that is smooth in principle and a hard threshold in
practice — 31 shell voxels out of 110,592 — which is precisely what the
gradients and the diffuse variance depend on.

The curve, on the same fixture, with width = ½ cutoff throughout:

| cutoff / peak ρ | solvent fraction | agreement vs gemmi | shell voxels |
|---|---|---|---|
| 1e-5 | 0.828 | 0.995 | 13 |
| 1e-3 | 0.830 | 0.995 | 93 |
| **1e-2** | **0.835** | **0.994** | **1,464** |
| 3e-2 | 0.850 | 0.978 | 2,331 |
| 1e-1 | 0.874 | 0.954 | 3,746 |
| 3e-1 | 0.920 | 0.908 | 8,701 |

(rows measured on the larger 400-atom fixture; the test's own numbers differ in
magnitude and not in shape)

**Recommendation, superseded — see "A real case" below.** The reasoning here
("put the cutoff near 1% of peak") was drawn from this sparse fixture and does
not transfer to a real structure, where the same calibration lands near 11% of
peak. Calibrate on occupancy, with `calibrate_cutoff()`; do not use a fixed
fraction of peak.

Note what this means for the diffuse work: a 2–3 voxel shell, which is what the
variance-bias argument asks for, is at the expensive end of this curve on a
0.625 Å grid and will be more expensive on the finer grids real `d_min` values
imply. The width, the grid and the diffuse bias have to be chosen together —
the convergence study in Validation is where that gets settled, not here.

### The cutoff is a calibration, not a constant

The matched cutoff moves by 4.6× between B = 20 and B = 60 on the test fixture
(0.0129 → 0.0595 e/Å³; it read as 21× with the taper reaching zero at the threshold, for the
reason given above), and by three orders of magnitude on a larger one. Borrowing B = 20's cutoff for
a B = 60 structure costs real agreement (0.996 → 0.974). A geometric mask does
not move with B and a density threshold does — so the cutoff must be calibrated
for the system, B convention and grid in use. The test asserts this rather than
describing it, so that a future hard-coded default fails loudly.

## What the diffuse study found

`tools/study_diffuse_solvent.py`, on a 200-atom cluster in a 30 Å cell, 8
configurations displaced by σ = 0.3 Å, low-resolution reflections only, cutoff
at 1% of peak density per the parity recommendation.

**The instrument, and what it is not.** Displace every configuration by the
same sub-voxel vector. For the underlying model this multiplies every `F(h)` by
one common phase, so `⟨|F|²⟩` and `|⟨F⟩|²` are both unchanged and diffuse is
exactly invariant. The grid pipeline does not reproduce that: `compute_density`
samples each atom at fixed voxel centres, so a displaced structure is
*resampled* rather than shifted, and recovering the true shift would require
interpolation. The residual is therefore **not a null test** and not a bound on
the error against the truth — it measures how far the discretized calculation
is from a translation-invariant one. Grid refinement is the complementary
measurement: it is closer to the continuum limit but moves the sampling of the
density and the mask together, so it cannot separate them. Differencing with
and without solvent is what isolates the mask's share.

**The mask multiplies the pipeline's grid sensitivity by about seven.** At
0.625 Å voxels, translation non-commutation is 3.6e-3 of the diffuse signal
without solvent and 2.0e-2 with it. The reason is not subtle: the mask is
nearly a step function, so it is far less bandlimited than the smooth atomic
density and correspondingly worse sampled.

**The solvent's contribution to diffuse is real and large** — 16% of the
protein-only diffuse in this system, and stable across grids (0.166, 0.161,
0.166 at three spacings). It is signal, not an artifact.

**Grid spacing is the lever; the taper width is not.**

| voxel | solvent signal | translation noise | refinement | signal / noise |
|---|---|---|---|---|
| 0.833 Å | 0.166 | 4.3e-2 | 2.8e-2 | 3.8 |
| 0.625 Å | 0.161 | 2.0e-2 | 1.5e-2 | 8.1 |
| 0.417 Å | 0.166 | 8.9e-3 | 5.7e-3 | 18.6 |

The noise falls roughly as the **square of the voxel spacing** while the signal
stays put. Against that, widening the taper barely helps: over a 16× change in
shell voxels (width 0.05 → 0.9 × cutoff) the noise moves only ~25%, because
what dominates is *where the sampled density crosses the cutoff*, not how
smoothly it crosses. That is worth stating plainly because the earlier reasoning
in this note — "diffuse wants a wider taper than Bragg" — is directionally right
and quantitatively almost irrelevant.

**Superseded: `mask_blur` is a cheaper lever than the grid.** The paragraph
that stood here recommended oversampling — raising `rate` to 2–3 to buy the h²
improvement at the cost of one FFT on a larger grid. That still works, but the
probe-radius blur added for the R-factor work buys more of the same thing for
less, which is unsurprising in hindsight: the mechanism the study identifies is
that *the mask is nearly a step function and therefore badly bandlimited*, and
the blur attacks that directly where a finer grid only samples it better.

Re-measured, same study, occupancy held fixed, taper width 0.5 × cutoff:

| voxel | translation noise, `mask_blur=0` | `mask_blur=100` | signal/noise |
|---|---|---|---|
| 0.833 Å | 4.31e-2 | **1.64e-2** | 3.8 → 6.5 |
| 0.625 Å | 1.99e-2 | **7.34e-3** | 8.1 → 14.3 |
| 0.417 Å | 8.94e-3 | **1.43e-3** | 18.6 → **74.4** |

The `mask_blur=0` column reproduces the published table above exactly, so this
is like-for-like and the anchoring change below did not move the baseline.

**The blur on a 0.833 Å grid beats refining to 0.625 Å without it** (1.64e-2
against 1.99e-2) — one FFT pair rather than a 2.4× larger grid, and the two
compose: at 0.417 Å the blur is worth a further 6.3×.

Two honest qualifications. The **solvent signal itself falls**, 0.166 → 0.105,
because a smoother mask genuinely fluctuates less; the noise falls faster, so
signal/noise improves everywhere, but this is not a free lunch and the blurred
mask is a weaker diffuse contributor. And the blur delivers the **2–3 voxel
shell** the taper-width argument wanted without widening the taper — 967 → 2,720
shell voxels at 0.625 Å — so `taper_width` can stay where it is.

**Recommendation: take the blur first, then oversample if the required
signal/noise is still not met.** The default `rate=1.5` gives `d_min/3`, so a
diffuse study at `d_min` 2 Å lands at 0.67 Å and, with the blur on, a
signal/noise near 14 rather than 8. Re-run this study when the system changes;
the numbers are one cluster in one cell and the *scaling* is the transferable
part, not the values.

**Note on the anchoring.** This study used to fix the cutoff at 1% of peak on
every grid — the recommendation this note has since superseded, and one that
cannot survive `mask_blur` at all, since blurring changes both the peak and the
shape of the density distribution, so the same fraction of peak carves out a
different fraction of the cell. It now holds the *occupancy* fixed instead, at
whatever the old rule produced, across blur values and across both grids. The
coarse/fine refinement comparison gains from that too: it previously used 1% of
each grid's own peak, which was already slightly inconsistent between them.

A cheap regression guard lives in `tests/test_solvent.py`
(`test_solvent_diffuse_signal_dominates_grid_alignment_noise`), pinned at a
factor of three on a 0.62 Å grid where the measured ratio is ~5.

## At production scale

`tools/bench_solvent.py`, float32, one configuration.

**Measured on CUDA**, 7FPV in its own cell (P2₁2₁2₁, 120 × 160 × 360, waters
excluded), whole pipeline warmed before timing:

| phase | ms, `mask_blur=0` | ms, `mask_blur=100` |
|---|---|---|
| density (3,165 atoms) | 5.3 | 5.4 |
| symmetrize | 0.6 | 0.6 |
| fft+extract (protein) | 0.3 | 0.3 |
| **solvent (whole `apply`)** | **0.9** | **1.1** |
| solvent, repeated block (steady state) | 0.7 | 1.1 |
| **per configuration** | **7.1** | **7.4** |

The last row is protein + solvent, not the tool's `total`. `total` sums the
phase rows and two of those OVERLAP — the mask build is inside `apply()`, not
additional to it — so it overstates the blurred configuration by the mask
build. Harmless before `mask_blur` (0.1 ms) and worth 1.5 ms after.

**Solvent costs ~1 ms per configuration either way.** The blur adds ~0.4 ms —
**1.6× on the solvent path, against 2.7× on CPU** — because a GPU FFT on this
grid is 0.3 ms where the CPU's is 20. On the 135,834-atom trajectory frame
(≈70 ms) that is ~1.6% of a frame. The cost is **per-grid, not per-atom**: the
mask, the blur and their FFTs scale with voxels while the density calculation scales with
atoms.

**On GPU the blur's real cost is memory, not time.** Peak device memory goes
229 MB without it to **342 MB** with — about +113 MB, which is the cached
frequency grid (27 MB), the `complex64` forward transform (55 MB) and its
inverse. That is a ~1.5× increase in the quantity `docs/performance.md` names
as the binding constraint for ensembles, so it is the number to check before
raising N, not the milliseconds. The cached grid is per `SolventModel` and
therefore shared across configurations, so it amortizes; the transform
intermediates do not.

Two measurement traps found in taking these, both worth keeping:

- **Warm the model, not just the pipeline.** `mask_blur` caches a grid-sized
  frequency array on first use *per `SolventModel` instance*. Timing a freshly
  constructed one charges that construction to the mask, which on CUDA read as
  a 1.5 ms mask build inside a 1.1 ms `apply()` — impossible, and how it was
  caught. `bench_solvent.py` now warms the instance too.
- **A fixed fraction of peak is not comparable across `mask_blur` values.**
  Blurring moves the peak and reshapes the distribution, so `--cutoff-frac
  0.01` gave occupancy 0.5516 unblurred and 0.2772 blurred — different masks,
  and `|F_total|/|F_protein|` of 0.9275 against 0.9758 comparing nothing. At a
  matched occupancy of 0.5516 the blurred mask gives 0.9394. Use
  `--occupancy`, which the tool now takes and warns about.

Two earlier figures for this were wrong and are worth recording as traps. A
"3.9% on compare_gemmi" number came from forcing a mask onto an all-atom MD
model by selecting the peptide — a configuration nobody should run, since that
model carries its solvent explicitly. And an "85.9% of the frame" number was
one-time CUDA library initialisation, `torch.linalg.inv` loading cuSOLVER on
first use, landing in the timed row: the same block repeated measured 0.7 ms.
Both benchmarks now warm the whole pipeline before timing.

### Fold last: the mask belongs in the model's own frame

Folding a model into a smaller cell destroys the boundary the mask needs.
Measured on the compare_gemmi topology, protein only, cutoff 1% of peak:

| frame | median ρ | occupancy |
|---|---|---|
| the model's own P1 box | 0.076 | **0.344** |
| folded into the crystallographic cell | 0.578 | 0.010 |

So a mask thresholded from the folded density describes a cell with no empty
space left in it. The order has to be: build the density in the model's frame,
**build the mask there**, then fold.

`supercell=(na, nb, nc)` on both entry points does that. The atoms are placed on the grid
onto the larger grid, the mask is built on it, and density and mask are folded
into the target cell separately — which is exact, because folding is linear, and
which keeps `exp(−B_sol·s²/4)` in reciprocal space where it belongs rather than
forcing the mask to be blurred in real space before it is added.

**Commensurate or refuse.** `symmetry_torch.supercell_factors()` derives the
factors from the two cells and raises unless each axis ratio is an integer,
because folding a density *grid* is only exact when the target tiles the source.
(Folding *atoms* is always well defined — the modulo in the density calculation's scatter —
which is why the constraint only appears once masks are folded.) A model
spanning several cells already contains its symmetry copies, so `supercell=`
refuses `grid_ops=` as well: expanding again would double-count, and summing a
mask over the symmetry orbit does not give a mask.

Without solvent, `supercell=` changes nothing observable, and there is a test
asserting exactly that against the direct path — if the two foldings ever
disagree, every supercell result is suspect.

### Retracted: "the compare_gemmi system cannot exercise this model"

An earlier version of this section said that, on the strength of a mask that
came out empty with any selection or cutoff. The measurement was real; the
explanation was wrong, and so was the conclusion.

The example was being run with `unit_cell=88.451,88.451,39.823` and
`space_group=P43`, carried over from a different example. The crystal is **PDB
7FPV, 34.196 × 45.558 × 99.044, P2₁2₁2₁**, and the simulation box is exactly a
2×2×2 supercell of it. Folding into the correct cell stacks the eight images
coherently and the boundary survives; folding into a cell with no integer
relationship to the box scatters 32 protein copies at unrelated positions and
fills it solid.

| configuration | atoms | occupancy in the box | occupancy after folding |
|---|---|---|---|
| wrong cell, 88.451 / P4₃, protein only | 77,056 | — | **0.0100** |
| **7FPV cell, P2₁2₁2₁, 2×2×2, protein only** | 77,056 | 0.3443 | **0.3122** |
| 7FPV cell, all atoms (explicit water) | 135,834 | 0.0022 | 0.0000 |

So the system exercises the model perfectly well, and the all-atom row is still
the degenerate case this note warns about — explicit bulk water leaves nothing
for a mask to find, which is a property of the model, not of the cell.

`calibrate_cutoff(density, 0.50)` on the folded protein-only density lands at
**1.1e-01 of peak**, the same ~11% found independently on 4WOR. Two unrelated
real crystals agreeing on the calibration is worth more than either alone.

**The lesson worth keeping** is about the diagnosis, not the cell: an empty
mask says the density has no empty space in it, and that has at least two
causes — a model that genuinely fills the cell (explicit solvent), and a model
folded into the wrong cell. `mask_occupancy()` detects the symptom; it cannot
distinguish the causes. Check that the box is a supercell of the cell before
concluding anything about the solvent, which is what
`symmetry_torch.supercell_factors()` is now for.

### The right input is a crystallographic model

One asymmetric unit in its own cell, with solvent channels. Two of them,
independently:

| structure | occupancy | shell voxels | `\|F_total\|/\|F_protein\|` |
|---|---|---|---|
| 4WOR, P4₁ | 0.5097 | 258,256 | 0.9176 |
| 7FPV, P2₁2₁2₁ | 0.5516 | 672,888 | 0.9275 |

— textbook solvent contents, and a 7–8% low-resolution contrast cancellation,
which is what this model exists to represent.

Both rows predate `mask_blur` and were taken at `mask_blur=0`, cutoff 1% of
peak. At the same occupancy with the blur on, 7FPV gives 0.9394 rather than
0.9275; the shell voxel counts roughly double, which is the blur delivering the
2–3 voxel shell without widening the taper. The conclusion — a real
crystallographic model exercises this and an MD box does not — is unaffected.

This also sharpens the scope statement at the top. Bulk solvent belongs with
crystallographic models and ensembles built from them; an all-atom MD box in
its own P1 frame already contains its solvent explicitly and needs no mask.

## A real case: 4WOR

P4₁, 48.499 × 48.499 × 63.430, waters excluded, 160 × 160 × 208 grid, d_min 2.0,
9,988 reflections. `F_total` built two ways — our threshold mask, and gemmi's
geometric mask through the same FFT and the same `f_total` — so the comparison
isolates the mask model in the quantity that would actually be fitted.

| cutoff | occupancy | shell voxels | R vs gemmi-mask `F_total` |
|---|---|---|---|
| 1% of peak (the sparse-fixture recommendation) | 0.3817 | 57,076 | 0.0528 |
| 0.3% of peak | 0.3752 | 5,932 | 0.0549 |
| **occupancy-matched, = 11% of peak** | 0.5085 | 377,216 | **0.0246** |

**The fixed-fraction recommendation was wrong for real structures.** Matching
gemmi's solvent content on 4WOR needs a cutoff two orders of magnitude higher
than the sparse fixture implied, and it is simultaneously twice as accurate
(R 0.025 against 0.053) and an order of magnitude smoother (377k shell voxels
against 57k). The earlier tension — "matching gemmi forces a nearly hard
threshold" — was an artifact of a model with genuine vacuum between its atoms.
A real structure has no vacuum, only overlapping tails, so carving out the same
volume takes a much higher threshold, and that threshold sits where the density
is varying quickly and the shell is thick.

Hence `calibrate_cutoff(density, target_occupancy)`: bisection to a requested
solvent content, run once at setup. It also refuses targets outside the
reachable range, which is **not** (0, 1) — a model with vacuum has an occupancy
floor at the vacuum fraction, and asking for less than that used to return a
meaningless cutoff without complaint.

**How large is the model difference, in context?** At the calibrated cutoff,
`F_total` from the two masks agrees to R = 0.025 overall and 0.036 in the worst
shell (> 6 Å). The solvent contribution itself — `F_protein` against `F_total` —
is R = 0.066 overall and **0.267 beyond 10 Å**. So the choice of mask model is
roughly a third of the size of the effect it models at low resolution: real, and
subdominant.

## float32 is not the limiting precision

Everything in the tests runs float64 for exact comparisons; production runs
float32 on a GPU, and the mask is the part of the pipeline most likely to care,
since its level set sits in the density tail and its taper shell can be a few
tens of voxels wide.

Measured, same structure through both precisions:

| cutoff | shell voxels (f32 / f64) | mean rel. error on F_total | max |
|---|---|---|---|
| 1% of peak | 1134 / 1134 | 1.3e-6 | 3.1e-5 |
| 1e-5 of peak | 9 / 9 | 1.2e-5 | 1.6e-4 |

The thin-shell case — the one a geometric-mask match forces — costs about 9×,
which is the expected direction and still small. **The shell voxel count is
identical in the two precisions in both cases**, so the level set does not move;
what differs is only the taper value within it.

For the diffuse observable, the cancellation-sensitive one, float32 against
float64 is **1.6e-6 with solvent and 3.0e-6 without** — the mask does not make
it worse.

Against `docs/performance.md`'s reproducibility floor for this pipeline — GPU
non-determinism of 4e-5 on Icalc and 2e-4 on diffuse — float32 sits one to two
orders of magnitude below the noise already present. It is not worth switching
the solvent path to float64.

## Cost

One extra FFT per configuration, plus the mask evaluation over the grid.

**Measured, not assumed** — CUDA, the corrected 120 × 160 × 360 grid
(`docs/performance.md`): `fft+extract` is **0.3 ms/frame** median and
`symmetrize`, a comparable grid-wide pass, is 0.6 ms, in a frame whose
per-frame work is ~70 ms. Directly measured on 7FPV, the solvent path costs
**~1 ms** — one more FFT plus a pointwise taper. The earlier note here — "at
300³ the FFT is not the cheap part" — was wrong; the density calculation is ~94% of the
per-frame work and everything else together is under 5 ms.

Two caveats that survive the measurement. Under guidance the cost lands per
configuration per guided step, so it multiplies with the ensemble. And it
interacts with `use_checkpoint`: the mask FFT must happen **inside** the
checkpointed region, or the density grid is retained for all N configurations
simultaneously and the peak memory that checkpointing exists to control comes
back.

## Why this matters outside lunus

sampleworks' `StructureFactorRewardFunction` (SFC_Torch-backed) is memory bound
on its ASU-grid batch and does not reach large systems. A lunus path with bulk
solvent is what would let it be replaced there. Until then, lunus can generate
`F_protein` only, and any synthetic MTZ it writes will lack the `Ftotal` set that
the SFC-based generator produces.
