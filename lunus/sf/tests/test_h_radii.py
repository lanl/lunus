"""
Explicit hydrogens in the sphere mask, typed by the heavy atom they are
bonded to (since 2026-12-02).

Each explicit hydrogen is polar (on N, O, S), aromatic or aliphatic (on a
ring or other carbon) -- by name in the standard residues and water, by
geometry for the rest -- and sized by class: mask_spheres.H_SIGMA, polar
1.0 A and C-H 2.42 A, the measured best (docs/solvent-design.md). A sigma of
0 makes a hydrogen no sphere at all. Models without hydrogens are untouched.
"""

import contextlib
import io
import os
import sys

import numpy as np
import pytest

from lunus.sf import mask_spheres
from lunus.sf.mask_spheres import (H_SIGMA, SIGMA_UA, hydrogen_classes,
                                   sphere_radii_from_names)

from conftest import REPO_ROOT, requires_cctbx

# Ser with backbone H, hydroxyl HG and C-H hydrogens; one residue id
SER = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C"), ("OG", "O"),
       ("H", "H"), ("HA", "H"), ("HB2", "H"), ("HB3", "H"), ("HG", "H")]
SER_CLASSES = ["", "", "", "", "", "", "polar", "aliphatic", "aliphatic", "aliphatic", "polar"]


def columns(atoms, resname, rid):
    names = [a for a, _ in atoms]
    elements = [e for _, e in atoms]
    return elements, names, [resname] * len(atoms), [rid] * len(atoms)


def test_ser_hydrogens_typed_by_name_and_sized_by_class():
    el, nm, rn, ri = columns(SER, "SER", ("A", 1))
    assert hydrogen_classes(el, nm, rn, ri) == SER_CLASSES
    radii, classes = sphere_radii_from_names(el, nm, rn, ri, return_h_classes=True)
    assert classes == SER_CLASSES
    # H on N and O: sigma 1.0; H on C: sigma 2.42; heavy atoms as before
    assert H_SIGMA == {"polar": 1.0, "aromatic": 2.42, "aliphatic": 2.42}
    assert radii[6] == 0.5 and radii[10] == 0.5
    assert np.all(radii[7:10] == 0.5 * SIGMA_UA["H"])
    assert np.array_equal(radii[:6], 0.5 * np.array(
        [mask_spheres.lj_sigma("SER", a, e, True) for a, e in SER[:6]]))
    # other sigmas, and the offset, which a no-sphere hydrogen does not take
    radii = sphere_radii_from_names(el, nm, rn, ri, offset=0.1,
                                    h_sigmas={"polar": 0.0, "aliphatic": 2.5})
    assert radii[6] == 0.0 and radii[7] == pytest.approx(1.35)
    radii = sphere_radii_from_names(el, nm, rn, ri, offset=0.1)
    assert radii[6] == pytest.approx(0.6)


def test_name_typing_across_residues_and_conventions():
    cases = [
        ("PHE", [("CB", "C"), ("CG", "C"), ("CD1", "C"), ("CZ", "C"), ("HD1", "H"),
                 ("HZ", "H"), ("HB2", "H")], ["aromatic", "aromatic", "aliphatic"]),
        ("THR", [("CB", "C"), ("OG1", "O"), ("CG2", "C"), ("HG1", "H"), ("HG21", "H")],
         ["polar", "aliphatic"]),
        ("ASN", [("CG", "C"), ("OD1", "O"), ("ND2", "N"), ("HD21", "H")], ["polar"]),
        ("LEU", [("CG", "C"), ("CD1", "C"), ("CD2", "C"), ("HD21", "H")], ["aliphatic"]),
        ("ARG", [("NE", "N"), ("CZ", "C"), ("NH1", "N"), ("HH11", "H"), ("HE", "H")],
         ["polar", "polar"]),
        ("MSE", [("CE", "C"), ("SE", "SE"), ("HE1", "H")], ["aliphatic"]),
        ("TRP", [("CD1", "C"), ("NE1", "N"), ("HE1", "H"), ("HD1", "H")],
         ["polar", "aromatic"]),
        # PDB v2 digit-first names and deuterium
        ("ALA", [("N", "N"), ("CB", "C"), ("1HB", "H"), ("D", "D")], ["aliphatic", "polar"]),
        ("HOH", [("O", "O"), ("H1", "H"), ("H2", "H")], ["polar", "polar"]),
    ]
    for res, atoms, want in cases:
        el, nm, rn, ri = columns(atoms, res, ("A", 1))
        got = [c for c in hydrogen_classes(el, nm, rn, ri) if c != ""]
        assert got == want, (res, got)


def test_geometric_fallback_types_a_ligand_hydrogen():
    # a ligand fragment: C-H 1.09 A, O-H 0.96 A, and a stray H 2 A from both
    atoms = [("C1", "C", (0.0, 0.0, 0.0)), ("O1", "O", (1.43, 0.0, 0.0)),
             ("H1", "H", (-0.36, 1.03, 0.0)), ("HO1", "H", (1.75, 0.91, 0.0)),
             ("H9", "H", (0.7, -2.0, 0.0))]
    el = [a[1] for a in atoms]
    nm = [a[0] for a in atoms]
    xyz = np.array([a[2] for a in atoms])
    rn, ri = ["LIG"] * 5, [("B", 401)] * 5
    assert hydrogen_classes(el, nm, rn, ri) == ["", "", None, None, None]
    assert hydrogen_classes(el, nm, rn, ri, coordinates=xyz) == [
        "", "", "aliphatic", "polar", None]
    radii = sphere_radii_from_names(el, nm, rn, ri, coordinates=xyz)
    # an untyped H keeps 2.42 A
    assert radii[2] == 0.5 * SIGMA_UA["H"] and radii[3] == 0.5
    assert radii[4] == 0.5 * SIGMA_UA["H"]
    # without coordinates the ligand's hydrogens are untyped
    assert np.all(sphere_radii_from_names(el, nm, rn, ri)[2:] == 0.5 * SIGMA_UA["H"])


def test_no_sphere_hydrogen_adds_nothing_to_the_field():
    torch = pytest.importorskip("torch")
    from lunus.sf.cell_utils import orth_matrix
    from lunus.sf.density_torch import compute_density

    cell, grid = (20.0, 22.0, 24.0, 90.0, 90.0, 90.0), (20, 22, 24)
    orth = orth_matrix(*cell)
    rng = np.random.default_rng(1)
    frac = rng.random((6, 3))

    def field(radii, frac):
        A, lam, off, rad, tw, idx = mask_spheres.sphere_kernels(radii, grid, orth)
        return compute_density(torch.tensor(frac), idx, torch.ones(len(radii), dtype=torch.float64),
                               A, lam, off, rad, grid, torch.tensor(orth), tw,
                               compile_core=False)

    radii = np.array([1.9, 1.6, 0.0, 1.21, 0.0, 1.5])
    keep = radii > 0
    assert torch.allclose(field(radii, frac), field(radii[keep], frac[keep]),
                          rtol=0, atol=1e-14)


def test_models_without_hydrogens_are_unchanged():
    pytest.importorskip("torch")
    from lunus.sf.solvent_torch import SolventModel

    atoms = [a for a in SER if a[1] != "H"]
    el, nm, rn, ri = columns(atoms, "SER", ("A", 1))
    radii, classes = sphere_radii_from_names(el, nm, rn, ri, return_h_classes=True)
    assert classes is None
    assert np.array_equal(radii, 0.5 * np.array(
        [mask_spheres.lj_sigma("SER", a, e, False) for a, e in atoms]))
    assert np.array_equal(sphere_radii_from_names(el, nm, rn, ri, h_sigmas={"polar": 0.0}),
                          radii)
    a, b = SolventModel(), SolventModel()
    a.set_atoms(el, nm, rn, ri)
    b.set_atoms(el, nm, rn, ri, h_sigmas={"polar": 0.0})
    assert np.array_equal(a.atom_radii, b.atom_radii)
    assert a.threshold("spheres") == b.threshold("spheres") == (1.0, 0.5)


def test_solvent_model_types_hydrogens_and_keeps_its_level_only_for_the_defaults():
    pytest.importorskip("torch")
    from lunus.sf.solvent_torch import SolventModel

    el, nm, rn, ri = columns(SER, "SER", ("A", 1))
    m = SolventModel()
    m.set_atoms(el, nm, rn, ri)
    assert m.atom_h_classes == SER_CLASSES
    assert np.array_equal(m.atom_radii, sphere_radii_from_names(el, nm, rn, ri))
    level = 1.0 + 0.75 * 5 / 11
    assert m.threshold("spheres") == (level, 0.5 * level)
    # sizes other than the measured ones have no fixed level
    m.set_atoms(el, nm, rn, ri, h_sigmas={"polar": 0.0})
    with pytest.raises(ValueError, match="h_sigmas"):
        m.threshold("spheres")
    m.set_atoms(el, nm, rn, ri, h_sigmas=dict(H_SIGMA))     # the defaults, spelled out
    assert m.threshold("spheres") == (level, 0.5 * level)
    with pytest.raises(ValueError, match="atom_names"):
        SolventModel().set_atoms(el, h_sigmas={"polar": 0.0})
    with pytest.raises(ValueError, match="h_sigmas"):
        sphere_radii_from_names(el, nm, rn, ri, h_sigmas={"methyl": 2.0})
    with pytest.raises(ValueError, match="by_element"):
        sphere_radii_from_names(el, nm, rn, ri, h_sigmas={"polar": 0.0}, by_element=True)


@requires_cctbx
def test_tool_hydrogen_sizes_leave_3i7m_unchanged():
    """3I7M has no hydrogens: other hydrogen sizes must give the default
    run's numbers exactly (3 A, as the 7FPV tests cut)."""
    pytest.importorskip("torch")
    compare = os.path.join(REPO_ROOT, "lunus", "sf", "examples", "compare_gemmi")
    files = [os.path.join(compare, n) for n in ("3I7M.pdb", "3I7M-sf.cif")]
    if not all(os.path.exists(f) for f in files):
        pytest.skip("examples/compare_gemmi/3I7M files not present")
    tools = os.path.join(REPO_ROOT, "lunus", "sf", "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import fit_solvent_rfactor as fsr

    out = []
    for extra in ([], ["--h-sigma-polar", "0", "--h-sigma-ch", "2.5"]):
        args = fsr.build_parser().parse_args(
            files + ["--aniso-adp", "--device", "cpu", "--d-min", "3.0"] + extra)
        with contextlib.redirect_stdout(io.StringIO()):
            r = fsr.run(args)
        r.pop("timing", None)
        out.append(r)
    assert out[0] == out[1]
    with pytest.raises(ValueError, match="--sphere-radii element"):
        fsr.run(fsr.build_parser().parse_args(
            files + ["--h-sigma-ch", "2.5", "--sphere-radii", "element"]))
