"""Gates for the point-group irrep selector in `src/properties/characters.py`.

If `orbital_irreps`/`root_irreps`/`select`/`impure` disagree with the labels a
direct product of the point group predicts, a caller selecting a root by
symmetry can silently report one state's energy under another state's label --
QUEST reports the lowest root OF A GIVEN SYMMETRY, not the lowest root outright.

The gate is not vacuous: on water/STO-3G/RHF with the four lowest TDA
singlets, replacing the direct-product XOR in `root_irreps`
(`ids[:nocc, None] ^ ids[None, nocc:]`) with a bitwise AND was checked once to
turn the correct labels ['B1', 'A2', 'A1', 'B2'] into ['A1', 'B1', 'A1', 'A1'],
drop root 2's purity from 1.0 to 0.9448, and move `select(..., 'A1')`'s answer
from root 2 to root 0 -- a different state reported under the right-looking
label. The tests below would fail on that perturbation through either the
label comparison, the purity comparison, or the selected index.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf, tdscf

from src.properties import characters                              # noqa: E402
from tests.molecules import WATER_ROUNDED_LOW


def _water_sto3g_tda():
    """Water/STO-3G/RHF, the four lowest TDA singlets: the smallest case with
    a nontrivial (C2v) point group and more than one irrep among the roots.
    """
    mol = gto.M(atom=WATER_ROUNDED_LOW,
                basis='sto-3g', symmetry=True, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    nocc = mol.nelectron // 2
    td = tdscf.TDA(mf)
    td.singlet = True
    td.nstates = 4
    td.kernel()
    nvirt = mf.mo_coeff.shape[1] - nocc
    X = np.stack([np.asarray(x).reshape(nocc, nvirt).ravel()
                 for x, y in td.xy], axis=1)
    Y = np.zeros_like(X)
    return mol, mf.mo_coeff, nocc, np.asarray(td.e), X, Y


def _labels_equal(a, b):
    """True iff two `root_irreps` outputs agree bitwise, field by field."""
    return len(a) == len(b) and all(
        ra['irrep'] == rb['irrep'] and ra['occ'] == rb['occ']
        and ra['virt'] == rb['virt'] and ra['occ_irrep'] == rb['occ_irrep']
        and ra['virt_irrep'] == rb['virt_irrep']
        and ra['purity'] == rb['purity'] and ra['weight'] == rb['weight']
        for ra, rb in zip(a, b))


def test_root_labels_are_the_recorded_ones():
    """orbital_irreps/root_irreps/impure via `characters` give the labels
    recorded on water/STO-3G/RHF TDA: each root's irrep, dominant pair, the
    pair's irreps and purity 1, compared as labels and to 1e-8 in the weights
    so that no BLAS's last bits decide it."""
    mol, mo_coeff, nocc, omega, X, Y = _water_sto3g_tda()
    ids, names = characters.orbital_irreps(mol, mo_coeff)
    assert names == ['A1', 'A1', 'B2', 'A1', 'B1', 'A1', 'B2']
    labels = characters.root_irreps(mol, mo_coeff, nocc, X, Y)
    got = [(r['irrep'], r['occ'], r['virt'], r['occ_irrep'], r['virt_irrep'])
           for r in labels]
    assert got == [('B1', 4, 5, 'B1', 'A1'), ('A2', 4, 6, 'B1', 'B2'),
                   ('A1', 3, 5, 'A1', 'A1'), ('B2', 3, 6, 'A1', 'B2')]
    assert np.allclose([r['purity'] for r in labels], 1.0, rtol=0, atol=1e-12)
    assert np.allclose([r['weight'] for r in labels],
                       [0.5 ** 0.5, 0.5 ** 0.5, 0.6861306408412536,
                        0.6413225136882479], rtol=0, atol=1e-8)
    assert characters.impure(labels) == []


def test_select_by_irrep_picks_the_expected_root():
    """The lowest-of-symmetry root selected by irrep on water/STO-3G/RHF TDA
    is root 2 (A1, occ 3 -> virt 5), not root 0 (the lowest root outright)."""
    mol, mo_coeff, nocc, omega, X, Y = _water_sto3g_tda()
    n, labels = characters.select(mol, mo_coeff, nocc, omega, X, Y, 'A1')
    assert n == 2
    assert labels[n]['irrep'] == 'A1'
    assert labels[n]['occ'] == 3 and labels[n]['virt'] == 5
    assert n != int(np.argsort(np.asarray(omega))[0])


def test_select_missing_irrep_returns_none_not_raise():
    """A target irrep absent among the roots computed: `select` returns
    (None, labels) rather than raising. A caller that needs the available
    irreps named on a miss has to read them off `labels` itself.
    """
    mol, mo_coeff, nocc, omega, X, Y = _water_sto3g_tda()
    n, labels = characters.select(mol, mo_coeff, nocc, omega, X, Y, 'A1')
    assert n is not None

    n_missing, labels_missing = characters.select(
        mol, mo_coeff, nocc, omega, X, Y, 'NOSUCHIRREP')
    assert n_missing is None
    assert _labels_equal(labels_missing, labels)
    available = sorted({r['irrep'] for r in labels_missing})
    assert available == ['A1', 'A2', 'B1', 'B2']


N2 = 'N 0 0 0.5488; N 0 0 -0.5488'


def _n2_tda(nstates=8):
    """N2/6-31G/RHF in the D2h subgroup, the lowest TDA singlets: Sigma_u-,
    a Delta_u pair, a Pi_g pair, ... -- degenerate pi orbitals and roots."""
    mol = gto.M(atom=N2, basis='6-31g', verbose=0)
    msym, fold, note = characters.symmetry_frame(mol)
    mf = scf.RHF(msym)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = tdscf.TDA(mf)
    td.nstates, td.conv_tol = nstates, 1e-10
    td.kernel()
    X = np.stack([np.asarray(x).ravel() for x, y in td.xy], axis=1)
    return msym, fold, note, mf, mol.nelectron // 2, np.asarray(td.e), X


def _rotate_degenerate_pairs(mf, nocc, X, angle=0.4):
    """The same states in orbitals whose degenerate pairs are rotated by
    `angle`: C' = C R, X' = R_occ^T X R_virt -- what an SCF run without
    symmetry returns, made reproducible."""
    e = mf.mo_energy
    R = np.eye(len(e))
    p = 0
    while p < len(e) - 1:
        if abs(e[p + 1] - e[p]) < 1e-6:
            c, s = np.cos(angle), np.sin(angle)
            R[np.ix_([p, p + 1], [p, p + 1])] = [[c, -s], [s, c]]
            p += 2
        else:
            p += 1
    nvirt = len(e) - nocc
    X2 = np.stack([(R[:nocc, :nocc].T @ X[:, k].reshape(nocc, nvirt)
                    @ R[nocc:, nocc:]).ravel() for k in range(X.shape[1])], axis=1)
    return mf.mo_coeff @ R, X2


def test_linear_molecule_is_folded_to_sigma_pi_delta():
    """N2 is labelled in D2h and folded back: the lowest TDA singlets are
    Sigma_u-, Delta_u (2), Pi_g (2), Pi_u (2), Sigma_u+, each pure. The
    Delta_u pair is one Sigma_u+ and one Sigma_u- component in D2h; without
    `omega` it is not paired and stays named by its components."""
    msym, fold, note, mf, nocc, omega, X = _n2_tda()
    assert note == 'D2h (folded from Dooh)'
    labels = characters.root_irreps(msym, mf.mo_coeff, nocc, X, None, fold=fold, omega=omega)
    assert [r['irrep'] for r in labels] == ['Sigma_u-', 'Delta_u', 'Delta_u', 'Pi_g', 'Pi_g',
                                            'Pi_u', 'Pi_u', 'Sigma_u+']
    assert np.allclose([r['purity'] for r in labels], 1.0, rtol=0, atol=1e-10)
    unpaired = characters.root_irreps(msym, mf.mo_coeff, nocc, X, None, fold=fold)
    assert {r['irrep'] for r in unpaired[1:3]} <= {'Sigma_u+', 'Sigma_u-'}


def test_rotated_degenerate_orbitals_give_the_same_pure_labels():
    """The same N2 states in orbitals whose degenerate pi pairs are rotated by
    0.4 rad (an SCF without symmetry returns such a rotation): `root_irreps`
    gives the same labels, purity 1, and the same Delta_u pair, while
    `orbital_irreps` (pyscf's label_orb_symm) refuses the orbitals.

    Not vacuous: weighting |X|^2 by per-orbital irrep weights instead of
    projecting the amplitude (the incoherent sum the module docstring
    describes) was checked once to drop the purities on these rotated
    orbitals to 0.51 (Sigma_u-), 0.74 (Delta_u) and 0.57 (Sigma_u+).
    """
    msym, fold, note, mf, nocc, omega, X = _n2_tda()
    ref = characters.root_irreps(msym, mf.mo_coeff, nocc, X, None, fold=fold, omega=omega)
    C2, X2 = _rotate_degenerate_pairs(mf, nocc, X)
    with pytest.raises(ValueError, match='not symmetrized'):
        characters.orbital_irreps(msym, C2)
    weights, _ = characters.orbital_irrep_weights(msym, C2)
    assert weights.max(axis=1).min() < 0.99          # the rotation really mixes them
    got = characters.root_irreps(msym, C2, nocc, X2, None, fold=fold, omega=omega)
    assert [r['irrep'] for r in got] == [r['irrep'] for r in ref]
    assert np.allclose([r['purity'] for r in got], 1.0, rtol=0, atol=1e-10)
    assert characters.impure(got) == []


def test_symmetry_frame_labels_in_the_abelian_subgroup():
    """Water is labelled in C2v, unfolded; NH3 (C3v) in its abelian subgroup
    Cs, which the note says; C1 is not labelled (msym None, with the reason)."""
    water = gto.M(atom=WATER_ROUNDED_LOW, basis='sto-3g', verbose=0)
    msym, fold, note = characters.symmetry_frame(water)
    assert msym.groupname == 'C2v' and fold is None and note == 'C2v'
    hs = [('H', (0.9377 * np.sin(t), 0.9377 * np.cos(t), -0.2737))
          for t in np.radians([0.0, 120.0, 240.0])]           # exact C3 axis
    nh3 = gto.M(atom=[('N', (0.0, 0.0, 0.1173))] + hs, basis='sto-3g', verbose=0)
    msym, fold, note = characters.symmetry_frame(nh3)
    assert msym.groupname == 'Cs' and fold is None and note == 'Cs (abelian subgroup of C3v)'
    c1 = gto.M(atom='N 0 0 0; H 1.0 0 0; O -0.3 1.1 0.2; F 0.2 -0.4 1.3', spin=1,
               basis='sto-3g', verbose=0)                     # no symmetry at all
    msym, fold, note = characters.symmetry_frame(c1)
    assert msym is None and 'C1' in note


def _labels_without_symmetry(mol, nstates):
    """TDA singlets of an SCF run WITHOUT symmetry (as BSE@scGW's), labelled."""
    msym, fold, note = characters.symmetry_frame(mol)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = tdscf.TDA(mf)
    td.nstates, td.conv_tol = nstates, 1e-10
    td.kernel()
    X = np.stack([np.asarray(x).ravel() for x, y in td.xy], axis=1)
    return characters.root_irreps(msym, mf.mo_coeff, mol.nelectron // 2, X, None,
                                  fold=fold, omega=np.asarray(td.e))


@pytest.mark.parametrize('turn', ['water', 'n2'])
def test_labels_do_not_depend_on_the_orientation(turn):
    """A turned molecule gets the same labels, all pure, from an SCF without
    symmetry: water tilted out of its standard frame, and N2 off the z axis
    (folded to Sigma / Pi / Delta all the same). pyscf builds the symmetry
    orbitals along the molecule's axes, not the input's."""
    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    atom = WATER_ROUNDED_LOW if turn == 'water' else N2
    mol = gto.M(atom=atom, basis='6-31g', verbose=0)
    x = mol.atom_coords() @ R
    turned = gto.M(atom=[(mol.atom_symbol(i), x[i]) for i in range(mol.natm)],
                   unit='Bohr', basis='6-31g', verbose=0)
    ref, got = _labels_without_symmetry(mol, 8), _labels_without_symmetry(turned, 8)
    assert [r['irrep'] for r in got] == [r['irrep'] for r in ref]
    assert np.allclose([r['purity'] for r in got], 1.0, rtol=0, atol=1e-8)
    if turn == 'n2':
        assert 'Delta_u' in [r['irrep'] for r in got]
