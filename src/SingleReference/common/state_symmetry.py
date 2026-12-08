"""Point-group labels of excited states: which irrep each root of a linear-
response problem (BSE, TDHF, ...) belongs to, from its amplitudes.

The irrep is the direct product Gamma_i (x) Gamma_a over the transition
amplitude; in an abelian point group -- Cs, C2v, C2h, D2h, ... -- that product
is an XOR of pyscf's irrep ids.

The product is read off the AMPLITUDE, not off per-orbital labels: the
transition amplitude C_occ (X+Y) C_virt^T is projected on the orthonormalised
symmetry orbitals of every irrep pair, and those blocks split sum (X+Y)^2
exactly. For symmetry-pure orbitals that is the same as labelling each orbital
and adding |X+Y|^2 per channel. But an SCF run without symmetry returns a
degenerate pair (px/py of a linear molecule) as an arbitrary rotation, which
pyscf's `label_orb_symm` refuses, and a sum of |X+Y|^2 times per-orbital irrep
weights smears a pure root over several irreps because it drops the phases
that cancel the other components. Projecting the amplitude keeps them.

LINEAR molecules are labelled in the abelian subgroup pyscf offers (C2v for
C-inf-v, D2h for D-inf-h, z the molecular axis) and folded back to Sigma / Pi
(`LINEAR_FOLD`, `symmetry_frame`). A Delta level has one Sigma+ and one Sigma-
component there, so a degenerate pair whose summed shares are a Sigma+ and a
Sigma- is a Delta; the pair is judged as a whole because the solver returns
any rotation of it.

Kept below the methods (`src.properties.characters` re-exports it) so that a
solver such as `BSE.scgw.solve_bse_scgw` can label its own roots.
"""
import numpy as np
from pyscf import symm

from src.Base.numerics.constants import DEGENERATE_ROOT_TOL


# Abelian point groups: one-dimensional irreps whose direct product is the XOR
# of pyscf's irrep ids.
ABELIAN_GROUPS = ('C1', 'Ci', 'C2', 'Cs', 'C2h', 'C2v', 'D2', 'D2h')
# Linear molecules in pyscf's abelian subgroup, z the molecular axis, folded
# back by the correlation table. Delta's two components fold to a Sigma+ and a
# Sigma- (A1 + A2; Ag + B1g; Au + B1u): `DELTA_PAIRS`, told apart by degeneracy.
LINEAR_FOLD = {
    'C2v': {'A1': 'Sigma+', 'A2': 'Sigma-', 'B1': 'Pi', 'B2': 'Pi'},
    'D2h': {'Ag': 'Sigma_g+', 'B1g': 'Sigma_g-', 'B2g': 'Pi_g', 'B3g': 'Pi_g',
            'Au': 'Sigma_u-', 'B1u': 'Sigma_u+', 'B2u': 'Pi_u', 'B3u': 'Pi_u'},
}
DELTA_PAIRS = {frozenset(('Sigma+', 'Sigma-')): 'Delta',
               frozenset(('Sigma_g+', 'Sigma_g-')): 'Delta_g',
               frozenset(('Sigma_u+', 'Sigma_u-')): 'Delta_u'}


def symmetry_frame(mol, atol=1e-8):
    """(msym, fold, note) for labelling the states of `mol`, an SCF that may
    have been run without symmetry.

    msym is a copy of `mol` with its point group, whose symmetry orbitals
    `root_irreps` projects on. pyscf builds those in the largest abelian
    subgroup (`groupname`) of the full group (`topgroup`): a linear molecule
    in C2v / D2h, folded back by `fold` (the `LINEAR_FOLD` table, else None);
    any other non-abelian group (C3v, Td, D6h, ...) is labelled in its
    subgroup, which note says -- a degenerate E state then shows as two
    subgroup irreps. msym is None, and note says why, when the states cannot
    be labelled: C1, or a molecule pyscf moves to another frame (its symmetry
    orbitals would not be in the SCF's frame).

    Orientation is free: pyscf (2.14 here) keeps the input coordinates and
    builds the symmetry orbitals along the molecule's own axes, so a turned
    molecule, or a linear one off the z axis, gets the same labels in pyscf's
    convention (e.g. B1 out of plane for a planar C2v molecule). The frame
    check guards pyscf versions that move the atoms instead.
    """
    msym = mol.copy()
    msym.symmetry, msym.verbose = True, 0
    msym.build(False, False)
    fold = None
    if msym.topgroup in ('Coov', 'Dooh'):
        msym.symmetry_subgroup = 'C2v' if msym.topgroup == 'Coov' else 'D2h'
        msym.build(False, False)
        fold = LINEAR_FOLD[msym.groupname]
    if not np.allclose(msym.atom_coords(), mol.atom_coords(), atol=atol):
        return None, None, (f'no labels: pyscf reorients the molecule ({msym.groupname}); '
                            'give the geometry in its standard frame')
    if msym.groupname not in ABELIAN_GROUPS or msym.groupname == 'C1':
        return None, None, f'no labels in point group {msym.groupname}'
    if fold:
        note = f'{msym.groupname} (folded from {msym.topgroup})'
    elif msym.topgroup != msym.groupname:
        note = f'{msym.groupname} (abelian subgroup of {msym.topgroup})'
    else:
        note = msym.groupname
    return msym, fold, note


def _irrep_projections(mol, mo_coeff):
    """Per irrep of `mol` (with symmetry): O_g^T S C, the MOs on the
    orthonormalised symmetry orbitals O_g of that irrep."""
    S = mol.intor_symmetric('int1e_ovlp')
    out = []
    for so in mol.symm_orb:
        e, v = np.linalg.eigh(so.T @ S @ so)
        out.append((so @ (v / np.sqrt(e))).T @ S @ mo_coeff)
    return out


def orbital_irrep_weights(mol, mo_coeff):
    """(weights (nmo, nirrep), irrep names): each MO's norm on every irrep,
    rows summing to 1; a symmetry-pure orbital has one 1. Unlike
    `orbital_irreps`, accepts a degenerate pair in any rotation."""
    proj = _irrep_projections(mol, mo_coeff)
    return np.stack([np.sum(p ** 2, axis=0) for p in proj], axis=1), list(mol.irrep_name)


def root_irreps(mol, mo_coeff, nocc, X, Y, fold=None, omega=None):
    """Per root: (irrep name, purity, dominant (i, a), its weight).

    mol carries the point group (built with symmetry, or `symmetry_frame`'s
    msym) and the SCF's frame; mo_coeff are the orbitals X and Y are in,
    symmetry-pure or not. Purity is the share of sum (X+Y)^2 in the winning
    irrep: the amplitude C_occ (X+Y) C_virt^T projected on the symmetry
    orbitals of each irrep pair (module docstring). X + Y rather than X alone:
    it is the transition density's combination, and it is what the oscillator
    strength and the symmetry both read. Y None: X alone (TDA).

    fold: `LINEAR_FOLD` table (from `symmetry_frame`) for a linear molecule;
    names the root and orbital irreps Sigma / Pi, and with omega given
    (Hartree), a degenerate pair (within DEGENERATE_ROOT_TOL) whose summed
    shares are a Sigma+ and a Sigma- is named Delta, its purity the pair's
    mean.
    occ_irrep / virt_irrep: the dominant pair's orbitals by their largest
    irrep weight (`orbital_irrep_weights`).
    """
    proj = _irrep_projections(mol, mo_coeff)
    po = [p[:, :nocc] for p in proj]
    pv = [p[:, nocc:] for p in proj]
    gids = list(mol.irrep_id)

    def name(gid):
        n = symm.irrep_id2name(mol.groupname, int(gid))
        return fold.get(n, n) if fold else n

    orb_name = [name(gids[j]) for j in
                np.argmax(np.stack([np.sum(p ** 2, axis=0) for p in proj], axis=1), axis=1)]
    pair_name = {(a, b): name(ga ^ gb) for a, ga in enumerate(gids)
                 for b, gb in enumerate(gids)}
    X = np.asarray(X)
    amps = X if Y is None else X + np.asarray(Y)
    nvirt = mo_coeff.shape[1] - nocc
    out, shares = [], []
    for n in range(X.shape[1]):
        amp = amps[:, n].reshape(nocc, nvirt)
        total = float(np.sum(amp ** 2))
        share = {}
        for (a, b), k in pair_name.items():
            share[k] = share.get(k, 0.0) + float(np.sum((po[a] @ amp @ pv[b].T) ** 2))
        if total > 0:
            share = {k: v / total for k, v in share.items()}
        shares.append(share)
        best = max(share, key=share.get)
        i, a = np.unravel_index(np.abs(amp).argmax(), amp.shape)
        out.append(dict(
            irrep=best, purity=float(share[best]) if total > 0 else 0.0,
            occ=int(i), virt=int(nocc + a),
            occ_irrep=orb_name[i], virt_irrep=orb_name[nocc + a],
            weight=float(abs(amp[i, a]))))
    if fold and omega is not None:
        _name_delta_pairs(out, shares, np.asarray(omega, float))
    return out


def _name_delta_pairs(out, shares, omega):
    """Rename degenerate pairs of a linear molecule whose two largest summed
    shares are a Sigma+ and a Sigma- of one parity: one Delta level."""
    order = np.argsort(omega)
    k = 0
    while k < len(order):
        j = k
        while (j + 1 < len(order)
               and omega[order[j + 1]] - omega[order[k]] < DEGENERATE_ROOT_TOL):
            j += 1
        if j - k == 1:
            p, q = int(order[k]), int(order[j])
            tot = {n: shares[p].get(n, 0.0) + shares[q].get(n, 0.0)
                   for n in set(shares[p]) | set(shares[q])}
            top2 = frozenset(sorted(tot, key=tot.get, reverse=True)[:2])
            if top2 in DELTA_PAIRS:
                purity = sum(tot[n] for n in top2) / 2
                for r in (p, q):
                    out[r]['irrep'], out[r]['purity'] = DELTA_PAIRS[top2], float(purity)
        k = j + 1
