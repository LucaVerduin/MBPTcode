"""Labelling states: the BSE roots at one geometry, how much of each is charge
transfer and which point-group irrep it belongs to, and where the orbital a
quasiparticle removes or adds an electron lives.

None of the three is a surface property -- they need the eigenvectors, not
just one energy -- so `roots` and `ct_character` take a BSE chain rather than
a `PotentialEnergySurface`. They are what turns a list of numbers into
assigned states: a solvatochromic shift is only interpretable per state, and
telling a charge-transfer root from a local one is what makes the shift a
prediction rather than a coincidence.

The irrep label is the direct product Gamma_i (x) Gamma_a over the transition
amplitude. Every abelian point group -- Cs, C2v, C2h, D2h, ... -- turns that
product into an XOR of pyscf's irrep ids, and the result need not be an
orbital irrep at all: a totally symmetric-forbidden product such as
A2 = B2 (x) B1 can label a root even when the basis carries no A2 orbital.
Selecting a root by this label rather than by energy order or oscillator
strength matters because a solver reports the lowest root OF A GIVEN
SYMMETRY, not the lowest root outright, and a symmetry-forbidden transition
has zero oscillator strength regardless of where its energy ranks.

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

QUASIPARTICLE ORBITALS are labelled by fragment ("Li 2s-like" against
"carbonate pi*" for the electron an attachment adds). A canonical orbital near
a near-degeneracy is an arbitrary rotation within it, and its Loewdin
population then reports a mixture that belongs to neither state, so the label
is read through Pipek-Mezey localized orbitals (Pipek and Mezey, J. Chem.
Phys. 90, 4916 (1989)) of a window around the frontier: each localized orbital
belongs to one fragment by its population, and the quasiparticle orbital's
weight on a fragment is its weight on that fragment's localized orbitals. The
Loewdin population of the canonical orbital stays beside it as the cross-check.
The same localized set is the reference a geometry scan follows the orbital
by (`orbital_fingerprint`, `track_orbital`), and `quasiparticle_order` says
whether the orbital is the lowest-energy process at all.
"""
import warnings

import numpy as np
from pyscf import lo, scf as pyscf_scf, symm

from src.Base.numerics.constants import (CHARACTER_WINDOW, DEGENERATE_ROOT_TOL,
                                         LOCALIZED_ASSIGNMENT_FLOOR, PURITY_FLOOR,
                                         QP_ORDER_SEARCH)
from src.gradients.state_identity import (frontier_window, localized_window,
                                          orbital_channel)
from src.gradients.surface import require


def roots(chain, mol=None, mf=None):
    """(Omega, X, Y, nocc) -- every BSE root at one geometry, not just `state`.

    A chain's `excitation` returns one root. This is the same forward pass with
    the whole spectrum kept, and it works unchanged on the gas-phase and the
    solvated chain.
    """
    return require(chain, 'excited_states', 'characters.roots')(mol, mf)


def ct_character(chain, mf, xn, yn, fragment_atoms):
    """Per-root charge-transfer weight: hole on the fragment, electron off it.

    Loewdin-populates every MO on `fragment_atoms` (p_A(p) in [0, 1]) and
    contracts the Casida amplitudes with the product of the hole's and the
    electron's fragment weights:

        CT_n = sum_ia (|X_ia|^2 + |Y_ia|^2) [ p_A(i) (1 - p_A(a))
                                            + (1 - p_A(i)) p_A(a) ] / norm

    so 0 is a purely intrafragment excitation and 1 a complete interfragment
    transfer. Crude by design -- it needs no relaxed density and no dipole --
    and it is only used to LABEL roots, never to compute one.
    """
    p_a = fragment_populations(mf.mol, mf.mo_coeff, [fragment_atoms],
                               method='lowdin', ovlp=mf.get_ovlp())[:, 0]

    nocc = chain.nocc
    nvirt = len(p_a) - nocc
    ph = p_a[:nocc][:, None]
    pe = p_a[nocc:][None, :]
    weight = (ph * (1.0 - pe) + (1.0 - ph) * pe).reshape(-1)
    amp = (np.asarray(xn) ** 2 + np.asarray(yn) ** 2)     # (n_ov, nroots)
    assert amp.shape[0] == nocc * nvirt
    return (weight @ amp) / amp.sum(axis=0)


def orbital_irreps(mol, mo_coeff):
    """(irrep ids, irrep names) per molecular orbital, by pyscf's
    `label_orb_symm`: refuses orbitals that are not symmetry-pure (a
    degenerate pair rotated by an SCF run without symmetry);
    `orbital_irrep_weights` does not."""
    ids = np.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb,
                                         mo_coeff))
    names = list(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb,
                                     mo_coeff))
    return ids, names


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


def root_irreps(mol, mo_coeff, nocc, X, Y, fold=None, omega=None,
                degen_tol=DEGENERATE_ROOT_TOL):
    """Per root: (irrep name, purity, dominant (i, a), its weight).

    mol carries the point group (built with symmetry, or `symmetry_frame`'s
    msym) and the SCF's frame; mo_coeff are the orbitals X and Y are in,
    symmetry-pure or not. Purity is the share of sum (X+Y)^2 in the winning
    irrep: the amplitude C_occ (X+Y) C_virt^T projected on the symmetry
    orbitals of each irrep pair (module docstring). X + Y rather than X alone:
    it is the transition density's combination, and it is what the oscillator
    strength and the symmetry both read. Y None: X alone (TDA).

    fold: `LINEAR_FOLD` table (from `symmetry_frame`) for a linear molecule;
    names the root and orbital irreps Sigma / Pi, and with omega given, a
    degenerate pair (within degen_tol, omega's units) whose summed shares are
    a Sigma+ and a Sigma- is named Delta, its purity the pair's mean.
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
        _name_delta_pairs(out, shares, np.asarray(omega, float), degen_tol)
    return out


def _name_delta_pairs(out, shares, omega, tol):
    """Rename degenerate pairs of a linear molecule whose two largest summed
    shares are a Sigma+ and a Sigma- of one parity: one Delta level."""
    order = np.argsort(omega)
    k = 0
    while k < len(order):
        j = k
        while j + 1 < len(order) and omega[order[j + 1]] - omega[order[k]] < tol:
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


def select(mol, mo_coeff, nocc, omega, X, Y, target_irrep, fold=None):
    """(index of the LOWEST root with `target_irrep`, the per-root labels).

    Lowest-of-symmetry, because that is the convention QUEST reports. Returns
    index None when the symmetry does not appear among the roots computed,
    which means too few were asked for -- a caller that silently fell back to
    root 0 would report a different state's energy under the right label.
    fold: as in `root_irreps` (linear molecules; omega then also names Delta).
    """
    labels = root_irreps(mol, mo_coeff, nocc, X, Y, fold=fold, omega=omega)
    for n in np.argsort(np.asarray(omega)):
        if labels[int(n)]['irrep'] == target_irrep:
            return int(n), labels
    return None, labels


def impure(labels):
    """Roots whose symmetry label is not trustworthy, as (index, purity)."""
    return [(n, r['purity']) for n, r in enumerate(labels)
            if r['purity'] < PURITY_FLOOR]


def fragment_populations(mol, orbitals, fragments, method='meta_lowdin',
                         ovlp=None):
    """(norb, nfrag) population of each column of `orbitals` on each fragment.

    Counted in an orthogonal AO basis, so a normalized orbital's populations
    over a partition of the atoms sum to one: 'lowdin' is S^1/2 C, and
    'meta_lowdin' is pyscf's `lo.orth_ao(mol, 'meta_lowdin')`, the basis
    pyscf's Pipek-Mezey functional counts its own atomic populations in.

    fragments: a sequence of atom-index lists.
    """
    s = mol.intor_symmetric('int1e_ovlp') if ovlp is None else ovlp
    orbitals = np.asarray(orbitals, float)
    if method == 'lowdin':
        w, u = np.linalg.eigh(s)
        coeff = (u * np.sqrt(w)) @ u.T @ orbitals
    elif method == 'meta_lowdin':
        coeff = lo.orth_ao(mol, 'meta_lowdin', s=s).T @ s @ orbitals
    else:
        raise ValueError(f"method must be 'lowdin' or 'meta_lowdin', got "
                         f"{method!r}")
    aoslices = mol.aoslice_by_atom()
    out = np.zeros((orbitals.shape[1], len(fragments)))
    for f, atoms in enumerate(fragments):
        idx = np.concatenate([np.arange(aoslices[a][2], aoslices[a][3])
                              for a in atoms])
        out[:, f] = (coeff[idx] ** 2).sum(axis=0)
    return out


def _named_partition(mol, fragments):
    """(names, atom lists) of `fragments`, checked to partition the atoms."""
    names, atoms = list(fragments), [list(v) for v in fragments.values()]
    flat = sorted(a for group in atoms for a in group)
    if flat != list(range(mol.natm)):
        raise ValueError(
            f'fragments must partition the {mol.natm} atoms, each exactly '
            f'once, for the weights to sum to one; got {dict(fragments)}')
    return names, atoms


def quasiparticle_character(mf, orbital, fragments, window=CHARACTER_WINDOW,
                            spin=None, mo_coeff=None, pop_method='meta_lowdin'):
    """Where the orbital a quasiparticle removes or adds an electron lives.

    Localizes `window` canonical orbitals on the orbital's own side of the gap
    (Pipek-Mezey, `localized_window`), assigns each localized orbital to the
    fragment carrying the largest share of its population, and returns the
    orbital's weight on each fragment's localized orbitals. The localized set
    spans the window, so the weights sum to one exactly. Occupied and virtual
    orbitals are never localized together: that would mix the hole's and the
    particle's character into one label.

    fragments: {name: atom indices}, a partition of the atoms.
    spin: the channel of an unrestricted reference.
    mo_coeff: the orbitals, in place of the mean field's -- a qsGW-rotated set.

    Returns a dict: `weights` {fragment: weight} from the localized orbitals,
    `lowdin` {fragment: Loewdin population of the canonical orbital} as the
    cross-check, `dominant` the fragment of largest weight, `localized` one
    record per localized orbital (its fragment, its population there, the
    orbital's weight on it), and `unassigned` the localized orbitals whose
    largest fragment population is below LOCALIZED_ASSIGNMENT_FLOOR -- a label
    that leans on one of those is not clean.
    """
    names, atoms = _named_partition(mf.mol, fragments)
    coeff, nocc = orbital_channel(mf, spin, mo_coeff)
    start, stop = frontier_window(int(orbital), nocc, coeff.shape[1], int(window))
    s = mf.get_ovlp()
    local = localized_window(mf.mol, coeff[:, start:stop], pop_method)
    pops = fragment_populations(mf.mol, local, atoms, 'meta_lowdin', s)
    owner = pops.argmax(axis=1)
    amp = (local.T @ s @ coeff[:, int(orbital)]) ** 2
    weights = {n: float(amp[owner == f].sum()) for f, n in enumerate(names)}
    lowdin = fragment_populations(mf.mol, coeff[:, [int(orbital)]], atoms,
                                  'lowdin', s)[0]
    localized = [dict(fragment=names[int(owner[k])],
                      population=float(pops[k, owner[k]]),
                      weight=float(amp[k])) for k in range(len(amp))]
    return dict(orbital=int(orbital), spin=spin, window=(start, stop),
                weights=weights,
                lowdin={n: float(lowdin[f]) for f, n in enumerate(names)},
                dominant=max(weights, key=weights.get), localized=localized,
                unassigned=[k for k, r in enumerate(localized)
                            if r['population'] < LOCALIZED_ASSIGNMENT_FLOOR])


def quasiparticle_order(mf, orbital, energies, window=QP_ORDER_SEARCH,
                        spin_channel='alpha'):
    """Whether `orbital` is the lowest-energy removal or attachment, in eV.

    `energies(mf, states, spin_channel) -> ({orbital: eV}, reference
    diagnostics or None)` is the method's removal and attachment energies of
    `states` on `mf` (`gradients.gwbse.diagnostics.gw_qp_energies` for
    G0W0); they are asked for the `window` orbitals nearest the frontier on
    the orbital's side of the gap and the orbital itself. Warns when another
    orbital is the easier electron to remove (a higher occupied energy) or to
    add (a lower virtual one): G0W0 reorders states relative to the mean
    field, so a surface that follows a canonical index can be following the
    second-lowest process.

    Returns {'orbital', 'energies' {orbital: eV}, 'lowest_process',
    'reordered', 'reference_diagnostics'} -- the last what `energies` said of
    the reference (an unrestricted one's spin contamination and stability
    flags), None for none.
    """
    unrestricted = isinstance(mf, pyscf_scf.uhf.UHF)
    spin = (0 if spin_channel == 'alpha' else 1) if unrestricted else None
    coeff, nocc = orbital_channel(mf, spin, None)
    start, stop = frontier_window(int(orbital), nocc, coeff.shape[1], int(window))
    states = sorted(set(range(start, stop)) | {int(orbital)})
    found, diagnostics = energies(mf, states, spin_channel if unrestricted else None)
    energies = {p: float(found[p]) for p in states}
    pick = max if int(orbital) < nocc else min
    lowest = pick(energies, key=energies.get)
    if lowest != int(orbital):
        kind = 'removal' if int(orbital) < nocc else 'attachment'
        warnings.warn(
            f'orbital {orbital} is not the lowest-energy {kind}: orbital '
            f'{lowest} is, at {energies[lowest]:.3f} eV against '
            f'{energies[int(orbital)]:.3f} eV. A surface following orbital '
            f'{orbital} follows the higher-energy process.', RuntimeWarning,
            stacklevel=2)
    return dict(orbital=int(orbital), energies=energies,
                lowest_process=lowest, reordered=lowest != int(orbital),
                reference_diagnostics=diagnostics)


def surface_order(surface, energies, mol=None, window=QP_ORDER_SEARCH):
    """`quasiparticle_order` for a charged-excitation surface at `mol`.

    The surface's own mean field -- through its environment, so a solvated
    surface is audited in its continuum -- and the orbital its declared
    `ChargedExcitation` names; `energies` the method's (`quasiparticle_order`).
    Run it at the reference geometry before an optimization or a scan follows
    that orbital.
    """
    _, mf = surface.mean_field(mol)
    return quasiparticle_order(mf, surface.physics_excitation.orbital, energies,
                               window)
