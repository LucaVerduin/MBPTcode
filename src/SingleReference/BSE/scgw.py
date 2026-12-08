"""BSE@scGW: the static BSE on top of a converged scGW run.

scGW gives G(i w) and Sigma(i w), not orbitals plus one energy each, which is
what a BSE needs. `solve_bse_scgw` folds the Pade-continued Sigma into a
static Hermitian quasiparticle Hamiltonian H_qp in the saved (mean-field) MO
basis C0 (`GW.scgw.scgw_qp_hamiltonian`), whose eigenpairs give the BSE its
orbitals and its diagonal, and solves the BSE through the package's own
drivers (`solve.solve_bse`); the kernel screens with W(i w = 0) of the
converged G or, for comparison, with the RPA W at the H_qp spectrum.

The scGW run, its .h5 and the H_qp live in GW/scgw.py; this module reuses
or runs it, checks the file against the request (`report_scgw_reuse`,
`check_same_molecule`) and hands the result to the BSE.
"""
import os

import h5py
import numpy as np
from pyscf import lib

from src.Base.numerics.constants import SEPARABLE_AUX_GAUGE
from src.Base.pyscf.pyscf_interface import get_orbital_energies
from src.SingleReference.BSE.solve import isdf_bse_factors, solve_bse
from src.SingleReference.GW.scgw import (BSE_HQP_KINDS, SCGW_OTHER_SETTINGS,
                                         SCGW_RESULT_SETTINGS, build_B_ri, h5_str,
                                         ir_grid_parameters, load_scgw,
                                         scgw_qp_hamiltonian, scgw_settings,
                                         scgw_sigma_pade, solve_qp_energy_scgw)
from src.SingleReference.LinearResponse.linear_response import static_screened_coulomb_aux
from src.SingleReference.common.state_symmetry import root_irreps, symmetry_frame


def _scgw_h5_state(path, method='ISDF'):
    """(saved_method, missing) of `path` for BSE@scGW on a scGW run of
    `method`: the method its 'scgw' group records, upper case, and the list
    of what BSE@scGW needs that the group lacks (empty: ready to reuse).
    (None, None) without a file or an 'scgw' group; saved_method is None for
    a group that records no method."""
    if not os.path.isfile(path):
        return None, None
    need = ('W0_aux', 'F_mo', 'mu', 'mo_coeff', 'omega_points')
    if method.upper() == 'ISDF':
        need += ('isdf_D', 'isdf_X_ao')
    with h5py.File(path, 'r') as f:
        g = f.get('scgw')
        if g is None:
            return None, None
        saved = h5_str(g['method'][()]).upper() if 'method' in g else None
        missing = [k for k in need if k not in g]
        if not any(k in g for k in ('sigma_mo', 'pade')):
            missing.append('sigma_mo or pade')
    return saved, missing


# What solve_bse_scgw hands solve_qp_energy_scgw unless scgw_kwargs says otherwise.
BSE_SCGW_DEFAULTS = {'eta': 5e-3, 'analysis': 'separate'}
SETTINGS_RTOL = 1e-8        # numbers (beta, omega_max, ...) closer than this are the same
MOL_COORD_TOL = 1e-6        # Bohr; nuclei closer than this to the saved ones are the same


def check_same_molecule(h5_file, mol):
    """Refuse `mol` unless it is the molecule saved in `h5_file`: the same
    nuclei (charges) at the same positions (to MOL_COORD_TOL Bohr), the same
    basis, total charge and spin. The saved MOs, F and W0 belong to that
    molecule; the shape checks alone would pass any molecule with the same
    basis size (water is 24 AOs in cc-pVDZ and in def2-SVP alike).

    The basis is compared by its shells (the saved mol's parsed `_basis`,
    which every scGW run writes with `save_mol`), so two spellings of one
    basis ('cc-pVDZ', 'ccpvdz') agree and two bases of one size do not."""
    saved = lib.chkfile.load_mol(h5_file)
    if (saved.natm != mol.natm or saved.nao_nr() != mol.nao_nr()
            or not np.array_equal(saved.atom_charges(), mol.atom_charges())):
        raise ValueError(f'{h5_file} is for another molecule or basis '
                         f'(natm {saved.natm}, nao {saved.nao_nr()}, charges '
                         f'{saved.atom_charges().tolist()}), not natm {mol.natm}, '
                         f'nao {mol.nao_nr()}, charges {mol.atom_charges().tolist()}')
    if saved._basis != mol._basis or bool(saved.cart) != bool(mol.cart):
        raise ValueError(f'{h5_file} is for another basis: {saved.basis!r}'
                         f'{" (cartesian)" if saved.cart else ""}, not {mol.basis!r}'
                         f'{" (cartesian)" if mol.cart else ""}')
    if saved.charge != mol.charge or saved.spin != mol.spin:
        raise ValueError(f'{h5_file} is for charge {saved.charge}, spin {saved.spin}, '
                         f'not charge {mol.charge}, spin {mol.spin}')
    shift = np.abs(saved.atom_coords() - mol.atom_coords()).max()
    if shift > MOL_COORD_TOL:
        raise ValueError(f'{h5_file} is for another geometry: nuclei up to '
                         f'{shift:.2e} Bohr from the saved ones (tolerance {MOL_COORD_TOL:g})')


#: Settings whose recorded reprs are names compared without case: pyscf reads
#: 'cc-pVDZ-RI' and 'cc-pvdz-ri' as one basis.
CASELESS_SETTINGS = ('auxbasis',)


def _setting_differs(saved, wanted, name=None):
    """Whether two recorded settings (reprs) differ: numbers to SETTINGS_RTOL,
    anything else as text, without case for CASELESS_SETTINGS."""
    if name in CASELESS_SETTINGS and isinstance(saved, str) and isinstance(wanted, str):
        saved, wanted = saved.lower(), wanted.lower()
    try:
        a, b = float(saved), float(wanted)
    except (TypeError, ValueError):     # not numbers ('None', a name), or not given
        return saved != wanted
    return not np.isclose(a, b, rtol=SETTINGS_RTOL, atol=0.0)


def report_scgw_reuse(h5_file, mf, nocc, method, kwargs, verbose=True):
    """Print what a reused scGW file was run with and where `kwargs` (those
    solve_qp_energy_scgw would get now, `factors` and `auxbasis` included)
    ask for something else. Nothing is refused or rerun: a difference may be
    intended, and rerun=True redoes scGW.

    Differences in SCGW_RESULT_SETTINGS, which change what the BSE reads, are
    warnings and always printed; the rest, and the saved settings, only with
    `verbose`. beta and omega_max are compared with what `mf` would give, so
    a different mean field shows up there. Handed-in ISDF factors are
    compared with the saved isdf_D instead of by grid_accuracy, and a file
    made from handed-in factors is compared by grid_accuracy only when it is
    asked for by name. auxbasis is compared without case, and a setting the
    file does not record (written before it was) is listed, not compared.
    Returns {name: (saved, wanted)} of the settings that differ.
    """
    if verbose:
        print(f'Reusing {h5_file} (rerun=True redoes scGW)')
    saved = load_scgw(h5_file, ('settings',)).get('settings')
    if saved is None:
        if verbose:
            print('  its scGW settings were not recorded (written before they were)')
        return {}
    saved = {k: h5_str(v) for k, v in saved.items()}
    eps = get_orbital_energies(mf, representation='spatial')
    beta, omega_max = ir_grid_parameters(eps, nocc, kwargs.get('beta'), kwargs.get('omega_max'))
    wanted = scgw_settings(method, beta, omega_max, kwargs)
    names = SCGW_RESULT_SETTINGS + SCGW_OTHER_SETTINGS
    # a file written before a setting was recorded says nothing about it
    unrecorded = [k for k in names if k not in saved]
    names = tuple(k for k in names if k in saved)
    if verbose:
        print('  saved scGW settings: ' + ', '.join(f'{k}={saved[k]}' for k in names))
        if unrecorded:
            print(f'  not recorded in the file, so not compared: {", ".join(unrecorded)}')

    # tuple factors only: SlicedFactors hold a rank's rows, not the whole D
    handed_in = method.upper() == 'ISDF' and isinstance(kwargs.get('factors'), (tuple, list))
    # grid_accuracy says nothing beside handed-in factors (D is compared
    # instead), nor, unless asked for by name, when the run had them handed in
    skip_grid = handed_in or (saved.get('grid_accuracy') == repr('factors handed in')
                              and 'grid_accuracy' not in kwargs)
    differ = {k: (saved[k], wanted[k]) for k in names
              if not (skip_grid and k == 'grid_accuracy')
              and _setting_differs(saved[k], wanted[k], k)}
    if handed_in:
        D, D_saved = np.asarray(kwargs['factors'][1]), lib.chkfile.load(h5_file, 'scgw/isdf_D')
        if D.shape != D_saved.shape or not np.array_equal(D, D_saved):
            differ['factors'] = (f'isdf_D {D_saved.shape}', f'handed in, D {D.shape}')
    for k, (s, w) in differ.items():
        if k in SCGW_OTHER_SETTINGS:
            if verbose:
                print(f'  note: {k} = {w} asked for, the file has {s} (no effect on the BSE)')
        else:
            print(f'WARNING: reusing {h5_file} with {k} = {s}, but {w} was asked for; '
                  'the BSE is that of the file (rerun=True redoes scGW)')
    return differ


def _one_body_blocks(e, U, nocc):
    """H_qp = U diag(e) U^T back in the C0 basis, split for `with_one_body`:
    (diag(H), ((o, H_oo - diag), (v, H_vv - diag)), max |H_ov|). The occupied-
    virtual block cannot enter A as a one-body term and is dropped."""
    H = U @ np.diag(e) @ U.T
    H = 0.5 * (H + H.T)
    d = np.diag(H).copy()
    o, v = slice(0, nocc), slice(nocc, len(e))
    blocks = ((np.arange(nocc), H[o, o] - np.diag(d[o])),
              (np.arange(len(e) - nocc), H[v, v] - np.diag(d[v])))
    return d, blocks, float(np.abs(H[o, v]).max())


def _block_eigenbasis(e, U, nocc):
    """(e_b, U_b): H_qp diagonalised within the occupied and the virtual block
    separately (no occupied-virtual mixing), the orbital form of the one-body
    route."""
    H = U @ np.diag(e) @ U.T
    H = 0.5 * (H + H.T)
    o, v = slice(0, nocc), slice(nocc, len(e))
    e_o, U_o = np.linalg.eigh(H[o, o])
    e_v, U_v = np.linalg.eigh(H[v, v])
    U_b = np.zeros_like(U)
    U_b[o, o], U_b[v, v] = U_o, U_v
    return np.concatenate([e_o, e_v]), U_b


def solve_bse_scgw(mf, mol, nocc, save_file, method='ISDF', auxbasis=None, factors=None,
                   hqp='diag', kernel='scgw', orbitals='rotate', numerics=None,
                   spin='singlet', tda=False, probe=False, rerun=False, verbose=True,
                   **scgw_kwargs):
    """BSE on top of scGW through a static quasiparticle Hamiltonian.

    1. scGW: reuses save_file + '.h5' when it holds what is needed
       (`_scgw_h5_state`), else runs `solve_qp_energy_scgw` with save_sigma,
       save_W0 and save_pade (scgw_kwargs go to it, e.g. grid_accuracy, eta),
       which replaces the file's scGW results; a file that lacks something
       is warned about first. A file holding a run of the other method is
       refused, not replaced, unless rerun=True. A reused file's molecule
       must be `mol` (`check_same_molecule`), and its recorded settings are
       compared with these (`report_scgw_reuse`): differences are printed,
       never refused.
    2. H_qp from the converged F and Pade-continued Sigma
       (`scgw_qp_hamiltonian`, kind `hqp`), eigenpairs (e, U) in the saved
       MO basis C0. The saved Pade fit is used when it was made with
       SIGMA_PADE_SETTINGS, else sigma_mo is refitted (`scgw_sigma_pade`).
    3. The BSE through the package's own Davidson driver (`solve_bse`,
       integrals='isdf' or 'df', static kernel) on these inputs, in
       orbitals='rotate'   the eigenvectors of H_qp, C' = C0 U, diagonal e; or
       orbitals='one-body' the saved MOs C0, diagonal diag(H_qp) and its
                           occupied-occupied / virtual-virtual blocks as a
                           one-body term in A (`with_one_body`); the occupied-
                           virtual block is dropped. Same roots as rotating
                           within the two blocks. Equal to 'rotate' for 'diag'.
       kernel='scgw' screens with W(i w = 0) of the converged G (W0_aux);
       kernel='rpa' with the static RPA W at the H_qp spectrum and orbitals
       (the driver's screen_at='qp'; for 'one-body' built here in the
       eigenbasis of the occupied and virtual blocks and handed in).

    method: 'ISDF', the separable factors of the scGW run (isdf_D, isdf_X_ao
        from the .h5, the gauge of W0_aux), or 'RI', the RI tensor of
        `auxbasis` rebuilt by `build_B_ri` (the Cholesky gauge W0_aux was saved
        in; never pyscf's with_df, whose aux index may be rotated). mf, mol and
        nocc must be those of the scGW run (closed shell, no frozen core);
        mol is checked against the saved one (`check_same_molecule`).
    auxbasis: required for 'RI' (checked against the one the .h5 records);
        for 'ISDF' only used when scGW runs and builds its factors.
    factors: precomputed `separable_factors`, only used when ISDF scGW runs.
    numerics: the `Numerics` of the BSE (bse: nroots, conv_tol, ...) and of
        H_qp (hqp: eta, tol, max_cycle, mixing, deriv_step); None for defaults.
    probe: the driver's (A - B) stability check; False by default. The DF
        route refuses it beside 'one-body' (it probes before the solve).

    Returns (omega, X, Y, info), omega in Hartree, X and Y (nocc * nvir, nroots)
    in the orbitals info['mo_coeff']. info is the driver's (`solve_bse`: 'eps',
    the diagonal used, 'W_aux', 'oscillator_strength', 'transition_dipole',
    'exciton_descriptors', 'davidson_flags', 'min_eig_amb', 'timings', ...)
    plus 'e_qp' and 'U' (eigenpairs of H_qp in C0), 'mo_coeff', 'gap' (QP gap,
    Ha), 'max_H_ov' (for 'one-body'), 'hqp_info', 'hqp', 'kernel',
    'orbitals', 'method', 'h5_file' and 'sigma_pade' ('saved' or 'refit',
    `scgw_sigma_pade`), and the point-group labels of the roots: 'irreps',
    `state_symmetry.root_irreps` in the orbitals the BSE was solved in (per root
    its irrep, purity, dominant i -> a; Sigma / Pi / Delta for a linear
    molecule), None when `state_symmetry.symmetry_frame` cannot label the
    molecule, and 'symmetry', the group the labels are in or why there are
    none. The saved MOs come from an SCF without symmetry, so a degenerate
    pair is an arbitrary rotation; the labels project the amplitude and do
    not mind.
    """
    method, kernel, orbitals = method.upper(), kernel.lower(), orbitals.lower()
    if method not in ('ISDF', 'RI'):
        raise ValueError(f"method={method!r}; choose 'ISDF' or 'RI'")
    if method == 'RI' and auxbasis is None:
        raise ValueError("method='RI' needs auxbasis (the scGW run's)")
    if kernel not in ('scgw', 'rpa'):
        raise ValueError(f"kernel={kernel!r}; choose 'scgw' or 'rpa'")
    if orbitals not in ('rotate', 'one-body'):
        raise ValueError(f"orbitals={orbitals!r}; choose 'rotate' or 'one-body'")
    if str(hqp).lower() not in BSE_HQP_KINDS:
        raise ValueError(f"hqp={hqp!r}; choose one of {BSE_HQP_KINDS}")

    # --- 1. scGW, run or reused ---
    save_file = save_file[:-3] if save_file.endswith('.h5') else save_file
    h5_file = save_file + '.h5'
    scgw_kwargs = {**BSE_SCGW_DEFAULTS, **scgw_kwargs}
    saved_method, missing = _scgw_h5_state(h5_file, method)
    if saved_method not in (None, method) and not rerun:
        # a run of the other method is never replaced unasked: scGW can take hours
        print(f'WARNING: {h5_file} holds a {saved_method} scGW run, but '
              f'method={method!r} was asked for')
        raise ValueError(f'{h5_file} is a {saved_method} run, not {method}; refusing to '
                         f'overwrite it. Ask for method={saved_method!r}, give another '
                         'save_file, or pass rerun=True to replace it')
    if rerun or missing is None or missing:
        if missing and not rerun:
            print(f'WARNING: {h5_file} lacks {", ".join(missing)} for BSE@scGW; running '
                  'scGW again, which replaces the scGW results in it')
        solve_qp_energy_scgw(mf, mol, nocc, method=method, factors=factors, auxbasis=auxbasis,
                             save_file=save_file, save_sigma=True, save_W0=True, save_pade=True,
                             **scgw_kwargs)
    else:
        # the molecule first: the settings report is about this run's mf
        check_same_molecule(h5_file, mol)
        report_scgw_reuse(h5_file, mf, nocc, method,
                          dict(scgw_kwargs, auxbasis=auxbasis, factors=factors), verbose)

    data = load_scgw(h5_file, ('method', 'mo_coeff', 'F_mo', 'mu', 'W0_aux', 'nocc',
                                'frozen_core', 'auxbasis', 'isdf_D', 'isdf_X_ao'))
    saved_method = h5_str(data['method']).upper()
    if saved_method != method:
        raise ValueError(f'{h5_file} is a {saved_method} run, not {method}')
    C0, F_mo, mu, W0_aux = data['mo_coeff'], data['F_mo'], float(data['mu']), data['W0_aux']
    if C0.shape != np.asarray(mf.mo_coeff).shape:
        raise ValueError(f'saved mo_coeff {C0.shape} does not match the mean field '
                         f'{np.asarray(mf.mo_coeff).shape}')
    if int(data.get('nocc', nocc)) != nocc or int(data.get('frozen_core', 0)) != 0:
        raise ValueError(f'{h5_file} has another nocc / frozen-core setup')
    if method == 'ISDF':
        D, X_ao = data['isdf_D'], data['isdf_X_ao']
        naux = D.shape[1]
    else:
        aux_saved = h5_str(data.get('auxbasis', auxbasis))
        if aux_saved.lower() != str(auxbasis).lower():
            raise ValueError(f'{h5_file} used auxbasis {aux_saved}, not {auxbasis}')
        B0 = build_B_ri(mol, C0, auxbasis)
        naux = B0.shape[0]
    if W0_aux.shape != (naux, naux):
        raise ValueError(f'W0_aux {W0_aux.shape} does not match naux = {naux}')

    # The kernel's orbital-dependent input in the orbitals C0 @ U_x: the ISDF
    # factors (coords, factors[3], are only read by MPI-sliced factors, so
    # None serially) or the RI tensor B'[P] = U_x^T B0[P] U_x.
    def kernel_factor(U_x):
        if method == 'ISDF':
            return (X_ao @ (C0 @ U_x), D, X_ao, None)
        return np.matmul(U_x.T, np.matmul(B0, U_x))

    def rpa_W(e_s, U_s):
        """Static RPA W in the aux gauge, screened at (C0 U_s, e_s)."""
        if method == 'RI':
            return static_screened_coulomb_aux(np.asarray(e_s, float), kernel_factor(U_s), nocc)
        mf_s = mf.copy()
        mf_s.mo_coeff, mf_s.mo_energy = C0 @ U_s, np.asarray(e_s, float)
        return isdf_bse_factors(mf_s, mol, nocc, factors=kernel_factor(U_s),
                                numerics=numerics)[2]

    # --- 2. H_qp ---
    pade_Z, pade_A, sigma_pade = scgw_sigma_pade(h5_file, verbose=verbose)
    e_qp, U, hqp_info = scgw_qp_hamiltonian(F_mo, mu, pade_Z, pade_A, nocc, kind=hqp,
                                            numerics=numerics,
                                            verbose=verbose)

    # --- 3. orbitals, diagonal, one-body term, W ---
    nmo = len(e_qp)
    max_H_ov, one_body = None, None
    if orbitals == 'rotate' or str(hqp).lower() == 'diag':
        U_x, eps = U, e_qp
        e_s, U_s = e_qp, U
        gap = e_qp[nocc:].min() - e_qp[:nocc].max()
    else:
        eps, one_body, max_H_ov = _one_body_blocks(e_qp, U, nocc)
        U_x = np.eye(nmo)
        e_s, U_s = _block_eigenbasis(e_qp, U, nocc)
        gap = e_s[nocc:].min() - e_s[:nocc].max()
        if verbose:
            print(f'[one-body] max |H_qp[occ, virt]| = {max_H_ov * 27.211386245988:.4f} eV, dropped')
    # The kernel's W: handed in for 'scgw' (and for 'rpa' beside 'one-body',
    # whose screening orbitals the driver cannot express), else the driver's
    # own RPA W at the diagonal, screen_at='qp', in the orbitals it is given.
    if kernel == 'scgw':
        w_route = dict(W_aux=W0_aux)
    elif one_body is None:
        w_route = dict(screen_at='qp')
    else:
        w_route = dict(W_aux=rpa_W(e_s, U_s))
    # The factor W is in the gauge of: ISDF factors (declared separable beside
    # a W) or the RI tensor as the DF route's coeff_df.
    if method == 'ISDF':
        route = dict(integrals='isdf', factors=kernel_factor(U_x))
        if 'W_aux' in w_route:
            route['W_aux_gauge'] = SEPARABLE_AUX_GAUGE
    else:
        route = dict(integrals='df', coeff_df=kernel_factor(U_x))
    if one_body is not None:
        route['one_body'] = one_body

    mf_x = mf.copy()
    mf_x.mo_coeff, mf_x.mo_energy = C0 @ U_x, np.asarray(eps, float)
    omega, X, Y, info = solve_bse(mf_x, mol, nocc, numerics=numerics, qp=np.asarray(eps, float),
                                  spin=spin, tda=tda, probe=probe, progress=False,
                                  **w_route, **route)
    if info.get('davidson_flags'):
        print(f'WARNING [BSE@scGW {hqp}]: Davidson flags {info["davidson_flags"]}')

    # point-group labels of the roots, in the orbitals X and Y are in
    msym, fold, sym_note = symmetry_frame(mol)
    irreps = None if msym is None else root_irreps(msym, mf_x.mo_coeff, nocc, X, Y,
                                                    fold=fold, omega=omega)
    if verbose and msym is None:
        print(f'[BSE@scGW] {sym_note}')

    info.update(e_qp=e_qp, U=U, mo_coeff=mf_x.mo_coeff, gap=float(gap), max_H_ov=max_H_ov,
                hqp_info=hqp_info, hqp=str(hqp).lower(), kernel=kernel, orbitals=orbitals,
                method=method, h5_file=h5_file, sigma_pade=sigma_pade,
                irreps=irreps, symmetry=sym_note)
    return omega, X, Y, info
