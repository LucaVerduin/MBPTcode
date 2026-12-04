"""Self-consistent GW (scGW) on intermediate-representation (IR) grids.

Everything is done in the MO basis of the starting mean-field calculation.
Each iteration of the cycle is:

    G(i.omega) -> G(tau) -> chi(tau) -> chi(i.omega) -> W(i.omega) -> W(tau)
               -> Sigma(tau) = G(tau) W(tau) -> Sigma(i.omega)
    F = h + 2J[gamma] - K[gamma]
    G(i.omega) = [(i.omega + mu) I - F - Sigma(i.omega)]^-1

with mu adjusted so that Tr[gamma] equals the number of occupied orbitals.

Two IR grids are used, both at the same beta and omega_max: a fermion grid
for G and Sigma, and a boson grid for chi and W. Once converged, Sigma is
continued to the real axis with Pade and the quasiparticle energies are read
off the peaks of the spectral function. The total energy is the
Galitskii-Migdal energy of the converged G and Sigma
(`galitskii_migdal_energy`).

`solve_qp_energy_scgw` is the entry point. This module holds the driver (IR
grids, the self-consistency cycle with its DIIS packing, saving and loading
the .h5); the pieces it calls live in
    scgw_sigma.py      G -> Sigma (ISDF and RI)
    scgw_dyson.py      F, Dyson equation, density matrix, mu search, GM energy
    scgw_real_axis.py  G(omega) from the Pade fit of Sigma, A(omega)
    spectral_peaks.py  quasiparticle peaks of A(omega)
"""
import numpy as np

import os

import h5py
from pyscf import lib
from src.Solvers.diis import DIIS
from src.Base.numerics.constants import SURFACE_GRID_ACCURACY
from src.Base.numerics.numerics import numerics_or_default
from src.Base.pyscf.pyscf_interface import get_orbital_energies
from src.Base.utils.grids.time_frequency import (TimeFrequencyGrid)
from src.Base.orbital_spaces import get_occ_virt_indices
from src.SingleReference.GW.space_time import separable_factors
from src.Base.utils.grids.analytic_continuation import (pade_fit_elementwise,
                                                        pade_eval_elementwise)
from src.SingleReference.GW.scgw_dyson import (density_matrix_ir, galitskii_migdal_energy,
                                               build_new_F, build_G_from_F, mu_cycle)
# calc_new_sigma is imported by name and looked up in this module's namespace
# by the cycle, so tests can replace it with scgw.calc_new_sigma = ...
from src.SingleReference.GW.scgw_sigma import build_B_ri, calc_new_sigma
# The real-axis part; trace/diag_Greal_from_pade and the peak analysis are
# also imported here so that they can still be imported from scgw.
from src.SingleReference.GW.scgw_real_axis import (finish_qp_from_pade, pack_pade, unpack_pade,
                                                   trace_Greal_from_pade, diag_Greal_from_pade)
from src.SingleReference.GW.spectral_peaks import analyze_peaks, analyze_orbital_peaks

# --- Convergence parameters ---
# Outer scGW cycle
RESIDUAL_CONVERGENCE = 1e-7 # max |Sigma_out - Sigma_in|, |F_out - F_in| at which the cycle stops
LINEAR_MIXING = 1.0         # fraction of the new (Sigma, F) kept in linear-mixing steps
DIIS_SIZE = 8               # DIIS subspace; 0 mixes linearly throughout
DIIS_START = 3              # linear-mixing iterations before DIIS takes over
MAX_SCF_ITER = 150          # cap on scGW iterations

# How the converged Sigma(i w_n) is Pade-fitted, by solve_qp_energy_scgw and
# for BSE@scGW alike. Saved beside a saved fit ('scgw/pade_settings'), so a
# reader can tell whether refitting sigma_mo would give the same fit.
SIGMA_PADE_SETTINGS = {'max_order': 24, 'greedy': True, 'symmetric': True}

def pack_sigma_F(sigma, F, sigma_weight=1.0):
    """(Sigma, F) as one real vector, for DIIS.

    Sigma is stored as its complex memory read as float64 (real and
    imaginary parts interleaved), so the plain dot product of two such
    vectors is Re<e1|e2>, the DIIS inner product, and `unpack_sigma_F` can
    return views instead of copies.
    sigma_weight scales the Sigma block: it has nfreq times more entries
    than F and would otherwise dominate the DIIS B-matrix. It is applied to
    the error vectors only; the iterates are packed unweighted, so DIIS
    combines them without unpacking the weight again.

    sigma: (nfreq, nmo, nmo) complex. F: (nmo, nmo) real.
    """
    n2 = 2 * sigma.size
    x = np.empty(n2 + F.size)
    x[:n2] = np.ascontiguousarray(sigma).view(np.float64).ravel()
    x[n2:] = F.ravel()
    if sigma_weight != 1.0:
        x[:n2] *= sigma_weight
    return x

def unpack_sigma_F(x, sigma_shape):
    """Inverse of `pack_sigma_F` (for sigma_weight = 1). Sigma and F are
    views into x, not copies: the packed DIIS vector and the Dyson input
    share memory, and x stays alive as long as either is used."""
    n2 = 2 * int(np.prod(sigma_shape))
    sigma = x[:n2].view(np.complex128).reshape(sigma_shape)
    F = x[n2:].reshape(sigma_shape[1:])
    return sigma, F

def pack_G(G):
    """G as one real vector for DIIS, laid out as in `pack_sigma_F`; a view
    of G's memory (no copy) when G is contiguous."""
    return np.ascontiguousarray(G).view(np.float64).ravel()

def unpack_G(x, G_shape):
    """Inverse of `pack_G`; a view of x."""
    return x.view(np.complex128).reshape(G_shape)

def ir_grid_parameters(eps, nocc, beta=None, omega_max=None):
    """(beta, omega_max) of the IR grids for mean-field energies `eps`, each
    derived from them unless given."""
    occ, virt = get_occ_virt_indices(eps, nocc)
    mu = 0.5 * (eps[nocc - 1] + eps[nocc])
    # omega_max must cover G, W and Sigma = G*W at once, so it is the sum of
    # the largest orbital energy (from mu) and the largest transition, padded.
    dG = np.abs(eps - mu)
    e_max = eps[virt].max() - eps[occ].min()
    omega_max = omega_max or 3.0 * (dG.max() + e_max)

    # beta must be large enough that the gap is effectively at T = 0, but
    # not larger: Lambda = beta * omega_max also sets how well conditioned
    # the omega -> tau transform is. Measured on Ne/cc-pVDZ, with the default
    # Matsubara sampling: 100/dG.min() diverged within ~5 iterations,
    # 25/dG.min() was stable.
    beta = beta or 25.0 / dG.min()
    return beta, omega_max


# A run's settings, saved as 'scgw/settings' (each as its repr) and compared
# when solve_bse_scgw reuses the file. The first set changes the converged F,
# Sigma, mu and W0 the BSE reads; the second only the path to them (mixing)
# or the real-axis peaks, not the BSE.
SCGW_RESULT_SETTINGS = ('method', 'auxbasis', 'grid_accuracy', 'beta', 'omega_max',
                        'residual_tol')
SCGW_OTHER_SETTINGS = ('mix', 'mixing', 'diis_size', 'diis_start',
                       'eta', 'analysis', 'A_window', 'A_range')


def scgw_settings(method, beta, omega_max, kwargs):
    """{name: repr(value)} of SCGW_RESULT_SETTINGS and SCGW_OTHER_SETTINGS for
    a run with these `kwargs` (those of solve_qp_energy_scgw). Unset optional
    ones are 'None', their default; grid_accuracy is 'factors handed in' when
    the ISDF factors were not built by the run, and None for RI."""
    method = method.upper()
    if method != 'ISDF':
        grid = None
    elif kwargs.get('factors') is not None:
        grid = 'factors handed in'
    else:
        grid = kwargs.get('grid_accuracy', SURFACE_GRID_ACCURACY)
    s = {'method': method, 'auxbasis': kwargs.get('auxbasis'), 'grid_accuracy': grid,
         'beta': float(beta), 'omega_max': float(omega_max),
         'residual_tol': RESIDUAL_CONVERGENCE,
         'mix': kwargs.get('mix', 'sigma_F'), 'mixing': kwargs.get('mixing', LINEAR_MIXING),
         'diis_size': kwargs.get('diis_size', DIIS_SIZE),
         'diis_start': kwargs.get('diis_start', DIIS_START)}
    s.update({k: kwargs.get(k) for k in ('eta', 'analysis', 'A_window', 'A_range')})
    return {k: repr(v) for k, v in s.items()}


def _solve_qp_energy_scgw(mf, mol, nocc, skip_scf=False, method='ISDF', grid_kind='IR', save_file=None,
                          save_sigma=False, save_W0=False, **kwargs):
    """Self-consistent GW on IR grids, up to (not including) the real axis.

    Starts from the mean-field G0 and iterates Sigma and F to
    self-consistency (DIIS on (Sigma, F), convergence on their residual).
    The total energy is the Galitskii-Migdal energy of the converged G and
    Sigma.

    mf, mol: converged pyscf mean-field object and its molecule.
    nocc: number of doubly occupied orbitals.
    skip_scf: stop after the first Dyson step (see Returns).
    grid_kind: only 'IR' is implemented.
    save_file: if given, the converged F_mo, mu, density (dm_ao, gamma_mo),
        mo_coeff, the Matsubara frequencies omega_points, E_gm, E_c, e_hf
        and method are written to save_file + '.h5' (pyscf chkfile, key
        'scgw', with mol), together with what rebuilds the three-index
        factor in the gauge of W0_aux: nocc, mo_energy (of mf), frozen_core,
        auxbasis (when given) and, for ISDF, the factors isdf_D and
        isdf_X_ao; and the run's settings ('settings', `scgw_settings`).
    save_sigma: also write the converged Sigma (sigma_mo, on omega_points)
        to the h5. Off by default: it is (n_omega, nmo, nmo) complex and
        can be very large for large systems. Ignored without save_file.
    save_W0: also write the static screened interaction W(i omega = 0) of
        the converged G (W0_aux, (naux, naux) in the auxiliary basis of the
        ISDF factor D or the RI tensor B, for BSE). Every Sigma build returns
        its W0, a naux^2 copy, and only the latest is kept, so the one
        written is that of the last Sigma build, from the converged G.
        Ignored without save_file.
    method: 'ISDF' (separable factors) or 'RI' (plain RI three-index
        tensor, needs `auxbasis`); see `calc_new_sigma`.
    kwargs: `factors` (precomputed output of `separable_factors`) or
        `auxbasis` and `grid_accuracy` (ISDF grid level, default
        SURFACE_GRID_ACCURACY; used to build them); `auxbasis` is also the
        RI auxiliary basis; `beta` and `omega_max` override
        the IR grid parameters that are otherwise derived from mf's
        orbital energies (e.g. to run different starts on the same grid);
        `diis_size`, `diis_start` and `mixing` override DIIS_SIZE,
        DIIS_START and LINEAR_MIXING; `mix` picks what is mixed, 'sigma_F'
        (default) or 'G' (see the comment at the cycle).

    Returns (sigma, F, mu, omega_points, E_gm): the converged Sigma(i w_n)
    and F, of which the converged G is the Dyson solution, the chemical
    potential, the fermion Matsubara frequencies Sigma is on, and the
    Galitskii-Migdal total energy (`galitskii_migdal_energy`).
    With skip_scf=True, returns
    (G, F, G0, mu, h_mo, grid_f, grid_b, X_mo, D) instead.
    """

    if grid_kind.upper() != 'IR':
        raise NotImplementedError('The only method now implemented is the IR method')

    # --- Starting point: mean-field orbitals, mu in the middle of the gap ---
    eps = get_orbital_energies(mf, representation='spatial')

    mu = 0.5 * (eps[nocc - 1] + eps[nocc])
    F_bare = np.diag(eps)

    # --- IR grids: fermion for G/Sigma, boson for chi/W ---
    beta, omega_max = ir_grid_parameters(eps, nocc, kwargs.get('beta'), kwargs.get('omega_max'))

    # The default Matsubara sampling only reaches 1.1 - 1.4 x omega_max,
    # which leaves the transform ill-conditioned near tau = 0 and beta, where
    # the density is read off. n_matsubara_factor is chosen so the sampling
    # reaches about `reach` x omega_max, from
    #     omega_top / omega_max ~ 1 + factor * size * 2 pi / Lambda.
    # size_guess overestimates the IR size, so the true reach is a bit lower.
    # Measured on Ne/cc-pVDZ at Lambda = 1.7e4: reach 1.12 diverges, 5.4 is
    # stable.
    reach = 6.0
    size_guess = 100
    n_matsubara_factor = int(np.ceil(
        (reach - 1.0) * beta * omega_max / (2 * np.pi * size_guess)))

    grid_f = TimeFrequencyGrid.ir(beta, omega_max, statistics='fermion',
                                    n_matsubara_factor=n_matsubara_factor)
    
    grid_b = TimeFrequencyGrid.ir(beta, omega_max, statistics='boson',
                                    n_matsubara_factor=n_matsubara_factor)

    print(f'IR grids: Lambda={beta * omega_max:.4g}, '
            f'fermion size={grid_f.meta["basis"].size}, '
            f'boson size={grid_b.meta["basis"].size}, '
            f'n_matsubara_factor={n_matsubara_factor}, '
            f'highest sampled omega = '
            f'{grid_f.omega_points.max() / omega_max:.2f} x omega_max')
    # Grid quality check. duality_error is used rather than roundtrip_error
    # because the latter's test function is bosonic and so not valid for
    # the fermion grid.
    print(f'\nfermion duality_error (even/odd) = '
            f'{grid_f.duality_error("even"):.2e} / {grid_f.duality_error("odd"):.2e}')
    print(f'boson   duality_error (even/odd) = '
            f'{grid_b.duality_error("even"):.2e} / {grid_b.duality_error("odd"):.2e}\n')

    method = method.upper()
    if method == 'ISDF':
        X_mo, D, X_ao, _ = (kwargs.get('factors') if kwargs.get('factors') is not None
                                    else separable_factors(mf, mol, auxbasis=kwargs.get('auxbasis'),
                                                        grid_accuracy=kwargs.get('grid_accuracy',
                                                                                    SURFACE_GRID_ACCURACY)))
        B = None
    elif method == 'RI':
        if kwargs.get('auxbasis') is None:
            raise ValueError("If method == 'RI' auxbasis must be specified")
        B = build_B_ri(mol, mf.mo_coeff, kwargs.get('auxbasis'))

        X_mo = None
        D = X_ao = None
    else:
        raise ValueError(f"Unknown method {method!r}, expected 'ISDF' or 'RI'")

    # --- First iteration: G0 -> gamma, Sigma -> F -> G ---
    freq_points = grid_f.omega_points
    nmo = len(eps)
    eye = np.eye(nmo)
    G0 = np.array([np.linalg.inv((1j * w + mu) * eye - F_bare)
                    for w in freq_points])

    print(f'G0 (IR, bare): shape={G0.shape}, max|G0|={np.max(np.abs(G0)):.4e}')

    gamma = density_matrix_ir(G0, grid_f)
    print(f'Trace gamma_G0: {np.trace(gamma)}, expected nocc: {nocc}\n')

    sigma_new = calc_new_sigma(G0, grid_f, grid_b, X_mo=X_mo, D=D, B=B, method=method)

    h_mo = mf.mo_coeff.T @ mf.get_hcore(mol) @ mf.mo_coeff
    e_nuc = mol.energy_nuc()

    F = build_new_F(gamma, mf, h_mo)
    G = build_G_from_F(mu, grid_f.omega_points, sigma_new, F)

    if skip_scf:
        return G, F, G0, mu, h_mo, grid_f, grid_b, X_mo, D
    del G0

    # --- Self-consistency cycle ---
    # mix='sigma_F': the iterate is the Dyson input x_in = (Sigma_in, F_in).
    #   1. x_out = (Sigma[G], F[gamma[G]]) from the current G
    #   2. residual r = x_out - x_in; stop when it is below tolerance
    #   3. new x_in by linear mixing (first diis_start iterations, or when
    #      the DIIS B-matrix is singular) or DIIS
    #   4. mu search with x_in fixed -> G, gamma
    # The mu search comes last, so every G is the Dyson solution of x_in with
    # Tr[gamma] = nocc, and its GM energy is meaningful at every iteration.
    #
    # mix='G': the iterate is G_in (gamma_in = gamma[G_in] is linear in G,
    # so mixing G mixes gamma as well).
    #   1. Sigma[G_in], F[gamma_in], mu search -> G_out
    #   2. residual r = G_out - G_in; stop when it is below tolerance
    #   3. new G_in by linear mixing or DIIS
    # Every G_out has Tr[gamma] = nocc and the mixing coefficients sum to 1,
    # so G_in keeps the right particle number, but it is not the Dyson
    # solution of any Sigma; the GM energy is that of G_out.
    #
    # mu itself is not mixed in either: the search fixes it from Sigma and F.
    mix = kwargs.get('mix', 'sigma_F')
    if mix not in ('sigma_F', 'G'):
        raise ValueError(f"mix={mix!r}: choose 'sigma_F' or 'G'")
    alpha = kwargs.get('mixing', LINEAR_MIXING)
    diis_size = kwargs.get('diis_size', DIIS_SIZE)
    diis_start = kwargs.get('diis_start', DIIS_START)
    diis = DIIS(diis_size, start_iter=0) if diis_size > 0 else None

    # Weight of the Sigma block in the DIIS error, see pack_sigma_F.
    sigma_weight = 1.0 / np.sqrt(len(freq_points))
    sigma_shape = sigma_new.shape
    n_sigma = 2 * sigma_new.size    # length of the Sigma block of a packed vector

    # With mix='sigma_F', x_in is the only copy of the iterate: sigma_in and
    # F_in are views into it (`unpack_sigma_F`), so the Dyson input and the
    # DIIS vector are not stored twice.
    if mix == 'sigma_F':
        x_in = pack_sigma_F(sigma_new, F)
        sigma_in, F_in = unpack_sigma_F(x_in, sigma_shape)
    else:
        x_in = None
        sigma_in, F_in = sigma_new, F
    del sigma_new, F, G, gamma
    # print(f'Sigma_in: {sigma_in.nbytes / 2**30:.3f} GiB')
    mu, G, gamma = mu_cycle(mu, F_in, nocc, sigma_mo=sigma_in,
                            grid_f=grid_f, grid_kind='IR')

    print(f'\n----SCF (mixing {mix})----\n')

    # W0 = W(i omega = 0) of the latest Sigma build, overwritten each
    # iteration; at the break it is that of the converged G.
    want_W0 = save_W0 and save_file is not None

    def sigma_and_W0(G):
        if want_W0:
            return calc_new_sigma(G, grid_f, grid_b, X_mo=X_mo, D=D, B=B,
                                  method=method, return_W0=True)
        return calc_new_sigma(G, grid_f, grid_b, X_mo=X_mo, D=D, B=B, method=method), None

    residual = np.inf
    for it in range(MAX_SCF_ITER):
        mu_old = mu
        if mix == 'sigma_F':
            # 1. Outputs from the current G
            sigma_out, W0 = sigma_and_W0(G)
            F_out = build_new_F(gamma, mf, h_mo)
            x_out = pack_sigma_F(sigma_out, F_out)
            del sigma_out, F_out

            # 2. Residual, x_out - x_in, read off the packed vectors and
            # then weighted in place into the DIIS error.
            error = x_out - x_in
            res_sigma = np.max(np.abs(error[:n_sigma].view(np.complex128)))
            res_F = np.max(np.abs(error[n_sigma:]))
            residual = max(res_sigma, res_F)
            print(f'Iteration {it}: residual Sigma: {res_sigma:.3e}, F: {res_F:.3e}')
            if residual <= RESIDUAL_CONVERGENCE:
                del x_out, error
                break
            error[:n_sigma] *= sigma_weight
        else:
            # 1. G_out from the current G_in
            sigma_in, W0 = sigma_and_W0(G)
            F_in = build_new_F(gamma, mf, h_mo)
            mu, G_out, gamma_out = mu_cycle(mu, F_in, nocc, sigma_mo=sigma_in,
                                            grid_f=grid_f, grid_kind='IR')

            # 2. Residual. x_in and x_out are views of G and G_out, so only
            # the error is a new array.
            x_in = pack_G(G)
            x_out = pack_G(G_out)
            error = x_out - x_in
            res_G = np.max(np.abs(error.view(np.complex128)))
            res_gamma = np.max(np.abs(gamma_out - gamma))
            residual = res_G
            print(f'Iteration {it}: residual G: {res_G:.3e}, gamma: {res_gamma:.3e}')
            if residual <= RESIDUAL_CONVERGENCE:
                G, gamma = G_out, gamma_out
                x_in = None
                del G_out, gamma_out, x_out, error
                break

        # 3. Mix
        x_new = None
        if diis is not None and it >= diis_start:
            try:
                x_new = diis.compute_new_vec(x_out, error)
                step = 'DIIS'
            except np.linalg.LinAlgError:
                # Near convergence the error vectors can become linearly
                # dependent; take a linear step instead.
                pass
        if x_new is None:
            # x_in + alpha * (x_out - x_in), with one new array instead of three
            x_new = x_out - x_in
            x_new *= alpha
            x_new += x_in
            step = f'linear (alpha = {alpha})'
        del x_out, error

        if mix == 'sigma_F':
            x_in = x_new
            sigma_in, F_in = unpack_sigma_F(x_in, sigma_shape)
            del x_new, G, gamma

            # 4. Dyson + particle number
            mu, G, gamma = mu_cycle(mu, F_in, nocc, sigma_mo=sigma_in,
                                    grid_f=grid_f, grid_kind='IR')
            G_dyson = G
        else:
            # x_in is a view of the old G; drop it so that G can be freed.
            x_in = None
            G = unpack_G(x_new, sigma_shape)
            gamma = density_matrix_ir(G, grid_f)
            G_dyson = G_out
            del x_new, G_out, gamma_out

        # G_dyson is the Dyson solution for sigma_in, so this is the GM
        # energy of the current iterate; it converges with the cycle.
        E_gm, E_c = galitskii_migdal_energy(G_dyson, sigma_in, mf, h_mo, grid_f, e_nuc)
        print(f'Step: {step}\nmu: {mu} (delta mu: {abs(mu - mu_old):.3e})\n'
              f'E_GM: {E_gm} (E_c: {E_c})\n\n')
        del G_dyson
    else:
        raise RuntimeError(f'scGW: not converged in {MAX_SCF_ITER} iterations '
                           f'(residual = {residual:.2e})')

    print('\n----END SCF----\n')

    # G is the Dyson solution of (sigma_in, F_in); these are what is returned
    # and continued to the real axis, so G, F and Sigma stay consistent.
    sigma_new, F = sigma_in, F_in

    E_gm, E_c = galitskii_migdal_energy(G, sigma_new, mf, h_mo, grid_f, e_nuc)
    print(f'Galitskii-Migdal energy: E = {E_gm} Ha, E_c = {E_c} Ha\n')

    if save_file is not None:
        # Read back with lib.chkfile.load(save_file + '.h5', 'scgw') and
        # load_mol. gamma is per spin in the MO basis of mf, so the total AO
        # density is 2 C gamma C^T. With save_sigma, sigma_mo, F_mo, mu and
        # omega_points are enough to redo the real-axis continuation without
        # the cycle; sigma_mo is (n_omega, nmo, nmo) complex, so it is off by
        # default.
        data = {
            'dm_ao': 2.0 * mf.mo_coeff @ gamma @ mf.mo_coeff.T,
            'gamma_mo': gamma, 'mo_coeff': mf.mo_coeff, 'F_mo': F,
            'omega_points': grid_f.omega_points,
            'mu': mu, 'E_gm': E_gm, 'E_c': E_c, 'e_hf': mf.e_tot,
            'method': method,
            # What a later step (e.g. BSE on W0_aux) needs to rebuild the
            # three-index factor in the same auxiliary gauge, and the mean
            # field it started from. The orbital basis is in the saved mol.
            'nocc': nocc, 'mo_energy': eps,
            'frozen_core': int(getattr(mf, 'frozen_core', 0)),
            # what the run was asked for, compared when the file is reused
            'settings': scgw_settings(method, beta, omega_max, kwargs)}
        if kwargs.get('auxbasis') is not None:
            # a basis name; a dict basis is stored by its repr
            aux = kwargs['auxbasis']
            data['auxbasis'] = aux if isinstance(aux, str) else repr(aux)
        if method == 'ISDF':
            # The ISDF gauge is the fit itself (grid and auxbasis), so the
            # factors are stored rather than the keywords that made them:
            # B[P,p,q] = sum_k (X_ao C)[k,p] (X_ao C)[k,q] D[k,P].
            data['isdf_D'] = D
            if X_ao is not None:
                data['isdf_X_ao'] = X_ao
        if save_sigma:
            data['sigma_mo'] = sigma_new
        if want_W0:
            data['W0_aux'] = W0
        lib.chkfile.save(save_file + '.h5', 'scgw', data)
        lib.chkfile.save_mol(mol, save_file + '.h5')

    # Everything else from the cycle (G, the factors, DIIS, grid_b) is freed
    # on return, before the real-axis arrays are allocated.
    return sigma_new, F, mu, grid_f.omega_points, E_gm

def solve_qp_energy_scgw(mf, mol, nocc, ref_file=None, method='ISDF', grid_kind='IR', skip_scf=False, save_file=None,
                         save_pade=False, **kwargs):
    """Self-consistent GW quasiparticle energies on IR grids.

    Runs the scGW cycle (`_solve_qp_energy_scgw`), then continues the
    converged Sigma to the real axis with Pade and takes the quasiparticle
    energies from the peaks of the spectral function
    A(omega) = -Tr[Im G(omega)] / pi (`finish_qp_from_pade`).

    Arguments are those of `_solve_qp_energy_scgw`, plus:
    ref_file: an .h5 file written by an earlier run (its save_file + '.h5').
        If given, the cycle is skipped and the real-axis part is redone from
        the saved 'scgw/sigma_mo' (refitted), or else from 'scgw/pade'
        (the saved fit, used as is). mf and mol must be those of that run.
    save_file: if given, (w_real, A, mu) is also written there as CSV.
    save_sigma, save_W0: passed on to `_solve_qp_energy_scgw` through kwargs.
    save_pade: also write the Pade fit of Sigma to save_file + '.h5' under
        'scgw/pade' (see `pack_pade`), enough to redo A(omega), e.g. at a
        smaller eta, without Sigma. Smaller than sigma_mo, but fixes the
        fit (max_order, node choice). Ignored without save_file.
    kwargs: `eta` the real-axis broadening; `A_window` and `A_range` the
        margin around and the range of the real frequency axis;
        `min_qp_weight`, `return_peak_info`, `analysis` ('sum' or
        'separate') and `degen_tol` (see `finish_qp_from_pade`).

    Returns (qpes, A, w_real, E_gm, mu): the peak positions, the spectral
    function, the real frequency axis it is on, the Galitskii-Migdal
    total energy of the converged G and Sigma (`galitskii_migdal_energy`)
    and the converged chemical potential. With analysis='separate', qpes
    has one entry per orbital of F (nan where none). With
    return_peak_info=True, a sixth element gives each peak's integrated
    weight and whether it is a dip in A (see `finish_qp_from_pade`).
    With skip_scf=True (and no ref_file), returns
    (G, F, G0, mu, h_mo, grid_f, grid_b, X_mo, D) instead.
    """
    if ref_file is None:
        out = _solve_qp_energy_scgw(mf, mol, nocc, skip_scf=skip_scf, method=method,
                                    grid_kind=grid_kind, save_file=save_file, **kwargs)
        if skip_scf:
            return out
        sigma, F, mu, omega_points, E_gm = out

    else:
        if not ref_file.endswith('.h5'):
            raise ValueError(f"ref_file must be an .h5 file, got '{ref_file}'")

        with h5py.File(ref_file, 'r') as f:
            if 'scgw' not in f:
                raise ValueError(f"No 'scgw' group in {ref_file}")
            keys = f['scgw'].keys()
            has_sigma, has_pade = 'sigma_mo' in keys, 'pade' in keys

        if not (has_sigma or has_pade):
            raise ValueError('Ref. file was given to skip calculation, but no '
                             f'sigma or pade weights found in {ref_file}')

        F            = lib.chkfile.load(ref_file, 'scgw/F_mo')
        mu           = lib.chkfile.load(ref_file, 'scgw/mu')
        omega_points = lib.chkfile.load(ref_file, 'scgw/omega_points')
        E_gm         = lib.chkfile.load(ref_file, 'scgw/E_gm')

        if not has_sigma:
            # Saved fit, used as is: no Sigma(i*w_n) to refit or check against.
            pade_Z, pade_A = unpack_pade(lib.chkfile.load(ref_file, 'scgw/pade'),
                                         omega_points, mu)
            return finish_qp_from_pade(mf, mol, pade_Z, pade_A, F, mu, E_gm,
                                        save_file=save_file, **kwargs)

        sigma = lib.chkfile.load(ref_file, 'scgw/sigma_mo')

    # --- Real axis: Pade-continue Sigma, build G(omega), find peaks of A ---
    z_fit = mu + 1j * omega_points

    # Fit once; finish_qp_from_pade then evaluates Sigma(w) from the fit.
    pade_Z, pade_A = pade_fit_elementwise(z_fit, sigma, **SIGMA_PADE_SETTINGS)

    print(f'Pade check, max |Sigma_pade(i*w_n) - Sigma(i*w_n)|: '
        f'{np.max(np.abs(pade_eval_elementwise(z_fit, pade_Z, pade_A) - sigma))}\n')
    del sigma

    if save_file is not None and save_pade:
        # Next to the cycle's results; unpack_pade(d['pade'], d['omega_points'],
        # d['mu']) with d = lib.chkfile.load(save_file + '.h5', 'scgw') gives
        # back (Z, A) for trace_Greal_from_pade, e.g. to redo A at another eta.
        lib.chkfile.save(save_file + '.h5', 'scgw/pade',
                         pack_pade(pade_Z, pade_A, omega_points))
        lib.chkfile.save(save_file + '.h5', 'scgw/pade_settings', SIGMA_PADE_SETTINGS)

    return finish_qp_from_pade(mf, mol, pade_Z, pade_A, F, mu, E_gm,
                                save_file=save_file, **kwargs)

###### BSE@scGW #######
#
# scGW gives G(i w) and Sigma(i w), not orbitals plus one energy each, which is
# what a BSE needs. So the converged Sigma is Pade-continued and folded into a
# static Hermitian quasiparticle Hamiltonian H_qp in the saved (mean-field) MO
# basis C0 (`scgw_qp_hamiltonian`), whose eigenpairs give the BSE its orbitals
# and its diagonal; the kernel screens with W(i w = 0) of the converged G
# (`save_W0`) or, for comparison, with the RPA W at the H_qp spectrum.

BSE_HQP_KINDS = ('diag', 'static', 'zrenorm', 'qsgw')


def _scgw_h5_ready(path, method='ISDF'):
    """True if `path` holds what BSE@scGW needs from a scGW run of `method`."""
    if not os.path.isfile(path):
        return False
    need = ('W0_aux', 'F_mo', 'mu', 'mo_coeff', 'omega_points')
    if method.upper() == 'ISDF':
        need += ('isdf_D', 'isdf_X_ao')
    with h5py.File(path, 'r') as f:
        g = f.get('scgw')
        return (g is not None and all(k in g for k in need)
                and any(k in g for k in ('sigma_mo', 'pade')))


def _as_str(x):
    return x.decode() if isinstance(x, bytes) else str(x)


# What solve_bse_scgw hands solve_qp_energy_scgw unless scgw_kwargs says otherwise.
BSE_SCGW_DEFAULTS = {'eta': 5e-3, 'analysis': 'separate'}
SETTINGS_RTOL = 1e-8        # numbers (beta, omega_max, ...) closer than this are the same
MOL_COORD_TOL = 1e-6        # Bohr; nuclei closer than this to the saved ones are the same


def check_same_molecule(h5_file, mol):
    """Refuse `mol` unless it is the molecule saved in `h5_file`: the same
    nuclei (charges) at the same positions (to MOL_COORD_TOL Bohr) and the same
    number of AOs. The saved MOs, F and W0 belong to that molecule; the
    shape checks alone would pass any molecule with the same basis size."""
    saved = lib.chkfile.load_mol(h5_file)
    if (saved.natm != mol.natm or saved.nao_nr() != mol.nao_nr()
            or not np.array_equal(saved.atom_charges(), mol.atom_charges())):
        raise ValueError(f'{h5_file} is for another molecule or basis '
                         f'(natm {saved.natm}, nao {saved.nao_nr()}, charges '
                         f'{saved.atom_charges().tolist()}), not natm {mol.natm}, '
                         f'nao {mol.nao_nr()}, charges {mol.atom_charges().tolist()}')
    shift = np.abs(saved.atom_coords() - mol.atom_coords()).max()
    if shift > MOL_COORD_TOL:
        raise ValueError(f'{h5_file} is for another geometry: nuclei up to '
                         f'{shift:.2e} Bohr from the saved ones (tolerance {MOL_COORD_TOL:g})')


def _setting_differs(saved, wanted):
    try:
        a, b = float(saved), float(wanted)
    except ValueError:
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
    asked for by name.
    Returns {name: (saved, wanted)} of the settings that differ.
    """
    if verbose:
        print(f'Reusing {h5_file} (rerun=True redoes scGW)')
    saved = _load_scgw(h5_file, ('settings',)).get('settings')
    if saved is None:
        if verbose:
            print('  its scGW settings were not recorded (written before they were)')
        return {}
    saved = {k: _as_str(v) for k, v in saved.items()}
    eps = get_orbital_energies(mf, representation='spatial')
    beta, omega_max = ir_grid_parameters(eps, nocc, kwargs.get('beta'), kwargs.get('omega_max'))
    wanted = scgw_settings(method, beta, omega_max, kwargs)
    names = SCGW_RESULT_SETTINGS + SCGW_OTHER_SETTINGS
    if verbose:
        print('  saved scGW settings: ' + ', '.join(f'{k}={saved.get(k)}' for k in names))

    # tuple factors only: SlicedFactors hold a rank's rows, not the whole D
    handed_in = method.upper() == 'ISDF' and isinstance(kwargs.get('factors'), (tuple, list))
    # grid_accuracy says nothing beside handed-in factors (D is compared
    # instead), nor, unless asked for by name, when the run had them handed in
    skip_grid = handed_in or (saved.get('grid_accuracy') == repr('factors handed in')
                              and 'grid_accuracy' not in kwargs)
    differ = {k: (saved.get(k), wanted[k]) for k in names
              if not (skip_grid and k == 'grid_accuracy')
              and _setting_differs(saved.get(k), wanted[k])}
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


def _scgw_keys(h5_file):
    with h5py.File(h5_file, 'r') as f:
        return set(f['scgw'].keys())


def _load_scgw(h5_file, keys):
    """{key: value} of the 'scgw' group for the `keys` it holds, read one by
    one, so large entries nobody asked for (sigma_mo) stay on disk."""
    present = _scgw_keys(h5_file)
    return {k: lib.chkfile.load(h5_file, 'scgw/' + k) for k in keys if k in present}


def _plain(settings):
    """A loaded settings group with numpy scalars as Python values."""
    return {k: _as_str(v) if isinstance(v, bytes) else np.asarray(v).item()
            for k, v in settings.items()}


def scgw_sigma_pade(h5_file, settings=None, verbose=True):
    """(pade_Z, pade_A, source): the Pade fit of Sigma(z), z = mu + i w_n,
    from a scGW .h5, with `settings` overriding SIGMA_PADE_SETTINGS.

    The saved fit ('scgw/pade') when the settings it records are these
    (source 'saved'); else a refit of 'scgw/sigma_mo' with them ('refit');
    else, with no sigma_mo to refit, the saved fit as is, warned about
    ('saved'). Files from before the settings were recorded refit when they
    can. sigma_mo is only read from disk to refit.
    """
    settings = {**SIGMA_PADE_SETTINGS, **(settings or {})}
    keys = _scgw_keys(h5_file)
    d = _load_scgw(h5_file, ('mu', 'omega_points', 'pade_settings'))
    mu, omega_points = float(d['mu']), d['omega_points']
    saved = _plain(d['pade_settings']) if 'pade_settings' in d else None
    if 'pade' in keys and saved == settings:
        return (*unpack_pade(lib.chkfile.load(h5_file, 'scgw/pade'), omega_points, mu),
                'saved')
    why = ('no fit saved' if 'pade' not in keys else
           'the saved fit records no settings' if saved is None else
           f'the saved fit was made with {saved}')
    if 'sigma_mo' in keys:
        if verbose:
            print(f'Refitting Sigma with {settings}: {why}')
        sigma = lib.chkfile.load(h5_file, 'scgw/sigma_mo')
        return (*pade_fit_elementwise(mu + 1j * omega_points, sigma, **settings), 'refit')
    if 'pade' in keys:
        print(f'WARNING: using the saved Pade fit of Sigma as is, not one with '
              f'{settings}: {why}, and there is no sigma_mo to refit')
        return (*unpack_pade(lib.chkfile.load(h5_file, 'scgw/pade'), omega_points, mu),
                'saved')
    raise ValueError(f"no 'sigma_mo' or 'pade' in {h5_file}")


def hermitian_sigma(pade_Z, pade_A, w, eta=0.0):
    """Re[(Sigma + Sigma^T) / 2] at w + i eta, the Hermitian part of Sigma for
    real orbitals. eta = 0 is exact inside the gap (no poles there); away from
    it, give a small eta > 0 for the retarded limit."""
    s = pade_eval_elementwise(w + 1j * eta, pade_Z, pade_A)
    return np.real(0.5 * (s + s.T))


def hermitian_sigma_diag(pade_Z, pade_A, w, eta=0.0):
    """Re Sigma_pp(w_p + i eta) for every p at once, w an (nmo,) array: the
    diagonal of `hermitian_sigma` at a different energy per orbital, with the
    same arithmetic per element but O(nmo) work instead of O(nmo^3)."""
    Z = np.diagonal(pade_Z, axis1=1, axis2=2)
    A = np.diagonal(pade_A, axis1=1, axis2=2)
    z = np.asarray(w, dtype=float) + 1j * eta
    result = A[-1] * np.ones_like(z)
    for i in range(len(A) - 2, -1, -1):
        result = A[i] / (1.0 + (z - Z[i]) * result)
    return np.real(result)


def scgw_qp_hamiltonian(F, mu, pade_Z, pade_A, nocc, kind='diag', numerics=None,
                        verbose=True):
    """(e, U, info): a static H_qp from the converged scGW F and Sigma, in the
    basis F and Sigma are in (the saved mean-field MOs), as eigenpairs H U = U e.

    F is the converged h + 2J - K of the scGW density, so Sigma here is the
    correlation part only (G = [(i w + mu) - F - Sigma]^-1).

    kind:
      'diag'    e_p = F_pp + Re Sigma_pp(e_p + i eta) per orbital, U = 1: the
                diagonal QP equation, off-diagonal F and Sigma dropped (the
                usual "QP energies from scGW, then a regular BSE"). Damped
                fixed point from diag(F + Sigma(mu)); e is not re-sorted.
      'static'  H = F + Re Sigma(mu).
      'zrenorm' H = mu + S (F + Re Sigma(mu) - mu) S, S = (1 - Re Sigma'(mu))^-1/2:
                the poles of G linearised around mu. U are orthonormal
                eigenvectors (the Dyson amplitudes would be S U).
      'qsgw'    H_ij = F_ij + 1/2 Re[Sigma_ij(e_i) + Sigma_ij(e_j)] in the
                eigenbasis of H (mode A), iterated with mixing from 'static'.
                Sigma stays the scGW one: only its static projection is made
                self-consistent, unlike qsGW, which rebuilds Sigma each cycle.

    numerics: the `Numerics` whose `hqp` section is read (None for the
    defaults): eta, Sigma(e) is read at e + i eta; tol, max_cycle and mixing
    of the 'diag' / 'qsgw' iterations; deriv_step of Sigma'(mu).

    info: 'cycles' and 'converged' for 'diag' / 'qsgw', 'Z_range' for 'zrenorm'.

    'diag' and 'qsgw' read Sigma at every orbital energy, deep core and high
    virtual levels included, at only eta above the real axis. Where such an
    energy lies near a pole of Sigma (a satellite), Re Sigma is large and
    steep there, and the iteration can oscillate or stop unconverged; that is
    warned about and recorded as info['converged'] = False, not raised.
    'static' and 'zrenorm' only read Sigma at mu, inside the gap, and are
    not affected.
    """
    kind = kind.lower()
    if kind not in BSE_HQP_KINDS:
        raise ValueError(f"kind={kind!r}; choose one of {BSE_HQP_KINDS}")
    h = numerics_or_default(numerics).hqp
    eta, tol, max_cycle, mixing = h.eta, h.tol, h.max_cycle, h.mixing
    nmo = F.shape[0]
    sig = lambda w, e=0.0: hermitian_sigma(pade_Z, pade_A, w, e)
    info = {}
    if kind == 'diag':
        e = np.diag(F + sig(mu)).copy()
        for it in range(max_cycle):
            e_new = np.diag(F) + hermitian_sigma_diag(pade_Z, pade_A, e, eta)
            de = np.max(np.abs(e_new - e))
            e = (1 - mixing) * e + mixing * e_new
            if de < tol:
                break
        info.update(cycles=it + 1, converged=bool(de < tol))
        if np.any(np.argsort(e)[:nocc] >= nocc):
            print('WARNING [diag]: the QP energies reorder occupied and virtual orbitals')
        U = np.eye(nmo)
    elif kind == 'qsgw':
        e, U = np.linalg.eigh(F + sig(mu))
        for it in range(max_cycle):
            # Sig[i, j] = Sigma_ij(e_j) in the current eigenbasis
            Sig = np.empty((nmo, nmo))
            for j in range(nmo):
                Sig[:, j] = U.T @ sig(e[j], eta) @ U[:, j]
            # mode A, ½[Σ_ij(e_i) + Σ_ij(e_j)], back in the C0 basis F is in
            # (F needs no round trip: U (U^T F U) U^T = F for orthogonal U)
            H_new = F + U @ (0.5 * (Sig + Sig.T)) @ U.T
            H = (1 - mixing) * (U @ np.diag(e) @ U.T) + mixing * H_new
            e_new, U = np.linalg.eigh(0.5 * (H + H.T))
            de = np.max(np.abs(e_new - e))
            e = e_new
            if de < tol:
                break
        info.update(cycles=it + 1, converged=bool(de < tol))
    else:
        S_mu = sig(mu)
        if kind == 'static':
            H = F + S_mu
        else:
            dS = (sig(mu + h.deriv_step) - sig(mu - h.deriv_step)) / (2 * h.deriv_step)
            m, V = np.linalg.eigh(np.eye(nmo) - dS)       # Z^-1
            if m.min() <= 0:
                raise RuntimeError(f"1 - Sigma'(mu) has eigenvalue {m.min():.3e} <= 0")
            info['Z_range'] = (1 / m.max(), 1 / m.min())
            S = (V / np.sqrt(m)) @ V.T
            H = mu * np.eye(nmo) + S @ (F + S_mu - mu * np.eye(nmo)) @ S
        e, U = np.linalg.eigh(0.5 * (H + H.T))
    if 'converged' in info and not info['converged']:
        print(f'WARNING [{kind}]: H_qp not converged in {max_cycle} cycles (max |de| = {de:.1e})')
    if not e[nocc - 1] < mu < e[nocc]:
        print(f'WARNING [{kind}]: mu = {mu:.4f} not between e_HOMO = {e[nocc - 1]:.4f} '
              f'and e_LUMO = {e[nocc]:.4f}')
    if verbose:
        extra = (f", {info['cycles']} cycles" if 'cycles' in info else
                 f", Z in [{info['Z_range'][0]:.3f}, {info['Z_range'][1]:.3f}]" if 'Z_range' in info else '')
        print(f'[H_qp {kind}] e_HOMO = {e[nocc - 1] * 27.211386245988:.4f} eV, '
              f'e_LUMO = {e[nocc] * 27.211386245988:.4f} eV{extra}')
    return e, U, info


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
       (`_scgw_h5_ready`), else runs `solve_qp_energy_scgw` with save_sigma,
       save_W0 and save_pade (scgw_kwargs go to it, e.g. grid_accuracy, eta).
       A reused file's recorded settings are compared with these
       (`report_scgw_reuse`): differences are printed, never refused.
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
    `scgw_sigma_pade`).
    """
    # Lazy: the BSE stack is only needed here, and scgw stays light to import.
    from src.Base.numerics.constants import SEPARABLE_AUX_GAUGE
    from src.SingleReference.BSE.solve import isdf_bse_factors, solve_bse
    from src.SingleReference.LinearResponse.linear_response import static_screened_coulomb_aux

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
    if rerun or not _scgw_h5_ready(h5_file, method):
        solve_qp_energy_scgw(mf, mol, nocc, method=method, factors=factors, auxbasis=auxbasis,
                             save_file=save_file, save_sigma=True, save_W0=True, save_pade=True,
                             **scgw_kwargs)
    else:
        report_scgw_reuse(h5_file, mf, nocc, method,
                          dict(scgw_kwargs, auxbasis=auxbasis, factors=factors), verbose)

    data = _load_scgw(h5_file, ('method', 'mo_coeff', 'F_mo', 'mu', 'W0_aux', 'nocc',
                                'frozen_core', 'auxbasis', 'isdf_D', 'isdf_X_ao'))
    check_same_molecule(h5_file, mol)
    saved_method = _as_str(data['method']).upper()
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
        aux_saved = _as_str(data.get('auxbasis', auxbasis))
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

    info.update(e_qp=e_qp, U=U, mo_coeff=mf_x.mo_coeff, gap=float(gap), max_H_ov=max_H_ov,
                hqp_info=hqp_info, hqp=str(hqp).lower(), kernel=kernel, orbitals=orbitals,
                method=method, h5_file=h5_file, sigma_pade=sigma_pade)
    return omega, X, Y, info
