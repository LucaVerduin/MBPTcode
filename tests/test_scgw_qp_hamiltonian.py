"""The static quasiparticle Hamiltonian of BSE@scGW on a model self-energy.

Sigma(z) = sum_s V_s V_s^T / (z - w_s), poles well outside the gap, is fitted
with Pade on the Matsubara axis exactly as the scGW run fits its own Sigma,
so every claim here is checked against a self-energy whose answer is known:

  - `hermitian_sigma_diag` is the diagonal of `hermitian_sigma`, bit for bit;
  - 'diag' converges to its own fixed point e_p = F_pp + Re Sigma_pp(e_p),
    and 'qsgw' to its own to tol whatever the mixing;
  - the HOMO and LUMO reported are the levels, not positions nocc - 1, nocc;
  - 'zrenorm', the linearisation around mu, lands on the poles of G at the
    HOMO and LUMO;
  - `scgw_sigma_pade` takes a saved fit only when it records the settings
    asked for, refits sigma_mo otherwise, and falls back to the saved fit
    when there is nothing to refit.
"""
import numpy as np
import pytest
from pyscf import lib

from src.Base.utils.grids.analytic_continuation import pade_fit_elementwise
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.scgw import (SIGMA_PADE_SETTINGS, hermitian_sigma,
                                         hermitian_sigma_diag, pack_pade, scgw_qp_hamiltonian,
                                         scgw_sigma_pade)

NMO, NOCC = 8, 3
HQP = Numerics().hqp
ZRENORM_TOL = 1e-5      # Ha; measured 4e-6 at the LUMO


def _model():
    rng = np.random.default_rng(1)
    F = np.diag(np.sort(rng.uniform(-1.5, 1.5, NMO))) + 0.02 * rng.standard_normal((NMO, NMO))
    F = 0.5 * (F + F.T)
    e_F = np.linalg.eigvalsh(F)
    mu = 0.5 * (e_F[NOCC - 1] + e_F[NOCC])
    poles = mu + np.array([-3.5, -2.5, 2.5, 3.5])
    V = 0.15 * rng.standard_normal((len(poles), NMO))

    def sigma(z):
        return sum(np.outer(v, v) / (z - p) for v, p in zip(V, poles))

    Z, A = pade_fit_elementwise(mu + 1j * W_N, _on_axis(sigma, mu), **SIGMA_PADE_SETTINGS)
    return F, mu, sigma, Z, A


W_N = np.linspace(0.01, 30, 120)


def _on_axis(sigma, mu):
    return np.array([sigma(mu + 1j * x) for x in W_N])


def _pole_near(F, sigma, guess):
    """The pole of G = [w - F - Sigma(w)]^-1 next to `guess`, by damped iteration."""
    x = guess
    for _ in range(200):
        ev = np.linalg.eigvalsh(F + sigma(x).real)
        x = 0.5 * x + 0.5 * ev[np.argmin(np.abs(ev - x))]
    return x


def test_diagonal_evaluation_is_the_diagonal_of_the_full_one():
    _, _, _, Z, A = _model()
    e = np.random.default_rng(2).uniform(-1, 1, NMO)
    full = np.array([hermitian_sigma(Z, A, e[p], HQP.eta)[p, p] for p in range(NMO)])
    assert np.array_equal(hermitian_sigma_diag(Z, A, e, HQP.eta), full)


def test_diag_reaches_its_fixed_point():
    F, mu, _, Z, A = _model()
    e, U, info = scgw_qp_hamiltonian(F, mu, Z, A, NOCC, kind='diag', verbose=False)
    assert info['converged'] and np.array_equal(U, np.eye(NMO))
    residual = e - np.diag(F) - hermitian_sigma_diag(Z, A, e, HQP.eta)
    assert np.abs(residual).max() < HQP.tol


def _qsgw_update(F, Z, A, e, U):
    """The unmixed 'qsgw' map at (e, U): eigenvalues of F + mode-A Sigma."""
    Sig = np.array([[U[:, i] @ hermitian_sigma(Z, A, e[j], HQP.eta) @ U[:, j]
                     for j in range(NMO)] for i in range(NMO)])
    H = F + U @ (0.5 * (Sig + Sig.T)) @ U.T
    return np.linalg.eigvalsh(0.5 * (H + H.T))


@pytest.mark.parametrize('mixing', [0.5, 0.1])
def test_qsgw_reaches_its_fixed_point_to_tol_whatever_the_mixing(mixing):
    # tol bounds the move of the unmixed update, as for 'diag'; a test on the
    # mixed step would stop 1/mixing too early (and slow mixing needs cycles)
    F, mu, _, Z, A = _model()
    num = Numerics(hqp={'mixing': mixing, 'max_cycle': 400})
    e, U, info = scgw_qp_hamiltonian(F, mu, Z, A, NOCC, kind='qsgw', numerics=num,
                                     verbose=False)
    assert info['converged']
    assert np.abs(_qsgw_update(F, Z, A, e, U) - e).max() < num.hqp.tol


def test_homo_and_lumo_are_the_levels_not_the_positions(capsys):
    # 'diag' keeps the orbital order: with two occupied orbitals swapped the
    # HOMO is no longer at position nocc - 1
    F, mu, _, Z, A = _model()
    p = np.arange(NMO)
    p[[NOCC - 2, NOCC - 1]] = p[[NOCC - 1, NOCC - 2]]
    perm = lambda X: X[..., p, :][..., :, p]
    e = scgw_qp_hamiltonian(perm(F), mu, perm(Z), perm(A), NOCC, kind='diag')[0]
    assert e[NOCC - 1] < e[:NOCC].max()
    out = capsys.readouterr().out
    assert f'e_HOMO = {e[:NOCC].max() * 27.211386245988:.4f} eV' in out
    assert 'WARNING' not in out


def test_the_iteration_reads_its_settings_from_numerics():
    F, mu, _, Z, A = _model()
    one = Numerics(hqp={'max_cycle': 1})
    info = scgw_qp_hamiltonian(F, mu, Z, A, NOCC, kind='qsgw', numerics=one, verbose=False)[2]
    assert info == {'cycles': 1, 'converged': False}


@pytest.mark.parametrize('bad', [{'max_cycle': 0}, {'mixing': 0.0}, {'tol': -1.0},
                                 {'eta': -1e-3}, {'deriv_step': 0.0}])
def test_bad_hqp_settings_are_refused(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        Numerics(hqp=bad)


def test_zrenorm_lands_on_the_poles_at_the_gap():
    F, mu, sigma, Z, A = _model()
    e = scgw_qp_hamiltonian(F, mu, Z, A, NOCC, kind='zrenorm', verbose=False)[0]
    for p in (NOCC - 1, NOCC):
        assert abs(e[p] - _pole_near(F, sigma, e[p])) < ZRENORM_TOL, p



def _h5(path, pade=True, settings=SIGMA_PADE_SETTINGS, sigma_mo=True):
    """A scGW-like .h5 with the model's Sigma, its fit and the fit's settings."""
    _, mu, sigma, Z, A = _model()
    data = {'mu': mu, 'omega_points': W_N}
    if sigma_mo:
        data['sigma_mo'] = _on_axis(sigma, mu)
    if pade:
        data['pade'] = pack_pade(Z, A, W_N)
    if pade and settings is not None:
        data['pade_settings'] = settings
    lib.chkfile.save(str(path), 'scgw', data)
    return str(path), Z, A


def test_a_fit_with_the_wanted_settings_is_taken_as_saved(tmp_path):
    path, Z, A = _h5(tmp_path / 'a.h5')
    Zs, As, source = scgw_sigma_pade(path, verbose=False)
    assert source == 'saved'
    # the saved fit is the refit, bit for bit
    assert np.array_equal(Zs, Z) and np.array_equal(As, A)


@pytest.mark.parametrize('case', ['other settings', 'no settings', 'no fit'])
def test_sigma_is_refitted_when_the_saved_fit_will_not_do(tmp_path, case):
    path, Z, A = _h5(tmp_path / 'b.h5', pade=case != 'no fit',
                     settings=None if case == 'no settings' else SIGMA_PADE_SETTINGS)
    settings = {'max_order': 10} if case == 'other settings' else None
    Zs, As, source = scgw_sigma_pade(path, settings=settings, verbose=False)
    assert source == 'refit'
    if case == 'other settings':
        assert len(As) <= 10
    else:
        assert np.array_equal(Zs, Z) and np.array_equal(As, A)


def test_without_sigma_the_saved_fit_is_used_as_is(tmp_path, capsys):
    path, Z, A = _h5(tmp_path / 'c.h5', sigma_mo=False)
    Zs, As, source = scgw_sigma_pade(path, settings={'max_order': 10}, verbose=False)
    assert source == 'saved' and np.array_equal(As, A)
    assert 'WARNING' in capsys.readouterr().out
