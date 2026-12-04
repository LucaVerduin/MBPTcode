"""The static quasiparticle Hamiltonian of BSE@scGW on a model self-energy.

Sigma(z) = sum_s V_s V_s^T / (z - w_s), poles well outside the gap, is fitted
with Pade on the Matsubara axis exactly as the scGW run fits its own Sigma,
so every claim here is checked against a self-energy whose answer is known:

  - `hermitian_sigma_diag` is the diagonal of `hermitian_sigma`, bit for bit;
  - 'diag' converges to its own fixed point e_p = F_pp + Re Sigma_pp(e_p);
  - 'zrenorm', the linearisation around mu, lands on the poles of G at the
    HOMO and LUMO.
"""
import numpy as np

from src.Base.utils.grids.analytic_continuation import pade_fit_elementwise
from src.SingleReference.GW.scgw import (HQP_ETA, HQP_TOL, hermitian_sigma,
                                         hermitian_sigma_diag, scgw_qp_hamiltonian)

NMO, NOCC = 8, 3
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

    w = np.linspace(0.01, 30, 120)
    Z, A = pade_fit_elementwise(mu + 1j * w, np.array([sigma(mu + 1j * x) for x in w]),
                                greedy=True, symmetric=True, max_order=24)
    return F, mu, sigma, Z, A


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
    full = np.array([hermitian_sigma(Z, A, e[p], HQP_ETA)[p, p] for p in range(NMO)])
    assert np.array_equal(hermitian_sigma_diag(Z, A, e, HQP_ETA), full)


def test_diag_reaches_its_fixed_point():
    F, mu, _, Z, A = _model()
    e, U, info = scgw_qp_hamiltonian(F, mu, Z, A, NOCC, kind='diag', verbose=False)
    assert info['converged'] and np.array_equal(U, np.eye(NMO))
    residual = e - np.diag(F) - hermitian_sigma_diag(Z, A, e, HQP_ETA)
    assert np.abs(residual).max() < HQP_TOL


def test_zrenorm_lands_on_the_poles_at_the_gap():
    F, mu, sigma, Z, A = _model()
    e = scgw_qp_hamiltonian(F, mu, Z, A, NOCC, kind='zrenorm', verbose=False)[0]
    for p in (NOCC - 1, NOCC):
        assert abs(e[p] - _pole_near(F, sigma, e[p])) < ZRENORM_TOL, p

