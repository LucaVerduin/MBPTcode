"""The Davidson BSE drivers on inputs built elsewhere: a static W, its factor,
and a one-body term.

A BSE on top of a quasiparticle Hamiltonian that is not a GW route of this
package (scGW, `solve_bse_scgw`) hands the drivers its own diagonal, its own
W in the gauge of its own three-index factor, and the off-diagonal blocks of
its Hamiltonian. Each such route must give the roots `solve_casida_davidson`
gives on the same inputs, the one-body term must be the same problem as
rotating the orbitals within the occupied and the virtual block, and every
input that does not fit is refused rather than silently paired with the
wrong gauge or spectrum.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.environment_seam import attach_environment
from src.Base.numerics.constants import SEPARABLE_AUX_GAUGE
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import (get_density_fitting_coefficients,
                                            get_orbital_energies)
from src.SingleReference.BSE.solve import (isdf_bse_factors, solve_bse,
                                           solve_bse_df, solve_bse_isdf)
from src.SingleReference.GW.space_time import separable_factors
from src.SingleReference.LinearResponse.davidson import solve_casida_davidson
from src.SingleReference.LinearResponse.linear_response import \
    LinearResponseSolver
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.pins import assert_same

NROOTS = 3
NUM = Numerics(bse={'nroots': NROOTS})


def _one_body(nocc, nvir, scale=0.01, seed=7):
    """Symmetric zero-diagonal oo / vv blocks of a few mHa, as a quasiparticle
    Hamiltonian's off-diagonal part would be."""
    rng = np.random.default_rng(seed)
    blocks = []
    for n in (nocc, nvir):
        h = scale * rng.standard_normal((n, n))
        h = 0.5 * (h + h.T)
        np.fill_diagonal(h, 0.0)
        blocks.append((np.arange(n), h))
    return tuple(blocks)


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.kernel()
    nocc = mol.nelectron // 2
    eps = get_orbital_energies(mf, representation='spatial')
    nmo = len(eps)
    # an explicit diagonal that is not the mean field's, as a QP one is not
    qp = eps + 0.02 * np.sign(np.arange(nmo) - nocc + 0.5)
    coeff = get_density_fitting_coefficients(mol, mf, representation='spatial')
    W_df = LinearResponseSolver(qp, coeff_df=coeff,
                                spin_mode='restricted').static_screening_aux(nocc)
    factors = separable_factors(mf, mol, counts=g1(mol))
    W_sep = isdf_bse_factors(mf, mol, nocc, factors=factors)[2]
    # the same orbitals and energies on a mean field without density fitting
    plain = scf.RHF(mol)
    plain.mo_coeff, plain.mo_energy, plain.mo_occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    return SimpleNamespace(mol=mol, mf=mf, plain=plain, nocc=nocc, nmo=nmo, qp=qp,
                           coeff=coeff, W_df=W_df, factors=factors, W_sep=W_sep,
                           one_body=_one_body(nocc, nmo - nocc))


def _reference(w, W, one_body=None, coeff=None, factors=None, qp=None):
    qp = w.qp if qp is None else qp
    lr = LinearResponseSolver(qp, coeff_df=coeff, spin_mode='restricted')
    return solve_casida_davidson(lr, w.nocc, numerics=NUM, polarizability='BSE',
                                 W_aux=W, isdf_factors=factors, one_body=one_body)[0]


# --- the new routes give the roots of the lower-level solver ---------------

def test_df_with_a_handed_factor_and_w(water):
    w = water
    got = solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp,
                       coeff_df=w.coeff, W_aux=w.W_df, progress=False)[0]
    assert_same(got, _reference(w, w.W_df, coeff=w.coeff), quantity='root',
                label='DF, coeff_df + W_aux')


def test_df_with_pyscfs_own_factor_handed_in_is_the_built_route(water):
    w = water
    built = solve_bse_df(w.mf, w.mol, w.nocc, numerics=NUM, qp=w.qp, progress=False)[0]
    handed = solve_bse_df(w.mf, w.mol, w.nocc, numerics=NUM, qp=w.qp,
                          coeff_df=w.coeff, progress=False)[0]
    assert_same(handed, built, quantity='root', label='DF, coeff_df only')


def test_df_one_body(water):
    w = water
    got = solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp, coeff_df=w.coeff,
                       W_aux=w.W_df, one_body=w.one_body, progress=False)[0]
    want = _reference(w, w.W_df, one_body=w.one_body, coeff=w.coeff)
    assert_same(got, want, quantity='root', label='DF, one_body')
    # and the term is not a no-op
    assert np.max(np.abs(want - _reference(w, w.W_df, coeff=w.coeff))) > 1e-4


def test_isdf_one_body(water):
    w = water
    got = solve_bse_isdf(w.mf, w.mol, w.nocc, numerics=NUM, qp=w.qp, factors=w.factors,
                         W_aux=w.W_sep, W_aux_gauge=SEPARABLE_AUX_GAUGE,
                         one_body=w.one_body, progress=False)[0]
    want = _reference(w, w.W_sep, one_body=w.one_body, factors=w.factors)
    assert_same(got, want, quantity='root', label='ISDF, one_body')


def test_one_body_is_a_rotation_within_the_occupied_and_virtual_blocks(water):
    """A_ia,jb + d_ij H_ab - d_ab H_ij on the diagonal qp is A in the orbitals
    that diagonalise qp + H within each block: B and the kernel are covariant
    under such a rotation, so the roots agree."""
    w = water
    (_, h_oo), (_, h_vv) = w.one_body
    o, v = slice(0, w.nocc), slice(w.nocc, w.nmo)
    e_o, U_o = np.linalg.eigh(np.diag(w.qp[o]) + h_oo)
    e_v, U_v = np.linalg.eigh(np.diag(w.qp[v]) + h_vv)
    U = np.zeros((w.nmo, w.nmo))
    U[o, o], U[v, v] = U_o, U_v
    coeff_rot = np.matmul(U.T, np.matmul(w.coeff, U))
    rotated = _reference(w, w.W_df, coeff=coeff_rot, qp=np.concatenate([e_o, e_v]))
    coupled = _reference(w, w.W_df, one_body=w.one_body, coeff=w.coeff)
    assert_same(coupled, rotated, quantity='root', label='one_body vs block rotation')


# --- the dispatcher forwards them, and only to the routes that take them ---

def test_solve_bse_forwards_to_both_routes(water):
    w = water
    df = solve_bse(w.plain, w.mol, w.nocc, numerics=NUM, integrals='df', qp=w.qp,
                   coeff_df=w.coeff, W_aux=w.W_df, one_body=w.one_body, progress=False)
    assert_same(df[0], _reference(w, w.W_df, one_body=w.one_body, coeff=w.coeff),
                quantity='root', label='solve_bse df')
    isdf = solve_bse(w.mf, w.mol, w.nocc, numerics=NUM, integrals='isdf', qp=w.qp,
                     factors=w.factors, W_aux=w.W_sep, W_aux_gauge=SEPARABLE_AUX_GAUGE,
                     one_body=w.one_body, progress=False)
    assert_same(isdf[0], _reference(w, w.W_sep, one_body=w.one_body, factors=w.factors),
                quantity='root', label='solve_bse isdf')


@pytest.mark.parametrize('integrals, solver, kwargs', [
    ('isdf', 'davidson', {'coeff_df': 'x'}),       # a DF factor on the ISDF route
    ('df', 'davidson', {'W_aux_gauge': 'x'}),      # the ISDF gauge on the DF route
    ('df', 'dense', {'W_aux': 'x'}),               # the dense route builds its own W
    ('df', 'dense', {'one_body': 'x'}),
    ('df', 'dense', {'coeff_df': 'x'}),
])
def test_solve_bse_refuses_keywords_of_other_routes(water, integrals, solver, kwargs):
    with pytest.raises(TypeError, match='unexpected keyword'):
        solve_bse(water.mf, water.mol, water.nocc, numerics=NUM, integrals=integrals,
                  solver=solver, qp=water.qp, **kwargs)


# --- what does not fit is refused --------------------------------------------

def test_w_without_its_factor_is_refused(water):
    w = water
    with pytest.raises(ValueError, match='W_aux without coeff_df'):
        solve_bse_df(w.mf, w.mol, w.nocc, numerics=NUM, qp=w.qp, W_aux=w.W_df,
                     progress=False)


def test_w_of_the_wrong_size_is_refused(water):
    w = water
    with pytest.raises(ValueError, match='naux'):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp, coeff_df=w.coeff,
                     W_aux=w.W_df[:-1, :-1], progress=False)


def test_w_beside_its_own_screening_is_refused(water):
    w = water
    with pytest.raises(ValueError, match='builds its own W'):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp, coeff_df=w.coeff,
                     W_aux=w.W_df, screen_at='qp', progress=False)


@pytest.mark.parametrize('kw', [{'qp': 'G0W0'}, {'self_consistency': 'evGW'}])
def test_factor_beside_a_gw_route_is_refused(water, kw):
    w = water
    args = {'qp': w.qp, **kw}
    with pytest.raises(ValueError, match='Casida GW route'):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, coeff_df=w.coeff,
                     progress=False, **args)


def test_factor_of_the_wrong_shape_is_refused(water):
    w = water
    with pytest.raises(ValueError, match='coeff_df has shape'):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp,
                     coeff_df=w.coeff[:, :-1, :-1], progress=False)


def test_factor_beside_an_environment_is_refused(water):
    w = water
    mf = attach_environment(w.plain.copy(), SimpleNamespace(screens=True))
    with pytest.raises(ValueError, match='environment'):
        solve_bse_df(mf, w.mol, w.nocc, numerics=NUM, qp=w.qp, coeff_df=w.coeff,
                     progress=False)


def test_no_factor_and_no_with_df_is_refused(water):
    w = water
    with pytest.raises(ValueError, match='coeff_df'):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp, progress=False)


@pytest.mark.parametrize('route', ['df', 'isdf'])
def test_one_body_beside_a_computed_diagonal_is_refused(water, route):
    w = water
    with pytest.raises(ValueError, match='one_body beside'):
        if route == 'df':
            solve_bse_df(w.mf, w.mol, w.nocc, numerics=NUM, qp='G0W0',
                         one_body=w.one_body, progress=False)
        else:
            solve_bse_isdf(w.mf, w.mol, w.nocc, numerics=NUM, qp='G0W0',
                           factors=w.factors, one_body=w.one_body, progress=False)


def _broken(w, which):
    (o, h_oo), (v, h_vv) = w.one_body
    h_vv = h_vv.copy()
    if which == 'diagonal':
        h_vv[0, 0] = 0.01
        return ((o, h_oo), (v, h_vv)), 'nonzero diagonal'
    if which == 'asymmetric':
        h_vv[0, 1] += 0.01
        return ((o, h_oo), (v, h_vv)), 'not symmetric'
    return ((o, h_oo), (v, h_vv[:-1, :-1])), 'shape'


@pytest.mark.parametrize('which', ['diagonal', 'asymmetric', 'shape'])
def test_a_one_body_term_that_does_not_fit_is_refused(water, which):
    w = water
    one_body, match = _broken(w, which)
    with pytest.raises(ValueError, match=match):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp, coeff_df=w.coeff,
                     W_aux=w.W_df, one_body=one_body, progress=False)


def test_one_body_with_the_df_pre_solve_probe_is_refused(water):
    w = water
    with pytest.raises(NotImplementedError, match='probe with one_body'):
        solve_bse_df(w.plain, w.mol, w.nocc, numerics=NUM, qp=w.qp, coeff_df=w.coeff,
                     W_aux=w.W_df, one_body=w.one_body, probe=True, progress=False)
