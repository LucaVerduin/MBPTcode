"""sigma0_file in solve_qp_energy_scgw: the first Sigma build, Sigma[G0].

The cycle's first Sigma is the one-shot G0W0 self-energy of the mean-field
start; sigma0_file writes it, with F_mo = diag(eps) and mu, to a file of its
own. Checked on water/cc-pVDZ (RI, frozen core):

- with skip_scf the run returns G0 and G, the Dyson solutions of
  (F_bare, 0) and (F[gamma_G0], Sigma[G0]) at the same mu, so the written
  Sigma must equal G0^-1 - G^-1 - (F - F_bare), from the returned arrays
  alone;
- the written F_mo is the diagonal of the mean-field orbital energies and mu
  the returned (mid-gap) one;
- a full cycle with sigma0_file gives the same converged result as one
  without (to run-to-run rounding), and its save_file holds no 'g0w0'
  group (the file is separate).

    python tests/test_scgw_sigma0.py
"""
import os
import sys

import numpy as np
from pyscf import gto, lib, scf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py

import src.SingleReference.GW.scgw as scgw
from src.Base.pyscf.pyscf_interface import freeze_core
from tests.molecules import WATER

AUX = 'cc-pvdz-ri'
# |Sigma_written - Sigma_from_G|, relative to max |Sigma|: two inversions of
# well-conditioned (nmo x nmo) matrices per frequency, so rounding only.
SIGMA_TOL = 1e-9
# Two full cycles are compared to these, not bitwise: threaded BLAS sums in a
# different order from run to run. Measured between two runs without
# sigma0_file: E_GM 4e-14 Ha, mu 0, peaks 5e-7 Ha (the parabola refinement
# on a 1e-3 Ha step amplifies the rounding); with against without: the same.
E_TOL = 1e-10
QP_TOL = 1e-5


def _water():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.run()
    nocc = mol.nelectron // 2
    mf, mol = freeze_core(mf)
    return mf, mol, nocc - mf.frozen_core


def check_sigma0_is_the_first_build(mf, mol, nocc, tmpdir):
    f = os.path.join(tmpdir, 'sigma0.h5')
    G, F, G0, mu, *_ = scgw.solve_qp_energy_scgw(mf, mol, nocc, method='RI', auxbasis=AUX,
                                                 skip_scf=True, sigma0_file=f)
    d = lib.chkfile.load(f, 'g0w0')
    F_bare = np.diag(mf.mo_energy)
    sigma_from_G = (np.linalg.inv(G0) - np.linalg.inv(G)) - (F - F_bare)[None]
    err = np.max(np.abs(d['sigma_mo'] - sigma_from_G)) / np.max(np.abs(d['sigma_mo']))
    ok = (err < SIGMA_TOL and np.allclose(d['F_mo'], F_bare, rtol=0, atol=1e-14)
          and d['mu'] == mu and d['sigma_mo'].shape == G.shape)
    print(f'Sigma[G0] vs G0^-1 - G^-1 - dF: rel. err {err:.2e} (tol {SIGMA_TOL}); '
          f'F_mo, mu, shape: {"ok" if ok else "FAIL"}')
    return ok


def check_full_cycle_unchanged(mf, mol, nocc, tmpdir):
    plain = os.path.join(tmpdir, 'plain')
    with_s0 = os.path.join(tmpdir, 'with_s0')
    s0 = os.path.join(tmpdir, 'cycle_sigma0.h5')
    kw = dict(method='RI', auxbasis=AUX, eta=1e-2, analysis='separate')
    q1, _, _, e1, mu1 = scgw.solve_qp_energy_scgw(mf, mol, nocc, save_file=plain, **kw)
    q2, _, _, e2, mu2 = scgw.solve_qp_energy_scgw(mf, mol, nocc, save_file=with_s0,
                                                  sigma0_file=s0, **kw)
    with h5py.File(with_s0 + '.h5', 'r') as h:
        separate = 'g0w0' not in h and 'scgw' in h
    with h5py.File(s0, 'r') as h:
        written = 'g0w0' in h
    same = (abs(e1 - e2) < E_TOL and abs(mu1 - mu2) < E_TOL
            and np.array_equal(np.isnan(q1), np.isnan(q2))
            and np.nanmax(np.abs(q1 - q2)) < QP_TOL)
    print(f'full cycle: same result {same}, sigma0 written {written}, '
          f'save_file without g0w0 {separate}')
    return same and written and separate


def run():
    import tempfile
    mf, mol, nocc = _water()
    with tempfile.TemporaryDirectory() as tmpdir:
        oks = [check_sigma0_is_the_first_build(mf, mol, nocc, tmpdir),
               check_full_cycle_unchanged(mf, mol, nocc, tmpdir)]
    return all(oks)


def test_scgw_sigma0():
    assert run()


if __name__ == '__main__':
    ok = run()
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    sys.exit(0 if ok else 1)
