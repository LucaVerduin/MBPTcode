"""BSE@scGW end to end: scGW runs, its static quasiparticle Hamiltonian feeds
the package's BSE drivers, and the two factorizations agree.

`solve_bse_scgw` runs scGW (ISDF and RI, water/cc-pVDZ), folds the converged
F and Pade-continued Sigma into a static H_qp and solves the BSE through
`solve_bse`. Claims checked here, none of them a stored number:

  - ISDF and RI give the same QP gap and roots (the fit is not the physics);
  - the 'diag' and 'qsgw' H_qp put the HOMO and LUMO close to the peaks of
    the scGW spectral function, 'qsgw' (which keeps the off-diagonal Sigma)
    at least as close as 'diag' (which drops it): the peaks are poles of the
    full G, so a static projection is near them, not on them;
  - 'one-body' differs from 'rotate' only by the occupied-virtual mixing it
    drops, and 'diag' has no off-diagonal part, so the two coincide there;
  - kernel='rpa' beside 'one-body', whose W is built here rather than in the
    driver, agrees between ISDF and RI;
  - every root carries a pure point-group label (water: C2v, the lowest
    root 1B1), the same on both factorizations and in the rotated orbitals
    of 'qsgw' as in the HF orbitals of 'diag';
  - a second call reuses the .h5 instead of rerunning scGW, with the same
    roots and its saved Pade fit; a file of the other method is refused,
    not run over, as is one of another basis (even of the same size) or
    geometry, or a bad option; a file lacking what the BSE needs is warned
    about before scGW reruns over it;
  - on reuse, a setting that changes the BSE (beta, the ISDF factors) is
    warned about, one that does not (eta) only noted, and a file from before
    settings were recorded is reused without either.

Slow tier: two scGW cycles take about a minute on a workstation.
"""
import shutil

import h5py
import numpy as np
import pytest
from pyscf import gto, scf

import src.SingleReference.BSE.scgw as bse_scgw
from src.Base.numerics.constants import PURITY_FLOOR
from src.Base.numerics.numerics import Numerics
from src.SingleReference.BSE.scgw import solve_bse_scgw
from src.SingleReference.GW.scgw import solve_qp_energy_scgw
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.pins import assert_same

EV = 27.211386245988
AUX = 'cc-pvdz-ri'
NUM = Numerics(bse={'nroots': 3})
ISDF_RI_TOL = 2e-3 / EV        # Ha; measured 0.2 meV on the roots and the gap
# Ha; H_qp eigenvalue vs spectral peak. Measured (independent of the real-axis
# eta): diag HOMO 8.3, LUMO 13.2 meV; qsgw HOMO 6.2, LUMO 0.8 meV.
PEAK_TOL = 20e-3 / EV
OV_TOL = 0.05 / EV             # Ha; what the dropped occupied-virtual block may move


@pytest.fixture(scope='module')
def water(tmp_path_factory):
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run()
    nocc = mol.nelectron // 2
    d = tmp_path_factory.mktemp('bse_scgw')
    files = {'ISDF': str(d / 'water_ISDF'), 'RI': str(d / 'water_RI')}
    factors = separable_factors(mf, mol, auxbasis=AUX, counts=g1(mol))
    first = {}
    for method in ('ISDF', 'RI'):           # runs scGW once per method
        first[method] = solve_bse_scgw(mf, mol, nocc, files[method], method=method,
                                       auxbasis=AUX, factors=factors if method == 'ISDF' else None,
                                       hqp='diag', numerics=NUM, verbose=False)
    return dict(mol=mol, mf=mf, nocc=nocc, files=files, first=first)


def _bse(w, method, **kw):
    return solve_bse_scgw(w['mf'], w['mol'], w['nocc'], w['files'][method], method=method,
                          auxbasis=AUX, numerics=NUM, verbose=False, **kw)


@pytest.mark.parametrize('hqp', ['diag', 'qsgw'])
def test_isdf_and_ri_agree(water, hqp):
    isdf = _bse(water, 'ISDF', hqp=hqp)
    ri = _bse(water, 'RI', hqp=hqp)
    assert abs(isdf[3]['gap'] - ri[3]['gap']) < ISDF_RI_TOL
    assert np.max(np.abs(isdf[0] - ri[0])) < ISDF_RI_TOL


@pytest.fixture(scope='module')
def peak_errors(water):
    """|H_qp eigenvalue - spectral peak| at the HOMO and LUMO, per H_qp kind."""
    w = water
    nocc = w['nocc']
    peaks = solve_qp_energy_scgw(w['mf'], w['mol'], nocc, ref_file=w['files']['ISDF'] + '.h5',
                                 method='ISDF', eta=5e-3, analysis='separate')[0]
    errors = {}
    for hqp in ('diag', 'qsgw'):
        e_qp = _bse(w, 'ISDF', hqp=hqp)[3]['e_qp']
        # 'separate' gives one peak per orbital of F, in eps_F order; HOMO and
        # LUMO are the same orbitals in both orderings here (no crossing at the gap)
        errors[hqp] = np.abs(e_qp[[nocc - 1, nocc]] - peaks[[nocc - 1, nocc]])
    return errors


@pytest.mark.parametrize('hqp', ['diag', 'qsgw'])
def test_hqp_puts_homo_and_lumo_near_the_spectral_peaks(peak_errors, hqp):
    assert np.all(peak_errors[hqp] < PEAK_TOL), (hqp, peak_errors[hqp] * EV)


def test_qsgw_is_at_least_as_close_to_the_peaks_as_diag(peak_errors):
    assert peak_errors['qsgw'].max() <= peak_errors['diag'].max(), \
        {k: v * EV for k, v in peak_errors.items()}


def test_one_body_differs_from_rotate_only_by_the_dropped_ov_block(water):
    rot = _bse(water, 'ISDF', hqp='qsgw', orbitals='rotate')
    ob = _bse(water, 'ISDF', hqp='qsgw', orbitals='one-body')
    assert ob[3]['max_H_ov'] is not None and ob[3]['max_H_ov'] > 0
    assert np.max(np.abs(rot[0] - ob[0])) < OV_TOL


def test_rpa_one_body_builds_the_same_w_on_both_factorizations(water):
    # kernel='rpa' beside 'one-body' is the one route whose W solve_bse_scgw
    # builds itself (in the eigenbasis of the occupied and virtual blocks) and
    # hands in, rather than the driver's screen_at='qp': ISDF and RI must still
    # agree, and it must differ from 'rotate' only by the dropped ov block.
    # Measured: ISDF - RI 0.25 meV; one-body - rotate 7, 12, -11 meV.
    ob = {m: _bse(water, m, hqp='qsgw', kernel='rpa', orbitals='one-body')
          for m in ('ISDF', 'RI')}
    assert np.max(np.abs(ob['ISDF'][0] - ob['RI'][0])) < ISDF_RI_TOL
    assert abs(ob['ISDF'][3]['gap'] - ob['RI'][3]['gap']) < ISDF_RI_TOL
    rot = _bse(water, 'RI', hqp='qsgw', kernel='rpa', orbitals='rotate')
    assert np.max(np.abs(rot[0] - ob['RI'][0])) < OV_TOL
    # and it is an RPA W, not the scGW one handed through
    scgw_w = _bse(water, 'RI', hqp='qsgw', kernel='scgw', orbitals='one-body')
    assert np.max(np.abs(scgw_w[0] - ob['RI'][0])) > 1e-3


def test_diag_one_body_is_diag_rotate(water):
    rot = _bse(water, 'RI', hqp='diag', orbitals='rotate')
    ob = _bse(water, 'RI', hqp='diag', orbitals='one-body')
    assert_same(ob[0], rot[0], quantity='root', label="diag: one-body is rotate")


@pytest.mark.parametrize('method', ['ISDF', 'RI'])
def test_a_second_call_reuses_the_file(water, method, monkeypatch):
    def no_rerun(*a, **k):
        raise AssertionError('scGW reran although the .h5 holds what the BSE needs')
    monkeypatch.setattr(bse_scgw, 'solve_qp_energy_scgw', no_rerun)
    again = _bse(water, method, hqp='diag')
    assert_same(again[0], water['first'][method][0], quantity='root',
                label=f'{method} reused')
    assert again[3]['sigma_pade'] == 'saved'


def _reuse_output(w, capsys, method='ISDF', file=None, **kw):
    capsys.readouterr()
    solve_bse_scgw(w['mf'], w['mol'], w['nocc'], file or w['files'][method], method=method,
                   auxbasis=AUX, numerics=NUM, verbose=True, **kw)
    return capsys.readouterr().out


def test_reuse_with_the_same_settings_is_quiet(water, capsys):
    out = _reuse_output(water, capsys)
    assert 'saved scGW settings' in out
    assert 'WARNING' not in out and 'note:' not in out


def test_reuse_notes_a_real_axis_setting(water, capsys):
    out = _reuse_output(water, capsys, eta=1e-2)
    assert 'note: eta' in out and 'WARNING' not in out


def test_reuse_warns_about_a_setting_the_bse_reads(water, capsys):
    out = _reuse_output(water, capsys, method='RI', beta=50.0)
    assert 'WARNING' in out and 'beta' in out


def test_reuse_warns_about_other_factors(water, capsys):
    X_mo, D, X_ao, coords = separable_factors(water['mf'], water['mol'], auxbasis=AUX,
                                              counts=g1(water['mol']))
    assert 'WARNING' not in _reuse_output(water, capsys, factors=(X_mo, D, X_ao, coords))
    out = _reuse_output(water, capsys, factors=(X_mo, 2 * D, X_ao, coords))
    assert 'WARNING' in out and 'factors' in out


def test_a_file_without_settings_is_reused(water, capsys, tmp_path):
    old = str(tmp_path / 'old_RI')
    shutil.copy(water['files']['RI'] + '.h5', old + '.h5')
    with h5py.File(old + '.h5', 'a') as f:
        del f['scgw/settings'], f['scgw/pade_settings']
    out = _reuse_output(water, capsys, method='RI', file=old)
    assert 'not recorded' in out and 'WARNING' not in out
    assert 'Refitting Sigma' in out         # the fit records no settings either


def test_a_setting_the_file_does_not_record_is_listed_not_compared(water, capsys, tmp_path):
    # a file from before a setting was added to SCGW_*_SETTINGS: no crash on
    # float(None), and no warning about a value the file never had
    older = str(tmp_path / 'older_RI')
    shutil.copy(water['files']['RI'] + '.h5', older + '.h5')
    with h5py.File(older + '.h5', 'a') as f:
        del f['scgw/settings/beta'], f['scgw/settings/A_range']
    out = _reuse_output(water, capsys, method='RI', file=older)
    assert 'not recorded in the file, so not compared: beta, A_range' in out
    assert 'WARNING' not in out


def test_the_auxbasis_is_compared_without_case(water, capsys):
    capsys.readouterr()
    w = water
    solve_bse_scgw(w['mf'], w['mol'], w['nocc'], w['files']['RI'], method='RI',
                   auxbasis=AUX.upper(), numerics=NUM, verbose=True)
    assert 'WARNING' not in capsys.readouterr().out
    assert not bse_scgw._setting_differs(repr('cc-pVDZ-RI'), repr('cc-pvdz-ri'), 'auxbasis')
    assert bse_scgw._setting_differs(repr('cc-pvdz-ri'), repr('cc-pvtz-ri'), 'auxbasis')
    assert bse_scgw._setting_differs(None, repr(1.0))      # not given: differs, no raise


def test_kernel_and_info(water):
    scgw_w = _bse(water, 'ISDF', hqp='diag', kernel='scgw')
    rpa_w = _bse(water, 'ISDF', hqp='diag', kernel='rpa')
    # same diagonal and orbitals: only W differs, and it matters
    assert_same(scgw_w[3]['eps'], rpa_w[3]['eps'], quantity='energy', label='same diagonal')
    assert np.max(np.abs(scgw_w[0] - rpa_w[0])) > 1e-3
    info = scgw_w[3]
    for key in ('e_qp', 'U', 'mo_coeff', 'gap', 'W_aux', 'oscillator_strength',
                'exciton_descriptors', 'davidson_flags', 'hqp_info', 'h5_file'):
        assert key in info, key
    assert len(info['oscillator_strength']) == NUM.bse.nroots


@pytest.mark.parametrize('hqp', ['diag', 'qsgw'])
def test_roots_carry_point_group_labels(water, hqp):
    """Each root is labelled in C2v, purely (the amplitude sits in one
    irrep), the lowest one B1 (1b1 -> 4a1), and both factorizations give the
    same labels -- in the HF orbitals of 'diag' and the H_qp-rotated ones of
    'qsgw' alike."""
    labels = {}
    for method in ('ISDF', 'RI'):
        info = _bse(water, method, hqp=hqp)[3]
        assert info['symmetry'] == 'C2v'
        assert len(info['irreps']) == NUM.bse.nroots
        assert min(r['purity'] for r in info['irreps']) > PURITY_FLOOR
        labels[method] = [r['irrep'] for r in info['irreps']]
    assert labels['ISDF'] == labels['RI']
    assert labels['RI'][0] == 'B1'


@pytest.mark.parametrize('saved, asked', [('ISDF', 'RI'), ('RI', 'ISDF')])
def test_a_file_of_the_other_method_is_refused_not_overwritten(water, saved, asked,
                                                                 monkeypatch, capsys):
    # an RI file lacks the ISDF factors, so asking it for ISDF used to rerun
    # scGW over it; either way round it is now refused before anything runs
    def no_rerun(*a, **k):
        raise AssertionError('scGW reran over a file of the other method')
    monkeypatch.setattr(bse_scgw, 'solve_qp_energy_scgw', no_rerun)
    w = water
    with pytest.raises(ValueError, match=f'{saved} run, not {asked}; refusing to overwrite'):
        solve_bse_scgw(w['mf'], w['mol'], w['nocc'], w['files'][saved], method=asked,
                       auxbasis=AUX, numerics=NUM, verbose=False)
    assert 'WARNING' in capsys.readouterr().out


def test_a_file_lacking_what_the_bse_needs_is_warned_about_before_rerunning(
        water, monkeypatch, capsys, tmp_path):
    class Reran(Exception):
        pass

    def rerun(*a, **k):
        raise Reran
    monkeypatch.setattr(bse_scgw, 'solve_qp_energy_scgw', rerun)
    partial = str(tmp_path / 'no_W0_RI')
    shutil.copy(water['files']['RI'] + '.h5', partial + '.h5')
    with h5py.File(partial + '.h5', 'a') as f:
        del f['scgw/W0_aux']
    w = water
    with pytest.raises(Reran):
        solve_bse_scgw(w['mf'], w['mol'], w['nocc'], partial, method='RI',
                       auxbasis=AUX, numerics=NUM, verbose=False)
    out = capsys.readouterr().out
    assert 'WARNING' in out and 'W0_aux' in out


def test_a_file_of_another_geometry_is_refused(water):
    w = water
    moved = w['mol'].copy()
    moved.set_geom_(w['mol'].atom_coords() + 1e-3, unit='Bohr')
    with pytest.raises(ValueError, match='another geometry'):
        solve_bse_scgw(w['mf'], moved, w['nocc'], w['files']['RI'], method='RI',
                       auxbasis=AUX, numerics=NUM, verbose=False)


def test_a_file_of_another_basis_of_the_same_size_is_refused(water):
    # water has 24 AOs in cc-pVDZ and in def2-SVP: the shapes alone agree
    w = water
    other = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    assert other.nao_nr() == w['mol'].nao_nr()
    with pytest.raises(ValueError, match='another basis'):
        solve_bse_scgw(w['mf'], other, w['nocc'], w['files']['RI'], method='RI',
                       auxbasis=AUX, numerics=NUM, verbose=False)


def test_another_spelling_of_the_basis_is_the_same_basis(water):
    w = water
    respelled = gto.M(atom=WATER, basis='ccpVDZ', verbose=0)
    bse_scgw.check_same_molecule(w['files']['RI'] + '.h5', respelled)


@pytest.mark.parametrize('kw, match', [
    ({'method': 'RI', 'auxbasis': None}, 'needs auxbasis'),
    ({'hqp': 'nonsense'}, 'hqp='),
    ({'kernel': 'nonsense'}, 'kernel='),
    ({'orbitals': 'nonsense'}, 'orbitals='),
    ({'method': 'nonsense'}, 'method='),
])
def test_bad_options_are_refused(water, kw, match):
    w = water
    args = dict(method='ISDF', auxbasis=AUX, **{k: v for k, v in kw.items()
                                                 if k not in ('method', 'auxbasis')})
    args.update({k: v for k, v in kw.items() if k in ('method', 'auxbasis')})
    with pytest.raises(ValueError, match=match):
        solve_bse_scgw(w['mf'], w['mol'], w['nocc'], w['files']['ISDF'], numerics=NUM,
                       verbose=False, **args)
