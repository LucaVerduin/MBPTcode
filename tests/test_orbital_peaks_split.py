"""analyze_orbital_peaks on accidentally near-degenerate orbitals.

Synthetic Lorentzians, no scGW run. Two orbitals of F within degen_tol of
each other form one group:

- accidental (ACC24 phthalic anhydride in aug-cc-pVTZ: a diffuse state and
  the pi* within 5e-6 Ha in F[D_scGW]): the group holds two quasiparticles,
  each of weight ~0.95, mixed over the two A_i. Both must be kept, one per
  orbital, with Z ~ 0.95 each. Before the split rule, the largest peak / 2 =
  0.49 < 0.7 dropped both, and the EA came from a higher level.
- a true degenerate level: one peak of weight 2 x 0.95 shared by both
  orbitals, unchanged (one energy, Z = weight / 2).
- a heavy shared peak that fails weight / degeneracy (3 orbitals, total
  weight 1.8, Z 0.6): still dropped, not handed to one orbital.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.SingleReference.GW.spectral_peaks import analyze_orbital_peaks

ETA = 5e-3
W_STEP = ETA / 10
W = np.arange(-0.5, 0.5, W_STEP)
MU = -0.2
QP_TOL = W_STEP          # peak positions are parabola-refined on the grid
Z_TOL = 0.03             # Lorentzian tails beyond the window and the boundaries


def lorentz(w0, z):
    return z * ETA / np.pi / ((W - w0) ** 2 + ETA ** 2)


def check_accidental_pair():
    """Two different quasiparticles in two near-degenerate orbitals."""
    eps = np.array([-0.4, -0.05, -0.05 + 5e-6, 0.1])
    qp_diffuse, qp_pistar = -0.01, -0.06
    # the two eigenvectors of F mix the two states 70/30 and 30/70
    a1, a2 = lorentz(qp_diffuse, 0.97), lorentz(qp_pistar, 0.93)
    A = np.stack([lorentz(-0.42, 0.95), 0.7 * a1 + 0.3 * a2, 0.3 * a1 + 0.7 * a2,
                  lorentz(0.12, 0.96)], axis=1)
    qpes, info = analyze_orbital_peaks(W, A, eps, MU, ETA, W_STEP)
    ok = (info['group'][1] == info['group'][2]
          and abs(qpes[1] - qp_diffuse) < QP_TOL and abs(qpes[2] - qp_pistar) < QP_TOL
          and abs(info['Z'][1] - 0.97) < Z_TOL and abs(info['Z'][2] - 0.93) < Z_TOL
          and info['split'][1] and info['split'][2] and not info['split'][0]
          and info['degeneracy'][1] == info['degeneracy'][2] == 1
          and abs(qpes[0] + 0.42) < QP_TOL and abs(qpes[3] - 0.12) < QP_TOL)
    lowest_virtual = np.nanmin(qpes[eps > MU])
    ok = ok and abs(lowest_virtual - qp_pistar) < QP_TOL
    print(f'accidental pair: qpes {np.round(qpes, 5).tolist()}, Z {np.round(info["Z"], 3).tolist()}, '
          f'split {info["split"].tolist()} -> {"PASSED" if ok else "FAILED"}')
    return ok


def check_true_degenerate_level():
    """One shared peak of two degenerate orbitals: unchanged by the split rule."""
    eps = np.array([-0.3, 0.05, 0.05])
    A = np.stack([lorentz(-0.31, 0.95), lorentz(0.04, 0.95), lorentz(0.04, 0.95)], axis=1)
    qpes, info = analyze_orbital_peaks(W, A, eps, MU, ETA, W_STEP)
    ok = (qpes[1] == qpes[2] and abs(qpes[1] - 0.04) < QP_TOL
          and info['degeneracy'][1] == 2 and not info['split'].any()
          and abs(info['Z'][1] - 0.95) < Z_TOL)
    print(f'true degenerate level: qpes {np.round(qpes, 5).tolist()}, Z {np.round(info["Z"], 3).tolist()} '
          f'-> {"PASSED" if ok else "FAILED"}')
    return ok


def check_heavy_peak_stays_dropped():
    """A 3-fold level with Z 0.6 (weight 1.8) is not given to one orbital."""
    eps = np.array([0.05, 0.05, 0.05])
    A = np.stack([lorentz(0.04, 0.6)] * 3, axis=1)
    qpes, info = analyze_orbital_peaks(W, A, eps, MU, ETA, W_STEP)
    ok = np.all(np.isnan(qpes)) and not info['split'].any()
    print(f'heavy shared peak: qpes {qpes.tolist()} -> {"PASSED" if ok else "FAILED"}')
    return ok


def run():
    return {'accidental pair': check_accidental_pair(),
            'true degenerate level': check_true_degenerate_level(),
            'heavy peak stays dropped': check_heavy_peak_stays_dropped()}


def test_orbital_peaks_split():
    results = run()
    assert all(results.values()), results


if __name__ == '__main__':
    results = run()
    print('ALL PASSED' if all(results.values()) else f'FAILURES DETECTED: {results}')
