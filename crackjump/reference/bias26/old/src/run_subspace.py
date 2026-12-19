"""Fixed calibration coefficients for the upstream motion initializer."""

from run_confidence import base, curve, cv2, discover, distance_transform_edt, hats, held, np, setup, states, weight
from subspace import Adaptive

BETA = np.array((-21.197381838186626, 22.04699708303902, 25.214506502652046, 2.9718557091876026, -40.83268102209336), dtype=float)
