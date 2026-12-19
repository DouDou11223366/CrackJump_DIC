"""Fixed-material-probe and common-target-row measurements."""

import numpy as np


def relative_displacement(minus, plus, pitch=1.):
    """Read Eq. (2) at fixed material probes, in standard-pixel units."""
    return pitch * (np.asarray(plus, dtype=float) - np.asarray(minus, dtype=float))


def target_row_crossings(curve, rows):
    """Intersect an ordered (x, y) polyline with each requested target row."""
    line = np.asarray(curve, dtype=float)
    rows = np.asarray(rows, dtype=float)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
        raise ValueError("A projected lip must contain at least two (x, y) vertices.")
    crossings = np.full(rows.shape, np.nan)
    if not np.isfinite(line).all():
        return crossings
    y = line[:, 1]
    for i, row in np.ndenumerate(rows):
        hits = np.flatnonzero((y[:-1] <= row) != (y[1:] <= row))
        if len(hits) == 1:
            a, b = line[hits[0]:hits[0]+2]
            crossings[i] = a[0] + (b[0] - a[0]) * (row - a[1]) / (b[1] - a[1])
    return crossings


def common_row_mae(rows, observed_x, candidates, eligible=None):
    """Score each pair of projected lips on the same observed target rows.

    candidates maps method names to (left_polyline, right_polyline). Returned
    errors are native horizontal pixels. The support mask is indexed by rows.
    """
    rows = np.asarray(rows, dtype=float)
    observed_x = np.asarray(observed_x, dtype=float)
    if rows.ndim != 1 or rows.shape != observed_x.shape or not candidates:
        raise ValueError("Supply equally sized row and observation vectors and at least one method.")
    common = np.isfinite(observed_x)
    if eligible is not None:
        mask = np.asarray(eligible, dtype=bool)
        if mask.shape != rows.shape:
            raise ValueError("The observation mask must have the same length as the rows.")
        common &= mask
    errors = {}
    for name, (left, right) in candidates.items():
        a = target_row_crossings(left, rows)
        b = target_row_crossings(right, rows)
        common &= np.isfinite(a) & np.isfinite(b) & (a <= b)
        errors[name] = np.abs(.5 * (a + b) - observed_x)
    scores = {name: (float(np.mean(error[common])) if np.any(common) else None)
              for name, error in errors.items()}
    return scores, common
