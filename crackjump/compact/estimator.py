"""Matched Coarse, Refined and Wide compact fits from four ordered images."""

import numpy as np
from scipy.special import expit

from .model import Config
from .optimizer import SplineJoint, robust_cost

SPLIT_WIDTHS = ("hard", 0.10, 0.25, 1.0)
WIDE_WIDTHS = (2.0, 3.0, 6.0, 12.0)


def terminal_displacement(model, parameters, width):
    """Evaluate Eq. (10) at the terminal target sites, in native pixels."""
    cfg = model.cfg
    distance = model.x - parameters[68] - parameters[69] * (model.y - cfg.height / 2)
    tip = expit((model.y - parameters[70]) / .30)
    side = np.sign(distance) if width == "hard" else np.tanh(distance / width)
    common = model.N @ parameters[:48].reshape(24, 2)
    jump = model.B @ (
        parameters[48:58].reshape(5, 2) + cfg.history[-1] * parameters[58:68].reshape(5, 2)
    )
    return cfg.loads[-1] * common + .5 * (tip * side)[:, None] * jump


def fit(reference, images, variant="refined", mixed=False):
    """Fit the compact model on its 48-by-48 target grid."""
    cfg = Config()
    if reference.shape != (cfg.height, cfg.width) or len(images) != len(cfg.loads):
        raise ValueError("Compact DIC expects a 48-by-48 reference and three loaded images.")

    model = SplineJoint(reference, cfg)
    observation = model.observation(images)
    initial, _ = model.optimize(model.initial(), observation, 1.0, active="q4",
                                nfev=cfg.max_nfev_q4, robust_iters=2)

    trials = []
    widths = WIDE_WIDTHS if variant == "wide" else SPLIT_WIDTHS
    active = "motion" if variant == "coarse" else "all"
    for width in widths:
        model.z = np.zeros(4)
        profile = []
        for offset in (-2., 0., 2.):
            candidate = initial.copy()
            candidate[68] += offset
            candidate[48:58:2] = .12
            candidate[49:58:2] = .025
            candidate, _ = model.optimize(candidate, observation, width, z=model.z,
                                          active="motion", nfev=7, robust_iters=1)
            profile.append((robust_cost(model, candidate, observation, width, model.z), candidate))
        _, parameters = min(profile, key=lambda trial: trial[0])
        parameters, _ = model.optimize(parameters, observation, width, z=model.z,
                                       active=active, nfev=14, robust_iters=2)
        if mixed:
            model.update_z(parameters, observation, width)
        parameters, _ = model.optimize(parameters, observation, width, z=model.z,
                                       active=active, nfev=7, robust_iters=1)
        trials.append((robust_cost(model, parameters, observation, width, model.z),
                       width, parameters.copy(), model.z.copy()))

    _, width, parameters, offsets = min(trials, key=lambda trial: trial[0])
    mechanical = terminal_displacement(model, parameters, width)
    apparent = mechanical.copy()
    inside_tile = model.tile_ids >= 0
    apparent[inside_tile, 0] -= offsets[model.tile_ids[inside_tile]]
    return {
        "xy": np.column_stack((model.x, model.y)),
        "displacement": apparent if mixed else mechanical,
        "mechanical": mechanical,
        "apparent": apparent,
        "geometry": parameters[68:71],
        "optical_width": 0. if width == "hard" else width,
        "sampling_offsets": offsets,
        "model": variant,
        "grid": "target",
    }
