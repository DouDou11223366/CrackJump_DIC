"""Generate small, deterministic speckle-image sequences for the examples."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import expit


def speckles(height, width, seed):
    random = np.random.default_rng(seed)
    small = gaussian_filter(random.normal(size=(height, width)), .63)
    broad = gaussian_filter(random.normal(size=(height, width)), 2.1)
    return .5 + .35 * np.tanh((small + .22 * broad) / max(.1, small.std()))


def compact():
    reference = speckles(48, 48, seed=11)
    y, x = np.indices(reference.shape, dtype=float)
    center = 22.7 + .092 * (y - 24)
    split = np.tanh((y - 14) * 1.4).clip(0) * np.sign(x - center)
    images = []
    for load, history in zip((.50, .90, 1.35), (0., .60, -.35)):
        dx = load * (.54 + .06 * np.sin(y / 5)) + .5 * split * (1.1 + .31 * history)
        dy = load * (-.16 + .05 * np.cos(x / 7)) + .11 * split
        target = map_coordinates(reference, [y-dy, x-dx], order=3, mode="nearest")
        images.append(gaussian_filter(target, .38))
    return reference, images


def reference():
    reference = speckles(120, 176, seed=17)
    y, x = np.indices(reference.shape, dtype=float)
    center = 84.5 + .13 * (y - 60.) + 1.9 * np.sin(y / 20.)
    activity = expit((y - 17.) / 3.)
    images = []
    for load in (.8, 1.55):
        dx = load * (.65 + .008 * (y - 60.))
        dy = load * (.20 + .065 * np.cos(x / 15.))
        separation = load * activity * 1.65
        left = map_coordinates(reference, [y - dy + .21*separation, x - dx + separation],
                               order=3, mode="nearest")
        right = map_coordinates(reference, [y - dy - .21*separation, x - dx - separation],
                                order=3, mode="nearest")
        left_weight = expit((center + dx - separation - x) / .36)
        right_weight = expit((x - center - dx - separation) / .36)
        combined = left_weight * left + right_weight * right
        combined += (1. - left_weight - right_weight) * .21
        images.append(gaussian_filter(combined, .49))
    return reference, images
