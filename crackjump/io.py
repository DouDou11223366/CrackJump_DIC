"""Load grayscale images into the estimator's [0, 1] intensity convention."""

import cv2
import numpy as np


def normalized_image(image, white_level=None):
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Each image must be a nonempty two-dimensional grayscale array.")
    if np.issubdtype(array.dtype, np.integer):
        scale = np.iinfo(array.dtype).max if white_level is None else white_level
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("The integer-image white level must be positive.")
        array = array.astype(np.float64) / scale
    elif not np.issubdtype(array.dtype, np.floating):
        raise ValueError("Images must contain integer or floating-point intensities.")
    if not np.isfinite(array).all() or array.min() < 0. or array.max() > 1.:
        raise ValueError("Normalized image intensities must be finite and in [0, 1].")
    return np.ascontiguousarray(array, dtype=np.float64)


def load_sequence(archive=None, reference=None, targets=None, white_level=None):
    if archive is not None:
        with np.load(archive, allow_pickle=False) as data:
            if not {"reference", "targets"} <= set(data.files):
                raise ValueError("The image NPZ must contain reference and targets arrays.")
            ref = data["reference"]
            loaded = data["targets"]
            if loaded.ndim != 3:
                raise ValueError("The targets array must have shape (frames, height, width).")
    else:
        def read(path):
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Could not read the grayscale image {path}.")
            return image
        ref, loaded = read(reference), [read(path) for path in targets]

    ref = normalized_image(ref, white_level)
    if len(loaded) == 0:
        raise ValueError("Supply at least one loaded image.")
    sequence = [normalized_image(image, white_level) for image in loaded]
    if any(image.shape != ref.shape for image in sequence):
        raise ValueError("The reference and all loaded frames must have the same dimensions.")
    return ref, sequence
