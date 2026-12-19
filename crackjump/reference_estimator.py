"""Reference-grid fields and matched partition refits from a grayscale sequence."""

from pathlib import Path
import sys

import numpy as np

BACKEND_PATHS = (
    "branch_stage", "shape_stage", "material_stage", "resolution_stage", "scale_local",
    "sided_local", "joint_local", "structured_local", "global_local", "identity_local",
    "interface_resolved", "boundary_forward", "bidir27", "coupled_stage", "multi_state",
    "taskobs27", "decouple26", "tasksep26", "bias26", "bias26/old/src",
)
CANDIDATE_NAMES = ("previous_auto", "joint", "joint_continuous")


def backend_paths():
    """Locate the shipped numerical kernels for this process."""
    root = Path(__file__).resolve().parent / "reference"
    for module_dir in reversed(BACKEND_PATHS):
        directory = str(root / module_dir)
        if directory not in sys.path:
            sys.path.insert(0, directory)


def grid(shape):
    yy, xx = np.indices(shape)
    return np.column_stack((xx.ravel(), yy.ravel())).astype(float)


def fields(models, points):
    return np.stack([model.displacement(points) for model in models])


def mapped_lips(models, height):
    rows = np.linspace(0., height - 1., (height - 1) * 8 + 1)
    pairs = []
    for model in models:
        left, right = model.geometry.edges(rows)
        pairs.append((model.map(left, -1), model.map(right, 1)))
    return np.stack(pairs)


def automatic(reference, images, pitch=1., psf=(.71, .66), noise=.010):
    backend_paths()
    from experiments import pure
    from sensor_optics import Camera

    camera = Camera(pitch, *psf, noise)
    result = pure(reference, images, camera, block=28, budget=73, policy="evidence_scaled")
    points = grid(reference.shape)
    candidate_stats = result["budget"]["validation"]
    models = result["fit"].models
    return {
        "xy": points,
        "displacement": fields(models, points),
        "projected_lips": mapped_lips(models, reference.shape[0]),
        "selected": result["selected"],
        "candidate_names": np.array(CANDIDATE_NAMES),
        "validation_risk": np.array([candidate_stats[name]["joint_evidence"] for name in CANDIDATE_NAMES]),
        "far_residual": np.array([candidate_stats[name]["far_risk"] for name in CANDIDATE_NAMES],
                                dtype=float),
        "grid": "reference",
    }


def prescribed(reference, images, pitch=1., psf=(.71, .66), noise=.010):
    backend_paths()
    from branch_experiment import inference
    from sensor_optics import Camera
    from variational import infer

    camera = Camera(pitch, *psf, noise)
    upstream = infer(reference, images, camera, block=28, budget=73, controls=False)
    starts = upstream["alternatives"]
    initial = ("mat_joint_0.00", "mat_joint_0.10", "native_0.00", "deployed")
    estimates, _, diagnostics, _ = inference(
        upstream["obs"], *(starts[name].models for name in initial), camera
    )
    points = grid(reference.shape)
    fixed = estimates["fixed_initial_side"]
    native = estimates.get("native_refit", fixed)
    scored = diagnostics["selection"]
    native_feasibility = scored.get("native_refit", {}).get("legality")
    return {
        "xy": points,
        "fixed": fields(fixed, points),
        "native": fields(native, points),
        "fixed_projected_lips": mapped_lips(fixed, reference.shape[0]),
        "native_projected_lips": mapped_lips(native, reference.shape[0]),
        "fixed_fallback": "native_refit" not in estimates,
        "native_feasible": bool(native_feasibility and all(row["feasible"] for row in native_feasibility)),
        "grid": "reference",
    }
