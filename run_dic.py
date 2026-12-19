"""Run a CrackJump_DIC estimator on a synthetic example or your own images."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

# Set these before importing numerical libraries so demo runs are repeatable.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import cv2
import numpy as np

from crackjump import demo
from crackjump.compact.estimator import fit as fit_compact
from crackjump.io import load_sequence
from crackjump.reference_estimator import automatic, prescribed


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("compact", "reference", "prescribed"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Generate an example image sequence.")
    source.add_argument("--input", type=Path, help="NPZ with reference and targets image arrays.")
    source.add_argument("--reference", type=Path, help="Path to the reference grayscale image.")
    parser.add_argument("--targets", type=Path, nargs="+", help="Loaded image paths in acquisition order.")
    parser.add_argument("--out", type=Path, required=True, help="Output NPZ.")
    parser.add_argument("--white-level", type=float, help="White level for integer images.")
    parser.add_argument("--variant", choices=("refined", "coarse", "wide"), default="refined",
                        help="Compact geometry model.")
    parser.add_argument("--mixed", action="store_true", help="Enable compact sampling-offset fitting.")
    parser.add_argument("--pitch", type=float, default=1., help="Standard-pixel units per native pixel.")
    parser.add_argument("--psf", type=float, nargs=2, default=(.71, .66), metavar=("X", "Y"),
                        help="Nominal blur widths in standard-pixel units.")
    parser.add_argument("--noise", type=float, default=.010, help="Nominal normalized intensity noise.")
    args = parser.parse_args()
    if bool(args.reference) != bool(args.targets):
        parser.error("--reference and --targets are used together.")
    if not np.isfinite([args.pitch, *args.psf, args.noise]).all() or min(args.pitch, *args.psf) <= 0 or args.noise < 0:
        parser.error("Use finite positive pitch and blur widths and nonnegative noise.")
    if args.out.suffix.lower() != ".npz":
        parser.error("--out must have the .npz extension.")
    inputs = [args.input] if args.input else [args.reference, *(args.targets or [])]
    if args.out.resolve() in {path.resolve() for path in inputs if path is not None}:
        parser.error("Choose a separate file for the results.")
    if args.route != "compact" and (args.variant != "refined" or args.mixed):
        parser.error("--variant and --mixed apply to the compact route.")
    return parser, args


def main():
    parser, args = options()
    cv2.setNumThreads(1)
    try:
        if args.demo:
            reference, images = demo.compact() if args.route == "compact" else demo.reference()
        else:
            reference, images = load_sequence(
                archive=args.input, reference=args.reference, targets=args.targets,
                white_level=args.white_level,
            )
        if args.route == "compact":
            result = fit_compact(reference, images, variant=args.variant, mixed=args.mixed)
        else:
            estimator = automatic if args.route == "reference" else prescribed
            result = estimator(reference, images, pitch=args.pitch, psf=args.psf, noise=args.noise)
    except ValueError as error:
        parser.error(str(error))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=args.out.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **result)
        temporary.replace(args.out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if args.route == "prescribed":
        print(f"{args.out} | {len(result['xy'])} reference sites | native fallback {result['fixed_fallback']}")
    elif args.route == "reference":
        print(f"{args.out} | {len(result['xy'])} reference sites | selected {result['selected']}")
    else:
        print(f"{args.out} | {len(result['xy'])} terminal target sites | {args.variant}")


if __name__ == "__main__":
    main()
