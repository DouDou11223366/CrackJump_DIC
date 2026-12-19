# CrackJump_DIC

CrackJump_DIC estimates displacement near material interfaces in grayscale image sequences. It includes a compact shared-geometry estimator for prescribed loads, an automatic reference-coordinate estimator, and a matched partition-refit comparison.

## Run a synthetic example

The release was tested with Python 3.12 and the dependency versions in `requirements.txt`. From the repository root:

```sh
python -m pip install -r requirements.txt
python run_dic.py compact --demo --out outputs/compact.npz
python run_dic.py reference --demo --out outputs/reference.npz
python run_dic.py prescribed --demo --out outputs/prescribed.npz
python -m unittest discover -s tests -v
```

The demos generate their own speckle images in memory. The compact example uses a 48 × 48 reference and three ordered loading images. The reference-coordinate examples use 120 × 176 images and two loaded states. The last two fits can take a few minutes on CPU.

## Run on your images

```sh
python run_dic.py compact \
    --reference reference.png --targets load1.png load2.png load3.png \
    --variant refined --out outputs/field.npz

python run_dic.py reference --input sequence.npz \
    --pitch 1 --psf 0.71 0.66 --noise 0.010 --out outputs/field.npz
```

Use grayscale images with matching dimensions. An input NPZ contains a `reference` array of shape `(H, W)` and a `targets` array of shape `(T, H, W)` in acquisition order. Floating arrays use normalized intensities in [0, 1]. Integer inputs use their storage range unless `--white-level` supplies a different sensor maximum. For 12-bit counts stored in uint16, use `--white-level 4095`.

The compact estimator uses the prescribed load factors (0.50, 0.90, 1.35) and history factors (0.00, 0.60, −0.35). Its Coarse control retains the nominated geometry, Refined updates the shared geometry, and Wide uses a continuous transition profile. Add `--mixed` to fit the compact model's discrete texture-sampling offsets.

In reference-coordinate fits, pitch is expressed in standard-pixel units per native pixel. The nominal X and Y blur widths use the same standard-pixel convention. Intensities and intensity noise use normalized units.

## Outputs

Coordinates are ordered (x, y). Displacements are in native pixels. Frame order follows the input loading sequence.

| Route | Output |
|---|---|
| `compact` | `xy` and `displacement` have 400 terminal target-grid sites. The file includes `mechanical` and `apparent` displacements, the three geometry parameters, the optical transition width and the fitted sampling offsets. |
| `reference` | `xy` places each site on the reference grid. `displacement` has shape `(T, H*W, 2)`. The file includes the selected field, each candidate's validation risk and available far-track residual, and both projected lips. |
| `prescribed` | `fixed` and `native` hold the matched motion refits at the same reference sites. The output identifies use of the fixed-field fallback, reports native feasibility and includes the projected lips for both fields. |

For a field, `projected_lips` is indexed by loading state, lip (left, right), sampled vertex and coordinate. The scoring routines evaluate the predicted lips on common target-image rows and read relative motion at fixed material points.

## Source layout

| File or directory | Role |
|---|---|
| `run_dic.py`, `crackjump/io.py` | Run the estimators, normalize images and export NPZ fields. |
| `crackjump/compact/` | Shared 68-coefficient motion model, spline image derivatives and matched geometry fits. |
| `crackjump/reference_estimator.py` | Image-only wrappers for automatic selection and prescribed refits. |
| `crackjump/reference/material_stage/` | Material chart initialization and native-pixel image prediction. |
| `crackjump/reference/shape_stage/` | Anchor transport, feasible shape/motion updates and the whole-field validation decision. |
| `crackjump/reference/branch_stage/` | Alternative material partitions and matched motion-only refits. |
| Other folders in `crackjump/reference/` | Registration, tracking, interpolation, optics and the motion initialization kernels used by the estimators. |
| `crackjump/evaluation.py` | Fixed-probe displacement and common-target-row scoring on supplied arrays. |
| `crackjump/demo.py`, `tests/` | Procedural input images and coordinate/support checks. |

The repository source is provided under the [MIT License](LICENSE). NumPy, SciPy and OpenCV are installed as separate dependencies.
