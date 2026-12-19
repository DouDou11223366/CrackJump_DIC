"""Numerical kernel for reference-coordinate discontinuous DIC."""

from infer_sided import solve
from evaluate_joint import previous_bundle
from infer_joint import solve as solve_joint
from infer_multi import solve as solve_interface

def compare(a, b, block, budget, real, ablate):
    p = solve_interface(a, b, block, budget, real, steps=2, ablate=True)
    baselines = previous_bundle(p, False)
    q = solve_joint(a, b, block, budget, real, prior=p, ablate=False)
    r = solve(a, b, block, budget, real, previous=q, ablate=ablate)
    return r, dict(baselines, old_joint=q['fit'], **r['alternatives'], sided=r['fit'])
