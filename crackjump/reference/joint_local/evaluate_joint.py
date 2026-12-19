"""Numerical kernel for reference-coordinate discontinuous DIC."""

from infer_structured import solve as solve_previous

def previous_bundle(r,step=True):
    obs=r['observations']
    p=r['hypotheses']
    z=solve_previous(obs.reference,obs.targets,prior=r,ablate=step)
    return dict(previous_unified=z['hypotheses'][z['main']],
                previous_local_structure=p[r['choice_j']],
                previous_visible=p[r['choice_u']],global_split=p['global_split'],
                previous_continuous=p[r['best_continuous']])
