"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.special import ndtr
from forward_dic import Tracks, inverse2, sample, signed_support

def local_match(source, destination, query, initial, matrix, weight, offsets,
                affine=True, iterations=9, max_move=2.6):
    """Fit destination center and optional affine perturbation.

    The source query is held fixed. Illumination is eliminated in each iteration.
    The input mask is fixed for the local solve so shrinking support cannot alone
    make the objective smaller.
    """
    signal = sample(source, query+offsets)
    if weight.sum() < 18 or np.std(signal[weight > .1]) < .008:
        return initial.copy(), {'accepted': 0, 'error': None, 'support': float(weight.sum())}
    radius = max(1.,np.max(np.abs(offsets)))
    basis = np.column_stack((np.ones(len(offsets)),offsets/radius))
    if not affine:
        basis = basis[:, :1]
    params = np.zeros((basis.shape[1],2))
    base = initial+offsets@matrix.T
    previous = np.inf
    accepted = 0
    regularization = np.repeat([.00005]+[.0004]*(basis.shape[1]-1), 2)

    def evaluate(p, derivative=False):
        xy = base+basis@p
        values,grad = sample(destination,xy,True)
        regressors = np.column_stack((values,np.ones(len(values))))
        wt = weight
        for _ in range(2):
            normal = regressors.T@(wt[:,None]*regressors)+np.diag([.07,.018])
            coef = np.linalg.solve(normal,regressors.T@(wt*signal)+np.array([.07,0.]))
            residual = regressors@coef-signal
            wt = weight*np.minimum(1,.047/np.maximum(abs(residual),1e-10))
        a = abs(residual)
        loss = np.sum(weight*np.where(a <= .047, a*a,2*.047*a-.047**2))/weight.sum()
        loss += np.sum(regularization*p.ravel()**2)
        if not derivative:
            return loss
        jac = (basis[:,:,None]*(coef[0]*grad)[:,None,:]).reshape(len(values),-1)
        jac -= regressors@np.linalg.solve(normal,regressors.T@(wt[:,None]*jac))
        wt = wt/weight.sum()
        hess = jac.T@(wt[:,None]*jac)+np.diag(regularization+.00015)
        rhs = jac.T@(wt*residual)+regularization*p.ravel()
        return loss, -np.linalg.solve(hess,rhs).reshape(p.shape)

    for _ in range(iterations):
        previous, step = evaluate(params,True)
        if np.linalg.norm(step) < .007:
            break
        for alpha in (1.,.5,.25):
            trial = params+alpha*step
            if np.linalg.norm(trial[0]) > max_move or np.linalg.norm(trial[1:]) > .38*radius:
                continue
            if evaluate(trial) < previous-1e-9:
                params = trial
                accepted += 1
                break
        else:
            break
    return initial+params[0], {'accepted': accepted, 'error': float(evaluate(params)),
                              'support': float(weight.sum())}

def support_controls(model, reference, target, dx, mode, reverse=True, sigma=(.56,.70)):
    """Common source offsets, PSF-purity weights and capacity controls."""
    h,w = model.shape
    phi,_,_,_ = model.geometry.fields(reference[None,:],h)
    side = 1 if phi[0] >= 0 else -1
    b, db = model.basis(reference[None,:], side, True)
    forward_j = np.einsum('nki,kj->nji',db,model.parameters)+np.eye(2)
    inv_j,valid = inverse2(forward_j)
    a = (inv_j if reverse else forward_j)[0] if valid[0] else np.eye(2)
    if mode in ('translation','adaptive'):
        a = np.eye(2)
    if reverse:
        q0, q1 = reference+dx@a.T, target+dx
    else:
        q0, q1 = reference+dx, target+dx@a.T
    in_view = np.all((q0 >= 1)&(q1 >= 1)&(q0 < np.array([w-2,h-2]))
                     &(q1 < np.array([w-2,h-2])),axis=1)
    if mode in ('translation','affine'):
        return a, in_view.astype(float)
    ref_distance,_ = signed_support(model,q0,side)
    if mode in ('same_side','equal_area','adaptive'):
        same = in_view & (ref_distance >= 0)
        if mode == 'same_side':
            return a, same.astype(float)
        order = np.argsort(np.sum(dx*dx,axis=1)+100000*~in_view,kind='stable')
        count = same.sum() if mode == 'equal_area' else max(20, int(.8*same.sum()))
        mask = np.zeros(len(dx))
        mask[order[:count]] = 1
        return a, mask*in_view

    x, legal, _ = model.inverse(q1,side if model.width == 0 else None)
    target_distance, gt = signed_support(model,x,side)
    _, grad0 = signed_support(model,q0,side)
    scale_xy = np.sqrt(np.asarray(sigma)[::-1]**2+1/12)
    s0 = np.linalg.norm(grad0*scale_xy,axis=1)
    gi = np.einsum('ni,ij->nj',gt,inv_j[0])
    s1 = np.linalg.norm(gi*scale_xy,axis=1)
    purity = ndtr(ref_distance/np.maximum(s0,.2))*ndtr(target_distance/np.maximum(s1,.2))
    return a, in_view*legal*purity**2

def revise_tracks(reference, target, tracks, model, mode='boundary', radius=7,
                  reverse=True, all_tracks=False, sigma=(.56,.70)):
    """Update one endpoint per correspondence on common identities."""
    oy,ox = np.mgrid[-radius:radius+1,-radius:radius+1]
    dx = np.column_stack((ox.ravel(),oy.ravel()))
    rx,py = tracks.reference.copy(),tracks.target.copy()
    changes, support, accepted = [],[],[]
    phi = model.geometry.fields(rx,model.shape[0])[0]
    ids = np.arange(len(rx)) if all_tracks else np.flatnonzero(abs(phi) < 2*radius+model.geometry.gap/2)
    for i in ids:
        a,weight = support_controls(model,rx[i],py[i],dx,mode,reverse,sigma)
        if reverse:
            upd, log = local_match(target,reference,py[i],rx[i],a,weight,dx,
                                   mode not in ('translation','adaptive'))
            if mode == 'boundary':
                side = np.sign(phi[i]) or 1
                distance,_ = signed_support(model,upd[None,:],side)
                if distance[0] < -.65:
                    upd,log['accepted'] = rx[i],0
            changes.append(float(np.linalg.norm(upd-rx[i])))
            rx[i] = upd
        else:
            upd, log = local_match(reference,target,rx[i],py[i],a,weight,dx,
                                   mode not in ('translation','adaptive'))
            changes.append(float(np.linalg.norm(upd-py[i])))
            py[i] = upd
        support.append(log['support'])
        accepted.append(log['accepted'])
    return Tracks(rx,py,tracks.quality.copy()), dict(queries=len(ids),accepted=sum(x>0 for x in accepted),
                  shift_mean=float(np.mean(changes)) if changes else 0.,
                  support_mean=float(np.mean(support)) if support else None)
