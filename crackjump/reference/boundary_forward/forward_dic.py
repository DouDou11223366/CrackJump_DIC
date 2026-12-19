"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter

def smoothstep(x):
    z = np.clip(x, 0, 1)
    return z*z*(3-2*z), 6*z*(1-z)

def grid(shape, step=1, margin=0):
    h, w = shape
    y, x = np.mgrid[margin:h-margin:step, margin:w-margin:step]
    return np.column_stack((x.ravel(), y.ravel())).astype(float)

def sample(image, xy, gradient=False):
    """Bilinear interpolation and its exact derivative inside each cell."""
    h, w = image.shape
    x = np.clip(xy[:, 0], 0, w-1.000001)
    y = np.clip(xy[:, 1], 0, h-1.000001)
    j, i = x.astype(int), y.astype(int)
    u, v = x-j, y-i
    a, b, c, d = image[i, j], image[i, j+1], image[i+1, j], image[i+1, j+1]
    values = (1-v)*(a+(b-a)*u)+v*(c+(d-c)*u)
    if not gradient:
        return values
    grad = np.column_stack(((1-v)*(b-a)+v*(d-c), (1-u)*(c-a)+u*(d-b)))
    grad *= (xy >= 0) & (xy < np.array([w-1, h-1]))
    return values, grad

def inverse2(matrix):
    a, b, c, d = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 1, 0], matrix[:, 1, 1]
    det = a*d-b*c
    inverse = np.stack((d, -b, -c, a), axis=1).reshape(-1, 2, 2)
    inverse /= np.where(np.abs(det)>1e-8, det, 1.0)[:, None, None]
    size = np.sqrt(a*a+b*b+c*c+d*d)
    good = (det > .05) & (det > .06*size)
    return inverse, good

@dataclass
class Tracks:
    reference: np.ndarray
    target: np.ndarray
    quality: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        return cls(rows[:, :2].copy(), rows[:, 2:4].copy(), rows[:, 8].copy())

    def subset(self, mask):
        return Tracks(self.reference[mask], self.target[mask], self.quality[mask])

def linear_hats(z, length):
    phase = np.clip(z*3/(length-1),0,3)
    delta = phase[:,None]-np.arange(4)
    val = np.maximum(0.,1-abs(delta))
    grad = np.where(abs(delta)<1,-np.sign(delta)*3/(length-1),0.)
    grad *= ((z>=0)&(z<=length-1))[:,None]
    return val,grad

class Forward:

    def __init__(self, shape, geometry, width, parameters=None):
        self.shape = shape
        self.geometry = geometry
        self.width = width  # 0: hard step. >0: smooth tanh transition in px.
        self.q4 = max(shape)>=400
        self.size = 24 if self.q4 else 10
        if self.q4:
            ident = np.eye(self.size)
            grid = ident[:16].reshape(4,4,self.size)
            diff = np.concatenate([np.diff(grid,n=2,axis=i).reshape(-1,self.size) for i in (0,1)])
            self.penalty = np.diag(np.r_[np.full(16,.00045),np.full(8,.0006)])+.0015*diff.T@diff
        else:
            self.penalty = np.diag([1e-7,.0001,.0001,.0008,.0008,.0008,
                                    .00016,.0006,.0012,.0008])
        self.parameters = np.zeros((self.size, 2)) if parameters is None else parameters.copy()

    def initial_shift(self):
        return self.parameters[:16].mean(axis=0) if self.q4 else self.parameters[0]

    def basis(self, xy, side=None, derivative=False):
        h, w = self.shape
        x, y = ((xy-np.array([(w-1)/2, (h-1)/2]))/np.array([w/2, h/2])).T
        phi, dc, active, da = self.geometry.fields(xy, h)
        one, zero = np.ones_like(x), np.zeros_like(x)
        if self.width == 0:
            step = .5*np.where(phi >= 0, 1, -1) if side is None else .5*np.broadcast_to(side, phi.shape)
            ds = zero
        else:
            step = .5*np.tanh(phi/self.width)
            ds = (.5-2*step*step)/self.width
        support = np.exp(-.5*(phi/(.34*w))**2)
        shape = active*support*step
        dsx = active*support*(ds-step*phi/(.34*w)**2)
        dsy = -dc*dsx+da*support*step
        if self.q4:
            fx,dfx = linear_hats(xy[:,0],w)
            fy,dfy = linear_hats(xy[:,1],h)
            sign_distance = phi/(.34*w)
            tensor = (fy[:,:,None]*fx[:,None,:]).reshape(len(x),16)
            enrich = np.column_stack((fy,fy*sign_distance[:,None]))
            value = np.column_stack((tensor,enrich*shape[:,None]))
            if not derivative:
                return value
            de_x = np.column_stack((np.zeros_like(fy),fy/(.34*w)))
            de_y = np.column_stack((dfy,(dfy*sign_distance[:,None]-fy*dc[:,None]/(.34*w))))
            dbx = np.column_stack(((fy[:,:,None]*dfx[:,None,:]).reshape(len(x),16),
                                   enrich*dsx[:,None]+de_x*shape[:,None]))
            dby = np.column_stack(((dfy[:,:,None]*fx[:,None,:]).reshape(len(x),16),
                                   enrich*dsy[:,None]+de_y*shape[:,None]))
            return value,np.stack((dbx,dby),axis=-1)
        enrich = np.column_stack((one,y,y*y,x))
        value = np.column_stack((one,x,y,x*y,x*x,y*y,enrich*shape[:, None]))
        if not derivative:
            return value
        dx, dy = 2/w, 2/h
        dbx = np.column_stack((zero,one*dx,zero,y*dx,2*x*dx,zero,
                               enrich*dsx[:, None]+np.column_stack((zero,zero,zero,shape*dx))))
        dby = np.column_stack((zero,zero,one*dy,x*dy,zero,2*y*dy,
                               enrich*dsy[:, None]+np.column_stack((zero,shape*dy,2*y*shape*dy,zero))))
        return value, np.stack((dbx, dby), axis=-1)

    def displacement(self, x, side=None):
        return self.basis(x, side)@self.parameters

    def map(self, x, side=None):
        return x+self.displacement(x, side)

    def fit(self, tracks, side=None):
        basis = self.basis(tracks.reference, side)
        response = tracks.target-tracks.reference
        weight = tracks.quality
        if not len(basis):
            return self
        penalty = self.penalty*max(12,len(basis))
        prior = np.zeros_like(self.parameters)
        if self.q4:
            prior[:16] = np.median(response,axis=0)
        for _ in range(6):
            self.parameters = np.linalg.solve(basis.T@(basis*weight[:, None])+penalty,
                                              basis.T@(response*weight[:, None])+penalty@prior)
            err = np.linalg.norm(basis@self.parameters-response, axis=1)
            scale = np.clip(2.7*np.median(err), .22, 2.0)
            weight = tracks.quality*np.minimum(1, scale/np.maximum(err, 1e-8))
        return self

    def inverse(self, p, side=None, jacobian=False):
        x = p-self.initial_shift()
        for _ in range(12):
            b, db = self.basis(x, side, derivative=True)
            matrix = np.einsum('nki,kj->nji', db, self.parameters)+np.eye(2)
            ji, valid = inverse2(matrix)
            residual = x+b@self.parameters-p
            norm = np.max(np.abs(residual), axis=1)
            if np.max(norm, initial=0) < 2e-7:
                break
            step = np.einsum('nij,nj->ni', ji, residual)
            step = np.clip(step, -12, 12)*valid[:, None]
            trial = x-step
            # A thin, steep continuous ramp can straddle a Newton step.
            if 0 < self.width < 5:
                moving = norm > 1e-4
                if np.any(moving):
                    ids = np.flatnonzero(moving)
                    for _ in range(5):
                        err = np.max(np.abs(self.map(trial[ids], side)-p[ids]), axis=1)
                        ids = ids[err > norm[ids]]
                        if not len(ids):
                            break
                        step[ids] *= .5
                        trial[ids] = x[ids]-step[ids]
            x = trial
        b, db = self.basis(x, side, derivative=True)
        ji, valid = inverse2(np.einsum('nki,kj->nji', db, self.parameters)+np.eye(2))
        norm = np.linalg.norm(x+b@self.parameters-p, axis=1)
        valid &= norm < .025
        if jacobian:
            return x, valid, norm, b, ji
        return x, valid, norm

    def target_inverse(self, p):
        if self.width > 0 and not self.geometry.gap:
            x, good, closure = self.inverse(p)
            return x, good, closure, np.zeros(len(p), dtype=bool)
        left = self.inverse(p, -1 if self.width == 0 else None)
        right = self.inverse(p, 1 if self.width == 0 else None)
        dl = signed_support(self, left[0], -1)[0]
        dr = signed_support(self, right[0], 1)[0]
        vl, vr = left[1] & (dl >= 0), right[1] & (dr >= 0)
        overlap = (dl > 1e-7) & (dr > 1e-7) & vl & vr
        use_l = (vl & ~vr) | ((vl == vr) & (dl-left[2] >= dr-right[2]))
        return (np.where(use_l[:, None], left[0], right[0]),
                (vl | vr) & ~overlap, np.where(use_l, left[2], right[2]), overlap)

    def boundary(self, y):
        left, right = self.geometry.edges(y, self.shape[0])
        return self.map(left, -1), self.map(right, 1), (
            self.displacement(right, 1)-self.displacement(left, -1))

def signed_support(model, xy, side):
    phi, dc, a, da = model.geometry.fields(xy, model.shape[0])
    half_gap = model.geometry.gap/2
    return side*phi-half_gap*a, np.column_stack((
        np.full(len(xy), side), -side*dc-half_gap*da))

def latent_texture(reference, sigma, iterations=3):
    """Limited, regularized inverse of reference PSF plus pixel aperture."""
    sigma = tuple(np.sqrt(np.array(sigma)**2 + 1/12))
    texture = reference.copy()
    for _ in range(iterations):
        error = reference-gaussian_filter(texture, sigma, mode='reflect')
        texture = np.clip(texture+.85*gaussian_filter(error, sigma, mode='reflect'), 0, 1)
    return texture

class Photometry:
    def __init__(self, xy, texture, sigma=(.56,.70), raster=.52):
        self.xy = xy
        self.texture = texture
        self.raster = raster
        if sigma is None:
            self.points = xy
            self.weights = np.ones(1)
        else:
            # Three Gaussian quadrature nodes per axis, with aperture variance.
            sy, sx = np.sqrt(np.asarray(sigma)**2+1/12)
            t = np.array([-np.sqrt(3),0,np.sqrt(3)])
            dy, dx = np.meshgrid(t*sy,t*sx,indexing='ij')
            offset = np.column_stack((dx.ravel(),dy.ravel()))
            weights = np.array([1/6,2/3,1/6])
            self.points = (xy[:,None,:]+offset[None,:,:]).reshape(-1,2)
            self.weights = np.outer(weights,weights).ravel()

    def integrate(self, values):
        values = values.reshape(len(self.xy),len(self.weights),*values.shape[1:])
        return np.einsum('nj...,j->n...', values,self.weights)

    def design(self, model, derivative=False):
        p = self.points
        h,w = model.shape
        split = model.width == 0 or model.geometry.gap > 0
        sides = (-1,1) if split else (None,)
        signal, opacity = np.zeros(len(p)),np.zeros(len(p))
        count = np.zeros(len(p),dtype=int)
        failures = np.zeros(len(p),dtype=int)
        dsignal = np.zeros((len(p),model.size,2)) if derivative else None
        dopacity = np.zeros_like(dsignal) if derivative else None
        for side in sides:
            inverse = model.inverse(p, side if model.width == 0 else None, derivative)
            x, ok, _ = inverse[:3]
            in_view = np.all((x >= 0)&(x < np.array([w-1,h-1])),axis=1)
            if side is None:
                distance = np.full(len(p), 1.0)
                support, grad_s = np.ones(len(p)), np.zeros_like(x)
            else:
                distance, gd = signed_support(model,x,side)
                support, slope = smoothstep(.5+.5*distance/self.raster)
                grad_s = gd*(slope/(2*self.raster))[:,None]
            failures += (~ok)&(support > .3)
            good = in_view & ok
            support *= good
            count += (distance > 0)&good
            opacity += support
            if derivative:
                t, dt = sample(self.texture,x,True)
                b, invj = inverse[3:]
                grad_s *= good[:,None]
                for dst, g in ((dsignal, support[:,None]*dt+t[:,None]*grad_s),
                               (dopacity,grad_s)):
                    g = -np.einsum('ni,nij->nj',g,invj)
                    dst += b[:,:,None]*g[:,None,:]
            else:
                t = sample(self.texture,x)
            signal += support*t
        saturated = opacity > 1+1e-10
        norm = np.maximum(1.0,opacity)
        light = signal/norm
        material = np.minimum(opacity,1)
        design = np.column_stack((self.integrate(light),self.integrate(material),
                                  self.integrate(1-material)))
        if derivative:
            dsignal = (dsignal-saturated[:,None,None]*light[:,None,None]*dopacity)/norm[:,None,None]
            dopacity *= (~saturated)[:,None,None]
            return design, (self.integrate(dsignal),self.integrate(dopacity)), self.integrate(
                np.column_stack((failures > 0, count > 1, opacity <= .01)))
        return design, self.integrate(np.column_stack((failures > 0,count > 1,opacity <= .01)))

def huber(residual):
    a = np.abs(residual)
    return np.where(a <= 1, .5*a*a, a-.5), 1/np.maximum(1,a)

def radiometry(design, target):
    regularization = np.array([.12, .12, .15])
    precision = np.diag(regularization)
    prior = np.array([1.,0.,.18])
    wt = np.ones(len(target))
    for _ in range(3):
        coef = np.linalg.solve(design.T@(wt[:,None]*design)+precision,
                               design.T@(wt*target)+regularization*prior)
        _,wt = huber((design@coef-target)/.065)
    return coef

def refine(model, traces, photo, pixels, iterations=7, trace_weight=.28,
           sigma_photo=.035, sigma_trace=.55):
    """Robust reduced Gauss-Newton with joint image and trace objective."""
    tx = model.basis(traces.reference)
    measurement = traces.target-traces.reference
    trace_weight = trace_weight if len(tx) else 0.0
    wg = traces.quality/max(traces.quality.sum(),1)
    start = model.parameters.copy()
    trust_ref = grid(model.shape, max(6, min(model.shape)//13), 5)
    trust_basis = model.basis(trust_ref)
    regularization = np.kron(model.penalty,np.eye(2))*.18

    def evaluate(derivative):
        if derivative:
            design, gradients, status = photo.design(model,True)
        else:
            design,status = photo.design(model)
        coef = radiometry(design,pixels)
        rp = (design@coef-pixels)/sigma_photo
        rt = (tx@model.parameters-measurement)/sigma_trace
        lp,wp = huber(rp)
        lt,wt = huber(rt)
        dp = (model.parameters-start).ravel()
        obj = ((1-trace_weight)*lp.mean()+trace_weight*np.sum(wg[:,None]*lt)
               +.5*dp@regularization@dp+1.5*status[:,0].mean())
        if not derivative:
            return obj,coef,status
        j = (coef[0]*gradients[0]+(coef[1]-coef[2])*gradients[1]).reshape(len(rp),-1)/sigma_photo
        # Remove the radiometric column space when estimating motion increments.
        weighted_design = wp[:,None]*design
        j -= design@np.linalg.solve(design.T@weighted_design+np.eye(3)*.12,weighted_design.T@j)
        wp *= (1-trace_weight)/len(rp)
        jac_track = (tx[:,None,:,None]*np.eye(2)[None,:,None,:]).reshape(len(tx)*2,model.size*2)/sigma_trace
        wt = (wt*wg[:,None]*trace_weight).ravel()
        hess = j.T@(wp[:,None]*j)+jac_track.T@(wt[:,None]*jac_track)+regularization
        grad = j.T@(wp*rp)+jac_track.T@(wt*rt.ravel())+regularization@dp
        return obj,hess,grad

    values = []
    damping = .004
    reason = 'iteration_budget'
    for _ in range(iterations):
        obj,hess,grad = evaluate(True)
        if not values:
            values.append(float(obj))
        orig = model.parameters.copy()
        step = -np.linalg.solve(hess+np.eye(hess.shape[0])*damping,grad).reshape(-1,2)
        step_norm = np.linalg.norm(trust_basis@step,axis=1).max()
        if step_norm < .003:
            reason = 'small_step'
            break
        step *= min(1.0,1.25/step_norm)
        for alpha in (1.,.5,.25,.125):
            model.parameters = orig+alpha*step
            candidate,_,_ = evaluate(False)
            if candidate < obj-1e-7:
                values.append(float(candidate))
                damping = max(.0004,.6*damping)
                break
        else:
            model.parameters = orig
            reason = 'no_descent'
            break
        if obj-candidate < 1e-5:
            reason = 'small_improvement'
            break
    loss,coef,status = evaluate(False)
    return dict(radiometry=coef.tolist(), objective=float(loss), accepted=len(values)-1 if values else 0,
                history=values, termination=reason, inverse_failed=float(status[:,0].mean()),
                overlap=float(status[:,1].mean()), rendered_gap=float(status[:,2].mean()))
