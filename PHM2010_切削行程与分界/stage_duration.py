"""Conditional transfer of the middle-stage duration given a measured early landmark."""
import numpy as np
from scipy.interpolate import PchipInterpolator

import damage
import history_calibration as hist


def one_bend(curves):
    """Locate an acceleration in normalized post-landmark optical response."""
    n = 81
    t = np.linspace(0., 1., n)
    knot = np.arange(9, n-9, 1)
    q = np.linalg.qr(np.column_stack((np.ones(n),t)))[0]
    basis = np.maximum(t[:,None] - t[knot],0.)
    basis = basis - q @ (q.T @ basis)
    basis /= np.maximum(np.linalg.norm(basis,axis=0),1.e-10)
    grid = PchipInterpolator(np.linspace(0.,1.,curves.shape[1]),curves.T)(t)
    return t[knot[np.argmax(basis.T @ grid, axis=0)]]


def source_data(x, group):
    g = group.sort_values('run')
    n = len(g)
    schedules = hist.schedules(n)
    optical = g.wear.to_numpy()
    boundaries = hist.labels(optical)[:,:2]
    first, second = boundaries.T
    t = np.linspace(0.,1.,n)
    prepared, responses = [], []
    for jitter in (0., -.055, .055):
        reference = np.clip(first+jitter,.07,.70)
        position = schedules[:,[0]]+(schedules[:,[-1]]-schedules[:,[0]])*(reference[:,None]+(1.-reference[:,None])*t)
        described = hist.describe(x[g.signal_row.to_numpy()],position)
        observed = hist.sample(optical[:,None],position)[:,:,0]
        curve = (observed-observed[:,[0]])/np.maximum(observed[:,[-1]]-observed[:,[0]],1.)
        kept = np.rint(np.linspace(0,n-1,17)).astype(int)
        prepared.append(described)
        responses.append(np.column_stack((second-reference,(second-reference)/(1.-reference),curve[:,kept])))
    return {k:np.vstack([v[k] for v in prepared]) for k in prepared[0]}, np.vstack(responses), boundaries


def descriptor(x,h,first):
    n = len(x)
    u = np.linspace(0.,1.,n)
    pos = (first[:,None] + (1.-first[:,None])*u)*(n-1)
    return hist.describe(x[np.argsort(h,kind='stable')],pos)


def regress(source,target,ys,first):
    result = {}
    y = np.vstack(ys)
    for mode in ('amplitude','shape'):
        ds = [v[mode] for v in source]
        slopes = np.stack([np.column_stack([damage.correlation(a,z[:,j]) for j in (0,1)])
                          for a,z in zip(ds,ys)])
        quality = np.maximum(np.min(slopes*np.sign(slopes.mean(0)),axis=0),0.).max(1)
        keep = np.argsort(quality,kind='stable')[-min(len(quality),96):]
        x = np.vstack(ds)[:,keep]
        center = np.median(x,axis=0)
        lo,hi = np.quantile(x,[.09,.91],axis=0)
        scale = np.maximum(hi-lo,1.e-6)
        x = hist.normalized_matrix(x,center,scale)
        xt = hist.normalized_matrix(target[mode][:,keep],center,scale)
        weight = np.ones(len(x))
        weight[::100] = 6.
        weight /= weight.sum()
        xm = weight @ x
        ym = weight @ y
        x -= xm
        # The maximum feature dimension is 96; solve once in primal coordinates.
        gram = x.T @ (weight[:,None]*x)
        xy = x.T @ (weight[:,None]*(y-ym))
        for reg in (.003,.035):
            coef = np.linalg.solve(gram+reg*x.shape[1]*np.eye(x.shape[1]),xy)
            pred = ym+(xt-xm) @ coef
            result[f'{mode}/{reg}/width'] = first+pred[:,0]
            result[f'{mode}/{reg}/share'] = first+(1.-first)*pred[:,1]
            result[f'{mode}/{reg}/bend'] = first+(1.-first)*one_bend(pred[:,2:])
    return {k:np.clip(v,.14,.93) for k,v in result.items()}


def proposals(views, table, fold, first, previous, current):
    first = np.atleast_1d(first).astype(float)
    n = len(fold.ids)
    anchor, last = previous
    current = np.broadcast_to(np.asarray(current,float),first.shape)
    result = {'base': current}
    widths, shares, betas = [],[],[]
    for g in (v for _,v in table.groupby('tool',sort=True)):
        b = hist.labels(g.sort_values('run').wear.to_numpy())[:,:2]
        width = b[0,1]-b[0,0]
        widths.append(width)
        shares.append(width/(1.-b[0,0]))
        x0 = b[:,0]-b[0,0]
        y0 = b[:,1]-b[0,1]
        beta = np.dot(x0,y0)/max(np.dot(x0,x0),1.e-8)
        betas.append(np.clip(beta,0.,1.))
    pooled_width=float(np.mean(widths))
    pooled_share=float(np.mean(shares))
    ref_width=last-anchor
    result.update({
        'geometry|source_width':first+pooled_width,
        'geometry|source_share':first+(1.-first)*pooled_share,
        'geometry|carry_width':first+ref_width,
        'geometry|carry_share':first+(1.-first)*ref_width/max(1.-anchor,.1),
        'geometry|covariance':last+np.mean(betas)*(first-anchor),
    })
    for name, observations, available in [('width',widths,np.ones_like(first)),('share',shares,1.-first)]:
        lo,hi = min(observations),max(observations)
        lower = first + available*lo
        upper = first + available*hi
        # Guarding a compressed stage, an expanded stage, and both can be tested
        # separately. Neither direction nor guard strength is set from a target label.
        result['guard|'+name+'_lower'] = np.maximum(current, lower)
        result['guard|'+name+'_upper'] = np.minimum(current, upper)
        result['guard|'+name+'_both'] = np.clip(current, lower, upper)
        slack = available*(hi-lo) + 4/n
        result['guard|'+name+'_uncertain'] = np.clip(current,lower-slack,upper+slack)
    for name,x in views.items():
        data = [source_data(x,g) for _,g in table.groupby('tool',sort=True)]
        target = descriptor(x[fold.ids],fold.ref['ht'],first)
        estimated = regress([v[0] for v in data],target,[v[1] for v in data],first)
        result.update({name+'|'+k:v for k,v in estimated.items()})
    return {k:np.clip(v,first+40/n,1.-40/n) for k,v in result.items()}


def choose(records,names):
    options = [('base',0.)]+[(k,s) for k in records[0][3] if k.split('|')[0] in names for s in (.5,1.)]
    errors = []
    for true, first, initial, bank in records:
        row = []
        for key,mix in options:
            b = initial+mix*(bank[key]-initial)
            deviation = abs(b-true)
            # The measured SVM output and the other sensor-only boundary proposals
            # on the same donor both count. One difficult donor cannot be outvoted.
            row.append(.5*deviation[0]+.5*np.mean(deviation[1:]))
        errors.append(row)
    err = np.asarray(errors)
    risk = .5*(err.mean(0)+err.max(0))
    width = 4/315.
    positions = np.flatnonzero((err-err[:,[0]]).max(0)<=width+1.e-9)
    best = positions[np.argmin(risk[positions])]
    weights = np.exp(-(risk[positions]-risk[positions].min())/width)
    groups = np.array([options[i][0].split('|')[0] for i in positions])
    for g in np.unique(groups):
        weights[groups==g] /= (groups==g).sum()
    weights /= weights.sum()
    return {'select':[(options[best],1.)], 'average':[(options[i],v) for i,v in zip(positions,weights)]}, {
        'choices':options,'source_errors':err.tolist(),'best':int(best),'admissible':positions.tolist(),'weights':weights.tolist()}
