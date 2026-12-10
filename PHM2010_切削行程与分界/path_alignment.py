"""Infer monotone sensor correspondences between cutters, without target exposure or labels."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

import damage
from incumbent import ce


def ordered_view(x, h):
    order = np.argsort(h, kind='stable')
    v = gaussian_filter1d(x[order], 3., axis=0, mode='nearest')
    lo, median, hi = np.quantile(v.mean(1), [.08, .50, .92], axis=0)
    uncertainty = np.median(abs(x[:,0]-x[:,1]), axis=0)
    scale = np.maximum.reduce((hi-lo, uncertainty*.7, np.full(hi.shape, 1.e-5)))
    observed = np.clip((v-median)/scale, -3., 3.)
    spread = uncertainty/scale
    return observed.mean(1), spread, order


def anchors(records):
    # Comparability is assessed at the same SOURCE optical wear fraction.
    response, effect, scatter = [], [], []
    for seq, noise, wear, _ in records:
        y = (wear-wear.min())/max(wear.max()-wear.min(), 1.e-5)
        o = np.argsort(y)
        loc = np.searchsorted(y[o], np.linspace(.05, .95, 19)).clip(1, len(y)-2)
        resp = gaussian_filter1d(seq[o], 4., axis=0, mode='nearest')[loc]
        response.append(resp)
        effect.append(damage.correlation(seq, y))
        scatter.append(noise)
    effect = np.stack(effect)
    importance = np.maximum(np.min(effect*np.sign(effect.mean(0)), axis=0), 0.)**1.5
    if len(response) > 1:
        importance /= 1.+4*np.mean(abs(response[0]-response[1]), axis=0)
    importance /= .35+np.mean(scatter, axis=0)
    return importance


def path_marginals(cost, temperature, gap):
    # Gibbs distribution over all monotone paths. Forward and backward messages
    # include the current node; remove one copy of its cost when combining them.
    def forward(c):
        n, m = c.shape
        f = np.full((n+1, m+1), -np.inf)
        f[0,0] = 0.
        for diag in range(2, n+m+1):
            i = np.arange(max(1,diag-m), min(n,diag-1)+1)
            j = diag-i
            f[i,j] = -c[i-1,j-1]/temperature+np.logaddexp(
                f[i-1,j-1], np.logaddexp(f[i-1,j], f[i,j-1])-gap/temperature)
        return f[1:,1:]
    a = forward(cost)
    b = forward(cost[::-1,::-1])[::-1,::-1]
    log_p = a+b+cost/temperature
    probabilities = np.exp(log_p-logsumexp(log_p, axis=1, keepdims=True))
    nodes = np.arange(cost.shape[1])
    np.testing.assert_allclose(probabilities.sum(1), 1., atol=1.e-9)
    return probabilities, probabilities@nodes, float(-temperature*a[-1,-1]/len(a))


def estimate(data, source, ids, ref):
    sr = source.signal_row.to_numpy()
    wear, y = source.wear.to_numpy(), source.stage_code.to_numpy()
    records = []
    for idx in ref['source_rows']:
        seq, noise, o = ordered_view(data[sr[idx]], ref['hs'][idx])
        records.append((seq, noise, wear[idx][o], y[idx][o]))
    target, target_noise, _ = ordered_view(data[ids], ref['ht'])
    importance = anchors(records)/(.5+target_noise)
    selected = np.argsort(importance, kind='stable')[-min(48,len(importance)):]
    weights = np.sqrt((importance[selected]+1.e-6)/np.sum(importance[selected]+1.e-6))
    n = len(target)
    bins = np.rint(np.linspace(0,n-1,80)).astype(int)
    grid = np.rint(ce.geometry(n)[-1]*n).astype(int)
    scores, traces = {}, {}
    for mode in ('level','shape'):
        transfers = {k:[] for k in ('sharp','soft')}
        distances = {k:[] for k in transfers}
        for seq, _, optical, stage in records:
            src = seq[bins][:,selected]*weights
            dst = target[bins][:,selected]*weights
            cost = cdist(dst, src, 'sqeuclidean')
            if mode == 'shape':
                da = gaussian_filter1d(dst, 2., order=1, axis=0, mode='nearest')
                db = gaussian_filter1d(src, 2., order=1, axis=0, mode='nearest')
                diff = cdist(da, db, 'sqeuclidean')
                cost = cost/np.maximum(np.quantile(cost,.65),1.e-6) + .5*diff/np.maximum(np.quantile(diff,.65),1.e-6)
            cost /= max(np.quantile(cost,.65), 1.e-6)
            optical = (optical-optical.min())/max(optical.max()-optical.min(),1.e-7)
            values = np.column_stack((optical, stage < 1, stage < 2))
            sm = gaussian_filter1d(values.astype(float), 2., axis=0, mode='nearest')
            for name, temp, penalty in [('sharp', .035, .05), ('soft', .15, .12)]:
                probabilities, locations, distance = path_marginals(cost, temp, penalty)
                mapped = probabilities@sm[bins]
                aligned = np.stack([np.interp(np.arange(n), bins, a) for a in mapped.T], axis=1)
                transfers[name].append(aligned)
                distances[name].append(distance)
        for name, predicted in transfers.items():
            result = np.mean(predicted, axis=0)
            q = result[:,0]
            # The two source stage decisions can be transported directly; the
            # alternative finds the bends of the transported continuous optical curve.
            cumulative = np.vstack((np.zeros(2),np.cumsum(2*result[:,1:]-1.,axis=0)))
            transported = damage.stable(cumulative[grid[:,0],0]+cumulative[grid[:,1],1])
            shape = damage.stable(ce.projection(q[:,None]).ravel())
            for criterion, s in [('stage',transported),('bend',shape),('both',.5*(transported+shape))]:
                scores[f'{mode}/{name}/{criterion}'] = s
            traces[f'{mode}/{name}'] = dict(absolute_disagreement=float(np.mean(np.std(predicted,axis=0))),
                                              energy=distances[name], inferred_fraction=q.tolist(),
                                              stage_crossings=[int(np.sum(v>.5)) for v in result[:,1:].T])
    return scores, traces
