"""Reconstruction of Algorithm 2, ideal one-layer statevectors and controls."""
from itertools import combinations, product
from time import perf_counter
import gzip
import json

import numpy as np

from blocks import OUT, endpoints, instances, partition, save, bootstrap

REFERENCE = (1., -.125)  # angles in multiples of pi
METHODS = ('arrival','exact','uniform','gibbs','prescribed','optimized')
POLICIES = ('index','conflict','full')


def costs(x, group):
    c, pairs = endpoints(x, group)
    for r in pairs:
        c += (r[:,:,0]/x['H'] + r[:,:,1]/x['S']).min(axis=1)
    return (c-c.min())/np.ptp(c) if np.ptp(c) else np.zeros_like(c)


def qaoa(d, beta, gamma):
    """Phase then independent X rotations, angles specified in units of pi."""
    psi = np.exp((-1j*np.pi*beta)*d) / np.sqrt(len(d))
    c, s = np.cos(np.pi*gamma), -1j*np.sin(np.pi*gamma)
    for k in range(len(d).bit_length()-1):
        view = psi.reshape(-1,2,1<<k)
        view[:] = c*view + s*view[:,::-1,:]
    return abs(psi)**2


def train(cases):
    grid = list(product([0,.5,1,1.5,2,3,4,6,8],[-.125,-.25,-.375,0,.125,.25]))
    trained = {}
    for b in (4,8):
        t = perf_counter()
        data = [costs(x,g) for x in (cases[str(i)] for i in range(8))
                for g in partition(x,b)]
        scores = [np.mean([qaoa(d,*angles) @ d for d in data]) for angles in grid]
        best = grid[int(np.argmin(scores))]
        trained[b] = dict(angles=best, grid=grid, scores=scores, seconds=perf_counter()-t)
        print('training',b,best,min(scores),flush=True)
    save('training',trained)
    return trained


def place(x, order, side):
    """Zero-based berth coordinates. Rectangles use half-open intervals."""
    a,p,s,w,H,S = (x[k] for k in ('a','p','s','w','H','S'))
    placed = []
    schedule = [None]*len(a)
    cost = 0
    for i in order:
        right = side[i]
        events = sorted({a[i]} | {end for _,end,_,_ in placed if end>a[i]})
        positions = ({S-s[i]} | {l-s[i] for _,_,l,_ in placed} if right else
                     {0} | {r for _,_,_,r in placed})
        positions = sorted((v for v in positions if 0<=v<=S-s[i]), reverse=bool(right))
        for t in events:
            if t+p[i] > H:
                return None
            active = [(l,r) for start,end,l,r in placed if start<t+p[i] and t<end]
            for v in positions:
                if all(v>=r or v+s[i]<=l for l,r in active):
                    break
            else:
                continue
            break
        else:
            return None
        placed.append((t,t+p[i],v,v+s[i]))
        schedule[i] = (t,v)
        cost += w[i]*(t+p[i]-a[i])
    return cost, schedule


def repair(x, codes):
    n = len(codes)
    order = sorted(range(n), key=lambda i:(codes[i]>>1,x['a'][i],-x['w'][i],i))
    side = [v&1 for v in codes]
    initial = best = place(x,order,side)
    swap = None
    for i,j in combinations(range(n),2):
        order[i],order[j] = order[j],order[i]
        result = place(x,order,side)
        order[i],order[j] = order[j],order[i]
        if result and (best is None or result[0]<best[0]):
            best, swap = result, (i,j)
    if not best:
        raise RuntimeError('No feasible trial')
    return dict(bits=codes, initial=initial[0] if initial else None,
                repaired=best[0], swap=swap, schedule=best[1])


def distribution(d, method, angles):
    if method=='exact':
        p = np.zeros_like(d)
        p[d.argmin()] = 1
    elif method=='gibbs':
        p = np.exp(-d)
    else:
        p = qaoa(d,*(REFERENCE if method=='prescribed' else angles))
    return p/p.sum()


def sample(x, groups, method, cdfs, uniforms):
    codes = [0]*len(x['a'])
    if method!='arrival':
        for k,group in enumerate(groups):
            z = (int(uniforms[k]*4**len(group)) if method=='uniform' else
                 int(np.searchsorted(cdfs[k],uniforms[k],side='right')))
            for i in reversed(group):
                codes[i] = z & 3
                z >>= 2
    return repair(x,codes)


def experiment(x, policy, method, angles, uniforms):
    t = perf_counter()
    b = {'single':1,'full':8}.get(policy,4)
    groups = partition(x,b,policy=='conflict')
    cdfs, tv, energy = [], [], []
    if method not in ('arrival','uniform'):
        for g in groups:
            d = costs(x,g)
            prob = distribution(d,method,angles)
            tv.append(abs(prob-1/len(d)).sum()/2)
            energy.append(prob@d)
            cdf = prob.cumsum()
            cdf[-1] = 1.
            cdfs.append(cdf)
    setup = perf_counter()-t
    t = perf_counter()
    if method in ('arrival','exact'):
        uniforms = uniforms[:1]
    draws = [sample(x,groups,method,cdfs,u) for u in uniforms]
    return dict(draws=draws, tv=tv, energy=energy, groups=groups,
                ms=1000*(setup+(perf_counter()-t)/len(draws)))


def summary(records):
    means = {}
    for key,record in records.items():
        means[key] = {}
        for name,entry in record.items():
            means[key][name] = np.mean([[d['initial'],d['repaired']]
                                         for d in entry['draws']],axis=0).tolist()
    return means


def comparisons(means):
    rows = [(g+'_optimized','arrival') for g in POLICIES]
    rows += [('full_optimized','full_'+m) for m in ('prescribed','uniform','gibbs')]
    rows.append(('conflict_optimized','index_optimized'))
    result = {}
    for a,b in rows:
        delta = [means[str(i)][a][1]-means[str(i)][b][1] for i in range(100,132)]
        result[a+' minus '+b] = [np.mean(delta), *bootstrap(delta)]
    return result


def main():
    cases = instances()
    records = {}
    for name in 'BRCW':
        uniforms = [np.random.default_rng(seed).random(10) for seed in range(30)]
        records[name] = {m:experiment(cases[name],'single',m,None,uniforms)
                         for m in METHODS[:-1]}
    print('Busan',summary(records),flush=True)
    print('TV',[np.mean(records[k]['prescribed']['tv']) for k in 'BRCW'],flush=True)
    trained = train(cases)
    for seed in range(100,132):
        key = str(seed)
        # Independent stream for sampling, separate from the instance generator.
        uniforms = np.random.default_rng([seed, 2026]).random((12,2))
        x = cases[key]
        rec = records[key] = dict(arrival=experiment(x,'index','arrival',None,uniforms))
        for policy in POLICIES:
            angles = trained[8 if policy=='full' else 4]['angles']
            for method in METHODS[1:]:
                rec[policy+'_'+method] = experiment(x,policy,method,angles,uniforms)
    with gzip.open(OUT/'schedules.json.gz','wt') as f:
        json.dump(records,f,allow_nan=False)
    means = summary(records)
    save('means',means)
    save('paired',comparisons(means))
    for key in means['100']:
        print(key,np.mean([means[str(i)][key] for i in range(100,132)],axis=0))


if __name__=='__main__':
    main()
