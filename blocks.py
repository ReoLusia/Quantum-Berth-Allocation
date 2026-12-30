"""Reconstructed block dual separation and occupancy bounds (Tables V–VII)."""
from itertools import product
from pathlib import Path
import json
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def save(name, data):
    with (OUT / (name + ".json")).open("w") as f:
        json.dump(data, f, indent=1, allow_nan=False)


def instances():
    cases = {}
    for k, name in enumerate(("B", "R", "C", "W")):
        a = [0, 10, 5, 6, 21, 11, 27, 18, 59, 41]
        cases[name] = dict(a=[x // 4 if k >= 2 else x for x in a],
                           p=[7,4,11,11,6,17,12,23,4,9],
                           s=[209,182,242,245,197,295,249,350,180,225],
                           w=[1,2,1,2,1,3,1,2,1,3] if k == 3 else [1]*10,
                           S=700 if k else 1500, H=160 if k else 72)
    for seed in [*range(8), *range(100,132)]:
        rng = np.random.default_rng(seed)
        a = rng.integers(0, 4 if seed % 2 else 17, 8).tolist()
        p = rng.integers(2, 10, 8).tolist()
        cases[str(seed)] = dict(a=a, p=p, s=rng.integers(25,76,8).tolist(),
                                w=rng.integers(1,4,8).tolist(), S=100, H=max(a)+sum(p))
    return cases


def partition(x, b=4, conflict=False):
    a, p, s = x['a'], x['p'], x['s']
    left = list(range(len(a)))
    groups = []

    def score(i, j):
        overlap = max(0, min(a[i]+p[i], a[j]+p[j])-max(a[i],a[j]))
        return overlap * (1 + (s[i]+s[j] > x['S']))

    while left:
        group = []
        while left and len(group) < b:
            i = max(left, key=lambda i: sum(score(i,j) for j in (group or left)
                                             if j != i)) if conflict else left[0]
            group.append(i)
            left.remove(i)
        groups.append(sorted(group))
    return groups


def endpoints(x, group):
    """Lexicographic (t0,r0,t1,r1,...). External copies minimize per relation."""
    a,p,s,w,H,S = (x[k] for k in ('a','p','s','w','H','S'))
    codes = np.arange(4**len(group))
    u, v = {}, {}
    cost = np.zeros(len(codes))
    for k,i in enumerate(group):
        q = (codes >> (2*(len(group)-1-k))) & 3
        u[i] = a[i] + (H-p[i]-a[i])*(q >> 1)
        v[i] = (S-s[i])*(q & 1)
        cost += w[i]*(p[i]+u[i]-a[i])

    def relations():
        for i in group:
            for j in range(i+1,len(a)):
                pairs = []
                for sig,delta in product(range(2), repeat=2):
                    uj = u.get(j, a[j]+(H-p[j]-a[j])*sig)
                    vj = v.get(j, (S-s[j])*delta)
                    xi = sig ^ delta
                    g = 1-xi+(2*sig-1)*(u[i]-uj+p[i]*(1-delta)-p[j]*delta)
                    h = xi+(2*delta-1)*(v[i]-vj+s[i]*sig-s[j]*(1-sig))
                    pairs.append((g,h))
                yield np.array(pairs).transpose(2,0,1)
    return cost, relations()


def block_bound(x, group):
    base, relations = endpoints(x, group)
    residual = np.array(list(relations))
    m = len(residual)
    if not m:
        return float(base.min())
    cap = x['H'] * sum(x['w'][i] for i in group)
    lam = np.zeros((m,2))
    upper = cap
    cuts, rhs = [], []
    for _ in range(2000):
        terms = np.einsum('mkrd,md->mkr', residual, lam)
        values = base + terms.min(axis=2).sum(axis=0)
        if upper - values.min() < 1e-7:
            return float(upper)
        for k in values.argsort()[:16]:
            if upper - values[k] < 1e-7:
                break
            choice = terms[:,k,:].argmin(axis=1)
            row = residual[np.arange(m),k,choice,:].ravel()
            cuts.append([*(-row),1])
            rhs.append(base[k])
        lp = linprog([0]*(2*m)+[-1], A_ub=cuts, b_ub=rhs,
                     bounds=[(0,None)]*(2*m)+[(None,cap)],
                     options={'primal_feasibility_tolerance':1e-9})
        if not lp.success:
            raise RuntimeError(lp.message)
        upper, lam = lp.x[-1], lp.x[:-1].reshape(m,2)
    raise RuntimeError("Separation did not converge")


def dual(x, groups):
    return sum(block_bound(x,g) for g in groups)


def occupancy(x, thresholds):
    a,p,s,w,H,S = (x[k] for k in ('a','p','s','w','H','S'))
    lengths = sorted(set(s)) if thresholds else []
    n = len(a)
    rows, cols, data, obj = [], [], [], []
    for i in range(n):
        for t in range(a[i], H-p[i]+1):
            j = len(obj)
            obj.append(w[i]*(t+p[i]-a[i]))
            rows.append(i)
            cols.append(j)
            data.append(1)
            for k,d in enumerate([0]+lengths):
                if d > s[i]:
                    break
                rows.extend(range(n+k*H+t,n+k*H+t+p[i]))
                cols.extend([j]*p[i])
                data.extend([1 if d else s[i]]*p[i])
    rhs = np.repeat([S]+[S//d for d in lengths],H)
    A = coo_matrix((data,(rows,cols)),shape=(n+len(rhs),len(obj))).tocsr()
    lp = linprog(obj,A_ub=A[n:],b_ub=rhs,A_eq=A[:n],b_eq=np.ones(n))
    if not lp.success:
        raise RuntimeError(lp.message)
    return lp.fun


def bootstrap(values):
    """Rows in test seed order. Resample even and odd seeds independently."""
    rng = np.random.default_rng(2026)
    idx = np.concatenate([2*rng.integers(0,16,(10000,16))+r for r in range(2)],axis=1)
    draws = np.asarray(values)[idx].mean(axis=1)
    return np.percentile(draws,[2.5,97.5],axis=0).tolist()


def main():
    cases = instances()
    save('instances', cases)
    family = {}
    for n,s in product([3,4,6,8,10],[5,6]):
        x = dict(a=[0]*n, p=[1]*n, s=[s]*n, w=[1]*n, S=10, H=n)
        row = [dual(x,partition(x,b)) for b in [1,2,4]]
        row.append(sum(1+i//(10//s) for i in range(n)))
        family[f'{n}-{s}'] = row
    save('controlled', family)
    print(family, flush=True)
    results = {}
    for key,x in cases.items():
        if key.isdigit() and int(key)<100:
            continue
        groups = dict(index=partition(x), conflict=partition(x,4,True))
        if not key.isdigit():
            groups.update(single=partition(x,1), double=partition(x,2))
        record = dict(groups=groups, processing=sum(i*j for i,j in zip(x['p'],x['w'])), ms={})
        for name in [*groups,'length','threshold']:
            t = time.perf_counter()
            record[name] = dual(x,groups[name]) if name in groups else occupancy(x,name=='threshold')
            record['ms'][name] = 1000*(time.perf_counter()-t)
        results[key] = record
    save('bounds',results)
    vals = np.array([[results[str(i)][k] for k in ['index','conflict','length','threshold']]
                     for i in range(100,132)])
    print(vals.mean(0),bootstrap(vals[:,3]-vals[:,2]))


if __name__ == '__main__':
    main()
