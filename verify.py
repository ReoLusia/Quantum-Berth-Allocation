"""Independent schedule checks and comparison with printed values. Run last."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def load(name):
    return json.loads((OUT/(name+'.json')).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(x, schedule):
    """Rasterize occupied hours and metres, independently of the event scheduler."""
    quay = np.zeros((x['H'],x['S']), dtype=bool)
    check(len(schedule)==len(x['a']), 'Incomplete schedule')
    total = 0
    for i,(t,y) in enumerate(schedule):
        end, edge = t+x['p'][i], y+x['s'][i]
        check(x['a'][i]<=t and end<=x['H'] and 0<=y and edge<=x['S'], 'Out of bounds')
        check(not quay[t:end,y:edge].any(), 'Overlapping rectangles')
        quay[t:end,y:edge] = True
        total += x['w'][i]*(end-x['a'][i])
    return total


def main():
    cases, family, bounds, means, pairs, training = map(load,
        ['instances','controlled','bounds','means','paired','training'])
    with gzip.open(OUT/'schedules.json.gz','rt') as f:
        runs = json.load(f)
    keys = list(map(str,range(100,132)))
    check(set(runs)==set(keys+list('BRCW')), 'Instance list')
    counts = [0,0]
    for k,methods in runs.items():
        for name,item in methods.items():
            draws = item['draws']
            deterministic = name=='arrival' or name.endswith('exact')
            check(len(draws)==(1 if deterministic else (12 if k.isdigit() else 30)), 'Replicates')
            for row in draws:
                check(validate(cases[k],row['schedule'])==row['repaired']<=row['initial'],
                      'Invalid cost or worsening repair')
                counts[int(k.isdigit())] += 1
            avg = np.mean([[r['initial'],r['repaired']] for r in draws],axis=0)
            np.testing.assert_allclose(avg, means[k][name], atol=1e-10,rtol=0)
    check(counts==[368,4736], 'Draw counts')
    for v in bounds.values():
        for policy in v['groups']:
            check(abs(v[policy]-v['processing'])<1e-6,'Unexpected block value')
    check(all(bounds[k]['threshold']>bounds[k]['length']>bounds[k]['processing'] for k in keys),
          'Occupancy ordering')
    rows = []

    def compare(table, label, fields, reference, values, digits):
        for field,target,z in zip(fields.split(), reference, values, strict=True):
            status = 'match' if abs(float(z)-target)<=.5*10**(-digits)+1e-9 else 'different'
            rows.append([table,label,field,target,format(z,'.10f'),status])

    targets = [[3,3,3.2778,4],[3,3.1818,3.4545,6],
               [4,4,4.370,6],[4,4.364,4.606,10],[6,6,6.370,12],[6,6.545,6.788,21],
               [8,8,8.741,20],[8,8.727,9.212,36],[10,10,10.741,30],[10,10.909,11.394,55]]
    labels = [f'{n}-{s}' for n in (3,4,6,8,10) for s in (5,6)]
    for label,ref in zip(labels,targets):
        small = label.startswith('3-')
        compare('V' if small else 'VI',label,'b1 b2 b4_or_full primal',
                ref,family[label],4 if small else 3)
    for k,target in zip([*'BRCW','test'],[[104,104,104],[104,112.98,118.65],
            [104,155.66,161.39],[194,287.19,294.48],[87.53,136.79,143.58]]):
        vals = np.mean([[bounds[i][j] for j in ('index','length','threshold')]
                        for i in (keys if k=='test' else [k])],axis=0)
        compare('VII',k,'block length threshold',target,vals,2)
    diff = np.array([bounds[k]['threshold']-bounds[k]['length'] for k in keys])
    rng = np.random.default_rng(2026)
    samples = [rng.choice(diff[r::2],size=(10000,16)) for r in (0,1)]
    ci = np.percentile(np.hstack(samples).mean(1),[2.5,97.5])
    compare('VII text','threshold gain','mean lower upper',[6.79,4.86,8.82],[diff.mean(),*ci],2)
    for m,ref in dict(arrival=[104,133,226,399,104,126,182,325],
            exact=[104,133,226,399,104,126,182,325],
            uniform=[104.2,152.5,237.3,425,104,128.6,187.2,346.1],
            gibbs=[104.1,144.8,226.6,411.1,104,128.3,181.3,340.6],
            prescribed=[104.2,148.3,229.3,418.3,104,127.8,183.6,344.8]).items():
        compare('IX',m,'B R C W B_repaired R_repaired C_repaired W_repaired',ref,
                [means[k][m][j] for j in (0,1) for k in 'BRCW'],1)
    compare('IX text','TV','B R C W',[.0052,.019,.0179,.0137],
            [np.mean(runs[k]['prescribed']['tv']) for k in 'BRCW'],4)
    for b,beta in [('4',1.5),('8',3)]:
        entry = training[b]
        check(entry['grid'][np.argmin(entry['scores'])]==entry['angles'],'Incorrect grid selection')
        compare('Training',b,'beta/pi gamma/pi',[beta,-.25],entry['angles'],4)
    refs = [[205.94,173.31],[205.16,173.81],[217.16,178.28],[211.25,176.48],[204.89,173.80],
            [201.19,172.84],[204.81,174.03],[214.64,177.60],[211.91,176.51],[206.52,174.01],
            [202.03,173.54],[203.56,174.94],[215.56,177.51],[212.99,177.75],[209.05,175.47],
            [201.29,172.82]]
    names = ['arrival']+[p+'_'+m for p in ('index','conflict','full')
                         for m in ('exact','uniform','gibbs','prescribed','optimized')]
    for m,ref in zip(names,refs):
        compare('X',m,'initial repaired',ref,np.mean([means[k][m] for k in keys],axis=0),2)
    for p,ref in zip(('index','conflict','full'),[[.236,.062,.759],[.236,.062,.758],[.336,.060,.898]]):
        vals = [np.mean([runs[k][p+'_'+m][stat] for k in keys])
                for m,stat in [('prescribed','energy'),('optimized','energy'),('optimized','tv')]]
        compare('X text',p,'energy_ref energy_opt TV_opt',ref,vals,3)
    targets = [[-.47,-2.14,1.02],[.23,-1.32,1.82],[-.49,-1.87,.76],[-2.66,-4.33,-.79],
               [-4.69,-6.95,-2.60],[-4.93,-6.93,-3.05],[.70,-.08,1.63]]
    for (label,values),ref in zip(pairs.items(),targets,strict=True):
        a,b = label.split(' minus ')
        delta = np.array([means[k][a][1]-means[k][b][1] for k in keys])
        rng = np.random.default_rng(2026)
        rep = np.hstack([rng.choice(delta[r::2],size=(10000,16)) for r in (0,1)])
        np.testing.assert_allclose(values,[delta.mean(),*np.percentile(rep.mean(1),[2.5,97.5])])
        compare('XI',label,'mean lower upper',ref,values,2)
    with (OUT/'comparison.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['table','row','field','manuscript','reconstruction','status'])
        w.writerows(rows)
    with (OUT/'scheduling.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['method','initial_mean','repaired_mean','median_ms','wins_vs_arrival',
                    'ties_vs_arrival','losses_vs_arrival'])
        for name in names:
            delta = np.array([means[k][name][1]-means[k]['arrival'][1] for k in keys])
            avg = np.mean([means[k][name] for k in keys],axis=0)
            w.writerow([name,*avg,np.median([runs[k][name]['ms'] for k in keys]),
                        sum(delta<0),sum(delta==0),sum(delta>0)])
    print('Valid final schedules (Busan, test):', counts)
    for table in dict.fromkeys(r[0] for r in rows):
        group = [r for r in rows if r[0]==table]
        print(table, sum(r[-1]=='match' for r in group),'of',len(group),'within rounding')
    print('See results/comparison.csv for discrepancies.')


if __name__=='__main__':
    main()
