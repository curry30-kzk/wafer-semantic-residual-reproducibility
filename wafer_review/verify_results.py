"""Check published comparisons from per-draw aggregate results. Python 3.9+."""
import csv
from pathlib import Path
from statistics import mean, stdev
from math import sqrt, isclose
ROOT = Path(__file__).resolve().parent
T9 = 2.262157162798205
CLASSES = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def by_seed(rows, **where):
    filtered = [r for r in rows if all(r[key] == str(val) for key,val in where.items())]
    filtered.sort(key=lambda r:int(r['seed']))
    assert [int(r['seed']) for r in filtered] == list(range(10)), where
    return filtered

def series(records, field, **filters):
    return [float(r[field]) for r in by_seed(records, **filters)]

def diff(a,b):
    return [x-y for x,y in zip(a,b)]

def equal(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        assert isclose(float(x),float(y),rel_tol=0,abs_tol=1e-7), (x,y)

def compare(label, score, ref):
    ds = diff(score,ref)
    delta=mean(ds)
    if label == 'Holdout, macro8 vs global':
        print(f'{label:<43} {mean(score):8.3f} {mean(ref):8.3f} {delta:+8.3f} [descriptive only]')
        return None
    half=T9*stdev(ds)/sqrt(len(ds))
    print(f'{label:<43} {mean(score):8.3f} {mean(ref):8.3f} {delta:+8.3f} [{delta-half:7.3f}, {delta+half:7.3f}]')
    return [delta,delta-half,delta+half]

def main():
    original=read('original_by_seed')
    performance=read('performance')
    conf=read('holdout_confusion')
    totals=read('holdout_overall_by_draw')
    controls=read('control_draws')
    paired=read('matched_controls')
    turnover=read('holdout_by_seed')
    print('Units are percentages and percentage points, or counts of maps.')
    print('Paired intervals vary the support draw and hold the query set fixed.')
    for k in (5,10):
        print(f'\n{k} labels per class                        Classwise   Other    Delta       95% CI')
        def original_macro(field):
            cols=[series(original,field,K=k,label=label) for label in CLASSES]
            return list(map(mean,zip(*cols)))
        compare('Original test, macro-F1 vs global',original_macro('classwise_F1'),original_macro('global_F1'))
        def test(m):
            return series(performance,'macro8',K=k,query='Test',model=m)
        compare('Matched test, macro-F1 vs visual',test('residual'),test('visual'))
        compare('Matched test, macro-F1 vs LP++',test('residual'),test('lpp'))
        def metrics(model):
            rows = [by_seed(conf,rule='on',K=k,model=model,actual=c) for c in CLASSES]
            scores = {s:[] for s in ['accuracy','macro7','macro8','TP','FP']}
            for seed in range(10):
                a = [[int(r[seed][c]) for c in CLASSES] for r in rows]
                n = list(map(sum,a))
                assert n==[2336,95,1843,5164,1048,167,272,1] and sum(n)==10926
                p = list(map(sum,zip(*a)))
                per_class = [200*a[i][i]/(n[i]+p[i]) for i in range(8)]
                scores['accuracy'].append(100*sum(a[i][i] for i in range(8))/sum(n))
                scores['macro7'].append(mean(per_class[:7]))
                scores['macro8'].append(mean(per_class))
                scores['TP'].append(a[6][6])
                scores['FP'].append(p[6]-a[6][6])
            for f in ['accuracy','macro7','macro8']:
                equal(scores[f],series(totals,f,K=k,model=model,rule='on'))
            return scores
        cw,global_scores = metrics('classwise'),metrics('shared')
        for key in ['accuracy','macro7','macro8','TP','FP']:
            compare('Holdout, '+key+' vs global',cw[key],global_scores[key])
        def rank(m,field):
            return series(controls,field,K=k,name=m)
        for B in [109,218,546,1092]:
            key='B'+str(B)
            cv=rank('classwise',key)
            gv=rank('global',key)
            equal(cv,series(turnover,'cw_hits',K=k,slots=B))
            equal(gv,series(turnover,'global_hits',K=k,slots=B))
            equal(diff(cv,gv),diff(series(turnover,'enter',K=k,slots=B),series(turnover,'exit',K=k,slots=B)))
            for name in ['global','visual','scratch_fixed_gate','scratch_learned']:
                vals=compare('Hits at '+str(B)+' vs '+name,cv,rank(name,key))
                matching=[r for r in paired if r['K']==str(k) and r['rule']=='on' and r['method']==name and r['metric']==key]
                assert len(matching)==1
                equal(vals,[matching[0][col] for col in ('diff','lo','hi')])
        compare('Hits at 546 vs fixed scratch, fallback off',rank('no_gate','B546'),rank('scratch_fixed','B546'))
    print('\nChecks passed. No model training or hyperparameter selection was performed.')

if __name__ == '__main__':
    main()
