"""Summarize paired FP32 vs FP64 runs. Uses only Python's standard library."""
from pathlib import Path
import math,csv,hashlib,statistics,sys,json
from statistics import median,mean
root=Path(__file__).resolve().parent
def read_seed(seed):
    file=root/f'trials/{seed}.csv'
    a=list(csv.DictReader(file.open()))
    assert len(a)==802
    ret={}
    for p in ['FP32','FP64']:
        r=[{k:float(v) for k,v in x.items() if k!='precision'} for x in a if x['precision']==p]
        assert [x['step'] for x in r]==list(range(401))
        assert all(math.isfinite(v) for x in r for v in x.values())
        assert all(x['fevals']<y['fevals'] and x['obj']>=y['obj'] for x,y in zip(r,r[1:]))
        for x in r:
            for k,n in [('tr_acc',3763),('va_acc',5646)]:
                assert 0<=x[k]<=1 and abs(round(x[k]*n)-x[k]*n)<1e-8
        ret[p]=r
    return ret
def hit(r,n=1,level=.10):
    return next((i for i in range(len(r)-n+1) if all(x['va_acc']>=level for x in r[i:i+n])),None)
def summary(seed,p,r):
    h=hit(r)
    return dict(seed=seed,precision=p,step10=h,eval10=int(r[h]['fevals']) if h is not None else None,
      time10_s=round(r[h]['elapsed_s'],4) if h is not None else None,sustain10=hit(r,5),
      step5=hit(r,1,.05),step15=hit(r,1,.15),train_acc400=r[-1]['tr_acc'],val_acc400=r[-1]['va_acc'],
      train_loss400=r[-1]['tr_ce'],val_loss400=r[-1]['va_ce'],obj400=r[-1]['obj'],
      grad_norm400=r[-1]['grad_norm'],grad_norm_min=min(x['grad_norm'] for x in r),
      curvature_median=median(x['secant_curvature'] for x in r[1:] if x['alpha']>0),
      fevals=int(r[-1]['fevals']),wolfe_misses=sum(x['strong_wolfe']==0 for x in r),
      backtracks=int(r[-1]['ls_fails']),skips=int(r[-1]['sy_skips']),resets=int(r[-1]['dir_resets']),
      stalls=sum(x['alpha']==0 for x in r[1:]),seconds=round(r[-1]['elapsed_s'],3))
def sign_test(d):
    n=sum(v!=0 for v in d); w=sum(v<0 for v in d); l=n-w
    return (w,l,len(d)-n,min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n))
def save(name,rows):
    with (root/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
def analyze():
    pairs=[];summaries=[]; combined=[]; hashes=[]
    live=(root/"trials/1042.csv.init").exists()
    for seed in range(1043,1053):
        prefix=root/f'trials/{seed}'
        if live:
            row={'seed':seed}
            for suffix in ['train','val','init']:
                b=prefix.with_suffix('.csv.'+suffix).read_bytes()
                row[suffix]=hashlib.sha256(b).hexdigest()
            hashes.append(row)
        a=read_seed(seed)
        u,v=[summary(seed,p,r) for p,r in a.items()]
        summaries.extend([u,v])
        pairs.append((u,v))
        combined.extend({'seed':seed,**r} for r in csv.DictReader(prefix.with_suffix('.csv').open()))
        print(seed,'step10',u['step10'],v['step10'],'eval10',u['eval10'],v['eval10'],'sustain',u['sustain10'],v['sustain10'],'final %.2f %.2f'%(100*u['val_acc400'],100*v['val_acc400']))
    if live:
        assert len({x['init'] for x in hashes})==len(hashes)
        for k in ('train','val'):
            assert len({x[k] for x in hashes})==1
            assert hashes[0][k]==hashlib.sha256((root/f'trials/1042.csv.{k}').read_bytes()).hexdigest()
        save('inputs.csv',hashes)
    save('summary.csv',summaries)
    save('all_steps.csv',combined)
    for k in ("step10","sustain10"):
        decisive=[(401 if a[k] is None else a[k])-(401 if b[k] is None else b[k]) for a,b in pairs]
        print(k,'all pairs (FP32 first, FP64 first, unresolved/tied, sign p)', sign_test(decisive))
    print("Remaining paired differences and sign counts use only pairs with both endpoints observed. Sign counts give FP32 lower, FP64 lower, tied, two-sided p.")
    for k in summaries[0]:
        if k in ['seed','precision']:continue
        d=[u[k]-v[k] for u,v in pairs if u[k] is not None and v[k] is not None]
        if not d:continue
        print(k,'medians %.6g %.6g'%tuple(median(s[k] for s in ss if s[k]!=None) for ss in zip(*pairs)), 'paired median %.6g mean %.6g'% (median(d),mean(d)), 'sign',sign_test(d))
if __name__=='__main__':analyze()
