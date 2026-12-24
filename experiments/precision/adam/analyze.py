from pathlib import Path
import math,csv
def read(file):
 return [{k:(v if k=='arm' else float(v)) for k,v in x.items()} for x in csv.DictReader(open(file))]
rows=read('results.csv')+read('projected.csv')
ref=read('fp128_grokking_results.csv')
base={r['step']:r for r in rows if r['arm'] in ('shared','standard')}
for r in ref:
 if r['step'] in base: assert abs(r['va_acc_f32']-base[r['step']]['val_acc'])<=5.1e-7,(r['step'],r['va_acc_f32'],base[r['step']]['val_acc'])
print('baseline FP32 pilot matched:',sum(r['step'] in base for r in ref))
print('FP128 reference at end:',ref[-1]['va_loss_f128'])
for name in ['standard','balanced','projected','both']:
 a=[r for r in rows if r['arm']==name]
 if not a:continue
 assert all(a[0][k]==base[1400][k] for k in ('step','train_ce','val_ce','train_acc','val_acc'))
 assert [r['step'] for r in a]==list(range(1400,int(a[-1]['step'])+1,10))
 print(name,len(a),'last step',a[-1]['step'])
 print('first 100%',next((int(r['step']) for r in a if r['val_acc']==1),None))
 b=[x for x in a if x['step']>=1800]
 if b:
  print('min acc, peak train CE, peak val CE, max zeros, max residual after 1800:',min(x['val_acc'] for x in b),max(x['train_ce'] for x in b),max(x['val_ce'] for x in b),max(x['zero_targets'] for x in b),max(x['sum_abs_row_residual'] for x in b))
 print('last train CE, val CE, acc, zeros, residual, fraction of reference',*[a[-1][k] for k in ('train_ce','val_ce','val_acc','zero_targets','sum_abs_row_residual')],a[-1]['val_ce']/ref[-1]['va_loss_f128'])
