import csv,math
from pathlib import Path
base=Path(__file__).parent
groups={}
for file in ['results','control']:
 for r in csv.DictReader(open(base/f'lbfgs_{file}.csv')):
  name=r.pop('precision') if file=='results' else 'FP32 + wider sums'
  r.pop('precision',None)
  groups.setdefault(name,[]).append({k:float(v) for k,v in r.items()})
assert len(groups)==4
out=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="555" viewBox="0 0 960 555" font-family="DejaVu Sans,sans-serif" fill="#192d40"><rect width="100%" height="100%" fill="white"/>']
def label(x,y,s,size=14):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
label(30,40,'Validation accuracy on addition modulo 97',26)
label(30,68,'L-BFGS  /  SiLU  /  seed 42  /  5,646 held-out examples  /  20-step checkpoints',15)
for i in range(7):
 y=460-i*55
 label(22,y+5,str(i*5)+'%')
 out.append(f'<path d="M75 {y}H920" stroke="#dee6eb"/>')
for i in range(9):label(66+105*i,485,i*50)
for j,(name,rows) in enumerate(groups.items()):
 assert [r['step'] for r in rows]==list(range(0,401,20))
 assert all(math.isfinite(v) for r in rows for v in r.values())
 assert all(a['obj']>=b['obj'] for a,b in zip(rows,rows[1:]))
 c=['#3751b6','#be500b','#008165','#a43381'][j]
 pts=' '.join(f"{75+r['step']*2.1},{460-r['va_acc']*1100}" for r in rows)
 out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"/>')
 x=72+193*j
 out.append(f'<rect x="{x}" y="91" width="18" height="5" fill="{c}"/>')
 label(x+26,99,name)
 print(name,rows[0]['obj'],next((r['step'] for r in rows if r['va_acc']>=.1),None),rows[-1]['va_acc'],rows[-1]['va_ce'],rows[-1]['fevals'],rows[-1]['ls_fails'])
label(30,530,'FP32 + wider sums uses FP64 to accumulate sample losses and the L2 penalty. All training runs use λ = 0.001.',14)
out.append('</svg>')
(base/'lbfgs_accuracy.svg').write_text('\n'.join(out))
