from analyze import rows,ref,math
from pathlib import Path
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="635" viewBox="0 0 1040 635" font-family="DejaVu Sans,sans-serif" fill="#16293d"><rect width="100%" height="100%" fill="#fcfcfa"/>']
def label(x,y,t,size=14,clr='#16293d',weight=400):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{clr}" font-weight="{weight}">{t}</text>')
label(42,46,'FP32 AdamW after step 1,400',29,weight=700)
label(42,76,'Validation cross-entropy on a logarithmic scale   /   seed 42   /   lower is better',17)
colors=['#bc4423','#8156ae','#007766','#23558a','#46535f']
names=['Original','Projection only','Target fix','Both','FP128 reference']
arms=['standard','projected','balanced','both','reference']
def x(t):return 96+(t-1400)*.55
def y(v):return 185-53*math.log10(v)
for j in range(8):
 yy=y(10**-j)
 out.append(f'<path d="M96 {yy}h880" stroke="#dbe1e3"/>')
 label(41,yy+5,'1' if j==0 else f'1e−{j}')
for i in range(1400,3001,200):
 label(x(i)-20,589,str(i))
for i,(c,name,arm) in enumerate(zip(colors,names,arms)):
 vals=[(r['step'],r['val_ce']) for r in rows if r['arm']==arm] if i<4 else [(r['step'],r['va_loss_f128']) for r in ref if r['step']>=1400]
 assert len(vals)==(17 if i==4 else 161)
 pts=' '.join(f'{x(t):.2f},{y(v):.2f}' for t,v in vals)
 a=[45,219,440,630,770][i]
 dash=['none','none','none','6 5','2 5'][i]
 out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-dasharray="{dash}" stroke-width="{2.8 if i!=2 else 4.5}"/><path d="M{a} 111h25" stroke="{c}" stroke-dasharray="{dash}" stroke-width="3"/>')
 label(a+32,116,name,15,c,600)
label(365,166,'2.37 at step 1,850',15,colors[0],600)
label(42,620,'FP32 runs share weights and Adam moments. The FP128 reference trained separately. Both fixes closely overlap.',14)
out.append('</svg>')
Path('validation.svg').write_text('\n'.join(out))
