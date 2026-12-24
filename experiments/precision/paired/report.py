from analyze import *
data={}
for seed in range(1043,1053):
    if (root/f'trials/{seed}.csv').exists():data[seed]=read_seed(seed)
def comparison(pair):
    return [hit(r) for r in pair.values()]
pairs=[comparison(p) for p in data.values()]
n=len(pairs)
wins=sum(x is not None and (y is None or x<y) for x,y in pairs)
losses=sum(y is not None and (x is None or y<x) for x,y in pairs)
both=[y-x for x,y in pairs if x!=None and y!=None]
pvalue=sign_test([-1]*wins+[1]*losses)[-1]
fmt=lambda x: str(x) if x!=None else '>400'
pct=lambda x: f'{x*100:.2f}%'
rows=[]
for seed,pair in data.items():
    u,v=pair.values()
    x,y=comparison(pair)
    diff=f'{y-x:+}' if x!=None and y!=None else '—'
    vals=(seed,fmt(x),fmt(y),diff,fmt(int(u[x]['fevals']) if x!=None else None),fmt(int(v[y]['fevals']) if y!=None else None),pct(u[-1]['va_acc']),pct(v[-1]['va_acc']))
    rows.append('<tr data-id="%d">'%seed+''.join(f'<td>{x}</td>' for x in vals)+'</tr>')
metrics={'va_acc':'Validation accuracy','tr_acc':'Training accuracy','va_ce':'Validation cross-entropy','tr_ce':'Training cross-entropy','grad_norm':'Gradient norm','obj':'Training objective','secant_curvature':'Secant curvature','fevals':'Function evaluations','alpha':'Step length'}
series={k:{p:{m:[round(z[m],9) for z in r] for m in metrics} for p,r in pair.items()} for k,pair in data.items()}
intro=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Precision and learning time | crtblas</title>
<style>
*{{box-sizing:border-box}}body{{background:#f6f7f5;color:#142938;margin:0;font:16px/1.5 system-ui,sans-serif}}main{{max-width:1000px;padding:4vw 3vw;margin:auto}}h1{{font-size:clamp(26px,4vw,45px);line-height:1.13;letter-spacing:-.04em;margin:12px 0}}h2{{letter-spacing:-.025em;font-size:23px;margin:0 0 8px}}p{{max-width:75ch}}small,footer,aside{{color:#425969}}header{{color:#316261;font-size:13px;font-weight:650;letter-spacing:.09em}}section{{background:white;border:1px solid #dfe5e5;padding:clamp(12px,2.4vw,26px);border-radius:13px;margin:22px 0}}.summary{{display:flex;flex-wrap:wrap;gap:4vw;margin:22px 0}}strong{{display:block;font-size:33px;font-weight:600;letter-spacing:-.04em}}.a{{color:#007467}}.b{{color:#9e4917}}.bar{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}}select{{background:#fff;border:1px solid #bac8cb;padding:7px;border-radius:6px;color:inherit;font:inherit}}svg{{display:block;width:100%;margin:12px 0}}input{{width:100%;accent-color:#26394e}}#readout{{font-variant-numeric:tabular-nums;font-weight:600}}table{{border-collapse:collapse;width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}th,td{{padding:7px 8px;border-bottom:1px solid #e8eded}}th{{font-size:13px}}td:first-child,th:first-child{{text-align:left}}tbody tr{{cursor:pointer}}tbody tr:hover,.picked{{background:#eaf3f1}}aside,footer{{font-size:14px;margin:10px 0}}.scroll{{overflow:auto}}
</style>
<main><header>CRTBLAS &nbsp; / &nbsp; L-BFGS &nbsp; / &nbsp; MODULAR ADDITION</header>
<h1>Which run reached 10% accuracy first?</h1>
<p>Each pair started from the same weights and used the same 5,646 validation examples. We measured the first training step at or above 10% validation accuracy.</p>
<div class="summary"><div><strong class="a">{wins} / {n}</strong>FP32 earlier</div><div><strong class="b">{losses} / {n}</strong>FP64 earlier</div><div><strong>{n-wins-losses}</strong>Tied or unresolved</div></div>
<section><h2>Training trajectories</h2>
<div class="bar"><label>Seed <select id="seed"><option value="all">Median by step</option>{''.join(f'<option>{k}</option>' for k in data)}</select></label>
<select id="metric" aria-label="Metric">{''.join(f'<option value="{k}">{v}</option>' for k,v in metrics.items())}</select></div>
<svg id="plot" viewBox="0 0 880 320" role="img" aria-label="FP32 and FP64 values by training step"></svg>
<input type="range" min="0" max="400" value="300" id="step" aria-label="Training step">
<div id="readout" class="bar"></div>
<aside>Move the slider to inspect a step. The median curve combines seeds at each step. Its crossing can differ from the median of the individual crossing times.</aside></section>
<section><h2>Paired results</h2><aside>Select a row to inspect that seed. A positive lead means FP32 reached the target earlier. Evaluations count training objective and gradient calls.</aside>
<div class="scroll"><table><thead><tr><th>Seed</th><th class="a">FP32 step</th><th class="b">FP64 step</th><th>FP32 lead</th><th>FP32 evals</th><th>FP64 evals</th><th>FP32 final</th><th>FP64 final</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<aside>Final accuracy is measured at step 400. A value above 400 indicates that the threshold was not reached. Two-sided sign test on decisive pairs, p = {pvalue:.4g}.</aside></section>
<footer>FP32 uses CPU OpenMP. FP64 uses Vulkan FAST on an RTX 4070 Ti SUPER. This comparison combines precision and backend. All pairs use split seed 42, full batches, SiLU, L2 coefficient 0.001 and L-BFGS history 50. The pilot seed is excluded. Secant curvature is sᵀy / sᵀs for accepted steps.</footer></main>
<script>const raw={json.dumps(series,separators=(',',':'))};
"""
js=(root/'plot.js').read_text()
(root/'report.html').write_text(intro+js+'</script></html>')
