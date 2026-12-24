const src=require('fs').readFileSync('report.html','utf8').split('<script>')[1].split('</script>')[0]
const els={seed:{value:"all"},metric:{value:"va_acc"},step:{value:300},readout:{},plot:{}},document={getElementById:x=>els[x],querySelectorAll:()=>[]}
eval(src)
console.log(els.readout.innerHTML)
for(let seed of ['all',...Array.from({length:10},(_,i)=>''+(i+1043))])for(let m of ['va_acc','tr_acc','va_ce','tr_ce','grad_norm','obj','secant_curvature','fevals','alpha']){
els.seed.value=seed;els.metric.value=m;els.metric.onchange()
if(/NaN|Infinity|undefined/.test(els.plot.innerHTML)||!els.readout.innerHTML.includes("FP64"))throw Error(m)
}
console.log("All 99 chart views generated successfully")
