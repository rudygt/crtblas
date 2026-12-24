const el=x=>document.getElementById(x);
const med=v=>{v.sort((a,b)=>a-b);return (v[Math.floor(v.length/2)]+v[Math.floor((v.length-1)/2)])/2};
let m,lines,scale;
function refresh(){
 m=el('metric').value;
 const seed=el('seed').value;
 document.querySelectorAll('tbody tr').forEach(t=>t.classList.toggle('picked',t.dataset.id===seed));
 lines=['FP32','FP64'].map(p=>seed==='all'?Array.from({length:401},(_,i)=>med(Object.values(raw).map(r=>r[p][m][i]))):raw[seed][p][m]);
 const max=Math.max(...lines.flat(),m==='va_acc'?.1:.000001);
 scale=v=>286-v/max*258;
 plot()
}
function plot(){
 const fmt=v=>m.endsWith('acc')?(v*100).toFixed(2)+'%':Number(v.toPrecision(4)).toString();
 const step=Number(el('step').value),x=i=>76+1.95*i;
 let s='<g font-size="15" fill="#435a6b">';
 for(let k=0;k<=4;k++){
   let y=286-k*64.5;
   s+='<path stroke="#e1e6e9" d="M76 '+y+'h780"/><text x="68" text-anchor="end" y="'+(y+5)+'">'+fmt(64.5*k/(286-scale(1)))+'</text>';
 }
 for(let i=0;i<=400;i+=50)s+='<text x="'+x(i)+'" y="310" text-anchor="middle">'+i+'</text>';
 if(m==='va_acc')s+='<path d="M76 '+scale(.10)+'h780" stroke="#667585" stroke-dasharray="3,5"/><text x="82" y="'+(scale(.10)-6)+'">10%</text>';
 s+='</g><path stroke="#546577" d="M'+x(step)+' 20V286"/>';
 lines.forEach((v,j)=>{
   const c=['#007467','#b0541b'][j];
   s+='<polyline stroke="'+c+'" fill="none" stroke-width="2.4" points="'+v.map((a,i)=>x(i).toFixed(2)+','+scale(a).toFixed(2)).join(' ')+'"/><circle cx="'+x(step)+'" cy="'+scale(v[step])+'" r="5" stroke="white" fill="'+c+'"/>';
 });
 el('plot').innerHTML=s;
 el('readout').innerHTML='<span>Step '+step+'</span><span class="a">FP32 &nbsp; '+fmt(lines[0][step])+'</span><span class="b">FP64 &nbsp; '+fmt(lines[1][step])+'</span>';
}
el('seed').onchange=el('metric').onchange=refresh;
el('step').oninput=plot;
el('plot').onpointermove=e=>{const box=el('plot').getBoundingClientRect();el('step').value=Math.round(((e.clientX-box.left)*880/box.width-76)/1.95);plot()};
document.querySelectorAll('tbody tr').forEach(tr=>tr.onclick=()=>{el('seed').value=tr.dataset.id;refresh();el('plot').scrollIntoView({block:'center'})});
refresh();
