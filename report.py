from pathlib import Path
import json
def read(name):
    return json.loads(Path(name+'.json').read_text())
g=read('gallery')
r=read('neural')['rows']
for m in ['raw','topology']:
    assert sum(j==v for j,v in enumerate(g[m]))/400==next(i['top1'] for i in r if i['seed']==0 and i['method']==m and i['noise']==.5)
Path('neural.html').write_text('''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which digit matches?</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:900px;padding:clamp(14px,4vw,40px);background:#f8f6ef;color:#162d30;font:16px/1.45 system-ui}small,label{font: bold 12px monospace;letter-spacing:1px}h1{font:normal clamp(32px,6vw,57px)/1 Georgia;margin:18px 0}h2{font:normal 27px Georgia;margin:0 0 12px}section{border-top:1px solid #adbab4;padding:22px 0;margin-top:20px}button,select{font:inherit;border:1px solid #71847c;border-radius:6px;background:transparent;color:inherit;padding:6px 12px;cursor:pointer}button:hover{background:#e0e7dc}.line{display:grid;grid-template-columns:48px 1fr 1fr;gap:12px;align-items:center;margin:11px 0}.bar{border-bottom:8px solid #ac5b39;white-space:nowrap;font-variant-numeric:tabular-nums}.bar:last-child{border-color:#087666}.gallery{display:flex;gap:12px;text-align:center;justify-content:space-evenly;margin:16px 0}.gallery div{width:30%}canvas{display:block;width:100%;max-width:152px;image-rendering:pixelated;margin:6px auto;background:#162d30;border-radius:5px}b{color:#087666}.tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap}p{max-width:74ch}footer{font-size:14px;color:#485d58}a{color:inherit}
</style>
<small>02 / REPRESENTATION LEARNING &nbsp; • &nbsp; DIGITS</small>
<h1>Which digit matches?</h1>
<p>Two networks see the same handwriting through pixels and gradients. Can they find the exact same image among 400 unseen candidates? We give more weight to training pairs that share many neighbors.</p>
<section><h2>How much noise can the networks handle?</h2>
<select id="metric" aria-label="Retrieval metric"><option value="top1">Exact match</option><option value="top5">Match in top five</option></select>
<div class="line"><small>NOISE</small><small style="color:#ac5b39">ORIGINAL</small><small style="color:#087666">REWEIGHTED</small></div><div id="chart"></div>
<p>Five runs per condition. With half the links replaced at random, reweighting helped in all five runs. At 75% corruption, both networks struggled.</p>
<p><strong>Baseline check.</strong> With the same rotation and splits, 32-component PCA reached <b>98.85%</b> exact matches and untrained networks reached 33.15%. Neither uses the graph. The gradients come directly from the pixels, making this a test of information lost during training.</p></section>
<section><h2>Inspect the predictions</h2>
<small>50% CORRUPTION / SEED 0</small>
<p>The left image is the source of the gradient query. Compare the two retrieved images stroke by stroke.</p>
<div class="tools"><select id="subset" aria-label="Show examples"><option value="all">All queries</option><option value="gain">Corrected</option><option value="loss">Regressed</option><option value="miss">Both missed</option></select><button id="prev" aria-label="Previous">←</button><button id="next" aria-label="Next">→</button><span id="count"></span></div>
<div class="gallery"><div>Source<canvas></canvas><span></span></div><div>Original<canvas></canvas><span></span></div><div>Reweighted<canvas></canvas><span></span></div></div></section>
<footer>1,100 training images · 297 rotation anchors · 400 test images. Each encoder learns independently for 80 epochs. The filter sees only the corrupted graph. The networks still receive intact input features. Inspired by <a href="https://arxiv.org/abs/2610.39302">Balestriero &amp; LeCun</a>. This experiment uses a VICReg-style objective on digits.</footer>
<script>
const rows='''+json.dumps(r)+''', data='''+json.dumps(g)+''';
const el=id=>document.getElementById(id);
function plot(){el('chart').innerHTML=[0,.25,.5,.75].map(n=>'<div class="line">'+100*n+'%'+['raw','topology'].map(m=>{
const vals=rows.filter(x=>x.noise===n&&x.method===m).map(x=>100*x[el('metric').value]),avg=vals.reduce((a,b)=>a+b)/5;
return '<div class="bar" style="width:'+avg+'%" title="'+vals.map(v=>v.toFixed(2)).join(', ')+'">'+avg.toFixed(2)+'%</div>'}).join('')+'</div>').join('')}
el('metric').onchange=plot;plot();
let pos=0;
function show(step){
const ids=data.images.map((_,i)=>i).filter(i=>{let a=data.raw[i]===i,b=data.topology[i]===i;return {all:true,gain:!a&&b,loss:a&&!b,miss:!a&&!b}[el('subset').value]});
pos=(pos+step+ids.length)%ids.length;const i=ids[pos];el('count').textContent=(pos+1)+' / '+ids.length;
document.querySelectorAll('canvas').forEach((c,k)=>{let j=[i,data.raw[i],data.topology[i]][k];c.width=c.height=8;let ctx=c.getContext('2d');data.images[j].forEach((v,l)=>{ctx.fillStyle='rgba(255,249,214,'+v/16+')';ctx.fillRect(l%8,l>>3,1,1)});c.nextElementSibling.textContent=k?(i===j?'Match':'Miss'):'#'+(i+1)})}
el('subset').onchange=()=>{pos=0;show(0)};el('prev').onclick=()=>show(-1);el('next').onclick=()=>show(1);show(0)
</script>''')
