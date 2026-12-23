'use strict';
function gradients(a){
  const x=[],y=[];
  for(let i=0;i<64;i++){
    const c=i%8,r=i>>3;
    x.push((a[i+(c<7?1:0)]-a[i-(c?1:0)])/(c&&c<7?2:1));
    y.push((a[i+(r<7?8:0)]-a[i-(r?8:0)])/(r&&r<7?2:1));
  }
  return [...x,...y,...x.map((v,i)=>Math.hypot(v,y[i]))];
}
function gelu(x){
  const t=1/(1+0.3275911*Math.abs(x)/Math.SQRT2);
  const tail=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x/2);
  return x*(x<0?tail/2:1-tail/2);
}
function rank(a,d,key){
  const m=d[key], dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
  const g=gradients(a).map((v,i)=>(v-d.mean[i])/d.scale[i]);
  const h=m.w1.map((w,i)=>gelu(dot(w,g)+m.b1[i]));
  const z=m.w2.map((w,i)=>dot(w,h)+m.b2[i]);
  const norm=Math.hypot(...z)||1;
  const q=z.map((_,j)=>z.reduce((s,v,i)=>s+v*m.R[i][j],0)/norm);
  return d.gallery.map((v,i)=>({i,s:dot(q,v)})).sort((a,b)=>b.s-a.s);
}
if(typeof document==='undefined') module.exports=rank;
else start().catch(e=>{document.getElementById('status').textContent='Could not load the demo. Reload this page.';console.error(e)});
async function start(){
  const $=id=>document.getElementById(id);
  const [d,r]=await Promise.all(['live','neural'].map(k=>fetch(k+'.json').then(v=>v.json())));
  let id=1,a=d.images[id].slice(),edges=false,prev;
  const pad=$('pad');
  function paint(c,img,green=false){
    const ctx=c.getContext('2d'),step=c.width/8;
    ctx.fillStyle='#141a17';ctx.fillRect(0,0,c.width,c.width);
    img.forEach((v,i)=>{
      ctx.fillStyle='rgb('+(green?'163 255 123':'250 249 236')+' / '+(.065+.935*v/16)+')';
      ctx.fillRect(i%8*step,Math.floor(i/8)*step,step-1,step-1);
    });
  }
  function render(){
    paint(pad,edges?gradients(a).slice(128).map(v=>Math.min(16,v*1.5)):a,true);
    $('mode').textContent=id<0?'Drawing':'Test '+(id+1);
    $('switch').textContent=edges?'Show pixels':'Show edges';
    $('status').textContent=id<0?'Custom input · no ground truth':'Seed 0 · 50% random links';
    $('models').replaceChildren();
    for(const key of ['raw','topology']){
      const list=rank(a,d,key),pos=list.findIndex(v=>v.i===id);
      const title=document.createElement('div'),strip=document.createElement('div');
      title.className='row model';strip.className='strip';
      title.textContent=key==='raw'?'Original':'Reweighted';
      const info=document.createElement('span');
      info.textContent=id>=0?'Rank '+(pos+1)+' / 400':a.some(Boolean)?'Best cosine '+list[0].s.toFixed(2):'Draw to begin';
      title.append(info);
      for(const {i,s} of list.slice(0,5)){
        const c=document.createElement('canvas');c.width=c.height=128;
        if(i===id)c.className='hit';
        c.title=a.some(Boolean)?'Image '+(i+1)+' · '+s.toFixed(3):'Waiting for drawing';
        c.setAttribute('aria-label',c.title);paint(c,a.some(Boolean)?d.images[i]:Array(64).fill(0),i===id);strip.append(c);
      }
      $('models').append(title,strip);
    }
  }
  $('random').onclick=()=>{id=(id+1+Math.floor(Math.random()*399))%400;a=d.images[id].slice();edges=false;render()};
  $('clear').onclick=()=>{id=-1;a.fill(0);edges=false;render()};
  $('switch').onclick=()=>{edges=!edges;render()};
  function draw(e){
    const b=pad.getBoundingClientRect(),x=8*(e.clientX-b.left)/b.width,y=8*(e.clientY-b.top)/b.height;
    const [u,v]=prev||[x,y],n=Math.ceil(Math.hypot(x-u,y-v)*4)||1;
    for(let t=1;t<=n;t++)for(let i=0;i<64;i++){
      const dist=Math.hypot(i%8+.5-u-(x-u)*t/n,(i>>3)+.5-v-(y-v)*t/n);
      a[i]=Math.max(a[i],Math.min(16,21-18*dist));
    }
    prev=[x,y];render();
  }
  pad.onpointerdown=e=>{if(id>=0)$('clear').click();prev=null;pad.setPointerCapture(e.pointerId);draw(e)};
  pad.onpointermove=e=>{if(pad.hasPointerCapture(e.pointerId))draw(e)};
  $('metric').onchange=()=>{
    $('plot').innerHTML=[0,.25,.5,.75].map(noise=>'<div class="pair"><b>'+noise*100+'%</b><div>'+['raw','topology'].map(m=>{
      const v=r.rows.filter(x=>x.noise===noise&&x.method===m).reduce((s,x)=>s+x[$('metric').value]*20,0);
      return '<div class="bar" style="--w:'+v+'%">'+v.toFixed(2)+'%</div>';
    }).join('')+'</div></div>').join('');
  };
  $('hard').textContent='At 50% random replacement, accuracy rose from 6.65% to 22.70%. When wrong links connected similar images, the gain shrank to 2.80 points, from 26.45% to 29.25%.';
  $('metric').onchange();render();
}
