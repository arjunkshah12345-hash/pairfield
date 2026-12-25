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
else start().catch(e=>{document.getElementById('mode').textContent='Could not load the networks. Reload the page to try again.';console.error(e)});
async function start(){
  const $=id=>document.getElementById(id),R='#ff4a1c',K='#111110',W='#f4f5f2';
  const [d,r]=await Promise.all(['live','neural'].map(k=>fetch(k+'.json').then(v=>{if(!v.ok)throw Error(k+' '+v.status);return v.json()})));
  let id=1,a=d.images[id].slice(),prev,top={},cols=25;
  const pad=$('pad'),wall=$('wall'),blank=()=>!a.some(Boolean);
  const nth=n=>n+(n%100>10&&n%100<14?'th':['th','st','nd','rd'][n%10]||'th');
  // Solid squares are right answers, hollow squares are wrong ones.
  function digit(ctx,img,x,y,size,color,hollow){
    const q=size/8;
    img.forEach((v,i)=>{
      if(v<1)return;
      const f=Math.min(1,.2+.9*v/16),l=Math.max(1,q*.1),k=ctx.getTransform().a,n=t=>Math.round(t*k)/k,m=(1-f)/2;
      // Snap to device pixels so full squares join without a seam.
      const X=n(x+(i%8+m)*q),Y=n(y+((i>>3)+m)*q),z=n(x+(i%8+1-m)*q)-X,z2=n(y+((i>>3)+1-m)*q)-Y;
      if(!hollow){ctx.fillStyle=color;ctx.fillRect(X,Y,z,z2)}
      else if(Math.min(z,z2)>l*2){ctx.strokeStyle=color;ctx.lineWidth=l;ctx.strokeRect(X+l/2,Y+l/2,z-l,z2-l)}
    });
  }
  function surface(c,w,h){
    const s=Math.min(2,devicePixelRatio||1);c.width=Math.round(w*s);c.height=Math.round(h*s);
    const ctx=c.getContext('2d');ctx.scale(s,s);return ctx;
  }
  function paint(c,img,color,hollow){const w=c.clientWidth||64;digit(surface(c,w,w),img,0,0,w,color,hollow)}
  function paintPad(){
    const w=pad.clientWidth,ctx=surface(pad,w,w),q=w/8;
    if(id<0){ctx.fillStyle='#c3c7c0';for(let i=0;i<64;i++)ctx.fillRect((i%8+.5)*q-2,((i>>3)+.5)*q-2,4,4)}
    digit(ctx,a,0,0,w,K);
  }
  function paintWall(){
    const w=wall.parentNode.clientWidth;cols=w>800?25:16;
    const q=w/cols,rows=400/cols,ctx=surface(wall,w,q*rows);wall.style.height=q*rows+'px';
    d.images.forEach((img,i)=>{
      const x=i%cols*q,y=Math.floor(i/cols)*q,me=i===id,o=!me&&i===top.raw,t=!me&&i===top.topology;
      if(me||o||t){ctx.fillStyle=me||t?R:K;ctx.fillRect(x,y,q,q)}
      digit(ctx,img,x+q*.1,y+q*.1,q*.8,me||o?W:K,(o||t)&&id>=0);
    });
  }
  function render(){
    paintPad();const said=[];
    $('mode').innerHTML=id<0?'<b>Your drawing</b>'+(blank()?'Draw a digit in the square.':'It has no right answer, only a closest one.'):'<b>Test image '+(id+1)+'</b>It appears once in 400 images.';
    for(const key of ['raw','topology']){
      const el=$(key),big=el.querySelector('canvas'),next=el.querySelector('.next'),name=key==='raw'?'Original network':'Reweighted network',ink=key==='raw'?W:K;
      const list=rank(a,d,key),pos=list.findIndex(v=>v.i===id)+1,first=list[0].i,none=id<0&&blank();
      top[key]=none?-1:first;
      const head=none?'Waiting':id<0?'Closest':nth(pos);
      const line=none?'':id<0?'It picked test image '+(first+1)+'.':pos===1?'It found the exact image.':'It guessed image '+(first+1)+' and ranked the right one '+nth(pos)+'.';
      el.querySelector('h2').textContent=head;el.querySelector('p').innerHTML='<b>'+name+'</b>'+line;
      paint(big,none?[]:d.images[first],ink,id>=0&&pos!==1);big.setAttribute('aria-label',none?'No guess yet':name+' guess, test image '+(first+1));
      next.replaceChildren(...(none?[]:list.slice(1,5)).map(({i})=>{const c=document.createElement('canvas');c.title='Next guess, test image '+(i+1);c.setAttribute('role','img');c.setAttribute('aria-label',c.title);return c}));
      [...next.children].forEach((c,j)=>paint(c,d.images[list[j+1].i],ink,id>=0&&list[j+1].i!==id));
      if(!none)said.push(name+': '+line);
    }
    paintWall();return said.join(' ');
  }
  const say=()=>{$('say').textContent=render()};
  const choose=i=>{id=i;a=d.images[i].slice();say()};
  const clear=()=>{id=-1;a.fill(0);say()};
  $('random').onclick=()=>choose((Math.max(0,id)+1+Math.floor(Math.random()*399))%400);
  $('clear').onclick=clear;
  function draw(e){
    const b=pad.getBoundingClientRect(),x=8*(e.clientX-b.left)/b.width,y=8*(e.clientY-b.top)/b.height;
    const [u,v]=prev||[x,y],n=Math.ceil(Math.hypot(x-u,y-v)*4)||1;
    for(let t=1;t<=n;t++)for(let i=0;i<64;i++){
      const dist=Math.hypot(i%8+.5-u-(x-u)*t/n,(i>>3)+.5-v-(y-v)*t/n);
      a[i]=Math.max(a[i],Math.min(16,21-18*dist));
    }
    prev=[x,y];render();
  }
  pad.onpointerdown=e=>{if(id>=0)clear();prev=null;pad.setPointerCapture(e.pointerId);draw(e)};
  pad.onpointermove=e=>{if(pad.hasPointerCapture(e.pointerId))draw(e)};
  pad.onpointerup=say;
  wall.onclick=e=>{const b=wall.getBoundingClientRect(),q=b.width/cols;choose(Math.min(399,Math.floor((e.clientY-b.top)/q)*cols+Math.floor((e.clientX-b.left)/q)));$('random').closest('.lab').scrollIntoView({block:'start'})};
  wall.onkeydown=e=>{const n={ArrowLeft:-1,ArrowRight:1,ArrowUp:-cols,ArrowDown:cols}[e.key];if(!n)return;e.preventDefault();const i=Math.max(0,id)+n;if(i>=0&&i<400)choose(i)};
  const names=['No wrong links','25% random','50% random','75% random'];
  function plot(metric){
    $('plot').innerHTML=[0,.25,.5,.75].map((noise,i)=>'<div class="pair"><h3>'+names[i]+'</h3>'+['raw','topology'].map(m=>{
      const v=r.rows.filter(x=>x.noise===noise&&x.method===m).reduce((s,x)=>s+x[metric]*20,0);
      return '<div class="bar" style="--w:'+v*.72+'%;--c:var(--'+(m==='raw'?'ink':'red')+')"><i></i><b>'+v.toFixed(2)+'%</b><span>'+(m==='raw'?'Original':'Reweighted')+'</span></div>';
    }).join('')+'</div>').join('');
  }
  const metrics=[...document.querySelectorAll('[data-m]')];
  metrics.forEach(b=>b.onclick=()=>{metrics.forEach(x=>x.setAttribute('aria-pressed',x===b));plot(b.dataset.m)});
  let width=innerWidth;addEventListener('resize',()=>{if(innerWidth!==width){width=innerWidth;render()}});
  plot('top1');render();
}
