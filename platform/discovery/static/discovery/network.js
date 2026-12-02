(()=>{
'use strict';
const panel=document.getElementById('network-panel');
if(!panel)return;
const byId=id=>document.getElementById('network-'+id);
const svg=byId('svg-view'),message=byId('message'),details=byId('details');
const ns='http://www.w3.org/2000/svg';
const css=getComputedStyle(document.documentElement);
const colors={positive:css.getPropertyValue('--action').trim(),negative:css.getPropertyValue('--error').trim(),
 disease:css.getPropertyValue('--evidence').trim(),ink:css.getPropertyValue('--ink').trim(),edge:css.getPropertyValue('--scroll-thumb').trim()};
let data=null,nodes=[],edges=[],world=null,selected=null,view={x:0,y:0,w:1000,h:640},drag=null,frame=0,controller;
let edgeElements=[],nodeElements=[],eligibleEdges=0;
const el=(tag,attrs={},text)=>{
 const node=document.createElementNS(ns,tag);
 Object.entries(attrs).forEach(([key,value])=>node.setAttribute(key,value));
 if(text!==undefined)node.textContent=text;
 return node;
};
const format=value=>value===null||value===undefined?'Not available':Number(value).toPrecision(5);
const color=node=>node.role==='disease'?colors.disease:node.role.includes('destabilized')?colors.negative:colors.positive;
const radius=node=>node.role==='disease'?17:Math.max(7,17-2*Math.log2(Math.max(1,node.rank||500)));
function setView(){svg.setAttribute('viewBox',[view.x,view.y,view.w,view.h].join(' '));}
function bounds(){
 const box=world.getBBox();
 return {x:box.x-35,y:box.y-35,w:Math.max(200,box.width+70),h:Math.max(180,box.height+70)};
}
function fit(){if(world&&nodes.length){view=bounds();setView();}}
function zoom(factor,point=null){
 const p=point||{x:view.x+view.w/2,y:view.y+view.h/2};
 const width=Math.max(80,Math.min(6000,view.w*factor)),scale=width/view.w;
 view={x:p.x-(p.x-view.x)*scale,y:p.y-(p.y-view.y)*scale,w:width,h:view.h*scale};setView();
}
function coordinates(event){
 const point=svg.createSVGPoint();point.x=event.clientX;point.y=event.clientY;
 return point.matrixTransform(svg.getScreenCTM().inverse());
}
function select(id){
 selected=id||null;byId('node').value=selected||'';
 const node=nodes.find(n=>n.id===selected);
 const neighbors=new Set([selected]);
 edges.forEach(edge=>{if(edge.source===selected)neighbors.add(edge.target);if(edge.target===selected)neighbors.add(edge.source);});
 nodeElements.forEach(({node,group,shape})=>{
  group.setAttribute('opacity',!selected||neighbors.has(node.id)?1:.3);
  shape.setAttribute('stroke',node.id===selected?colors.ink:'#ffffff');
  shape.setAttribute('stroke-width',node.id===selected?3:1.5);
 });
 // Explicit comparison also handles IDs containing punctuation or whitespace.
 edgeElements.forEach(({edge,line})=>line.setAttribute('opacity',!selected||edge.source===selected||edge.target===selected?'.65':'.1'));
 if(!node){details.textContent='Select a node to view rank, score and direct connections.';return;}
 const incident=edges.filter(e=>e.source===id||e.target===id);
 details.textContent=node.role==='disease'
  ?node.label+' · Disease context · '+incident.length+' displayed connections.'
  :node.label+' · Rank '+format(node.rank)+' · TIDPC '+format(node.score)+' · log2FC '+format(node.log2fc)+' · −log10(p) '+format(node.p)+' · -log10(adj.p) '+format(node.fdr)+' · DWPR '+format(node.dwpr)+' · '+incident.length+' displayed connections.';
}
function paint(){
 frame=0;
 nodeElements.forEach(({node,group})=>group.setAttribute('transform','translate('+node.x+','+node.y+')'));
 edgeElements.forEach(({edge,line})=>{
  const a=nodes[edge.a],b=nodes[edge.b];
  if(edge.source===edge.target){
   const r=radius(a);
   line.setAttribute('d','M '+(a.x-r/2)+' '+(a.y-r/2)+' C '+(a.x-36)+' '+(a.y-48)+' '+(a.x+36)+' '+(a.y-48)+' '+(a.x+r/2)+' '+(a.y-r/2));
   return;
  }
  line.setAttribute('x1',a.x);line.setAttribute('y1',a.y);line.setAttribute('x2',b.x);line.setAttribute('y2',b.y);
 });
}
function layout(){
 // Deterministic, bounded force relaxation is display-only, never a scientific score.
 nodes.forEach((node,i)=>{
  const angle=i*2.399963229728653,r=25+10*Math.sqrt(i+1);
  node.x=500+r*Math.cos(angle);node.y=320+r*Math.sin(angle);
 });
 for(let step=0;step<65;step++){
  const delta=nodes.map(()=>({x:0,y:0}));
  for(let a=0;a<nodes.length;a++)for(let b=a+1;b<nodes.length;b++){
   let dx=nodes[a].x-nodes[b].x,dy=nodes[a].y-nodes[b].y,d2=dx*dx+dy*dy+10;
   const force=45/d2;delta[a].x+=dx*force;delta[a].y+=dy*force;delta[b].x-=dx*force;delta[b].y-=dy*force;
  }
  edges.forEach(edge=>{
   const a=nodes[edge.a],b=nodes[edge.b],dx=b.x-a.x,dy=b.y-a.y;
   const distance=Math.hypot(dx,dy)||1,force=.02*(distance-85)/distance;
   delta[edge.a].x+=dx*force;delta[edge.a].y+=dy*force;delta[edge.b].x-=dx*force;delta[edge.b].y-=dy*force;
  });
  nodes.forEach((node,i)=>{
   node.x+=Math.max(-8,Math.min(8,delta[i].x+(500-node.x)*.01));
   node.y+=Math.max(-8,Math.min(8,delta[i].y+(320-node.y)*.01));
  });
 }
}
function render(reset=true){
 const limit=Number(byId('limit').value),relation=byId('relations').value;
 const proteins=data.nodes.filter(n=>n.role!=='disease').sort((a,b)=>(a.rank??Infinity)-(b.rank??Infinity)||a.id.localeCompare(b.id));
 const kept=limit?proteins.slice(0,limit):proteins;
 const previous=new Map(nodes.map(n=>[n.id,n]));
 nodes=[...data.nodes.filter(n=>n.role==='disease'),...kept].map(n=>({...n,...(previous.has(n.id)?{x:previous.get(n.id).x,y:previous.get(n.id).y}:{})}));
 const index=new Map(nodes.map((n,i)=>[n.id,i]));
 const eligible=data.edges.filter(e=>e.source!==e.target&&index.has(e.source)&&index.has(e.target)&&(relation==='all'||e.relation===relation));
 eligibleEdges=eligible.length;
 edges=eligible.sort((a,b)=>(b.relation==='disease_protein')-(a.relation==='disease_protein')||(b.weight??0)-(a.weight??0)||a.source.localeCompare(b.source)||a.target.localeCompare(b.target))
  .slice(0,3000).map(e=>({...e,a:index.get(e.source),b:index.get(e.target)}));
 svg.replaceChildren(el('title',{},'Evidence network: '+data.disease));
 world=el('g');svg.append(world);edgeElements=[];nodeElements=[];
 edges.forEach(edge=>{
  const disease=edge.relation==='disease_protein';
  const line=el(edge.source===edge.target?'path':'line',{fill:'none',stroke:disease?colors.disease:colors.edge,'stroke-width':1.2,'stroke-dasharray':disease?'5 4':'none',opacity:.6});
  line.append(el('title',{},edge.source+' — '+edge.target+' · '+edge.relation+' · Weight '+format(edge.weight)));
  world.append(line);edgeElements.push({edge,line});
 });
 const mode=byId('labels').value;
 nodes.forEach(node=>{
  const group=el('g',{'data-node':node.id,tabindex:0,role:'button','aria-label':node.label+(node.rank?' · Rank '+node.rank:' · Disease'),cursor:'grab'});
  const r=radius(node),shape=node.role==='disease'?el('path',{d:'M 0 -17 L 17 0 L 0 17 L -17 0 Z'}):el('circle',{r});
  shape.setAttribute('fill',color(node));shape.setAttribute('stroke','#ffffff');shape.setAttribute('stroke-width','1.5');
  group.append(shape,el('title',{},node.label));
  if(mode==='all'||mode==='top'&&(node.role==='disease'||node.rank<=10)){
   group.append(el('text',{x:r+5,y:4,fill:colors.ink,'font-family':'Arial, sans-serif','font-size':12},node.label.length>36?node.label.slice(0,33)+'…':node.label));
  }
  group.addEventListener('click',()=>select(node.id));
  group.addEventListener('keydown',event=>{
   if(event.key==='Enter'||event.key===' '){event.preventDefault();select(node.id);}
   if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)){
    event.preventDefault();node.x+=(event.key==='ArrowLeft'?-10:event.key==='ArrowRight'?10:0);
    node.y+=(event.key==='ArrowUp'?-10:event.key==='ArrowDown'?10:0);paint();
   }
  });
  world.append(group);nodeElements.push({node,group,shape});
 });
 byId('node').replaceChildren(new Option('Select a node',''),...nodes.map(n=>new Option(n.label,n.id)));
 if(reset||nodes.some(n=>!Number.isFinite(n.x)))layout();
 paint();fit();select(nodes.some(n=>n.id===selected)?selected:null);
 const omitted=eligibleEdges-edges.length;
 message.textContent=kept.length+' of '+proteins.length+' proteins · '+edges.length+' of '+eligibleEdges+' eligible edges'+(omitted?' · '+omitted+' edges omitted for readability.':'.')+(edges.length?'':' No connections in this view; try more candidates or another connection filter.');
}
async function loadNetwork(){
 const button=byId('load');button.hidden=true;button.disabled=true;button.setAttribute('aria-busy','true');message.textContent='Loading network…';
 controller=new AbortController();const timer=setTimeout(()=>controller.abort(),30000);
 try{
  const response=await fetch(panel.dataset.networkUrl,{signal:controller.signal,cache:'no-store'});
  if(!response.ok)throw new Error('Unavailable');
  data=await response.json();
  if(!data.nodes.length){message.textContent='No network nodes are available for this result.';return;}
  byId('controls').hidden=false;render();button.hidden=true;
 }catch{
  message.textContent='Could not load the network. Check your connection and retry. The result may have expired.';
  button.textContent='Retry network';button.hidden=false;
 }finally{clearTimeout(timer);button.disabled=false;button.removeAttribute('aria-busy');}
}
byId('load').addEventListener('click',loadNetwork);
loadNetwork();
['limit','relations'].forEach(id=>byId(id).addEventListener('change',()=>render()));
byId('labels').addEventListener('change',()=>render(false));
byId('node').addEventListener('change',event=>select(event.target.value));
byId('in').addEventListener('click',()=>zoom(.8));byId('out').addEventListener('click',()=>zoom(1.25));
byId('fit').addEventListener('click',fit);byId('reset').addEventListener('click',()=>render());
svg.addEventListener('wheel',event=>{if(!world)return;event.preventDefault();zoom(event.deltaY>0?1.12:.89,coordinates(event));},{passive:false});
svg.addEventListener('pointerdown',event=>{
 if(!world||event.button!==0)return;
 const target=event.target.closest('[data-node]'),point=coordinates(event);
 drag={node:target?nodes.find(n=>n.id===target.dataset.node):null,point};
 if(drag.node)select(drag.node.id);
 svg.setPointerCapture(event.pointerId);
});
svg.addEventListener('pointermove',event=>{
 if(!drag)return;
 const point=coordinates(event);
 if(drag.node){drag.node.x+=point.x-drag.point.x;drag.node.y+=point.y-drag.point.y;drag.point=point;if(!frame)frame=requestAnimationFrame(paint);}
 else{view.x+=drag.point.x-point.x;view.y+=drag.point.y-point.y;setView();}
});
['pointerup','pointercancel','lostpointercapture'].forEach(type=>svg.addEventListener(type,()=>{drag=null;}));
svg.addEventListener('keydown',event=>{
 if(event.target!==svg)return;
 if(['+','=','-','0','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key))event.preventDefault();
 if(event.key==='+'||event.key==='=')zoom(.8);if(event.key==='-')zoom(1.25);if(event.key==='0')fit();
 if(event.key.startsWith('Arrow')){view.x+=(event.key==='ArrowLeft'?-1:event.key==='ArrowRight'?1:0)*view.w*.1;view.y+=(event.key==='ArrowUp'?-1:event.key==='ArrowDown'?1:0)*view.h*.1;setView();}
});
function exported(){
 const b=bounds(),width=Math.max(800,b.w),height=b.h+145;
 const result=el('svg',{xmlns:ns,viewBox:[b.x,b.y-110,width,height].join(' '),width:1200,height:Math.round(1200*height/width)});
 result.append(el('title',{},'TIDPC evidence network — '+data.disease),
  el('desc',{},message.textContent+' '+details.textContent+' Layout is display-only. Original network data are provided separately.'),
  el('rect',{x:b.x,y:b.y-110,width,height,fill:'#ffffff'}),
  el('text',{x:b.x+10,y:b.y-80,fill:colors.ink,'font-family':'Arial, sans-serif','font-size':22},'TIDPC evidence network'),
  el('text',{x:b.x+10,y:b.y-55,fill:colors.ink,'font-family':'Arial, sans-serif','font-size':12},message.textContent),
  el('text',{x:b.x+10,y:b.y-30,fill:colors.ink,'font-family':'Arial, sans-serif','font-size':12},'Teal diamond: disease | Blue: stabilized | Red: destabilized | Dashed edges: disease associations'));
 const clone=world.cloneNode(true);
 clone.querySelectorAll('[tabindex]').forEach(n=>{n.removeAttribute('tabindex');n.removeAttribute('role');n.removeAttribute('cursor');});
 result.append(clone);
 return {blob:new Blob([new XMLSerializer().serializeToString(result)],{type:'image/svg+xml;charset=utf-8'}),width,height};
}
function save(blob,extension){
 const url=URL.createObjectURL(blob),link=document.createElement('a');
 link.href=url;link.download='tidpc-network.'+extension;document.body.append(link);link.click();link.remove();
 setTimeout(()=>URL.revokeObjectURL(url),10000);
}
byId('svg').addEventListener('click',()=>{try{save(exported().blob,'svg');}catch{message.textContent='Could not export SVG. Reload the network and try again.';}});
byId('png').addEventListener('click',async()=>{
 const button=byId('png');button.disabled=true;button.setAttribute('aria-busy','true');
 let url;
 try{
  const output=exported();url=URL.createObjectURL(output.blob);
  const img=new Image();
  await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=reject;img.src=url;});
  const scale=Math.min(2400/output.width,3600/output.height),canvas=document.createElement('canvas');
  canvas.width=Math.ceil(output.width*scale);canvas.height=Math.ceil(output.height*scale);
  canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height);
  const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
  if(!blob)throw new Error('Export failed');save(blob,'png');
 }catch{message.textContent='Could not export PNG. Download SVG instead or retry.';}
 finally{if(url)URL.revokeObjectURL(url);button.disabled=false;button.removeAttribute('aria-busy');}
});
window.addEventListener('pagehide',()=>{controller?.abort();if(frame)cancelAnimationFrame(frame);});
})();