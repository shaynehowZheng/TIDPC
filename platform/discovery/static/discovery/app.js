document.querySelectorAll('form[data-submit]').forEach(form=>{
 form.addEventListener('submit',event=>{
  if(form.dataset.pending){event.preventDefault();return;}
  form.dataset.pending='true';
  setTimeout(()=>{const b=form.querySelector('button[type="submit"]');if(b){b.disabled=true;b.setAttribute('aria-busy','true');}
   const s=form.querySelector('.submit-status');if(s)s.textContent='Processing…';},0);
 });
});
window.addEventListener('pageshow',()=>document.querySelectorAll('form[data-submit]').forEach(form=>{
 delete form.dataset.pending;form.querySelectorAll('button').forEach(b=>{b.disabled=false;b.removeAttribute('aria-busy');});
 const s=form.querySelector('.submit-status');if(s)s.textContent='';
}));
document.querySelectorAll('.clear-search').forEach(b=>{
 const input=b.closest('form').querySelector('input[name="q"]');
 const update=()=>{b.hidden=!input.value;};input.addEventListener('input',update);update();
 b.addEventListener('click',()=>{input.value='';update();input.focus();b.closest('form').requestSubmit();});
});
const invalid=document.querySelector('[aria-invalid="true"]');if(invalid)invalid.focus({preventScroll:true});
const polling=document.querySelector('[data-poll]');
if(polling){
 let stopped=false,attempts=0,controller;
 const poll=async()=>{
  if(stopped||attempts++>600)return;
  controller=new AbortController();const timeout=setTimeout(()=>controller.abort(),10000);
  try{
   const response=await fetch(polling.dataset.poll,{signal:controller.signal,cache:'no-store'});
   if(!response.ok)throw new Error('status');
   const state=await response.json();if(state.status!==polling.dataset.status){location.reload();return;}
   document.querySelector('#stage').textContent=state.stage;
   document.querySelector('#connection').textContent=state.cancel_requested?'Cancellation requested. Waiting for the worker.':'Checking for progress automatically.';
   setTimeout(poll,3000);
  }catch{document.querySelector('#connection').textContent='Progress updates are unavailable. Your task may still be running. Use Reload status to check again.';}
  finally{clearTimeout(timeout);}
 };
 setTimeout(poll,2000);window.addEventListener('pagehide',()=>{stopped=true;controller?.abort();});
}


// Store only scroll coordinates, never upload data or parameters. Restore position after same-path submissions.
const scrollKey='tidpc-scroll:'+location.pathname;
const rememberScroll=(target=null)=>{try{sessionStorage.setItem(scrollKey,JSON.stringify({y:scrollY,time:Date.now(),target}));}catch{}};
document.querySelectorAll('form').forEach(form=>form.addEventListener('submit',()=>{
 if(new URL(form.getAttribute('action')||location.href,location.href).pathname===location.pathname)rememberScroll();
}));
document.querySelectorAll('a[href]').forEach(link=>link.addEventListener('click',()=>{
 if(new URL(link.href,location.href).pathname===location.pathname)rememberScroll(link.dataset.scrollTarget||null);
}));
window.addEventListener('pageshow',()=>{
 try{
  const saved=JSON.parse(sessionStorage.getItem(scrollKey)||'null');sessionStorage.removeItem(scrollKey);
  if(saved&&Date.now()-saved.time<120000)requestAnimationFrame(()=>requestAnimationFrame(()=>{
   const target=saved.target?document.getElementById(saved.target):null;
   scrollTo({top:target?Math.max(0,scrollY+target.getBoundingClientRect().top-16):saved.y,behavior:'instant'});
  }));
 }catch{}
});
const scalesElement=document.getElementById('column-scales');
if(scalesElement){
 const scales=JSON.parse(scalesElement.textContent);
 const fcScales=JSON.parse(document.getElementById('fc-scales').textContent);
 [['pvalue','p_scale',scales],['fdr','fdr_scale',scales],['log2fc','fc_scale',fcScales]].forEach(([column,mode,values])=>{
  const select=document.getElementById('id_'+column),representation=document.getElementById('id_'+mode);
  select?.addEventListener('change',()=>{representation.value=values[select.value]||'auto';});
 });
}

// Keep the in-page upload labels English regardless of the browser's UI language.
document.querySelectorAll('.file-upload input[type=file]').forEach(input=>{
 const label=input.closest('.file-upload').querySelector('.file-upload-name');
 const update=()=>{label.textContent=input.files?.[0]?.name||'No file selected';};
 input.addEventListener('change',update);
 window.addEventListener('pageshow',update);
 update();
});
