// Run with a locally exported report. No video files or image data leave the computer.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url'),assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:"msedge",headless:true,args:["--disable-gpu"]});
 try{
  const p=await browser.newPage({offline:true,viewport:{width:1366,height:925}});
  const dir='runs/temporal-browser';fs.mkdirSync(dir,{recursive:true});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
  const ready=()=>p.waitForFunction(()=>{
   const pan=document.querySelector('#panes');
   return pan.dataset.ready===document.querySelector('#case').value&&
          [...document.querySelectorAll('#film img')].every(im=>im.naturalWidth>0)&&
          ['a','b'].every(id=>document.getElementById(id).getContext('2d').getImageData(256,256,1,1).data[3]===255)
  },null,{timeout:15000});
  await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  await ready();
  for(const [phase,n] of [['fresh',500],['revisit',144],['dev',24]]){
   const summary=JSON.parse(fs.readFileSync('examples/temporal/'+phase+'/summary.json'));
   await p.selectOption('#phase',phase);await ready();
   assert.equal(await p.locator('#case option').count(),n);
   assert.equal(await p.locator('#film button').count(),8);
   assert.equal(await p.locator('#rows tr').count(),6);
   assert.equal(await p.locator('#allRows tr').count(),6);
   assert.equal(await p.isVisible('#speed'),phase==='fresh');
   assert.equal(await p.isVisible('#precise'),phase==='fresh');
   if(phase==='fresh'){
    await p.click('#precise summary');
    assert.match(await p.textContent('#sensitivity'),/500 道题/);
    assert.equal(await p.locator('#readout tr').count(),await p.locator('#choices div').count());
    await p.click('#precise summary');
   }
   assert.equal(await p.locator('#types tr').count(),Object.keys(summary.counts).length);
   for(const width of [1366,390]){
    await p.setViewportSize({width,height:925});
    await p.screenshot({path:path.join(dir,phase+width+'.png'),fullPage:true});
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width);
    await p.locator('#film button').last().click();await ready();
    assert.match(await p.textContent('#rightTitle'),/当前帧 8/);
    await p.click('#play');await p.waitForFunction(()=>document.querySelector('#rightTitle').textContent.includes('当前帧 1'));await p.click('#play');
    await p.uncheck('#shade');await p.check('#shade');await ready();
    await p.click('#next');await ready();await p.click('#prev');await ready();
    if(await p.isEnabled('#sibling')){
     await p.click('#sibling');await ready();
     assert.notEqual(await p.inputValue('#case'),'0');
     await p.click('#reset');await ready();
    }
    if(await p.isEnabled('#forth')){
     await p.click('#forth');await ready();await p.click('#back');await ready();
     assert.match(await p.textContent('#retained'),/投影后/);
    }
    await p.evaluate(()=>scrollTo(0,0));
   }
   for(const key of Object.keys(summary.counts)){
    await p.selectOption('#kind',key);await ready();
    assert.equal(await p.locator('#case option').count(),summary.counts[key]);
   }
   await p.click('#reset');await ready();
   for(const k of ['gain','loss','diff','tie','all']){
    if(await p.locator('#filter option[value="'+k+'"]').isDisabled())continue;
    await p.selectOption('#filter',k);await ready();
    if(k==='gain')assert.match(await p.textContent('#comment'),/改对/);
    if(k==='loss')assert.match(await p.textContent('#comment'),/改错/);
    if(k==='tie')assert.match(await p.textContent('#rows'),/\*/);
   }
   for(const [key,c] of Object.entries(summary.contrasts)){
    await p.selectOption('#compare',key.split('-')[1]);
    assert((await p.textContent('#summary')).includes(c.js.mean.toFixed(7)))
   }
   const inspected=await p.evaluate(async()=>{
    const answers=[];
    for(let i=0;i<document.getElementById('case').length;i++){
     const el=document.getElementById('case');el.value=String(i);
     el.dispatchEvent(new Event('change'));
     await Promise.all(Array.from(document.querySelectorAll('#film img'),x=>x.decode()));
     const pan=document.getElementById('panes');
     for(let n=0;n<30&&pan.dataset.ready!==String(i);n++)await new Promise(r=>setTimeout(r,10));
     if(pan.dataset.ready!==String(i)||document.getElementById('rows').children.length!==6||
        !document.getElementById('qtype').textContent.includes('第 '+(i+1)+' 题')||
        !document.querySelector('#choices .truth'))throw Error('Case '+i+' did not render');
     answers.push(document.querySelector('#rows tr.hl td:nth-child(2)').textContent);
    }
    return answers;
   });
   assert.equal(inspected.filter(x=>x.includes('✓')).length,summary.methods.project.correct);
   console.log(phase,inspected.length,'complete questions checked');
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
