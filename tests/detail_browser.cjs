// Offline inspection of the exported, local-only GQA report.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const dir='runs/detail-browser'
  fs.mkdirSync(dir,{recursive:true})
  const p=await b.newPage({offline:true,viewport:{width:1366,height:960}})
  const errs=[]
  p.on('pageerror',e=>errs.push(e.message))
  p.on('request',r=>{if(/^https?:/.test(r.url()))errs.push(r.url())})
  const ready=()=>p.waitForFunction(()=>{
    const key=document.querySelector('#panes').dataset.drawn;
    return key&&document.querySelector('#meta').textContent.includes(key)&&
      ['a','b'].every(id=>document.getElementById(id).getContext('2d').getImageData(200,200,1,1).data[3]===255)
  },null,{timeout:10000})
  await p.goto(pathToFileURL(path.resolve(process.argv[2])).href)
  await ready()
  const sets=await p.locator('#split option').evaluateAll(o=>o.map(i=>i.value))
  assert.deepEqual(sets,process.argv.includes('--dev-only')?['dev']:['hold','dev'])
  for(const set of sets){
   await p.selectOption('#split',set);await ready()
   const n=set==='dev'?48:128
   assert.equal(await p.locator('#pick option').count(),n)
   assert.equal(await p.locator('#rows tr').count(),6)
   await p.screenshot({path:dir+'/'+set+'.png',fullPage:true})
   const q=await p.textContent('#meta')
   await p.click('#pair');await ready()
   assert.notEqual(q,await p.textContent('#meta'))
   await p.click('#pair');await ready();assert.equal(q,await p.textContent('#meta'))
   await p.click('#next');await ready();await p.click('#prev');await ready()
   for(const mode of ['full','joint','drop','other','content']){
    await p.selectOption('#base',mode);await ready()
    if(mode==='drop')assert.equal(await p.textContent('#aarea'),await p.textContent('#barea'))
    for(const f of ['tiny','win','loss','miss','back','error','better','all']){
     const id='#filter-'+f
     if(await p.isDisabled(id))continue
     await p.click(id);await ready()
     assert(await p.locator('#pick option').count()>0)
     if(f==='win')assert.match(await p.textContent('#note'),/由错变对/)
     if(f==='loss')assert.match(await p.textContent('#note'),/由对变错/)
     if(f==='miss')assert.match(await p.textContent('#note'),/没有保留/)
     if(f==='back')assert.match(await p.textContent('#note'),/补回了/)
     if(f==='error')assert.match(await p.textContent('#bans'),/×/)
    }
   }
   for(const id of ['box','shade','reserve','grid','zoom']){
    await p.click('#'+id);await ready();await p.click('#'+id);await ready()
   }
   await p.selectOption('#pick',String(n-1));await ready()
   assert(await p.isDisabled('#next'))
   await p.setViewportSize({width:390,height:884})
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
   await p.screenshot({path:dir+'/'+set+'-phone.png',fullPage:true})
   await p.setViewportSize({width:1366,height:960})
   console.log(set,n,await p.textContent('#interval'))
  }
  assert.deepEqual(errs,[])
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
