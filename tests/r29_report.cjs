const {chromium}=require('playwright')
const assert=require('node:assert/strict'),path=require('node:path')
const {pathToFileURL}=require('node:url')
const summary=require('../examples/correctness/summary.json')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await browser.newPage({viewport:{width:1200,height:900}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  await p.goto(pathToFileURL(path.resolve('runs/29 回答正确性与证据归因.html')).href)
  const count=()=>p.locator('#pick option').count()
  const width=async()=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  for(const group of ['test','unseen','seen','physics','abstraction','semantics','memory']){
   await p.selectOption('#group',group)
   const s=group==='test'?summary.test:summary.groups[group]
   for(const key of Object.keys(s.paired).filter(k=>k.startsWith('correct-'))){
    await p.selectOption('#base',key.split('-')[1])
    for(const f of ['gain','loss','wrong_switch','all']){
     await p.selectOption('#filter',f)
     assert.equal(await count(),f==='all'?s.n:s.paired[key][f])
    }
   }
   await width()
  }
  await p.selectOption('#group','test')
  await p.selectOption('#base','retain')
  await p.selectOption('#filter','gain')
  if(await count()>1){
   await p.click('#next')
   assert.equal(await p.locator('#pick').inputValue(),'1')
  }
  assert.equal(await p.locator('#time tr').count(),5)
  await p.screenshot({path:'runs/check29.png',fullPage:true})
  await p.setViewportSize({width:390,height:844})
  await p.selectOption('#group','unseen')
  await p.selectOption('#filter','loss')
  await width()
  await p.screenshot({path:'runs/mobile29.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R29 desktop + mobile, seven groups and all paired filters verified')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
