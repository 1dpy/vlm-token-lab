const {chromium}=require('playwright')
const assert=require('node:assert/strict'),path=require('node:path')
const {pathToFileURL}=require('node:url')
const s=require('../examples/counterfactual/summary.json')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await browser.newPage({viewport:{width:1280,height:980}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  const local=process.argv.includes('--local')
  const report=local?'30 本机画面与问题.html':'30 视觉反事实配对.html'
  await p.goto(pathToFileURL(path.resolve('runs',report)).href)
  const count=()=>p.locator('#pick option').count()
  const width=async()=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.equal(await p.locator('#pair img').count(),local?16:0)
  if(local)assert(await p.evaluate(()=>[...document.querySelectorAll('#pair img')].every(im=>im.naturalWidth>0)))
  for(const group of ['controlled','move','side','natural','interior']){
   await p.click('[data-g="'+group+'"]')
   for(const m of Object.keys(s.speed)){
    await p.selectOption('#method',m)
    const z=s.confirm[group].stats[m]
    for(const f of ['both','first_only','last_only','neither','flip','swapped','all']){
     await p.selectOption('#filter',f)
     const n=f==='all'?s.confirm[group].n:z[f]
     assert.equal(await count(),n)
     assert.equal(await p.locator('#next').isDisabled(),n<2)
    }
   }
   await width()
  }
  await p.selectOption('#method','correct')
  await p.click('[data-g="controlled"]')
  await p.click('#next')
  assert.equal(await p.locator('#pick').inputValue(),'1')
  if(!local)await p.screenshot({path:'runs/check30.png',fullPage:true})
  await p.setViewportSize({width:390,height:844})
  await p.click('[data-g="natural"]')
  await width()
  await p.selectOption('#filter','both')
  await width()
  if(!local)await p.screenshot({path:'runs/mobile30.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R30 desktop + mobile, five groups, all paired filters, images',local)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
