const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url'),assert=require('node:assert/strict')
const s=require('../examples/selective/summary.json')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await browser.newPage({viewport:{width:1366,height:970}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  const local=process.argv.includes('--local')
  await p.goto(pathToFileURL(path.resolve('runs',local?'33 本机同题换图.html':'33 同题换图.html')).href)
  for(const g of ['confirm','obj','rel','attr']){
   await p.click('[data-g="'+g+'"]')
   const a=g==='confirm'?s.confirm:s.groups[g]
   for(const [k,r] of Object.entries(a.stats)){
    await p.selectOption('#method',k)
    for(const [f,n] of Object.entries({both:r.both,error:r.opposite,same:r.same,all:a.pairs})){
     await p.selectOption('#filter',f)
     assert.equal(await p.locator('#pick option').count(),n)
    }
   }
  }
  await p.click('[data-g="confirm"]')
  await p.selectOption('#method','selective')
  await p.click('#next')
  assert.equal(await p.locator('#pick').inputValue(),'1')
  assert.equal((await p.locator('#privacy').innerText()).includes('仅供本机'),local)
  await p.uncheck('#overlay')
  if(local)await p.waitForFunction(()=>{const data=document.querySelector('canvas').getContext('2d').getImageData(0,0,448,448).data;return new Set(data).size>45})
  await p.check('#overlay')
  await p.setViewportSize({width:390,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  if(!local)await p.screenshot({path:'runs/mobile33.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R33 desktop + mobile, all pair groups and seven methods, local',local)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
