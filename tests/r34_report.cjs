const {chromium}=require('playwright'),assert=require('node:assert/strict')
const path=require('node:path'),{pathToFileURL}=require('node:url')
const d=require('../examples/latency/summary.json'),times=require('../examples/latency/times.json')
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1366,height:940}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  await p.goto(pathToFileURL(path.resolve('runs/34 推理加速.html')).href)
  assert.equal(await p.locator('#liveForm').count(),0)
  assert.equal(await p.locator('#saved').innerText(),d.speed.delta['fast_short-fast_full'].pct.toFixed(2)+'%')
  assert.equal(await p.locator('.bar').count(),4)
  assert.equal(await p.locator('#profile tr').count(),8)
  assert.equal(await p.locator('#sample option').count(),48)
  await p.click('#prev')
  assert.equal(await p.locator('#sample').inputValue(),'47')
  for(let j=0;j<48;j++){
   await p.selectOption('#sample',''+j)
   const lines=await p.locator('#raw tr').evaluateAll(a=>a.map(x=>Array.from(x.cells).slice(1,4).map(t=>t.innerText)))
   assert.deepEqual(lines,['full','short','fast_full','fast_short'].map(k=>times[j].ms[k].map(x=>x.toFixed(2))))
  }
  await p.click('#next')
  assert.equal(await p.locator('#sample').inputValue(),'0')
  await p.screenshot({path:'runs/desktop34.png',fullPage:true})
  await p.setViewportSize({width:390,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  await p.screenshot({path:'runs/mobile34.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R34 desktop + mobile, 576 timings, offline, no media')
 }finally{await b.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
