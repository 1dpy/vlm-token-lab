/* Requires the local R34 authorized data cache and Qwen weights. No picture is exported. */
const {chromium}=require('playwright'),assert=require('node:assert/strict')
const data=require('../data/r34/confirm.json'),ref=require('../examples/latency/confirm.json')
const study=require('../examples/latency/summary.json')
const url=process.argv[2]||'http://127.0.0.1:8772/'
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1366,height:940}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  p.setDefaultTimeout(180000)
  await p.goto(url+'#lab')
  assert.equal(await p.locator('a[href="/r34"]').count(),1)
  await p.goto(url+'r34')
  // Capture the response as consumed by the page. An initial GPU load can
  // outlive the browser inspector's response-body cache.
  await p.evaluate(()=>{
   const call=window.fetch.bind(window)
   window.fetch=async(...args)=>{
    const response=await call(...args)
    if(args[0]==='/evidence')window.proof=await response.clone().json()
    return response
   }
  })
  // Capture the response as consumed by the page. An initial GPU load can
  // outlive the browser inspector's response-body cache.
  await p.evaluate(()=>{
   const call=window.fetch.bind(window)
   window.fetch=async(...args)=>{
    const response=await call(...args)
    if(args[0]==='/evidence')window.proof=await response.clone().json()
    return response
   }
  })
  for(const [j,compare,accelerate] of [[0,false,true],[1,true,true],[0,true,false],[0,false,true]]){
   const item=data[0],original=ref[0].items[j].results
   await p.setInputFiles('#livePic','data/r34/'+item.images[j].name+'.jpg')
   await p.fill('#liveQ',item.question)
   if(study.adopt)await p.setChecked('#liveReplay',accelerate)

   await p.setChecked('#liveCompare',compare)
   const [response]=await Promise.all([p.waitForResponse(url+'evidence'),p.click('#liveRun')])
   await p.waitForFunction(()=>!!window.proof)
   const r=await p.evaluate(()=>{const v=window.proof;delete window.proof;return v})
   assert.equal(response.status(),200,r.error)
   assert.equal(r.replay,study.adopt&&accelerate)
   assert.deepEqual(r.methods.selective,r.replay?original.fast_short:original.short)
   if(r.replay){
    assert.equal(r.timing.selective.fallback,false)
    assert(r.timing.selective.ms>0)
   }
   if(compare){
    assert.deepEqual(r.methods.drop.idx,original.short.idx)
    assert.deepEqual(r.methods.full,r.replay?original.fast_full:original.full)
   }else assert.deepEqual(Object.keys(r.methods),['selective'])
   await p.waitForSelector('#liveGrid',{state:'visible'})
   assert((await p.locator('#liveTime').innerText()).length>0 || !study.adopt)
   console.log('R34 real Qwen OK',r.revision,compare?'three paths':'single path',r.replay,JSON.stringify(r.timing))
  }
  await p.setViewportSize({width:390,height:840})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.deepEqual(errors,[])
 }finally{await b.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
