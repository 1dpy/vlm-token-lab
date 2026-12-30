/* Requires the local R33 authorized data cache and Qwen weights. No picture is exported. */
const {chromium}=require('playwright'),assert=require('node:assert/strict')
const item=require('../data/r33/confirm.json')[0]
const ref=require('../examples/selective/confirm_compressed.json')[0].items[0]
const full=require('../examples/selective/confirm_qwen.json')[0].full[0]
const url=process.argv[2]||'http://127.0.0.1:8771/'
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1366,height:940}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  p.setDefaultTimeout(180000)
  await p.goto(url+'#lab')
  assert.equal(await p.locator('a[href="/r33"]').count(),1)
  await p.goto(url+'r33')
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
  await p.setInputFiles('#livePic','data/r33/'+item.images[0].name+'.jpg')
  await p.fill('#liveQ',item.question)
  for(const compare of [false,true]){
   await p.setChecked('#liveCompare',compare)
   const [response]=await Promise.all([p.waitForResponse(url+'evidence'),p.click('#liveRun')])
   await p.waitForFunction(()=>!!window.proof)
   const r=await p.evaluate(()=>{const v=window.proof;delete window.proof;return v})
   assert.equal(response.status(),200,r.error)
   assert.deepEqual(r.methods.selective,ref.selective)
   if(compare){
    assert.deepEqual(r.methods.drop,ref.drop)
    assert.deepEqual(r.methods.full.z,full)
   }else assert.deepEqual(Object.keys(r.methods),['selective'])
   await p.waitForSelector('#liveGrid',{state:'visible'})
   console.log('R33 real Qwen OK',r.revision,compare?'three paths':'single path')
  }
  await p.setViewportSize({width:390,height:840})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.deepEqual(errors,[])
 }finally{await b.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
