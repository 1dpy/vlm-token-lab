const {chromium}=require('playwright')
const assert=require('node:assert/strict'),path=require('path'),{pathToFileURL}=require('url')
const s=require('../examples/balance/summary.json')
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1366,height:880}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  const local=process.argv.includes('--local')
  await p.goto(pathToFileURL(path.resolve('runs',local?'31 本机三段画面.html':'31 水平位移三元组.html')).href)
  assert.equal(await p.locator('#pair img').count(),local?12:0)
  if(local)assert(await p.evaluate(()=>[...document.querySelectorAll('#pair img')].every(x=>x.naturalWidth>0)))
  for(const g of ['all','person','familiar','novel','items']){
   await p.click('[data-g="'+g+'"]')
   for(const [k,v] of Object.entries(s[g].stats)){
    await p.selectOption('#method',k)
    for(const [f,n] of Object.entries({ok:v.triples,same:v.fixed,bad:s[g].n-v.triples,any:s[g].n})){
     await p.selectOption('#filter',f)
     assert.equal(await p.locator('#pick option').count(),n)
    }
   }
  }
  await p.selectOption('#method','fused')
  await p.click('[data-g="all"]')
  await p.click('#next')
  assert.equal(await p.locator('#pick').inputValue(),'1')
  if(!local)await p.screenshot({path:'runs/check31.png',fullPage:true})
  await p.setViewportSize({width:390,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  if(!local)await p.screenshot({path:'runs/mobile31.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R31 desktop + mobile, 5 groups, 9 methods, all filters, local',local)
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
