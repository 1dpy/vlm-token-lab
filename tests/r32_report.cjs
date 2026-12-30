const {chromium}=require('playwright')
const assert=require('node:assert/strict'),path=require('path'),{pathToFileURL}=require('url')
const s=require('../examples/content/summary.json')
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1366,height:900}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  const local=process.argv.includes('--local')
  await p.goto(pathToFileURL(path.resolve('runs',local?'32 本机图像与视频.html':'32 删区信息对照.html')).href)
  for(const m of ['image','video']){
   await p.click('[data-m="'+m+'"]')
   for(const g of ['all','fresh','repeat']){
    const v=s[m][g]
    await p.selectOption('#group',g)
    if(!v.n)continue
    for(const k of ['kept','drop','mass','stats','full']){
     await p.selectOption('#base',k)
     for(const [f,n] of Object.entries({fixed:v.fixed[k],broken:v.broken[k],all:v.n})){
      await p.selectOption('#filter',f)
      assert.equal(await p.locator('#pick option').count(),n)
     }
    }
   }
   await p.selectOption('#group','all')
   await p.selectOption('#base','kept')
   await p.click('#next')
   assert.equal(await p.locator('#pick').inputValue(),'1')
   assert.equal(await p.locator('#pics img').count(),local?(m==='image'?1:8):0)
   if(local)await p.waitForFunction(()=>[...document.querySelectorAll('#pics img')].every(x=>x.naturalWidth>0))
   assert.equal(await p.locator('#values tr').count(),6)
  }
  await p.setViewportSize({width:390,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  if(!local)await p.screenshot({path:'runs/mobile32.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R32 desktop + mobile, both tasks, 3 groups, 5 comparisons, local',local)
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
