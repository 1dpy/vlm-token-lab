/* Browser checks for numeric review, opt-in local overlay and the studio route. */
const path=require('node:path'),{pathToFileURL}=require('node:url'),fs=require('node:fs')
const assert=require('node:assert/strict'),{chromium}=require('playwright')
const dir=path.resolve(__dirname,'..'),file=name=>path.join(dir,'runs',name)
const result=require('../examples/retention/r35/summary.json')
const url=process.argv[2],local=url==='local',online=url?.startsWith('http')
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1410,height:970}})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  if(online){
   await p.goto(url)
   assert.equal(await p.locator('a[href="/r35"]').count(),1)
   await p.locator('a[href="/r34"]').waitFor({state:'attached'})
   await p.goto(url+'r35')
  } else {
   const uri=file(local?'35 本机选区叠图.html':'35 自适应选区.html')
   if(!local)assert(!/data:image|data\/r35\/|"question":/.test(fs.readFileSync(uri,'utf8')))
   await p.goto(pathToFileURL(uri).href)
  }
  assert.equal(await p.locator('#scores tr').count(),4)
  assert.equal(await p.locator('#timing option').count(),48)
  assert.equal(await p.locator('#item option').count(),384)
  for(const group of ['attribute','object','relation','all']){
   await p.selectOption('#group',group)
   const summary=group==='all'?result.scores:result.groups[group]
   assert.equal(await p.locator('#scores tr:nth-child(4) td:nth-child(2)').textContent(),
          summary.stats.candidate.hits+'/'+summary.n)
  }
  if(!local&&!online)await p.screenshot({path:file('desktop35.png'),fullPage:true})
  for(const mode of ['fixed','broken','all']){
   const n=mode==='all'?384:result.scores.delta['candidate-r34'][mode]
   if(n===0)continue
   await p.selectOption('#filter',mode)
   assert.equal(await p.locator('#item option').count(),n)
   let i=Number(await p.locator('#item').inputValue())
   await p.click('#pair')
   assert.equal(Number(await p.locator('#item').inputValue()),i^1)
  }
  for(const sample of ['50','216','98']){
   await p.click('[data-case="'+sample+'"]')
   assert.equal(await p.locator('#item').inputValue(),sample)
  }
  await p.click('#next');await p.click('#prev')
  for(const mode of ['old','new']){
   await p.click('[data-mode="'+mode+'"]')
   assert.equal(await p.locator('#grid .a').count(),16)
   assert.equal(await p.locator('#grid .a,#grid .b,#grid .c,#grid .d').count(),32)
  }
  if(local){
   await p.click('#original')
   await p.locator('#photo').evaluate(e=>e.decode())
   assert(await p.locator('#photo').evaluate(e=>e.naturalWidth>0))
   assert.equal(await p.locator('#grid .a').count(),0)
  }else assert(!(await p.locator('#photo').isVisible()))
  await p.click('summary')
  await p.selectOption('#timing','47')
  assert.equal(await p.locator('#samples tr').count(),3)
  await p.setViewportSize({width:390,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  if(!local&&!online)await p.screenshot({path:file('mobile35.png'),fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R35 OK, desktop + mobile, 384 images, 3 groups, 48 timing rows, local',local,
        await p.locator('footer').innerText())
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
