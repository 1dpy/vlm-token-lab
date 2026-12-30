const {chromium}=require('playwright')
const assert=require('node:assert/strict'),path=require('node:path')
const {pathToFileURL}=require('node:url')
const summary=require('../examples/retention/summary.json')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await browser.newPage({viewport:{width:1200,height:900}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  await p.goto(pathToFileURL(path.resolve('runs/28 问题感知证据保留.html')).href)
  const count=()=>p.locator('#pick option').count()
  const width=async()=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  for(const group of ['video','objects','development']){
   await p.click('[data-group='+group+']')
   const s=summary[group]
   assert.equal(await count(),s.missed)
   await p.selectOption('#filter',{index:1})
   assert.equal(await count(),group==='development'?22:s.scores.retain.restored)
   await p.selectOption('#filter',{index:5})
   assert.equal(await count(),s.n)
   await p.click('#next')
   assert.equal(await p.locator('#pick').inputValue(),'1')
   if(group!=='development'){
    assert.equal(await p.locator('#frames i').count(),512)
    assert.equal(await p.locator('#frames i:is(.a,.b)').count(),176)
    assert.equal(await p.locator('#frames i:is(.a,.c)').count(),176)
    for(const [name,key] of [['reuse','retain-reuse'],['drop','retain-drop']]){
     await p.selectOption('#base',name)
     await p.selectOption('#filter',{index:3})
     assert.equal(await count(),s.paired[key].gain)
     await p.selectOption('#filter',{index:4})
     assert.equal(await count(),s.paired[key].loss)
    }
   }else assert(await p.isHidden('#gridPanel'))
   await width()
  }
  await p.click('[data-group=video]')
  await p.screenshot({path:'runs/check28.png',fullPage:true})
  await p.setViewportSize({width:390,height:844})
  await p.selectOption('#base','swap')
  await width()
  await p.screenshot({path:'runs/mobile28.png',fullPage:true})
  await p.click('[data-group=development]')
  await width()
  assert.equal(await p.locator('#times tr').count(),5)
  assert.deepEqual(errors,[])
  console.log('R28 OK: 710 / 176 / 470 questions, paired filters, 512-cell maps with 176 kept, desktop + mobile')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
