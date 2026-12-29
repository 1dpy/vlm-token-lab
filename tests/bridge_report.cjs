const {chromium}=require('playwright')
const assert=require('node:assert/strict'),path=require('node:path'),{pathToFileURL}=require('node:url')
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try {
  const p=await b.newPage({viewport:{width:1260,height:1000}}),errors=[]
  p.on('pageerror',err=>errors.push(err.message))
  await p.goto(pathToFileURL(path.resolve(process.argv[2]||'runs/23 四帧编码与逐格补全.html')).href)
  assert.equal(await p.locator('#table tbody tr').count(),7)
  assert.equal(await p.locator('#trials tbody tr').count(),24)
  await p.screenshot({path:'runs/bridge/overview.png',fullPage:true})
  for(const [task,n] of [['all',579],['fine_grained_action',200],['object_interaction',196],['moving_attribute',183]]){
   await p.selectOption('#subset',task)
   assert.equal(await p.locator('#pick option').count(),n)
   assert.equal(await p.locator('#strip div.real').count(),4)
   assert.equal(await p.locator('#values tbody tr').count(),7)
   for(const mode of ['full','quick','four','uniform','nearest','linear']){
    await p.selectOption('#ref',mode)
    for(const f of ['win','loss','same']){
     await p.selectOption('#filter',f)
     if(await p.locator('#pick option').count()){
      if(f!=='same')assert.equal(await p.locator('#values tr.ours td').last().innerText(),f==='win'?'正确':'错误')
      await p.click('#next')
      await p.click('#prev')
     }
    }
    await p.selectOption('#filter','any')
   }
  }
  await p.selectOption('#subset','all')
  await p.selectOption('#target','four')
  await p.selectOption('#ref','quick')
  await p.selectOption('#filter','win')
  assert.equal(await p.locator('#pick option').count(),38)
  await p.selectOption('#filter','loss')
  assert.equal(await p.locator('#pick option').count(),28)
  await p.setViewportSize({width:390,height:844})
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),390)
  await p.screenshot({path:'runs/bridge/phone.png'})
  assert.deepEqual(errors,[])
  console.log('OK · 579 records, all filters, 24 timing rows, desktop/mobile')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
