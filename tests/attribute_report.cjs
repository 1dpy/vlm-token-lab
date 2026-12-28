// Run after constructing the local GQA / MVBench viewer.
const {chromium}=require('playwright'),path=require('node:path'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await browser.newPage({viewport:{width:1150,height:875}}),errors=[]
  p.on('pageerror',e=>errors.push(e.message));p.setDefaultTimeout(10000)
  await p.goto(pathToFileURL(path.resolve(process.argv[2]||'runs/19 局部放大与视频判时.html')).href)
  const n=()=>p.locator('#pick option').count(), choose=(id,v)=>p.selectOption('#'+id,v)
  assert.equal(await n(),163)
  await p.setChecked('#tiles',true)
  assert(await p.locator('.tile').count()>0)
  await p.waitForFunction(()=>Array.from(document.images).every(im=>im.naturalWidth))
  await p.screenshot({path:'runs/check-appearance.png',fullPage:true})
  await choose('filter','gain');assert.equal(await n(),5)
  await choose('filter','loss');assert.equal(await n(),1)
  await choose('split','confirm');assert.equal(await n(),81)
  await choose('filter','loss');assert(await p.isVisible('#empty'))
  await choose('group','action');assert.equal(await n(),17)
  await choose('compare','zoom')
  await p.click('#video');assert.equal(await n(),160)
  assert.match(await p.innerText('#source'),/DOYQE/)
  assert.equal(await p.locator('.band i').count(),144)
  assert.equal(await p.locator('.anchor').count(),4)
  await p.screenshot({path:'runs/check-clock.png',fullPage:true})
  await choose('filter','gain');assert.equal(await n(),41)
  await choose('filter','loss');assert.equal(await n(),17)
  await p.click('#prev');await p.click('#next')
  await p.setViewportSize({width:390,height:860})
  for(const id of ['video','image']){
   await p.click('#'+id)
   assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),390)
  }
  assert.deepEqual(errors,[])
  console.log('OK: 163 + 81 photo queries and 160 video questions, desktop and mobile')
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
