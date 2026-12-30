// Real browser exercise using the first historical development lamp clip only.
const {chromium}=require("playwright")
const fs=require("node:fs"),assert=require("node:assert/strict"),path=require("node:path")
const url=process.argv[2]||"http://127.0.0.1:8767/"
;(async()=>{
 const browser=await chromium.launch({channel:"msedge",headless:true,args:["--disable-gpu"]})
 const page=await browser.newPage({viewport:{width:1360,height:940}})
 const errors=[]
 page.on("pageerror",e=>errors.push(e.message))
 page.setDefaultTimeout(180000)
 const folder="runs/studio-browser"
 fs.mkdirSync(folder,{recursive:true})
 try{
  await page.goto(url+"#lab")
  assert.match(await page.title(),/R28/)
  const ready=()=>page.waitForFunction(()=>!document.querySelector("#run").disabled)
  await ready()
  await page.click("#video")
  await ready()
  await page.selectOption("#mode","guarded")
  await page.check("#onlyBridge")
  await page.check("#reuse")
  await page.check("#replay")
  async function ask(text){
   await page.fill("#q",text)
   const res=page.waitForResponse(r=>r.url()===url+"predict")
   await page.click("#run")
   const response=await res
   await ready()
   assert(response.ok(),await page.locator('body').innerText().then(s=>s.slice(-250)))
   // Read the public JSON export. Browser inspector caches can evict responses
   // to uploads larger than ten megabytes before Playwright reads their body.
   const exported=page.waitForEvent("download")
   await page.click("#save")
   const file=await exported
   const out=JSON.parse(fs.readFileSync(await file.path()))
   assert(!out.photos && out.question===text)
   assert.equal(out.count,176)
   assert.equal(out.original,null)
   assert(await page.isVisible("#verifyBox"))
   return out
  }
  const vision=await ask("Where is this?"+'\nA. A field\nB. A classroom\nC. A library')
  assert.equal(vision.guarded.route,"visual")
  const keep=await ask("Is the water hot?"+'\nA. Yes\nB. No')
  assert.equal(keep.guarded.reason,"unsupported")
  assert.equal(keep.compressed,keep.guarded.base)
  const row=JSON.parse(fs.readFileSync("data/ensemble/state_change.json")).find(r=>r.question.includes("lighting device"))
  await page.setInputFiles("#file",path.resolve("data/ensemble/state_change",row.video))
  await page.waitForFunction(()=>document.querySelector("#filetag").textContent==="本次上传")
  const q="Is the lamp on at any point?\nA. Yes\nB. No\nC. Not sure"
  const out=await ask(q)
  assert.equal(out.guarded.route,"light")
  assert.equal(out.guarded.signal.points.length,8)
  assert.equal(await page.locator("#votes span").count(),8)
  assert.match(await page.innerText("#voteInfo"),/局部亮度/)
  await page.locator("#film button").nth(out.guarded.signal.bright).click()
  await page.waitForTimeout(500)
  await page.locator("#results").screenshot({path:path.join(folder,"r26-state.png")})
  await page.uncheck("#replay")
  const plain=await ask(q)
  assert.deepEqual(plain.guarded.signal,out.guarded.signal)
  assert.deepEqual(plain.scores,out.scores)
  const second=await ask("Was the light switched on?\nA. No\nB. Yes")
  assert(second.guarded.cache_hit)
  await page.setViewportSize({width:390,height:844})
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390)
  await page.locator("#verifyBox").screenshot({path:path.join(folder,"r26-mobile.png")})
  assert.deepEqual(errors,[])
  console.log("R26 visual, keep, lamp, graph parity, cached follow-up and narrow screen passed")
 }finally{
  await page.click("#clear",{timeout:4000}).catch(()=>{})
  await page.waitForTimeout(700)
  await browser.close()
 }
})().catch(e=>{console.error(e);process.exitCode=1})
