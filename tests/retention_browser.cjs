const {chromium}=require("playwright")
const fs=require("node:fs"),assert=require("node:assert/strict")
const url=process.argv[2]||"http://127.0.0.1:8767/"
;(async()=>{
 const browser=await chromium.launch({channel:"msedge",headless:true,args:["--disable-gpu"]})
 const page=await browser.newPage({viewport:{width:1360,height:940}})
 const errors=[]
 page.on("pageerror",e=>errors.push(e.message))
 page.setDefaultTimeout(180000)
 const ready=()=>page.waitForFunction(()=>!document.querySelector("#run").disabled)
 try{
  await page.goto(url+"#lab")
  assert.match(await page.title(),/R28/)
  await ready()
  await page.click("#video")
  await ready()
  assert.equal(await page.locator('#mode').inputValue(),'quick')
  await page.check("#reuse")
  await page.check("#replay")
  const q="Where is this?\nA. A field\nB. A classroom\nC. A library"
  async function run(mode,only=false){
   await page.selectOption("#mode",mode)
   if(mode==="retain")await page.setChecked("#onlyBridge",only)
   await page.fill("#q",q)
   const req=page.waitForResponse(r=>r.url()===url+"predict")
   await page.click("#run")
   const response=await req
   await ready()
   assert(response.ok(),await page.locator("body").innerText().then(s=>s.slice(-260)))
   const downloaded=page.waitForEvent("download")
   await page.click("#save")
   const d=await downloaded
   const out=JSON.parse(fs.readFileSync(await d.path()))
   assert.equal(out.count,176)
   assert.equal(out.mode,mode+(only?"_only":""))
   assert.equal(out.original===null,only)
   assert.equal(out.scores[1].length,3)
   assert(!out.photos)
   return out
  }
  const region=await run("retain")
  assert.equal(region.retention.regions,128)
  assert.match(await page.innerText('#rate'),/第 6 层/)
  await page.locator("#results").screenshot({path:"runs/r28-live.png"})
  const only=await run("retain",true)
  assert.deepEqual(only.scores[1],region.scores[1])
  const old=await run("drop176"),reuse=await run("reuse5")
  assert.deepEqual(old.kept,reuse.kept)
  assert.deepEqual(old.scores[0],region.scores[0])
  await page.uncheck("#replay")
  const plain=await run("retain")
  assert.deepEqual(plain.kept,region.kept)
  assert.deepEqual(plain.scores,region.scores)
  await page.setViewportSize({width:390,height:844})
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.deepEqual(errors,[])
  console.log("R28 live OK: original default, 3 controls, 128 regions, graph and eager parity, 176 positions, single path, mobile")
 }finally{
  await page.click("#clear",{timeout:4000}).catch(()=>{})
  await browser.close()
 }
})().catch(e=>{console.error(e);process.exitCode=1})
