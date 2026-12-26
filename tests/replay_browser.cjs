// Run with node tests/replay_browser.cjs path/to/replay-report.html
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 const dir=path.resolve('runs/replay-browser')
 fs.mkdirSync(dir,{recursive:true})
 try{
  const p=await b.newPage({offline:true}),errs=[]
  p.on('pageerror',e=>errs.push(e.message))
  p.on('request',r=>{if(/^https?:/.test(r.url()))errs.push(r.url())})
  await p.goto(pathToFileURL(path.resolve(process.argv[2])).href)
  const data=JSON.parse(fs.readFileSync('examples/replay/fresh/timing.json'))
  const summary=JSON.parse(fs.readFileSync('examples/replay/fresh/summary.json'))
  const sources=Object.keys(summary.pairs[0].by_source)
  assert.equal(await p.locator('#rows tr').count(),5)
  assert.equal(await p.locator('#pick button').count(),12)
  assert.match(await p.textContent('#checks'),/668 \/ 668/)
  assert.match(await p.textContent('#fallback'),/454/)
  for(const w of [1366,390]){
   await p.setViewportSize({width:w,height:930})
   await p.selectOption('#pair','0')
   await p.locator('#pick button').first().click()
   assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),w)
   await p.screenshot({path:path.join(dir,'report'+w+'.png'),fullPage:true})
   for(let i=0;i<6;i++){
    await p.selectOption('#pair',String(i))
    const pair=summary.pairs[i]
    assert((await p.textContent('#interval')).includes(pair.ratio.toFixed(3)))
    for(const j of [i,11-i]){
     await p.locator('#pick button').nth(j).click()
     assert((await p.textContent('#src')).includes(sources[j]))
     const row=data.find(t=>t.source===sources[j]&&t.trial===4&&t.method==='fast_project')
     assert.equal(await p.textContent('#trials tr:last-child td:last-child'),row.ms.toFixed(2))
     assert.equal(await p.locator('#trials tr.hot').count(),2)
    }
   }
   await p.click('summary')
   assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),w)
   assert.doesNotMatch(await p.locator('body').innerText(),/NaN|undefined|Infinity/)
  }
  const saved=p.waitForEvent('download')
  await p.click('#download')
  const lines=fs.readFileSync(await (await saved).path(),'utf8').trim().split(/\r?\n/)
  assert.equal(lines.length,301)
  const fields=lines.shift().split(',')
  assert.deepEqual(lines,data.map(t=>fields.map(k=>t[k]).join(',')))
  assert.deepEqual(errs,[])
  console.log('Verified offline replay, all 12 inputs and 6 comparisons, 300 downloaded rows, desktop and mobile')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
