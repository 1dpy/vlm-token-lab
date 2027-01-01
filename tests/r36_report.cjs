/* Browser checks for the CPU-only, opt-in raw image and HTTP reports. */
const {chromium}=require('playwright'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url')
const mode=process.argv[2]||'portable',local=mode==='local',server=mode.startsWith('http')
const root=path.resolve(__dirname,'..')
const summary=require('../examples/axis/summary.json')
const plan=require('../examples/axis/plan.json')
const raw=require('../examples/axis/confirm.json')
const groups=['relations','horizontal','vertical','position','directions','control']
;(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await b.newPage({viewport:{width:1376,height:915}})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  if(server){
   await p.goto(mode)
   for(const route of ['r34','r35','r36'])assert.equal(await p.locator('a[href="/'+route+'"]').count(),1)
   await p.goto(mode+'r36')
  }else{
   const file=path.join(root,'runs',local?'36 本机空间证据.html':'36 空间关系保护.html')
   if(!local)assert(!/data:image|data\/r36\/|"question":/.test(fs.readFileSync(file,'utf8')))
   await p.goto(pathToFileURL(file).href)
  }
  assert.equal(await p.locator('#case option').count(),384)
  if(!server&&!local)await p.screenshot({path:path.join(root,'runs/desktop36.png'),fullPage:true})
  for(const group of groups){
   await p.selectOption('#group',group)
   const data=summary.groups[group]
   assert.equal(await p.locator('#stats tr:nth-child(4) td:nth-child(2)').textContent(),
                data.stats.axis.hits+'/'+data.n)
   assert.equal(await p.locator('#case option').count(),data.n)
   const delta=data.delta['axis-r34']
   for(const [status,count] of [['改对',delta.fixed],['误改',delta.broken],['全部',data.n]]){
    if(!count)continue
    await p.selectOption('#change',status)
    assert.equal(await p.locator('#case option').count(),count)
    if(local)await p.locator('#photo').evaluate(e=>e.decode())
   }
   await p.click('#next');await p.click('#prev')
   const i=Number(await p.locator('#case').inputValue())
   for(const arm of ['r34','roles','axis']){
    await p.click('[data-mode="'+arm+'"]')
    const indices=await p.locator('#grid i').evaluateAll(nodes=>nodes.flatMap((n,i)=>n.className?[i]:[]))
    assert.deepEqual(indices,raw[i].scores[arm].idx)
    assert.equal(await p.locator('#grid .anchor').count(),16)
   }
   assert.equal(await p.locator('#grid .slot').count(),new Set(raw[i].scores.axis.slots||[]).size)
   await p.click('[data-mode="delta"]')
   assert.equal(await p.locator('#grid .slot').count(),await p.locator('#grid .removed').count())
   if(local){
    await p.click('#original')
    assert.equal(await p.locator('#grid i[class]').count(),0)
   }else assert(!await p.locator('#photo').isVisible())
  }
  await p.selectOption('#group','relations')
  await p.click('[data-mode="axis"]')
  await p.locator('summary').last().click()
  assert.equal(await p.locator('#time option').count(),48)
  await p.selectOption('#time','47')
  assert((await p.locator('#time option:checked').innerText()).includes(String(plan.timed[47]+1)))
  assert.equal(await p.locator('#samples tr').count(),3)
  await p.setViewportSize({width:390,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  if(!server&&!local)await p.screenshot({path:path.join(root,'runs/mobile36.png'),fullPage:true})
  assert.deepEqual(errors,[])
  console.log('R36 OK, six groups, slot identity, flips, timing, desktop + mobile, local',local,
              await p.locator('footer').innerText())
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
