// Real-model smoke test, invoked by tests/run_browser.py --chat.
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict')
const url=process.argv[2], dir=path.resolve('runs/studio-browser')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
  const p=await browser.newPage({viewport:{width:1366,height:910}}), errors=[]
  p.setDefaultTimeout(15000)
  p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)})
  p.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(url))errors.push(r.url())})
  p.on('response',r=>{if(r.status()>=400)errors.push([r.url(),r.status()])})
  p.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,160))})
  const wait=()=>p.waitForFunction(()=>document.querySelector('#filetag').textContent==='本机示例'&&!document.querySelector('#ask').disabled)
  const shot=async name=>{await p.waitForTimeout(200);await p.screenshot({path:path.join(dir,'chat-'+name+'.png'),fullPage:true})}
  const width=async w=>{await p.setViewportSize({width:w,height:910});await p.waitForTimeout(180);assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),w)}
  const exportJSON=async()=>{
   const download=p.waitForEvent('download');await p.click('#chatExport')
   const data=JSON.parse(fs.readFileSync(await (await download).path(),'utf8'))
   assert(!JSON.stringify(data).includes('data:image/'))
   return data.turns
  }
  const ask=async(q,compare,depth)=>{
   await p.setChecked('#pairChat',compare)
   await p.fill('#ask',q)
   const req=p.waitForResponse(r=>r.url()===url+'chat',{timeout:180000})
   await p.press('#ask','Enter')
   const response=await req
   assert(response.ok())
   await p.waitForFunction(()=>document.querySelector('#abortChat').hidden,null,{timeout:200000})
   assert(!await p.isVisible('#chatNotice'),await p.textContent('#chatNotice'))
   // Media previews can evict response bodies from Edge's inspector cache.
   // Validate the displayed answer and the user's saved record instead.
   const saved=(await exportJSON()).at(-1)
   assert.equal(saved.question,q)
   const r=saved.result
   assert.equal(await p.locator('#turns article').last().locator('.reply').first().textContent(),r.full.text)
   assert.equal(r.context,depth);assert.equal(!!r.compact,compare)
   assert(/[\u3400-\u9fff]/.test(r.full.text))
   if(compare){
    assert.equal(r.compact.kept.length,Math.ceil(r.count/2))
    assert.equal(new Set(r.compact.kept).size,r.compact.kept.length)
    assert.equal(await p.locator('#frameChoices button').count(),r.kind==='image'?0:8)
    await p.waitForFunction(()=>document.querySelector('#tokenView').width===900)
    assert(await p.isVisible('#inspect'))
   }
   console.log(r.kind,q,r.full.text.slice(0,95),r.context,'cache',r.cache_hit,'peak MiB',r.peak_mib)
   return r
  }
  await p.goto(url);await wait()
  assert(await p.isVisible('#chatPanel'))
  await shot('home');await width(390);await shot('mobile');await width(1366)
  await p.click('#suggestions button:first-child');assert((await p.inputValue('#ask')).length>0)
  await p.setInputFiles('#file',path.resolve('data/gqa/2341884.jpg'))
  assert.equal(await p.inputValue('#ask'),'')
  const a=await ask('图中主要的食物叫什么？用中文回答。',true,0)
  assert.equal(a.cache_hit,false);assert.match(a.full.text,/披萨|比萨|披薩/)
  await shot('image')
  const b=await ask('它上面有哪些配料？',false,1)
  assert(b.cache_hit);assert.equal((await exportJSON()).length,2)
  await p.click('#turns .viewSelection');assert(await p.isVisible('#inspect'))
  await p.click('#labTab');assert(await p.isVisible('#labPanel'));assert(!await p.isVisible('#chatPanel'))
  await p.click('#chatTab');assert.equal(await p.locator('#turns article').count(),2)
  if(fs.existsSync('data/gqa/2360477.jpg')){
   await p.setInputFiles('#file',path.resolve('data/gqa/2360477.jpg'))
   assert.equal(await p.locator('#turns article').count(),0)
   const d=await ask('我想把烤箱打开，手得往画面哪儿伸呀？用一句话告诉我。',false,0)
   assert.equal(d.cache_hit,false)
   const e=await ask('那它玻璃门上倒映出来的地板是啥花纹？',true,1)
   assert(e.cache_hit)
   await shot('kitchen')
  }
  await p.click('#video');await wait();assert.equal(await p.locator('#turns article').count(),0)
  await p.setInputFiles('#file',process.argv[3])
  const c=await ask('视频里什么东西在转动？',true,0)
  assert.equal(c.cache_hit,false);assert.equal(c.grid[0],4)
  assert.equal(await p.locator('#frameChoices button').count(),8)
  await p.locator('#frameChoices button').last().click()
  assert.match(await p.textContent('#tileHelp'),/第 8 帧/)
  await p.uncheck('#paths');await p.check('#paths')
  await width(390);await shot('video-mobile');await width(1366);await shot('video')
  await ask('它们周围的环境是什么样的？',false,1)
  assert.equal((await exportJSON()).length,2)
  await p.click('#chatReset');assert.equal(await p.locator('#turns article').count(),0)
  assert(await p.isHidden('#chatExport'))
  await p.fill('#ask','请用五段话详细介绍所见的环境和设备。')
  const pending=p.waitForResponse(r=>r.url()===url+'chat')
  await p.click('#sendChat')
  assert((await pending).ok())
  await p.waitForFunction(()=>document.querySelector('.reply')?.textContent.length>0,null,{timeout:60000})
  console.log('stopping generation')
  const stop=p.waitForResponse(r=>r.url()===url+'stop')
  await p.click('#abortChat')
  assert((await stop).ok())
  await p.waitForFunction(()=>document.querySelector('#chatNotice').textContent.includes('已停止'))
  assert.equal(await p.locator('#turns article').count(),0)
  console.log('stopped, resubmitting')
  await ask('只用一个词告诉我画面里的主要设备。',false,0)
  if(fs.existsSync('models/video/model.safetensors')){
   await p.click('#labTab')
   await p.fill('#q','What object is spinning?')
   const request=p.waitForResponse(r=>r.url()===url+'predict',{timeout:120000})
   await p.click('#run')
   assert((await request).ok())
   await p.waitForFunction(()=>!document.querySelector('#run').disabled,null,{timeout:60000})
   assert(await p.isVisible('#results'),await p.textContent('#message'))
   assert((await p.textContent('#beforeText')).trim()&&(await p.textContent('#afterText')).trim())
   await p.click('#chatTab')
   const after=await ask('它们附近有水吗？',false,1)
   assert(after.loaded&&!after.cache_hit)
  }
  const clear=p.waitForResponse(r=>r.url()===url+'clear')
  await p.click('#clear')
  assert((await clear).ok())
  await p.waitForFunction(()=>document.querySelector('#message').textContent.includes('本机模型缓存已清空'))
  assert.deepEqual(errors,[])
  console.log('CHAT QA OK')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
