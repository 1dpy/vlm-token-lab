// Requires the locally prepared images. The report must remain usable with no network.
const {chromium}=require("playwright");
const path=require("node:path"),fs=require("node:fs"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url"),zlib=require("node:zlib");
(async()=>{
 const browser=await chromium.launch({channel:"msedge",headless:true,args:["--disable-gpu"]});
 try{
  const dir="runs/fusion-browser";
  fs.mkdirSync(dir,{recursive:true});
  const p=await browser.newPage({offline:true,viewport:{width:1366,height:980}});
  const errors=[];
  p.on("pageerror",e=>errors.push(e.message));
  p.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
  const ready=async()=>p.waitForFunction(()=>{
   const drawn=document.querySelector("#panes").dataset.drawn;
   return drawn&&document.querySelector("#qid").textContent.endsWith(drawn)&&
   ["a","b"].every(id=>document.getElementById(id).getContext("2d").getImageData(310,310,1,1).data[3]===255)
  },null,{timeout:10000});
  await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  await ready();
  const phases=await p.locator("#phase option").evaluateAll(nodes=>nodes.map(x=>x.value));
  assert.deepEqual(phases,process.argv.includes("--dev-only")?["dev"]:["hold","dev"]);
  for(const phase of phases){
   const src="examples/fusion/"+phase;
   const records=JSON.parse(zlib.gunzipSync(fs.readFileSync(src+"/records.json.gz"))).flatMap(x=>x.rows);
   const summary=JSON.parse(fs.readFileSync(src+"/summary.json"));
   await p.selectOption("#phase",phase);await ready();
   assert.equal(await p.locator("#case option").count(),records.length);
   assert.equal(await p.locator("#rows tr").count(),7);
   assert.equal(await p.locator("#allRows tr").count(),7);
   const idx=records.findIndex(x=>x.strict.length>1&&x.expanded.length>1),r=records[idx];
   await p.selectOption("#case",String(idx));await ready();
   for(const width of [1366,390]){
    await p.setViewportSize({width,height:980});
    await p.screenshot({path:path.join(dir,phase+width+".png"),fullPage:true});
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width);
    for(const [id,links] of [["a",r.strict],["b",r.expanded]]){
     const cell=links[0][0];
     const size=await p.locator("#"+id).boundingBox();
     await p.locator("#"+id).click({position:{x:(cell%24+.5)*size.width/24,y:(Math.floor(cell/24)+.5)*size.height/24}});
     assert((await p.textContent("#traceTitle")).endsWith("1 / "+links.length));
     await p.click("#forth");assert((await p.textContent("#traceTitle")).endsWith("2 / "+links.length));
     await p.click("#back");
     assert.equal((await p.textContent("#share")).includes("注意力分数"),id==="b");
    }
    await p.uncheck("#overlay");await p.check("#overlay");
    await p.click("#sibling");await ready();
    assert((await p.textContent("#qid")).endsWith(records[idx^1].qid));
    await p.click("#sibling");await ready();
    await p.locator("#rows button").nth(3).click();
    assert((await p.textContent("#interpret")).includes("扩大融合"));
    await p.locator("#rows button").last().click();
    assert.equal((await p.locator("#rows tr").last().locator("td").last().textContent()),r.modes.local.js.toFixed(6));
    await p.evaluate(()=>scrollTo(0,0));
   }
   for(const cmp of Object.keys(summary.contrasts)){
    await p.selectOption("#method",cmp);
    const c=summary.contrasts[cmp];
    assert((await p.textContent("#summary")).includes(c.js.mean.toFixed(6)));
    assert.equal(await p.locator("#allRows tr.current").count(),2);
   }
   await p.click("#geometry summary");
   assert.match(await p.textContent("#spatial"),/未|没有/);
   await p.click("#geometry summary");
   if(phase==="hold"){
    await p.selectOption("#filter","repair");await ready();
    assert.equal(await p.locator("#case option").count(),2);
    for(const id of ["8","47"]){
     await p.selectOption("#case",id);await ready();
     assert.match(await p.textContent("#interpret"),/局部补偿恢复/);
    }
   }
   for(const filter of ["gain","loss","diff","wrong","closer","farther","any","all"]){
    if(await p.locator('#filter option[value="'+filter+'"]').isDisabled())continue;
    await p.selectOption("#filter",filter);await ready();
    const q=records[Number(await p.inputValue("#case"))].modes;
    if(filter==="closer")assert(q.local.js<q.strict.js);
    if(filter==="loss")assert(!q.local.correct&&q.strict.correct);
    if(filter==="gain")assert(q.local.correct&&!q.strict.correct);
    if(filter==="wrong")assert(!q.full.correct);
   }
   // Walk every question once to catch damaged image payloads and stale draw calls.
   for(let i=0;i<records.length;i++){
    await p.selectOption("#case",String(i));await ready();
    assert((await p.textContent("#qid")).endsWith(records[i].qid));
    assert.equal(await p.textContent("#countB"),records[i].expanded.length+" 个来源");
   }
   assert(await p.isDisabled("#next"));await p.click("#prev");await ready();await p.click("#next");await ready();
   console.log("Checked",phase,records.length,"questions at 1366/390 px");
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
