/* Create a local UI screenshot with known tiny text and measured label locations. */
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs')
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try{
 const page=await browser.newPage({viewport:{width:1680,height:960}})
 const cells=['北区资料室','设备编号 QX-7316','预约时间 14:35','陈列区 B17','样本批次 583924','复核日期 2027-04-19','请走西侧通道','访客代码 KL-4285','开放时间 09:20']
 await page.setContent('<style>body{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#f2f5fa;color:#19253b}main{padding:99px 120px}h1{font-size:30px;margin-bottom:48px}section{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}div{background:white;padding:40px;height:92px;display:grid;place-content:center;border:1px solid #d9dfed;border-radius:12px}</style><main><h1>实验室信息板</h1><section>'+cells.map((s,i)=>'<div><span style="font-size:'+(16-2*Math.floor(i/3))+'px">'+s+'</span></div>').join('')+'</section></main>')
 await page.evaluate(()=>document.fonts.ready)
 const items=await page.locator('span').evaluateAll(items=>items.map(el=>{const {left,top,right,bottom}=el.getBoundingClientRect();return {text:el.textContent,box:[left,top,right,bottom]}}))
 const dir=path.resolve('runs/reading-card')
 fs.mkdirSync(dir,{recursive:true})
 fs.writeFileSync(path.join(dir,'labels.json'),JSON.stringify(items))
 await page.screenshot({path:path.join(dir,'board.png')})
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
