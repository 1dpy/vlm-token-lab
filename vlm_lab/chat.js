// History lives in this tab. It is never recovered from another tab or from disk.
let talking=location.hash==='#chat'||(chatReady&&location.hash!=='#lab');
let turns=[],chatAbort=null,inspection=null,viewFrame=0,viewToken=0;
let roi=null,replyTo=null,boxing=false,dragBox=null,showMarks=true,support=null;
const strips=new Map(),videoPhotos=new Map();
const modesVideo={story:'按时间对照',timeline:'问题匹配与时间参照',search:'按问题找画面',question:'按问题选帧原版',adaptive:'按内容自适应',fixed8:'固定 8 帧',matched:'等量均匀'};
const matchReady=/*MATCH_READY*/false;
const sampleKey=a=>['question','timeline','story'].includes(a.mode)?a.mode+':'+a.indices.join(','):a.mode;
if(!matchReady){
 for(const mode of ['question','search','timeline']){
  const opt=$('sampleMode').querySelector('[value="'+mode+'"]');
  opt.disabled=true;opt.textContent=modesVideo[mode]+' · 需安装 SigLIP 2'
 }
}
let cropPhotos=new Map();
const headerTitle=document.querySelector('.intro h1'),introText=document.querySelector('.intro p');
function refreshWorkspace(){
 document.body.classList.toggle('chatMode',talking);
 $('chatTab').setAttribute('aria-pressed',talking);
 $('labTab').setAttribute('aria-pressed',!talking);
 $('chatPanel').hidden=$('chatHelp').hidden=!talking;
 $('labPanel').hidden=$('labHelp').hidden=talking;
 $('results').hidden=talking||!chosen;
 $('inspect').hidden=!talking||!inspection;
 $('noModel').hidden=chatReady;
 headerTitle.textContent=talking?'图像与视频问答':'视觉标记压缩实验台';
 introText.textContent=talking?'用自己的话提问，或接着上一个回答追问。':'换个问题，比较保留的画面细节、答案和耗时。';
 if(talking&&!adaptive)introText.textContent='此窗口为旧版，请重新双击启动文件，进入自适应抽帧版。';
 refreshTools();
 if(!talking&&chosen)draw();
 chatButtons()
}
function workspace(value){
 if(busy||talking===value)return;
 talking=value;stop();note('');
 history.replaceState(null,'',talking?'#chat':'#lab');
 refreshWorkspace()
}
$('chatTab').onclick=()=>workspace(true);
$('labTab').onclick=()=>workspace(false);
$('endServer').onclick=async()=>{
 if(busy||!confirm('退出本机推理服务并释放显存？其他已打开的实验台页面也会断开。'))return;
 lock(true);
 try{
  const res=await fetch('/shutdown',{method:'POST',headers});
  if(!res.ok||!(await res.json()).ok)throw Error();
  reset();$('workspace').hidden=true;$('endServer').hidden=true;
  document.querySelector('main').replaceChildren(node('p','notice','推理服务已退出。双击启动文件即可再次打开。'))
 }catch{lock(false);chatButtons();note('无法关闭服务，请检查启动窗口。',true)}
};
function chatButtons(){
 const n=turns.length;
 $('chatReset').hidden=$('chatExport').hidden=n===0;
 $('sendChat').disabled=busy||!chatReady||!blob||!$('ask').value.trim();
 $('sendChat').hidden=!!chatAbort;
 $('abortChat').hidden=!chatAbort;
 $('abortChat').disabled=false;
 $('ask').disabled=busy||!chatReady;
 $('welcome').hidden=n>0||!!chatAbort||!chatReady;
 txt('chars',$('ask').value.length+' / 800');
 const previous=n?turns[n-1].result.context:0;
 txt('memory',n?'已对话 '+n+' 轮'+(previous?' · 最近一次参考了 '+previous+' 轮上文':' · 可直接追问'):'支持连续追问 · Enter 发送');
}
function chatHints(example){
 const video=kind==='video';
 const extra=example&&$('filetag').dataset.extra;
 const qs=extra==='people'?[['找坐着的人','坐着的男人在哪里？'],['比较远近','近处的男人和远处的人各自在做什么？'],['看装备','离镜头最近的人戴着什么？']]:
 extra==='motion'?[['看方向','画面中的绿色球往哪个方向移动？'],['找其他物体','还有哪些物体？'],['比较位置','绿色球最初和最后的位置有什么变化？']]:
 extra==='leaves'?[['比较颜色','叶子的颜色是如何变化的？请用一句短话回答。'],['观察纹路','叶子上的纹路是什么样的？'],['描述变化','最开始和最后的画面有什么不同？']]:
 video?
 (example?[['识别主体','画面中正在转动的是什么？'],['描述环境','描述一下这些装置周围的环境。'],['观察变化','从开头到结尾，哪些东西在动？']]:
 [['主要内容','这个视频主要拍了什么？'],['动作变化','按时间顺序，说说画面中的动作和变化。'],['一句话概括','请用一句话概括这个视频。']]):
 (example?[['识别食物','图里最主要的食物是什么？'],['找细节','这份食物上面能看到哪些配料？'],['看位置','叉子在这张图的哪个位置？']]:
 [['描述画面','请简洁地描述这张图。'],['识别文字','请按顺序读出图中能看清的文字。'],['看位置','主要物体在哪里？周围还有什么？']]);
 txt('invitation',video?'可以问动作、场景或画面前后的变化。':'可以问物体、颜色、位置，也可以直接描述你的想法。');
 $('suggestions').replaceChildren(...qs.map(([label,q])=>{
   const b=button(label,()=>{$('ask').value=q;chatButtons();$('ask').focus()});b.title=q;return b
 }))
}
function notifyChat(message,error=false){
 $('chatNotice').hidden=!message;
 $('chatNotice').classList.toggle('error',error);
 txt('chatNotice',message)
}
function resetChat(){
 turns=[];chatPhotos=[];inspection=null;viewToken++;viewFrame=0;
 roi=replyTo=dragBox=support=null;boxing=false;showMarks=true;strips.clear();videoPhotos.clear();cropPhotos.clear();
 $('visionMode').value='auto';$('evidenceItems').replaceChildren();$('detected').replaceChildren();
 $('replyBar').hidden=$('evidencePanel').hidden=$('cropRect').hidden=true;txt('replyText','');
 $('zoomPanel').hidden=true;$('zoomImage').width=1;txt('zoomSize','');
 txt('evidenceTitle','');txt('evidenceInfo','');refreshTools();
 $('ask').value='';$('turns').replaceChildren();$('inspect').hidden=true;
 $('tokenView').width=1;$('frameChoices').replaceChildren();
 for(const id of ['focusQuestion','focusTurn','counts','budget','speedNote','tileHelp'])txt(id,'');
 $('timeTable').replaceChildren();
 notifyChat('');chatHints(false);chatButtons()
}
function node(tag,cls,text=''){
 const el=document.createElement(tag);el.className=cls;el.textContent=text;return el
}
function startTurn(q,compare){
 const item=node('article','');
 if(replyTo!==null||roi)item.append(node('small','askedAbout',[replyTo!==null?'引用第 '+(replyTo+1)+' 轮':'',roi?'框选局部':''].filter(Boolean).join(' · ')));
 item.append(node('p','chatQuestion',q));
 const fields={item};
 for(const key of (compare?['full','compact']:['full'])){
  const area=node('div',key==='compact'?'alt':'');
  fields[key]=node('p','reply','');
  area.append(node('div','turnCap',key==='compact'?'压缩后':(compare?'全量回答':'千问')),fields[key]);
  if(key==='compact')area.hidden=true;
  item.append(area)
 }
 $('turns').append(item);$('dialog').scrollTop=$('dialog').scrollHeight;
 return fields
}
function scrollEnd(){
 const log=$('dialog');log.scrollTop=log.scrollHeight
}
function briefTime(x){return (x/1000).toFixed(2)+' 秒'}
function presentResult(q,r,fields){
 const {photos,thumbs:small,match_thumbs,...payload}=r;
 if(match_thumbs)strips.set(sampleKey(r.sampling.matches),match_thumbs);
 if(small)strips.set(sampleKey(r.sampling),small);
 if(photos){
  if(r.sampling)videoPhotos.set(sampleKey(r.sampling),photos);
  else if(r.roi)cropPhotos.set(JSON.stringify(r.roi),photos);
  else chatPhotos=photos
 }
 turns.push({question:q,result:payload,reply_to:replyTo===null?null:replyTo+1});
 quoteTurn(null);
 const ix=turns.length-1;
 for(const key of ['full','compact']){
  if(!r[key])continue;
  const o=r[key];
  fields[key].textContent=o.text;
  if(o.source==='trajectory'){
   fields[key].parentNode.querySelector('.turnCap').textContent=r.model+' · 直接测量';
   fields[key].parentNode.append(node('small','turnNote',r.trajectory.note+' 分析用时 '+briefTime(r.assist_ms)+'，不含解码。'));
   continue
  }
  if(o.source==='timeline'){
   fields[key].parentNode.querySelector('.turnCap').textContent=r.model;
   fields[key].parentNode.append(node('small','turnNote','千问判断为'+(r.readout.qwen||'未确定')+'，结合完整时间轴后为'+r.readout.selected+'。'));
   continue
  }
  if(o.source==='coordinates'){
   fields[key].parentNode.querySelector('.turnCap').textContent=r.model+(r.boxes.length?' · 按原图坐标计算':'');
   fields[key].parentNode.append(node('small','turnNote','定位 '+briefTime(r.assist_ms)));
   continue
  }
  const timing='生成 '+briefTime(o.total_ms)+' · '+o.tokens+' 个标记'+(key==='full'&&r.assist_ms>20?' · 辅助分析 '+briefTime(r.assist_ms):'');
  fields[key].parentNode.append(node('small','turnNote',timing+(o.limited?' · 已到长度上限，可追问“请继续”':'')));
 }
 if(r.compact){
  const b=button('查看选区　'+r.compact.kept.length+' / '+r.count+' 格 ↓',()=>inspectTurn(ix,true));
  b.className='viewSelection';fields.item.append(b);inspectTurn(ix,false)
 }else{
  inspection=null;$('inspect').hidden=true;viewToken++
 }
 if(adaptive){
  const actions=node('div','replyActions'),quote=button('引用这条',()=>quoteTurn(ix));
  quote.className='quiet quoteButton';actions.append(quote);
  if(r.sampling||r.boxes?.length){
   const label=r.sampling?modesVideo[r.sampling.mode]+' · '+r.times.length+' 帧':r.boxes.length+(r.tool==='read'?' 行文字':' 个定位框');
   const view=button(label+' ↓',()=>showSupport(ix,true));view.className='quiet showEvidence';actions.append(view)
  }
  if(r.warning)fields.item.append(node('small','toolWarning',r.warning));
  fields.item.append(actions);
  showSupport(ix,false)
 }
 scrollEnd();
}
let chatPhotos=[];
async function sendChat(){
 if(busy||!blob||!chatReady)return;
 const q=$('ask').value.trim();if(!q)return;
 const compare=$('pairChat').checked;
 const pair=t=>[t.question,t.result.full.text.replaceAll('<|','< |')];
 const sampling=kind==='video'&&adaptive?$('sampleMode').value:undefined;
 const activeTurns=sampling?turns.filter(t=>t.result.sampling?.mode===sampling):turns;
 const context=activeTurns.slice(adaptive?-10:-6).map(pair);
 const prior=replyTo===null?activeTurns.at(-1):turns[replyTo];
 const ref=prior?.result.boxes;
 const ordinal=/^(那|那么)?(从?[左右上下].{0,10}第[一二三四五六七八九十0-9]+.{0,4}|(左上|右上|左下|右下|中上|中下|左侧中间|右侧中间|正中间|正中央|左中|右中)(角|方|边|部)?(的|那[个只辆位])?)呢[？?]?$/.test(q);
 const same=ref?.length&&ref.every(b=>b.detector&&b.text===ref[0].text);
 const refine=ordinal||(/呢[？?]?$/.test(q)&&!/^那?它/.test(q));
 const subject=ref?.length&&!prior.result.roi&&ref[0].source==='model'&&(ref.length===1||refine&&same)?
  (refine?ref[0].noun||ref[0].text:ref[0].text):null;
 const parent=subject&&ref.length===1&&!refine?ref[0].box:null;
 const parent_box=parent&&parent[2]-parent[0]>=.005&&parent[3]-parent[1]>=.005?parent:null;
 const extra=adaptive?{sampling,mode:kind==='video'?'auto':$('visionMode').value,roi,reply:replyTo===null?null:pair(prior),subject,parent_box}:{};
 const meta=new TextEncoder().encode(JSON.stringify({question:q,history:context,compare,limit:Number($('limitChat').value),...extra}));
 boxing=false;dragBox=null;refreshTools();
 const controller=new AbortController();
 let stopping=false,turnId='';
 async function cancelTurn(){
  if(stopping)return;
  stopping=true;
  $('abortChat').disabled=true;update();
  if(turnId)await requestStop()
 }
 async function requestStop(){
  try{
   const res=await fetch('/stop',{method:'POST',headers:{...headers,'X-Turn':turnId}});
   if(!res.ok)controller.abort();
   else await res.json()
  }catch{controller.abort()}
 }
 chatAbort=cancelTurn;
 $('movie').pause();stop();note('');lock(true);$('ask').value='';chatButtons();
 const fields=startTurn(q,compare),start=performance.now();
 let stage='decode',out=null;
 const states={decode:'读取本机素材',match:'正在匹配问题与候选画面',load:'正在加载千问，首次使用需要一些时间',encode:'读取画面和上文',read:'正在识别原图文字',locate:'正在定位物体',pose:'正在核对人物姿态和动作',zoom:'正在放大候选区域并复查',appearance:'正在核对局部外观和动作',verify:'千问正在对比两个候选区域',scene:'正在核对场景中的物体',full:'千问正在回答',compact:'正在生成压缩后的回答'};
 function update(){notifyChat((stopping?'正在停止，请稍候':states[stage]||'正在处理')+'　'+((performance.now()-start)/1000).toFixed(1)+' 秒')}
 update();const timer=setInterval(update,250);
 function consume(line){
  const d=JSON.parse(line);
  if(d.event==='error')throw Error(d.error);
  if(d.event==='stage'){stage=d.stage;if(stage==='scan')states.scan='扫描画面变化 · 已读 '+d.frames+' 帧';update()}
  if(d.event==='text'){
   const log=$('dialog'),near=log.scrollHeight-log.scrollTop-log.clientHeight<72;
   const field=fields[d.target];field.parentNode.hidden=false;field.textContent=d.text;
   if(near)scrollEnd()
  }
  if(d.event==='done')out=d.result
 }
 try{
  const response=await fetch('/chat',{method:'POST',headers:{...headers,'X-Kind':kind,'X-Text-Bytes':String(meta.length)},
     body:new Blob([meta,blob],{type:'application/octet-stream'}),signal:controller.signal});
  if(!response.ok)throw Error((await response.json()).error||'服务暂时不可用，请刷新页面。');
  turnId=response.headers.get('X-Turn');
  if(stopping)await requestStop();
  const stream=response.body.getReader(),decoder=new TextDecoder();
  let pending='';
  for(;;){
   const {value,done}=await stream.read();
   pending+=decoder.decode(value,{stream:!done});
   const lines=pending.split('\n');pending=lines.pop();
   for(const line of lines)if(line)consume(line);
   if(done)break
  }
  if(stopping||!out)throw Error('回答中断，问题已放回输入框。');
  presentResult(q,out,fields);notifyChat('')
 }catch(e){
  fields.item.remove();$('ask').value=q;
  if(stopping)notifyChat('已停止。本轮不加入上下文。');
  else notifyChat(e instanceof TypeError?'无法连接本机实验台，请检查启动窗口。':e.message,true)
 }finally{
  clearInterval(timer);chatAbort=null;lock(false);chatButtons();refreshTools();
  if(window.innerWidth>760)$('ask').focus({preventScroll:true})
 }
}
$('abortChat').onclick=()=>chatAbort?.();
$('ask').oninput=chatButtons;
$('ask').onkeydown=e=>{
 if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();sendChat()}
};
$('sendChat').onclick=sendChat;
$('chatReset').onclick=()=>{if(busy)return;resetChat();chatHints($('filetag').textContent==='本机示例');$('ask').focus()};
$('chatExport').onclick=()=>{
 const data={kind,name:$('name').textContent,turns};
 const u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=u;a.download='vlm-chat-'+Date.now()+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)
};
function inspectTurn(i,scroll){
 inspection=turns[i].result;const r=inspection,c=r.compact;
 $('inspect').hidden=false;
 txt('focusTurn','第 '+(i+1)+' 轮 · 千问 2.5-VL');
 txt('focusQuestion',turns[i].question);
 txt('budget','保留 '+c.kept.length+' / '+r.count+' 个视觉标记');
 $('budgetFill').style.width=(100*c.kept.length/r.count)+'%';
 txt('counts','第 '+c.score_layer+' 层按当前问题选区，第 '+c.cut+' 层后压缩。共 '+c.links.length+' 个来源格参与融合。'+
     (r.kind==='video'?'其中 '+c.cross+' 条为跨时间组连接。':''));
 $('frameChoices').replaceChildren();
 if(r.kind==='video'){
  r.times.forEach((t,j)=>$('frameChoices').append(button(t.toFixed(2)+' s',()=>{viewFrame=j;paintTokens()})))
 }
 const t=$('timeTable');t.replaceChildren();
 for(const row of [['语言推理','全量','压缩后'],['首标记',...['full','compact'].map(k=>r[k].first_ms.toFixed(1)+' ms')],
                   ['完整回答',...['full','compact'].map(k=>briefTime(r[k].total_ms))]]){
  const line=node('div','');row.forEach(v=>line.append(node('span','',v)));t.append(line)
 }
 txt('speedNote',(r.cache_hit?'本次复用同一素材的视觉特征。':'两组共享一次视觉编码，用时 '+r.vision_ms.toFixed(1)+' ms。')+
    '表内从语言模型开始计时，含选区和融合开销。两组依次生成，回答长短会影响耗时。');
 viewFrame=0;paintTokens();
 if(scroll)$('inspect').scrollIntoView({behavior:'smooth',block:'start'})
}
function paintTokens(){
 const r=inspection;if(!r)return;
 const i=++viewToken,photo=new Image(),f=viewFrame,[groups,rows,cols]=r.grid;
 const group=groups>1?Math.floor(f/2):0,offset=group*rows*cols;
 const selected=new Set(r.compact.kept),belongs=k=>k>=offset&&k<offset+rows*cols;
 const amount=r.compact.kept.filter(belongs).length;
 txt('tileHelp',(groups>1?'第 '+(f+1)+' 帧与第 '+(f%2?f:f+2)+' 帧共用选区，本组保留 '+amount+' 格。':'')+
   '亮格为保留位置。金色线条连接同组来源和接收格，圆点标出接收格。');
 [...$('frameChoices').children].forEach((b,j)=>b.setAttribute('aria-pressed',j===f));
 photo.onload=()=>{
  if(i!==viewToken)return;
  const canvas=$('tokenView'),ctx=canvas.getContext('2d');
  canvas.width=900;canvas.height=Math.max(1,Math.min(1800,Math.round(900*photo.height/photo.width)));
  if(photo.height>2*photo.width)canvas.width=Math.max(1,Math.round(canvas.height*photo.width/photo.height));
  const dx=canvas.width/cols,dy=canvas.height/rows;
  ctx.drawImage(photo,0,0,canvas.width,canvas.height);
  if($('overlay').checked){
   ctx.fillStyle='rgba(13,16,38,.72)';ctx.strokeStyle='rgba(255,255,255,.25)';ctx.lineWidth=1;
   for(let k=0;k<rows*cols;k++){
    const x=k%cols*dx,y=Math.floor(k/cols)*dy;
    if(!selected.has(k+offset))ctx.fillRect(x,y,dx,dy);
    ctx.strokeRect(x,y,dx,dy)
   }
  }
  if($('paths').checked){
   const xy=k=>[((k-offset)%cols+.5)*dx,(Math.floor((k-offset)/cols)+.5)*dy];
   ctx.strokeStyle='#ffd572';ctx.fillStyle='#ffd572';ctx.lineWidth=2.7;
   for(const [a,b] of r.compact.links)if(belongs(a)&&belongs(b)){
    ctx.beginPath();ctx.moveTo(...xy(a));ctx.lineTo(...xy(b));ctx.stroke();
    ctx.beginPath();ctx.arc(...xy(b),4,0,2*Math.PI);ctx.fill()
   }
  }
 };
 const source=r.sampling?videoPhotos.get(sampleKey(r.sampling)):r.roi?cropPhotos.get(JSON.stringify(r.roi)):chatPhotos;
 photo.src=source[f]
}
$('overlay').onchange=$('paths').onchange=paintTokens;

function quoteTurn(i){
 if(busy&&i!==null)return;
 replyTo=i;$('replyBar').hidden=i===null;
 txt('replyText',i===null?'':'引用第 '+(i+1)+' 轮　'+turns[i].question);
 if(i!==null)$('ask').focus()
}
$('unquote').onclick=()=>quoteTurn(null);
$('sampleMode').onchange=()=>{quoteTurn(null);support=null;refreshTools()};
$('backToAsk').onclick=()=>{$('ask').focus();$('composer').scrollIntoView({block:'center',behavior:'smooth'})};
function refreshTools(){
 const enabled=talking&&adaptive,isImage=enabled&&kind==='image';
 const extra=kind==='image'?'people':'leaves';
 $('actionSample').hidden=!enabled||!chatReady||!samples[extra];
 txt('actionSample',kind==='image'?'多人示例':'变色示例');
 $('actionSample').disabled=busy;
 $('motionSample').hidden=!enabled||!chatReady||kind!=='video'||!samples.motion;
 $('motionSample').disabled=busy;
 $('imageTools').hidden=!isImage||!chatReady;
 $('videoTools').hidden=!enabled||kind!=='video'||!chatReady;
 $('drawBox').disabled=busy||!blob;
 $('drawBox').setAttribute('aria-pressed',boxing);
 txt('drawBox',boxing?'取消框选':'框选细节');
 $('regionLayer').hidden=!isImage||!blob;
 $('regionLayer').classList.toggle('drawing',boxing);
 $('allImage').hidden=!roi;
 $('toggleBoxes').hidden=!support?.boxes?.length;
 txt('toggleBoxes',showMarks?'隐藏标记':'显示标记');
 $('detected').hidden=!showMarks||boxing;
 $('roiHint').hidden=!isImage||(!roi&&!boxing);
 txt('roiHint',boxing?'在图片上按住拖动，框出下一轮要看的部分。':roi?'当前只看框内。想问周围的情况，先点“看全图”。':'');
 $('evidencePanel').hidden=!enabled||!(support?.sampling||support?.boxes?.length);
 txt('shape',!talking?(kind==='image'?'24 × 24 格':'8 帧 × 64 格'):
     kind==='image'?(roi?'局部放大':'动态分辨率'):!adaptive?'抽取 8 帧':
    support?.sampling?support.times.length+' 张关键帧':modesVideo[$('sampleMode').value]);
 if(kind==='video')txt('limit','MP4、MOV、WebM，最长 60 秒，最大 32 MB，'+(enabled&&['matched','adaptive','story'].includes($('sampleMode').value)?'4':'8')+' 至 2000 帧。仅分析画面。');
 alignLayer();paintCrop(roi);$('zoomPanel').hidden=!roi||!isImage||boxing
}
function alignLayer(){
 const photo=$('photo'),host=$('preview'),layer=$('regionLayer');
 if(layer.hidden||!photo.naturalWidth)return;
 const s=Math.min(host.clientWidth/photo.naturalWidth,host.clientHeight/photo.naturalHeight);
 const w=s*photo.naturalWidth,h=s*photo.naturalHeight;
 Object.assign(layer.style,{width:w+'px',height:h+'px',left:(host.clientWidth-w)/2+'px',top:(host.clientHeight-h)/2+'px'})
}
new ResizeObserver(alignLayer).observe($('preview'));
$('photo').addEventListener('load',alignLayer);
function setRect(el,box){
 const [x,y,u,v]=box;
 Object.assign(el.style,{left:x*100+'%',top:y*100+'%',width:(u-x)*100+'%',height:(v-y)*100+'%'})
}
function paintCrop(box){
 $('cropRect').hidden=!box;
 if(box)setRect($('cropRect'),box)
}
function useCrop(box){
 if(busy)return;
 roi=box;boxing=false;dragBox=null;
 if(roi){
  showMarks=false;
  const im=$('photo'),c=$('zoomImage');
  const [x,y,u,v]=roi.map((n,i)=>Math.round(n*(i%2?im.naturalHeight:im.naturalWidth)));
  const w=u-x,h=v-y,s=Math.min(1024/Math.max(1,w),400/Math.max(1,h),5);
  c.width=Math.max(1,Math.round(w*s));c.height=Math.max(1,Math.round(h*s));
  c.getContext('2d').drawImage(im,x,y,w,h,0,0,c.width,c.height);
  txt('zoomSize','框内预览 · '+w+' × '+h+' 像素')
 }else{
  $('zoomImage').width=1;showMarks=true
 }
 refreshTools();$('ask').focus({preventScroll:true})
}
$('drawBox').onclick=()=>{boxing=!boxing;dragBox=null;refreshTools()};
$('allImage').onclick=()=>useCrop(null);
$('toggleBoxes').onclick=()=>{showMarks=!showMarks;refreshTools()};
function point(e){
 const r=$('regionLayer').getBoundingClientRect(),clip=x=>Math.max(0,Math.min(1,x));
 return [clip((e.clientX-r.left)/r.width),clip((e.clientY-r.top)/r.height)]
}
function drawn(e){
 const [x,y]=dragBox,[u,v]=point(e);
 return [Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)]
}
$('regionLayer').onpointerdown=e=>{
 if(!boxing||busy||e.button!==0||!e.isPrimary)return;
 e.preventDefault();dragBox=point(e);$('regionLayer').setPointerCapture(e.pointerId)
};
$('regionLayer').onpointermove=e=>{if(dragBox&&e.isPrimary)paintCrop(drawn(e))};
$('regionLayer').onpointercancel=()=>{dragBox=null;paintCrop(roi)};
$('regionLayer').onpointerup=e=>{
 if(!dragBox||!e.isPrimary)return;
 const b=drawn(e);dragBox=null;
 const im=$('photo');
 if(b[2]-b[0]<Math.max(.005,8/im.naturalWidth)||b[3]-b[1]<Math.max(.005,8/im.naturalHeight)){
  paintCrop(roi);txt('roiHint','框太小了，请稍微扩大范围后再试。');return
 }
 useCrop(b)
};
function focusMark(row){
 if(busy)return;
 const [x,y,u,v]=row.box,p=Math.max(.018,(u-x)*.045),q=Math.max(.025,(v-y)*.1);
 useCrop([Math.max(0,x-p),Math.max(0,y-q),Math.min(1,u+p),Math.min(1,v+q)]);
 $('preview').scrollIntoView({block:'center',behavior:'smooth'})
}
function showSupport(i,scroll){
 if(busy&&scroll)return;
 const r=turns[i].result;
 support=r;showMarks=true;
 const list=$('evidenceItems'),marks=$('detected');
 list.replaceChildren();marks.replaceChildren();
 list.className=r.sampling?'filmstrip':'wordlist';
 if(r.sampling){
  function filmstrip(matched){
  list.replaceChildren();
  const a=matched?r.sampling.matches:r.sampling,thumbs=strips.get(sampleKey(a));
  txt('evidenceTitle',(matched?'问题相关画面':a.mode==='search'?'模型作答画面':modesVideo[a.mode])+'　'+r.times.length+' / '+a.total+' 帧');
  let reason=a.query?(a.bank_hit?'复用':'扫描')+a.candidates+' 张预览，按“'+a.query+'”匹配。':r.sample_hit?'本轮复用已选帧。':a.mode==='adaptive'?'按画面变化与时间覆盖选取。':'按时间均匀选取。';
  if(a.mode==='story'){
   reason=a.story?'已按时间先后拼成分镜，模型对照各格作答。':r.compact?'压缩对比使用相同的自适应视频帧。':'本题直接读取自适应视频帧。';
   if(r.trajectory){
    reason=r.trajectory.points.length?'标记的三帧对应运动起点、途中和终点。':'已对照运动特征点，'+r.trajectory.note
   }else if(a.method==='motion'){
    const clue=r.video_guide?.match(/光流估计为“([^”]+)”/);
    reason=clue?'跟踪结果显示'+clue[1]+'。请核对运动的是主体还是背景。':'已提示模型核对位置和大小变化。跟踪结果不足以判断方向。'
   }
  }
  const note=matched?'相关画面用于跳转，模型按等距八帧作答。':a.mode==='question'?'这八帧用于作答，判断先后顺序时建议核对等距结果。':'';
  txt('evidenceInfo','片段长约 '+a.duration.toFixed(2)+' 秒。'+reason+note+'点击缩略图可跳到相应时刻。');
  if(a.timing){
   const peak=a.timing.peak;
   const hint=a.cue?(peak===null?'预览匹配分散。':'预览匹配最强的时段为'+['开头','中段','结尾'][peak]+'。')+'综合判断仅区分开头、中段、结尾和全程。':'本轮只调整取帧位置。';
   $('evidenceInfo').append(node('span','traceHint','每四分之一时段取两帧。'+hint))
  }
  if(r.sampling.matches){
   const toggle=button(matched?'查看作答帧':'查看问题相关帧',()=>filmstrip(!matched));
   toggle.className='quiet';$('evidenceInfo').append(toggle)
  }
  (matched?a.times:r.times).forEach((t,j)=>{
   const b=button('',()=>{
    if(busy)return;
    const movie=$('movie');movie.pause();
    if(movie.readyState>=1)movie.currentTime=t;
    [...list.children].forEach((el,k)=>el.setAttribute('aria-pressed',j===k));
    if(!matched&&inspection?.sampling&&sampleKey(inspection.sampling)===sampleKey(a)){viewFrame=j;paintTokens()}
    movie.scrollIntoView({block:'center',behavior:'smooth'})
   });
   const thumb=node('img','');thumb.src=thumbs[j];thumb.alt='第 '+(a.indices[j]+1)+' 帧';
   const p=r.trajectory?.points?.findIndex(x=>x[0]===j)??-1;
   let tile=thumb;
   if(p>=0){
    tile=node('span','trackTile');
    const [,x,y,w,h]=r.trajectory.points[p],box=node('i','trackBox');
    Object.assign(box.style,{left:(x-w/2)*100+'%',top:(y-h/2)*100+'%',width:w*100+'%',height:h*100+'%'});
    tile.append(thumb,box)
   }
   b.append(tile,node('b','',t.toFixed(2)+' s'),node('small','',p<0?a.reasons[j]:['起点','途中','终点'][p]));
   b.title='原视频第 '+(a.indices[j]+1)+' 帧';list.append(b)
  })
  }
  filmstrip(!!r.sampling.matches)
 }else if(r.boxes?.length){
  const read=r.tool==='read';
  txt('evidenceTitle','第 '+(i+1)+' 轮 · '+(read?'文字识别':'物体定位')+'　'+r.boxes.length+(read?' 行':' 处'));
  const detector=r.boxes[0].detector?.startsWith('grounding-dino');
  const origin=read?'数字为识别引擎的评分。':detector?(r.boxes[0].route?(r.boxes.length===2?(r.boxes[0].verification!=null?'千问已分别核对两个区域，推荐 1 号。':'原图和局部判断不同，请对照两个框。'):'原图和局部检测框重叠。'):'Grounding DINO 定位。'+(r.boxes.length>1?'编号按匹配度排列。可追问“从左数第二个呢？”或“右上角那个呢？”':'')):'标记为千问估计的位置。';
  const action=r.boxes[0].action;
  const oldRank=r.boxes.findIndex(row=>row.action?.from_full);
  const oldNote=oldRank>0?'原图首选是 '+(oldRank+1)+' 号，局部复查后改选 1 号。':r.boxes.length>1?'优先核对 1 号。':'';
  const steps=action?'比较了 '+action.count+' 个候选框。'+(action.reason||'')+oldNote:'';
  txt('evidenceInfo',(steps||origin)+(r.relation||'')+'点击条目可选中该区域继续提问。'+(r.compact?'这轮仅展示辅助结果，两组回答都未读取这些结果。':''));
  const detail=r.boxes[0].evidence,tiles=r.boxes[0].windows;
  if(action)r.boxes.forEach((candidate,index)=>{
   if(!candidate.action?.lines?.length)return;
   const label='查看 '+(index+1)+' 号姿态';
   const ns='http://www.w3.org/2000/svg',drawing=document.createElementNS(ns,'svg');
   drawing.setAttribute('viewBox','0 0 1 1');drawing.setAttribute('preserveAspectRatio','none');
   drawing.setAttribute('class','bodyOverlay');drawing.style.display='none';
   for(const [x1,y1,x2,y2] of candidate.action.lines){
    const line=document.createElementNS(ns,'line');
    for(const [attr,v] of Object.entries({x1,y1,x2,y2}))line.setAttribute(attr,v);
    line.setAttribute('vector-effect','non-scaling-stroke');drawing.append(line)
   }
   marks.append(drawing);
   const toggle=button(label,()=>{
    const on=drawing.style.display==='none';
    drawing.style.display=on?'block':'none';toggle.textContent=on?'隐藏 '+(index+1)+' 号姿态':label;
    toggle.setAttribute('aria-pressed',String(on));
    showMarks=true;refreshTools()
   });
   toggle.setAttribute('aria-pressed','false');
   toggle.className='quiet poseToggle';$('evidenceInfo').append(toggle)
  });
  if(detail&&!action){
   const cues=[detail.color&&'颜色',detail.clothing&&'穿着',detail.activity&&'动作'].filter(Boolean).join('、');
   $('evidenceInfo').append(node('span','traceHint','已对 '+detail.alternatives+' 个候选核对'+cues+'。'+(detail.close?'前两个候选得分接近，建议补充方位。':'')))
  }
  if(r.boxes.some(b=>b.related)){
   const layer=node('div','tileGroup');layer.hidden=true;
   for(const row of r.boxes){
    if(!row.related)continue;
    const mark=node('div','tileBorder relatedMark');setRect(mark,row.related);layer.append(mark)
   }
   marks.append(layer);
   const toggle=button('查看动作相关物品',()=>{
    layer.hidden=!layer.hidden;toggle.textContent=layer.hidden?'查看动作相关物品':'隐藏相关物品';
    showMarks=true;refreshTools()
   });
   toggle.className='quiet relatedToggle';$('evidenceInfo').append(toggle);
   $('evidenceInfo').append(node('span','traceHint','青色虚线标出人物附近的物品，可核对拿取、骑行等动作。'))
  }
  if(tiles?.length){
   const label='查看 '+tiles.length+' 个放大区域';
   const layer=node('div','tileGroup');layer.hidden=true;
   for(const tile of tiles){const el=node('div','tileBorder');setRect(el,tile);layer.append(el)}
   marks.append(layer);
   const toggle=button(label,()=>{
    layer.hidden=!layer.hidden;toggle.textContent=layer.hidden?label:'隐藏放大区域';
    showMarks=true;refreshTools()
   });
   toggle.className='quiet tileToggle';$('evidenceInfo').append(toggle)
  }
  r.boxes.forEach((row,j)=>{
   const [x,y,u,v]=row.box,[w,h]=r.original_size;
   const pos=[Math.round(x*w),Math.round(y*h),Math.round(u*w),Math.round(v*h)];
   const b=button('',()=>focusMark(row)),n=String(j+1);
   const detailLabel=j>0&&row.action?.from_full?'原图首选':row.route;
   b.append(node('b','',n),node('span','',row.text+(detailLabel?' · '+detailLabel:'')),node('small','',read?(row.score*100).toFixed(1)+'%':pos[0]+', '+pos[1]+' → '+pos[2]+', '+pos[3]+' px'));
   b.title='原图像素范围 '+pos.join(', ');list.append(b);
   const mark=node('div','rect '+(read?'word':''));setRect(mark,row.box);
   mark.append(node('b','',n));marks.append(mark);
   b.onmouseenter=b.onfocus=()=>mark.classList.add('active');
   b.onmouseleave=b.onblur=()=>mark.classList.remove('active')
  })
 }
 refreshTools();
 if(scroll)$('evidencePanel').scrollIntoView({block:'start',behavior:'smooth'})
}
