// History lives in this tab. It is never recovered from another tab or from disk.
let talking=location.hash==='#chat'||(chatReady&&location.hash!=='#lab');
let turns=[],chatAbort=null,inspection=null,viewFrame=0,viewToken=0;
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
 txt('shape',talking?(kind==='image'?'动态分辨率':'抽取 8 帧'):(kind==='image'?'24 × 24 格':'8 帧 × 64 格'));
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
 const qs=video?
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
 const {photos,...payload}=r;
 // Keep one preview of the current asset for the inspection view, never per turn.
 if(photos)chatPhotos=photos;
 turns.push({question:q,result:payload});
 const ix=turns.length-1;
 for(const key of ['full','compact']){
  if(!r[key])continue;
  const o=r[key];
  fields[key].textContent=o.text;
  const timing=briefTime(o.total_ms)+' · '+o.tokens+' 个生成标记';
  fields[key].parentNode.append(node('small','turnNote',timing+(o.limited?' · 已到长度上限，可追问“请继续”':'')));
 }
 if(r.compact){
  const b=button('查看选区　'+r.compact.kept.length+' / '+r.count+' 格 ↓',()=>inspectTurn(ix,true));
  b.className='viewSelection';fields.item.append(b);inspectTurn(ix,false)
 }else{
  inspection=null;$('inspect').hidden=true;viewToken++
 }
 scrollEnd();
}
let chatPhotos=[];
async function sendChat(){
 if(busy||!blob||!chatReady)return;
 const q=$('ask').value.trim();if(!q)return;
 const compare=$('pairChat').checked;
 const context=turns.slice(-6).map(t=>[t.question,t.result.full.text.replaceAll('<|','< |')]);
 const meta=new TextEncoder().encode(JSON.stringify({question:q,history:context,compare,limit:Number($('limitChat').value)}));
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
 const states={decode:'读取本机素材',load:'正在加载千问，首次使用需要一些时间',encode:'读取画面和上文',full:'千问正在回答',compact:'正在生成压缩后的回答'};
 function update(){notifyChat((stopping?'正在停止，请稍候':states[stage]||'正在处理')+'　'+((performance.now()-start)/1000).toFixed(1)+' 秒')}
 update();const timer=setInterval(update,250);
 function consume(line){
  const d=JSON.parse(line);
  if(d.event==='error')throw Error(d.error);
  if(d.event==='stage'){stage=d.stage;update()}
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
  clearInterval(timer);chatAbort=null;lock(false);chatButtons();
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
 photo.src=chatPhotos[f]
}
$('overlay').onchange=$('paths').onchange=paintTokens;
