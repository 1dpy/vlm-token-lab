"use strict";
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name=lab]').content;
const all=selector=>Array.from(document.querySelectorAll(selector));
const el=(tag,cls,text)=>{
  const node=document.createElement(tag);
  if(cls)node.className=cls;
  if(text!=null)node.textContent=text;
  return node;
};
function icon(name){
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  const use=document.createElementNS(svg.namespaceURI,"use");
  svg.setAttribute("class","ico");svg.setAttribute("aria-hidden","true");
  use.setAttribute("href","#"+name);svg.append(use);return svg;
}
function clock(seconds){
  const n=Math.floor(seconds), h=Math.floor(n/3600);
  const two=x=>String(x).padStart(2,"0");
  return (h?two(h)+":":"")+two(Math.floor(n/60)%60)+":"+two(n%60);
}
const interval=x=>clock(x.start)+" – "+clock(Math.ceil(x.end));
const movie=x=>x.kind==="video";
const label=x=>x.name.split(/[\\/]/).pop();
let state={sources:[],job:{}}, scope="all", query="", results=[], focusIndex=0;
let requestNumber=0, timer, activeJob=null, pendingQuery=false;
async function api(action,props={}){
  const resp=await fetch("/library",{method:"POST",headers:{"X-Lab":token,"Content-Type":"application/json"},
    body:JSON.stringify({action,...props})}).catch(()=>{throw Error("本地服务连接中断，请重新启动影像搜索。")});
  const data=await resp.json();
  if(!resp.ok)throw Error(data.error||"请求失败，请刷新页面后重试。");
  return data;
}
function notice(text="",error=false){
  $("notice").hidden=!text;$("notice").textContent=text;$("notice").classList.toggle("error",error);
}
function report(err){notice(err.message,true)}
function jobView(job){
  $("progress").hidden=!job.active;
  [...all("[data-action]"),$("example"),$("go"),$("cancel")].forEach(b=>b.disabled=!!job.active);
  $("cancel").disabled=false;
  if(!job.active)return;
  const title={pick:"请在系统窗口中选择文件",scan:"正在检查文件",wait:"等待实验台完成推理",index:"正在建立本地索引"};
  $("phase").textContent=title[job.phase]||"准备中";
  let detail=job.name||"";
  if(job.size>1)detail=job.num+" / "+job.size+"　"+detail;
  if(job.total){
    detail+="　"+(movie(job)?clock(job.position)+" / "+clock(job.total):
      job.position+" / "+job.total+" 张");
    $("bar").max=job.total;$("bar").value=job.position;
  }else $("bar").removeAttribute("value");
  if(job.phase==="pick")detail="没看到窗口？请查看任务栏。";
  else if(job.phase==="index"&&!job.position)detail+="　首次加载模型可能需要几十秒";
  $("detail").textContent=detail;
}
function setScope(value){
  scope=value;
  all("[data-kind]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.kind===value)));
}
function updateLibrary(){
  const sources=state.sources,has=sources.length>0;
  document.body.classList.toggle("hasMedia",has);
  $("count").textContent=sources.length;
  $("manage").title="管理 "+sources.length+" 个来源";
  $("first").hidden=has;$("collection").hidden=!has;
  $("example").hidden=!state.example;
  $("tips").hidden=has&&!sources.some(s=>s.example);
  const chosen=$("source").value;
  $("source").replaceChildren(new Option("所有来源",""));
  $("sources").replaceChildren();
  for(const s of sources){
    $("source").add(new Option(s.name,s.id));
    const row=el("div","origin"), name=el("div",null,s.name);
    name.append(el("small",null,(s.example?"示例 · ":"")+(movie(s)?clock(s.duration)+" · "+s.count+" 帧":s.count+" 张照片")));
    const refresh=el("button","square"),remove=el("button","link","移除");
    refresh.append(icon("refresh"));refresh.title="刷新 "+s.name;refresh.setAttribute("aria-label",refresh.title);
    refresh.onclick=()=>start("refresh",s.id);
    refresh.disabled=remove.disabled=!!state.job.active;
    remove.onclick=async()=>{
      if(!confirm("从媒体库移除「"+s.name+"」？原文件会保留。"))return;
      try{
        await api("remove",{key:s.id});$("drawer").close();setScope("all");
        await readState(true);notice("已移除索引，原文件保留。");
      }catch(err){$("drawer").close();report(err)}
    };
    row.append(icon(s.kind),name,refresh,remove);$("sources").append(row);
  }
  if(sources.some(s=>s.id===chosen))$("source").value=chosen;
  $("reveal").hidden=!state.explorer;
  if(!state.ready)notice("本机缺少搜索模型，请在项目目录运行 python -m vlm_lab.get_siglip。",true);
}
function completed(j){
  if(j.phase==="error")return notice(j.error,true);
  if(j.phase==="cancelled")return notice("已取消，之前完成的索引仍可用。");
  const r=j.report;
  const lines=["索引已更新。新增或重算 "+r.encoded+" 个画面，复用 "+r.reused+" 个文件。"];
  if(r.skipped)lines.push("跳过 "+r.skipped+" 张无法读取的图片。");
  if(r.removed)lines.push("清理了 "+r.removed+" 条已移走的文件记录。");
  if(j.errors.length&&r.encoded+r.reused===0)lines.length=0;
  notice(lines.concat(j.errors).join("\n"),!!j.errors.length||!!r.skipped);
}
async function readState(initial=false){
  clearTimeout(timer);
  state=await api("state");
  const j=state.job;
  jobView(j);
  if(initial||!j.active)updateLibrary();
  if(j.active){
    activeJob=j.number;
    timer=setTimeout(()=>readState().catch(report),550);
  }else if(activeJob){
    activeJob=null;completed(j);
    if(pendingQuery&&j.phase==="done"&&state.sources.length){
      query=$("query").value.trim();pendingQuery=false;
    }
  }
  if(initial||!j.active){
    if(state.sources.length)await show(false);
    else{
      requestNumber++;results=[];$("gallery").replaceChildren();
      $("heading").textContent="最近添加";query="";
    }
  }
}
async function start(action,key=""){
  $("drawer").close();notice();
  if(action!=="refresh"){setScope("all");$("source").value=""}
  if(!state.sources.length&&$("query").value.trim())pendingQuery=true;
  try{
    const job=await api(action,{key});activeJob=job.number;jobView(job);
    await readState();
  }catch(err){report(err)}
}
function card(x,index){
  const tile=el("button","result"), preview=el("span","preview"), img=new Image();
  img.loading="lazy";img.alt="";img.src=x.thumb;preview.append(img);
  const bottom=el("span","caption");
  const desc=movie(x)?(query?"命中 "+clock(x.point)+" · 全长 "+clock(x.duration):"视频 · "+clock(x.duration)):x.title;
  bottom.append(el("b",null,label(x)),el("small",null,desc));
  if(index===0&&query){preview.append(el("span","best","最相似"))}
  if(movie(x)){
    const tag=el("span","tag",query?interval(x):clock(x.duration));tag.prepend(icon("play"));preview.append(tag);
    if(query){
      const track=el("span","track"),mark=el("i");
      mark.style.left=100*x.start/x.duration+"%";mark.style.width=100*(x.end-x.start)/x.duration+"%";
      track.append(mark);preview.append(track);
    }
  }
  tile.append(preview,bottom);tile.title=x.name;
  tile.onclick=()=>openItem(index);
  return tile;
}
async function show(more=false){
  const serial=++requestNumber;
  if(!state.sources.length)return;
  const waiting=setTimeout(()=>{
    if(requestNumber===serial){
      $("stats").textContent="正在匹配画面，首次加载模型可能需要几十秒…";
      $("gallery").setAttribute("aria-busy","true");
    }
  },230);
  try{
    const data=await api("search",{q:query,scope,key:$("source").value,offset:more?results.length:0});
    if(serial!==requestNumber)return;
    if(!more){results=[];$("gallery").replaceChildren()}
    for(const x of data.items){
      $("gallery").append(card(x,results.length));results.push(x);
    }
    $("next").hidden=results.length>=data.total;
    $("heading").textContent=query?"“"+query+"” 的相关画面":"媒体浏览";
    $("stats").textContent=query?data.total+" 个候选 · 检索 "+data.elapsed+" ms":data.total+" 个文件";
    $("hint").textContent=!results.length?"当前筛选下没有素材，试试其他来源。":
      query?(data.items.some(movie)?"按画面相似度排序，视频时间段为估计范围。":"按画面相似度排序，点开照片可定位原文件。"):"输入中文描述查找画面，或直接点开文件。";
  }catch(err){if(serial===requestNumber){$("stats").textContent="";report(err)}}
  finally{clearTimeout(waiting);if(serial===requestNumber)$("gallery").removeAttribute("aria-busy")}
}
function submit(){
  const text=$("query").value.trim();
  $("reset").hidden=!text;
  if(!state.sources.length){
    pendingQuery=true;
    notice("已记下描述。选择相册或长视频后会自动搜索。");
    return;
  }
  notice();query=text;show();
}
function clearViewer(){
  const player=$("stage").querySelector("video");
  if(player){player.pause();player.removeAttribute("src");player.load()}
  $("stage").replaceChildren();$("problem").hidden=true;
  $("strip").replaceChildren();$("strip").hidden=true;
}
function problem(message){$("problem").textContent=message;$("problem").hidden=false}
async function filmstrip(x,media){
  const nearby=await api("neighbors",{id:x.id});
  if(!media.isConnected||nearby.length===0)return;
  const start=Math.max(x.point-12,x.start-1),end=Math.min(x.point+12,x.end+1);
  const targets=[start,(start+x.point)/2,x.point,(x.point+end)/2,end];
  const frames=new Set(targets.map(sec=>nearby.reduce((best,f)=>
    Math.abs(f.point-sec)<Math.abs(best.point-sec)?f:best)));
  for(const f of frames){
    const b=el("button",f.point===x.point?"hit":""),img=new Image();
    img.src=f.thumb;img.alt="";
    b.append(img,el("span",null,clock(f.point)));
    b.title="查看 "+clock(f.point);
    b.onclick=()=>{
      for(const button of $("strip").children)button.classList.toggle("hit",button===b);
      if(media.error)media.poster=f.thumb;
      else{media.pause();media.currentTime=f.point}
    };
    $("strip").append(b);
  }
  $("strip").hidden=false;
}
function openItem(index){
  if(!results[index])return;
  clearViewer();
  focusIndex=index;
  const x=results[index],video=movie(x);
  $("file").textContent=label(x);
  $("sub").textContent=video?(query?"建议片段 "+interval(x)+"　·　":"")+"全长 "+clock(x.duration):x.title+" / "+x.name;
  $("number").textContent=(index+1)+" / "+results.length;
  $("prevItem").disabled=index===0;$("nextItem").disabled=index===results.length-1;
  $("playline").hidden=!video||!query;
  const media=el(video?"video":"img");
  media.onerror=()=>{
    if(!media.isConnected)return;
    if(video){
      $("playline").hidden=true;media.controls=false;
      if(!query)filmstrip(x,media).catch(()=>{});
    }
    problem(video?"无法播放原视频。可查看下方帧预览，或定位原文件后用本地播放器打开。":"原照片已移动或变更，请刷新相册索引。")};
  if(video){
    media.controls=true;media.playsInline=true;media.poster=x.thumb;
    let limited=!!query;
    const jump=(sec,stop)=>{
      limited=stop;
      media.currentTime=sec;
      media.play().catch(()=>{});
    };
    media.onloadedmetadata=()=>{if(media.isConnected)jump(x.start,!!query)};
    media.ontimeupdate=()=>{
      if(limited&&media.currentTime>=x.end){media.pause();limited=false}
    };
    media.onseeking=()=>{if(media.currentTime<x.start-.1||media.currentTime>x.end+.1)limited=false};
    $("range").textContent="拖动进度条可看完整视频";
    $("replay").onclick=()=>jump(x.start,true);
    $("peak").textContent="命中 "+clock(x.point);
    $("peak").onclick=()=>{limited=false;media.pause();media.currentTime=x.point};
  }else media.alt=x.name;
  $("stage").append(media);media.src=x.view;
  if(video&&query)filmstrip(x,media).catch(()=>{});
  if(!$("viewer").open)$("viewer").showModal();
}
$("manage").onclick=$("addBtn").onclick=()=>$("drawer").showModal();
$("example").onclick=()=>start("example");
all("[data-action]").forEach(b=>b.onclick=()=>start(b.dataset.action));
all("[data-close]").forEach(b=>b.onclick=()=>b.closest("dialog").close());
all("dialog").forEach(d=>d.onclick=e=>{
  if(e.target===d){const b=d.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)d.close()}
});
$("cancel").onclick=()=>api("cancel").catch(report);
$("queryBox").onsubmit=e=>{e.preventDefault();submit()};
$("query").oninput=()=>{$("reset").hidden=!$("query").value};
$("reset").onclick=()=>{$("query").value="";$("query").focus();$("reset").hidden=true;query="";pendingQuery=false;notice();show()};
all("#tips button").forEach(b=>b.onclick=()=>{$("query").value=b.textContent;submit()});
all("[data-kind]").forEach(b=>b.onclick=()=>{
  setScope(b.dataset.kind);
  const selected=state.sources.find(s=>s.id===$("source").value);
  if(selected&&scope!=="all"&&scope!==selected.kind)$("source").value="";
  show();
});
$("source").onchange=()=>{setScope("all");show()};
$("next").onclick=()=>show(true);
$("prevItem").onclick=()=>openItem(focusIndex-1);
$("nextItem").onclick=()=>openItem(focusIndex+1);
$("viewer").onclose=clearViewer;
$("viewer").onkeydown=e=>{
  if(e.target.tagName==="VIDEO")return;
  if(e.key==="ArrowLeft")openItem(focusIndex-1);
  if(e.key==="ArrowRight")openItem(focusIndex+1);
};
$("reveal").onclick=()=>api("reveal",{id:results[focusIndex].id}).catch(err=>problem(err.message));
readState(true).catch(report);
