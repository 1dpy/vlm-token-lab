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
const exactTime=s=>clock(Math.round(s*10)/10)+"."+Math.round(s*10)%10;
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
  const title={captions:"读取内嵌和同名字幕",speech:"正在本机转写对白",ocr:"识别画面下方的字幕",pick:"请在系统窗口中选择文件",scan:"正在检查文件",wait:"等待实验台完成推理",index:"正在建立本地索引"};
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
let byMemory=false, clue="", originalPhrase="", omitRange=null;
function resetOmission(){
  originalPhrase="";omitRange=null;
  $("undoPiece").hidden=$("omitPiece").hidden=true;
}
function markSelection(){
  const input=$("query"),start=input.selectionStart,end=input.selectionEnd;
  const rest=(input.value.slice(0,start)+input.value.slice(end)).replace(/^[，,。\s]+|[，,。\s]+$/g,"");
  omitRange=byMemory&&scope==="album"&&end>start&&input.value.slice(start,end).trim()&&rest
      ?{before:input.value,after:rest}:null;
  $("omitPiece").hidden=!omitRange;
}
$("query").addEventListener("select",markSelection);
$("query").addEventListener("pointerup",markSelection);
$("query").addEventListener("keyup",markSelection);
$("omitPiece").onmousedown=e=>e.preventDefault();
$("omitPiece").onclick=()=>{
  if(!omitRange||omitRange.before!==$("query").value)return;
  originalPhrase=originalPhrase||omitRange.before;
  $("query").value=omitRange.after;
  omitRange=null;
  $("omitPiece").hidden=true;$("undoPiece").hidden=false;
  submit();
};
$("undoPiece").onclick=()=>{
  $("query").value=originalPhrase;resetOmission();submit();
};
function forgetClue(){
  clue="";
  $("moreCue").value="";
  $("clearCue").hidden=true;
}
function memoryView(hints){
  const allowed=state.memorySearch&&scope==="album";
  $("memoryRow").hidden=!allowed;
  $("memoryToggle").setAttribute("aria-pressed",String(byMemory));
  $("memoryBody").hidden=!allowed||!byMemory||!query||!hints;
  $("memoryHelp").textContent=byMemory?"有明显差异时会追问。选中搜索框里记错的字词可暂时忽略。":"细节记不清？用「好像」「可能」标出不确定的部分。";
  if(!hints)return;
  $("mainCue").textContent=hints.main;
  $("softLine").hidden=!hints.optional;
  $("softCue").textContent=hints.optional;
}
function setScope(value){
  scope=value;
  if(scope!=="album"){byMemory=false;forgetClue();resetOmission()}
  memoryView(null);
  $("channel").hidden=scope!=="words";
  $("level").hidden=scope==="video"||scope==="words";
  $("query").placeholder=scope==="words"?"输入一句台词或几个关键词":"比如，海边有人站在冲浪板上";
  $("directions").hidden=scope!=="words";
  $("directions").textContent="输入原话关键词，例如「摄影比赛」。画面里的硬字幕请先在媒体库中识别。";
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
  $("spokenTip").hidden=!sources.some(s=>s.example&&s.tracks?.speech);
  const chosen=$("source").value;
  $("source").replaceChildren(new Option("所有来源",""));
  $("sources").replaceChildren();
  $("speechStatus").textContent=state.speech?"添加视频时自动转写第一条音轨，读取内嵌字幕和同名字幕文件。画面内的字幕可按需识别。":"可搜索内嵌和同名字幕。安装离线语音组件后，刷新视频即可识别对白。";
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
    if(movie(s)){
      const tracks=s.tracks||{};
      const count=el("small","counts","对白 "+(tracks.speech||0)+" · 字幕 "+(tracks.captions||0)+" · 画面文字 "+(tracks.ocr||0));
      name.append(count);
      const group=el("div","trackActions");
      for(const [kind,text] of [["speech","识别对白"],["ocr","识别画面字幕"]]){
        if(kind in tracks||kind==="speech"&&!state.speech)continue;
        const button=el("button","",text);
        button.disabled=!!state.job.active;
        button.onclick=()=>start(kind,s.id);group.append(button);
      }
      if(group.childElementCount)$("sources").append(group);
    }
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
  if(r.cues)lines.push("已写入 "+r.cues+" 条带时间的文字。");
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
      requestNumber++;results=[];clearQuestions();resetCheck();$("reviewRow").hidden=true;$("gallery").replaceChildren();
      $("heading").textContent="最近添加";query="";
    }
  }
}
async function start(action,key=""){
  $("drawer").close();notice();
  if(!key){setScope("all");$("source").value=""}
  if(!state.sources.length&&$("query").value.trim())pendingQuery=true;
  try{
    const job=await api(action,{key});activeJob=job.number;jobView(job);
    await readState();
  }catch(err){report(err)}
}
function card(x,index,reviewed){
  const tile=el("button","result"), preview=el("span","preview"), img=new Image();
  img.loading="lazy";img.alt="";img.src=x.thumb;preview.append(img);
  const bottom=el("span","caption");
  const desc=x.text?x.label+" · "+exactTime(x.point):movie(x)?(query?"命中 "+clock(x.point)+" · 全长 "+clock(x.duration):"视频 · "+clock(x.duration)):x.title+(x.similarity==null?"":" · 初筛相似度 "+x.similarity.toFixed(3));
  bottom.append(el("b",null,label(x)),el("small",null,desc));
  if(x.text){
    bottom.append(el("span","excerpt",x.text));
    preview.append(el("span","best",x.exact?"原文命中":"近似匹配"));
  }else if(index===0&&query){preview.append(el("span","best",reviewed==="weak"?"可能相关":reviewed?"复核首选":"最相似"))}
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
function timeCost(ms){
  return ms>=1000?(ms/1000).toFixed(1)+" 秒":ms+" ms";
}
function showWeakCandidates(open){
  $("gallery").hidden=!open;
  $("weakToggle").textContent=open?"收起候选":"查看 "+results.length+" 张候选";
  $("weakToggle").setAttribute("aria-expanded",String(open));
}
$("weakToggle").onclick=()=>showWeakCandidates($("gallery").hidden);
function resetCheck(){
  $("weakPanel").hidden=true;
  $("gallery").hidden=false;
}
function reviewPanel(meta,pending=false){
  const method=meta?.reason?"off":meta?.method||"off";
  const row=$("reviewRow");
  row.hidden=!state.photoReview||scope!=="album"||!query||results.length<(state.matchCheck?1:2);
  if(!pending){
    resetCheck();
    if(meta?.weak){
      $("weakPanel").hidden=false;
      $("weakTitle").textContent="暂时没有找到明确匹配的照片";
      const more=results.length-meta.used;
      $("weakText").textContent="千问检查的 "+meta.used+" 张都倾向于不匹配。"+
        (more>0?"另有 "+more+" 张未检查。":"")+"你仍可展开查看，或换个描述。";
      showWeakCandidates(false);
    }
  }
  row.setAttribute("aria-busy",String(pending));
  all("[data-sort]").forEach(button=>{
    button.disabled=pending;
    const sort=button.dataset.sort;
    button.hidden=sort==="verify"?!state.matchCheck:sort!=="off"&&results.length<2;
    button.setAttribute("aria-pressed",String(button.dataset.sort===method));
  });
  let note="前两张分数接近时，最多复核 4 张。首次使用需加载本机模型。";
  if(state.matchCheck)note="检查匹配会核对前 "+Math.min(4,results.length)+" 张，收起证据不足的结果。首次使用需加载本机模型。";
  if(pending)note=method==="qwen"||method==="verify"?"千问正在本机核对照片，首次加载请稍候…":"正在核对颜色和分句…";
  else if(meta?.reason){
    const why={lead:"首张的初筛分数已明显领先",short:"描述太短",few:"候选不足两张",
      no_cue:"没有可单独核对的颜色或分句",memory:"可用显存不足",device:"未检测到 CUDA 显卡",
      missing:"本机未安装千问视觉模型",busy:"实验台正在处理其他任务"};
    note=(why[meta.reason]||"本次复核未完成")+"，保留原排序。";
  }else if(meta?.used){
    const status=meta.weak?"候选已保留":(meta.changed?"已更换首张":"首张不变");
    note=(meta.cache?"复用上次评分":"核对 "+meta.used+" 张")+" · "+status+" · "+timeCost(meta.ms);
  }
  $("reviewNote").textContent=note;
}
// Only permute the current visible cards. Neither a reply nor undo touches the model.
// The held-out benefit met the release rule only for fast recall-by-description.
const automaticQuestions=method=>byMemory&&method==="off";
const regularReplies=["likely","low"];
const regularRecovery=false;
let softTrial=location.hash==="#soft";
const replyExamples={
  inside:"比如，应该是室外",people:"比如，我记得好像没人",water:"比如，可能有水面",
  green:"比如，大概率是绿色的",blue:"比如，大概率是蓝色",red:"比如，可能没有红色",
  light:"比如，应该偏暗",shape:"比如，可能是竖图",mono:"比如，好像是彩色的"
};
function clearQuestions(){
  $("replyForm").onsubmit=null;
  $("extraPanel").hidden=true;
  $("extraGallery").replaceChildren();
  $("closeExtra").onclick=null;
  $("askPanel").hidden=$("askStart").hidden=true;
  $("askChoices").replaceChildren();
  $("askStart").onclick=null;
}
function offerQuestion(data,method,requested){
  if(!state.clarification||scope!=="album"||!query||results.length<2||data.review?.weak)return;
  const questions=data.questions||[];
  const start=$("askStart"),panel=$("askPanel"),choices=$("askChoices");
  const original=results.slice(),tiles=all("#gallery .result");
  const best=$("gallery").querySelector(".best"),caption=best?.textContent;
  function changeOrder(indices){
    results=indices.map(j=>original[j]);
    const cards=indices.map(j=>tiles[j]);
    cards.forEach((tile,i)=>tile.onclick=()=>openItem(i));
    $("gallery").replaceChildren(...cards);
    if(best)cards[0].querySelector(".preview").append(best);
  }
  const serial=requestNumber,form=$("replyForm"),input=$("replyText");
  let step=0;
  function clearExtra(){
    $("extraPanel").hidden=true;
    $("extraGallery").replaceChildren();
    $("closeExtra").onclick=null;
    results.length=original.length;
  }
  function message(title,info){
    step++;
    start.hidden=true;
    panel.hidden=false;
    $("askTitle").textContent=title;
    $("askInfo").textContent=info;
    choices.replaceChildren();
    form.hidden=true;
    form.onsubmit=null;
    input.value="";
    $("replyNote").textContent="";
    $("replyApply").disabled=false;
  }
  function button(label,handler,alt=false){
    const b=el("button",alt?"alt":"",label);
    b.onclick=handler;choices.append(b);
    return b;
  }
  function dismiss(){
    step++;
    panel.hidden=true;
    start.hidden=!questions.length;
    if(!start.hidden)start.focus();
  }
  function ask(index,focus=true){
    const item=questions[index];
    const enabled=method==="off"?regularReplies:[];
    const levels=["sure",...(softTrial?["likely","low"]:enabled)];
    const graded=levels.length>1;
    const labels={sure:"确定",likely:"大概率",low:"可能"};
    message(item.question,"对比了 "+original.length+" 张照片。不确定可以跳过，原图都会保留。");
    const select=el("select");
    select.id="replyTier";
    select.setAttribute("aria-label","回答的把握程度");
    for(const value of levels)select.add(new Option(labels[value],value));
    if(graded)choices.append(select);
    function answer(yes,level){
      const chosen=level==="sure"?item:item[level];
      const order=yes?chosen.yesOrder:chosen.noOrder;
      changeOrder(order);
      const moved=order.some((j,i)=>j!==i);
      if(best)best.textContent=moved?"线索优先":caption;
      message(item.question+"　"+(yes?item.yes:item.no),
        (graded?labels[level]+" · ":"")+(moved?"已调整排序":"顺序未变")+"，保留全部 "+original.length+" 张。");
      const undo=button("撤销回答",()=>{
        clearExtra();
        changeOrder(original.map((_,i)=>i));
        if(best)best.textContent=caption;
        ask(index);
      });
      if(data.ticket&&level!=="low"&&(regularRecovery||softTrial)){
        let cache=null;
        const more=button(regularRecovery?"按线索补找":"补找照片 · 试用",async()=>{
          const turn=step;
          more.disabled=true;
          $("extraPanel").hidden=false;
          $("extraInfo").textContent="正在原相册里查找其他照片…";
          $("closeExtra").onclick=()=>{ step++;clearExtra();more.disabled=false;more.focus() };
          try{
            cache=cache||await api("supplement",{axis:item.key,side:yes?1:-1,strength:level,ticket:data.ticket});
            if(serial!==requestNumber||turn!==step)return;
            const list=cache.items;
            $("extraInfo").textContent=list.length?"降低了初筛门槛，仅供参考 · "+list.length+" 张 · "+timeCost(cache.ms)
                :"没有找到符合线索的其他照片，原结果已保留。";
            for(const x of list){
              $("extraGallery").append(card(x,results.length,false));
              results.push(x);
            }
            $("extraPanel").scrollIntoView({block:"nearest"});
          }catch(err){
            if(serial===requestNumber&&turn===step)$("extraInfo").textContent=err.message;
          }
        });
      }
      undo.focus({preventScroll:true});
    }
    button(item.yes,()=>answer(true,select.value));
    button(item.no,()=>answer(false,select.value));
    if(index+1<questions.length)button("换个问题",()=>ask(index+1),true);
    button("记不清，跳过",dismiss,true);
    if(!softTrial&&(!regularRecovery||enabled.length<2)){
      button(data.ticket?"试用补找":"试用容错追问",()=>{softTrial=true;ask(index)},true);
    }else if(softTrial){
      button("退出试用",()=>{softTrial=false;ask(index)},true);
    }
    if(graded){
      form.hidden=false;
      input.placeholder=replyExamples[item.key];
      $("replyNote").textContent=softTrial?(data.ticket?"试用中 · 确定或大概率可补找":"试用中 · 复核后仅调整顺序"):"按措辞判断把握程度";
      form.onsubmit=async e=>{
        e.preventDefault();
        const text=input.value.trim();
        if(!text){input.focus();return}
        const turn=step;
        $("replyApply").disabled=true;
        try{
          const resp=await api("reply",{axis:item.key,text});
          if(serial!==requestNumber||turn!==step||input.value.trim()!==text)return;
          const r=resp.reply;
          if(!r){$("replyNote").textContent="没分清你的意思，请选上面的答案或换个说法。";return}
          if(!r.side){dismiss();return}
          if(!levels.includes(r.strength)){
            $("replyNote").textContent="这档把握程度仅在试用中开放。原顺序未变。";return
          }
          answer(r.side===1,r.strength);
        }catch(err){
          if(serial===requestNumber&&turn===step)$("replyNote").textContent=err.message;
        }finally{
          if(serial===requestNumber&&turn===step)$("replyApply").disabled=false;
        }
      };
    }
    if(focus)choices.firstElementChild.focus({preventScroll:true});
  }
  start.onclick=()=>{
    if(query!==$("query").value.trim()){submit();return}
    if(questions.length)ask(0);
    else show(false,method,true);
  };
  if(questions.length)ask(0,requested);
  else if(requested){
    message("暂时没有明显的差异可问","保留当前排序。可以在「按印象找」里补充确定的细节。");
    button("知道了",dismiss,true);
  }else if(!automaticQuestions(method)){
    start.hidden=original[0].similarity-original[1].similarity>.0220001;
  }
}
async function show(more=false,method="off",requested=false){
  clearQuestions();
  const serial=++requestNumber;
  if(method!=="off")reviewPanel({method},true);
  else { $("reviewRow").hidden=true;resetCheck() }
  if(!state.sources.length)return;
  const waiting=setTimeout(()=>{
    if(requestNumber===serial){
      $("stats").textContent=requested?"正在比较这些照片…":method==="off"?"正在匹配画面，首次加载模型可能需要几十秒…":"正在复核候选…";
      $("gallery").setAttribute("aria-busy","true");
    }
  },230);
  try{
    const data=await api("search",{q:query,scope:scope==="words"?"video":scope,
      channel:scope==="words"?$("channel").value:"visual",mode:$("level").value,
      key:$("source").value,offset:more?results.length:0,
      ...(scope==="album"&&query&&state.clarification&&(requested||automaticQuestions(method))?{clarify:true}:{}),
      ...(scope==="album"&&byMemory&&state.memorySearch?{recall:true,detail:clue}:{}),
      ...(scope==="album"&&method!=="off"&&state.photoReview?{rerank:method}:{})});
    if(serial!==requestNumber)return;
    if(!more){results=[];$("gallery").replaceChildren()}
    for(const x of data.items){
      $("gallery").append(card(x,results.length,data.review?.weak?"weak":data.review?.used));results.push(x);
    }
    $("next").hidden=results.length>=data.total;
    const words=data.channel!=="visual";
    if(words&&scope!=="words"){setScope("words");$("channel").value=data.channel}
    memoryView(data.hints);
    reviewPanel(data.review);
    offerQuestion(data,method,requested);
    $("heading").textContent=query?"“"+(words?data.needle:query)+"” 的"+(words?"时间位置":"相关画面"):"媒体浏览";
    $("stats").textContent=query?data.total+" 个候选 · 本次耗时 "+timeCost(data.elapsed):data.total+" 个文件";
    const policy={strict:"严格 · 最低 0.105，最多 4 张",balanced:"均衡 · 最低 0.080，最多 8 张",wide:"宽松 · 最低 0.055，最多 16 张"};
    $("hint").textContent=!query?"选择来源或直接搜索。":words?
      (results.length?"按匹配程度和时间排序，点开可从原话附近播放。":"没有匹配的台词。试试更短的原话，或到媒体库刷新视频、识别画面字幕。"):
      !results.length?"没有符合条件的结果。可降低筛选标准或换个描述。":scope==="video"?
      "时间段为估计范围，点开可查看前后画面。":"照片"+policy[$("level").value]+"。相似度是排序分数，不代表命中概率。";
    if(query&&scope==="all"&&state.photoReview&&results.filter(x=>x.kind==="album").length>=(state.matchCheck?1:2))
      $("hint").textContent+=" 切换到「照片」可让千问核对。";
  }catch(err){if(serial===requestNumber){$("stats").textContent="";$("reviewRow").hidden=true;report(err)}}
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
  if(query!==text)forgetClue();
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
  const nearest=nearby.reduce((a,b)=>Math.abs(a.point-x.point)<Math.abs(b.point-x.point)?a:b);
  for(const f of frames){
    const b=el("button",f===nearest?"hit":""),img=new Image();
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
  $("quote").hidden=!x.text;
  $("quote").textContent=x.text?x.label+"　"+exactTime(x.point)+" – "+exactTime(x.matchEnd)+"　"+x.text:"";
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
    $("peak").textContent="命中 "+(x.text?exactTime(x.point):clock(x.point));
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
$("memoryToggle").onclick=()=>{
  byMemory=!byMemory;
  if(!byMemory&&originalPhrase)$("query").value=originalPhrase;
  resetOmission();
  forgetClue();
  memoryView(null);
  if($("query").value.trim())submit();
  else $("query").focus();
};
$("moreCue").oninput=()=>{$("clearCue").hidden=!$("moreCue").value&&!clue};
$("detailForm").onsubmit=e=>{
  e.preventDefault();
  if($("query").value.trim()!==query){submit();return}
  clue=$("moreCue").value.trim();
  $("clearCue").hidden=!clue;
  notice();show();
};
$("clearCue").onclick=()=>{forgetClue();notice();show()};
$("queryBox").onsubmit=e=>{e.preventDefault();submit()};
$("query").oninput=()=>{resetOmission();$("reset").hidden=!$("query").value};
$("reset").onclick=()=>{resetOmission();forgetClue();memoryView(null);$("query").value="";$("query").focus();$("reset").hidden=true;query="";pendingQuery=false;notice();show()};
all("#tips button").forEach(b=>b.onclick=()=>{
  if(b.id==="spokenTip"){
    setScope("words");$("channel").value="words";$("source").value="";
  }else if(scope==="words")setScope("all");
  resetOmission();$("query").value=b.textContent;submit();
});
all("[data-kind]").forEach(b=>b.onclick=()=>{
  setScope(b.dataset.kind);
  const selected=state.sources.find(s=>s.id===$("source").value);
  if(selected&&scope!=="all"&&(scope==="words"?"video":scope)!==selected.kind)$("source").value="";
  show();
});
$("source").onchange=()=>{
  const selected=state.sources.find(s=>s.id===$("source").value);
  if(selected&&scope!=="all"&&(scope==="words"?"video":scope)!==selected.kind)setScope("all");
  show();
};
all("[data-sort]").forEach(b=>b.onclick=()=>{
  if(b.getAttribute("aria-pressed")==="true")return;
  if($("query").value.trim()!==query){submit();return}
  if(byMemory&&$("moreCue").value.trim()!==clue){
    clue=$("moreCue").value.trim();$("clearCue").hidden=!clue;
  }
  notice();show(false,b.dataset.sort);
});
$("level").onchange=$("channel").onchange=()=>show();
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
