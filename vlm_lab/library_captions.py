"""Timed text from local subtitles, offline speech recognition and frame OCR."""
from html import unescape
from collections import deque
import json
import re
import unicodedata


from .get_library_speech import MODEL, ready
from .library import check, original, regular, InvalidMedia

TIME = r"(?:\d{1,3}:)?\d{1,2}:\d{2}[.,]\d{1,3}"
SPAN = re.compile(r"^\s*("+TIME+r")\s*-->\s*("+TIME+r")")
STYLES = re.compile(r"<[^>]*>|\{\\[^}]*\}")
QUOTE = re.compile(r'[“「"‘](.{1,220}?)[”」"’]')
SPOKEN = re.compile(r"(?:对白|台词|字幕|对话里|有人说|说过|说了|提到|说的那句|听到)")


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s).casefold() if c.isalnum())


def extract(s):
    quote = QUOTE.search(s)
    if quote:
        return quote[1]
    s = re.sub(r"^(?:请帮我|帮我|搜索|查找|找一下|找出|视频中|视频里|谁|有人说|他说|她说|哪一段|哪里|什么时候|(?:字幕|台词|对白|对话)[里中]?|说了|说过|提到过|提到了|提到|说|[：:\s])+", "", s)
    return re.sub(r"(?:这句(?:话|台词)|那句话|的(?:那一?段|片段|时间)|在哪(?:儿|里|一段)|是什么时候|[？?。!！\s])+$", "", s)


def seconds(s):
    value=0.
    for part in s.replace(",",".").split(":"):
        value=60*value+float(part)
    return value


def plain(s):
    return " ".join(unescape(STYLES.sub("",s)).replace("\\N"," ").replace("\\n"," ").split())[:600]


def decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16",errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030",errors="replace")


def parse(text):
    lines = text.splitlines()
    for i,line in enumerate(lines):
        match=SPAN.match(line)
        if match:
            a,b=map(seconds,match.groups())
            parts=[]
            j=i+1
            while j<len(lines) and lines[j].strip() and not SPAN.match(lines[j]):
                parts.append(lines[j])
                j+=1
            caption=plain(" ".join(parts))
        elif line.lstrip().lower().startswith("dialogue:"):
            data=line.split(",",9)
            if len(data)!=10 or not all(re.fullmatch(TIME,x.strip()) for x in data[1:3]):
                continue
            a,b=map(seconds,data[1:3])
            caption=plain(data[-1])
        else:
            continue
        if b>a and norm(caption):
            yield [round(a,3),round(b,3),caption,[]]


def sidecars(path):
    # Exact stems only. Do not scan unrelated files in the user's directory.
    out=[]
    for locale in ("",".zh",".zh-CN",".zh-Hans",".chs",".en"):
        for suffix in (".srt",".vtt",".ass",".ssa"):
            name=path.with_name(path.stem+locale+suffix)
            try:
                stamp=regular(name)
            except OSError:
                continue
            if 0<stamp[0]<=16*1024**2:
                out.append((name,stamp))
    return out


def container(path):
    import av
    return av.open(str(path),format="matroska" if path.suffix.lower() in (".mkv",".webm") else "mov",
                   options={"protocol_whitelist":"file","enable_drefs":"0"})


def video_start(src):
    v=src.streams.video[0]
    return float((v.start_time or 0)*v.time_base)


def subtitles(path, files, stop):
    tracks={}
    for file,stamp in files:
        check(stop)
        if regular(file)!=stamp:
            raise InvalidMedia("字幕已变更，请刷新视频。")
        tracks["外挂字幕 · "+file.name]=list(parse(decode(file.read_bytes())))
    with container(path) as src:
        streams=[s for s in src.streams.subtitles if s.codec_context.name in
                 ("mov_text","subrip","srt","webvtt","ass","ssa","text")]
        if streams:
            zero=video_start(src)
            for packet in src.demux(*streams):
                check(stop)
                if packet.pts is None or packet.size>65536:
                    continue
                st=packet.stream
                codec=st.codec_context.name
                data=bytes(packet)
                if codec=="mov_text":
                    data=data[2:2+int.from_bytes(data[:2],"big")]
                text=decode(data)
                if codec in ("ass","ssa"):
                    text=text.split(",",8)[-1]
                text=plain(text)
                if not norm(text):
                    continue
                a=float(packet.pts*packet.time_base)-zero
                d=float((packet.duration or 0)*packet.time_base) or 2.
                tracks.setdefault("内嵌字幕 · "+str(st.index),[]).append(
                    [round(a,3),round(a+d,3),text,[]])
    return tracks


def speech(path,stop,progress,duration):
    """Resample one audio stream incrementally, preserving offsets from the video clock."""
    import av
    import numpy as np
    with container(path) as src:
        if not src.streams.audio:
            return {}
        if not ready():
            raise InvalidMedia("本机未安装离线语音组件，仍可搜索已有字幕。")
        import sherpa_onnx as so
        opt=so.VadModelConfig()
        opt.silero_vad.model=str(MODEL/"silero_vad.onnx")
        opt.silero_vad.min_silence_duration=.4
        opt.silero_vad.min_speech_duration=.2
        opt.silero_vad.max_speech_duration=14.
        opt.sample_rate=16000
        detector=so.VoiceActivityDetector(opt,buffer_size_in_seconds=35)
        recognizer=so.OfflineRecognizer.from_sense_voice(
            model=str(MODEL/"model.int8.onnx"),tokens=str(MODEL/"tokens.txt"),
            num_threads=4,use_itn=True,provider="cpu")
        resampler=av.AudioResampler(format="flt",layout="mono",rate=16000)
        rows=[]
        origin=video_start(src)
        count=0
        base=None
        history=deque()

        def drain():
            while not detector.empty():
                check(stop)
                segment=detector.front
                # VAD can cut unvoiced consonants. Restore up to 240 ms of real
                # surrounding audio, never moving the match clock forward.
                left=max(history[0][0],segment.start-3840)
                right=min(count,segment.start+len(segment.samples)+3840)
                detector.pop()
                if right<=left:
                    continue
                samples=np.concatenate([x[max(0,left-pos):right-pos] for pos,x in history
                                        if pos<right and pos+len(x)>left])
                a,b=base+left/16000.,base+right/16000.
                stream=recognizer.create_stream()
                stream.accept_waveform(16000,samples)
                recognizer.decode_stream(stream)
                r=stream.result
                clean=plain(r.text)
                if not norm(clean):
                    continue
                marks=[]
                for token,ts in zip(r.tokens,r.timestamps):
                    marks.extend([round(a+ts,3)]*len(norm(token)))
                if len(marks)!=len(norm(clean)):
                    marks=[]
                rows.append([round(a,3),round(b,3),clean,marks])

        def consume(frame):
            nonlocal count,base
            ts=frame.time-origin if frame.pts is not None else (base or 0.)+count/16000.
            if base is None:
                base=ts
            elif abs(ts-base-count/16000.)>.15:
                detector.flush()
                drain()
                detector.reset()
                history.clear()
                count=0
                base=ts
            samples=frame.to_ndarray().ravel()
            history.append((count,samples.copy()))
            count+=len(samples)
            while history and count-history[0][0]>30*16000:
                history.popleft()
            for i in range(0,len(samples),512):
                detector.accept_waveform(samples[i:i+512])
                drain()
            if count%32000<len(samples):
                progress(phase="speech",position=max(0,ts),total=duration)

        for frame in src.decode(audio=0):
            check(stop)
            for out in resampler.resample(frame):
                consume(out)
        for out in resampler.resample(None):
            consume(out)
        detector.flush()
        drain()
        return {"语音转写":rows}


def overlays(path,stop,progress,duration):
    """Opt-in OCR of burned-in lower captions. Keep only stable, legible runs."""
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR
    import cv2
    ocr=RapidOCR(intra_op_num_threads=3,inter_op_num_threads=1,
                   det_limit_type="max",det_limit_side_len=960)
    rows=[]
    with container(path) as src:
        zero=video_start(src)
        due=0.
        last=None
        for f in src.decode(video=0):
            check(stop)
            if f.pts is None or f.time-zero+.001<due:
                continue
            t=round(f.time-zero,3)
            due=(int(t*2+.002)+1)/2
            scale=min(1.,960/max(f.width,f.height))
            rgb=f.reformat(width=max(2,round(f.width*scale)),height=max(2,round(f.height*scale)),
                           format="bgr24").to_ndarray()
            if getattr(f,"rotation",0):
                rgb=np.rot90(rgb,round(f.rotation/90))
            crop=np.ascontiguousarray(rgb[int(len(rgb)*.63):,:])
            if crop.shape[1]<640:
                crop=cv2.resize(crop,(0,0),fx=2,fy=2)
            gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            if last is None or last.shape!=gray.shape or np.mean(cv2.absdiff(gray,last)>32)>.001:
                lines,_=ocr(crop,use_cls=False)
                line=plain(" ".join(x[1] for x in (lines or []) if float(x[2])>=.78))
                last=gray
            if len(norm(line))>=2:
                if rows and t-rows[-1][1]<.35 and norm(line)==norm(rows[-1][2]):
                    rows[-1][1]=t+.5
                else:
                    rows.append([t,t+.5,line,[]])
            progress(phase="ocr",position=t,total=duration)
    return {"画面字幕":rows}


def update(index,key,stop,progress,mode="auto"):
    """Each track commits separately. A cancelled audio pass keeps the visual index."""
    kind,path=index.source(key)
    if kind!="video":
        raise InvalidMedia("请选择一个视频来源。")
    _,stamp=original(path,"")
    with index.db() as db:
        stored=db.execute("""SELECT bytes,mtime,duration FROM samples i JOIN sources s ON s.id=i.src
                             WHERE src=? LIMIT 1""",(key,)).fetchone()
        prior=dict(db.execute("SELECT kind,stamp FROM tracks WHERE src=?",(key,)))
    if not stored or stamp!=stored[:2]:
        raise InvalidMedia("原视频已变更，请先刷新来源。")
    duration=stored[2]
    files=sidecars(path)
    modes=("captions","speech") if mode=="auto" else (mode,)
    added=0
    for track in modes:
        check(stop)
        sig=json.dumps([stamp,[(p.name,st) for p,st in files] if track=="captions" else None,2 if track in ("speech","ocr") else 1])
        if prior.get(track)==sig:
            continue
        progress(phase=track,position=0,total=duration)
        if track=="captions":
            rows=subtitles(path,files,stop)
        elif track=="speech":
            rows=speech(path,stop,progress,duration)
        elif track=="ocr":
            rows=overlays(path,stop,progress,duration)
        else:
            raise InvalidMedia("未知文本来源。")
        check(stop)
        if original(path,"")[1]!=stamp:
            raise InvalidMedia("处理期间视频发生变化，请刷新。")
        num=sum(map(len,rows.values()))
        with index.db() as db:
            db.execute("INSERT OR REPLACE INTO tracks VALUES (?,?,?,?,?)",
                       (key,track,sig,num,json.dumps(rows,ensure_ascii=False)))
        added+=num
    return added
