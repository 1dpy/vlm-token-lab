"""Short local user inputs for the live demo; no changes to benchmark decoding."""
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image, ImageOps

LIMITS = {"image": 8*1024**2, "video": 32*1024**2}
MAX_SECONDS = 60
MAX_FRAMES = 2000
MODES = {"image": ("late", "late_drop", "contrast", "guard", "pool", "local", "content", "adaptive", "fusion", "fixed", "zip", "uniform"),
         "video": ("quick", "four", "four_only", "guarded", "guarded_only", "semantic", "semantic_only", "balance", "balance_only",
                   "peak", "peak_only", "bridge", "bridge_only", "retain", "retain_only", "reuse5", "drop176",
                   "correct", "correct_only", "motion31", "motion31_only",
                   "dual", "project", "joint", "single", "frame")}
SAMPLES = {"image": ("data/gqa/2341884.jpg", None),
           "video": ("data/tempcompass/tempcompass_videos.zip","videos/1067268403.mp4"),
           "people": ("data/gqa/attribute-confirm/1159696.jpg",None),
           "motion": ("data/directions/video_13135.mp4",None),
           "leaves": ("data/tempcompass/tempcompass_videos.zip","videos/1081734740.mp4")}


class InvalidMedia(ValueError):
    """Message suitable to display to the local user."""


def sample(kind):
    name, entry = SAMPLES[kind]
    if entry is None:
        return Path(name).read_bytes()
    with ZipFile(name) as z:
        return z.read(entry)


def validate(kind, mode, question):
    if kind not in MODES or mode not in MODES[kind]:
        raise InvalidMedia("请选择与文件类型相符的压缩方法。")
    if not isinstance(question,str):
        raise InvalidMedia("请输入问题。")
    text = question.strip().replace("\r\n","\n")
    if not 1 <= len(text) <= 400 or any(c in text for c in "<>\x00") or any(
            ord(c)<32 and c!="\n" for c in text):
        raise InvalidMedia("请输入 1 至 400 字的问题，去掉尖括号或特殊控制字符。")
    choices = ""
    if kind == "video":
        lines = text.splitlines()
        option = re.compile(r"^([A-Z])\.\s+(.+)")
        if any(re.match(r"^[A-Za-z][.)．、]", s.strip()) for s in lines):
            tail = [option.fullmatch(s.strip()) for s in lines[1:]]
            if (not 2 <= len(tail) <= 4 or not all(tail)
                    or re.match(r"^[A-Z]\.\s", lines[0])):
                raise InvalidMedia("选择题先写一行题干，再逐行写 2 至 4 个选项，格式为 A. Left。")
            choices = "".join(m.group(1) for m in tail)
            if choices != "ABCD"[:len(tail)] or not all(m.group(2).strip() for m in tail):
                raise InvalidMedia("选项请按 A.、B.、C.、D. 排列，字母后的点和空格不能省。")
            text = "\n".join([lines[0].strip()]+[m[1]+". "+m[2].strip() for m in tail])
        if mode.removesuffix("_only")=="motion31":
            from .balanced_motion import parse
            if choices!="ABC":
                raise InvalidMedia("R31 需要三行选项 A.、B.、C.。")
            try:
                stem,*opts=text.splitlines()
                parse(stem,[x[3:] for x in opts])
            except ValueError as exc:
                raise InvalidMedia("R31 需要英文单目标水平位移三选一，请点击填入示例问题。") from exc
        if mode.removesuffix("_only")=="correct" and choices!="ABC":
            raise InvalidMedia("R29 需要英文三选一。题干后逐行填写 A.、B.、C. 三个选项。")
        if mode.removesuffix("_only") in ("semantic","balance","peak","guarded","retain","reuse5","drop176","correct"):
            if not choices:
                raise InvalidMedia("此方法需要选择题。题干后另起行，逐行填写 A. 和 B. 等选项。")
            if len({s[3:].strip().casefold() for s in text.splitlines()[1:]})!=len(choices):
                raise InvalidMedia("请为每个选项填写不同的内容。")
    return text, choices


def decode_image(data):
    try:
        with Image.open(BytesIO(data), formats=("JPEG","PNG","WEBP")) as source:
            if source.width*source.height > 16_000_000 or max(source.size)>8192:
                raise InvalidMedia("图片过大，请缩小到 1600 万像素以内，单边至多 8192 像素。")
            if getattr(source, "is_animated", False):
                raise InvalidMedia("请选择静态图片，动态内容请上传为视频。")
            return ImageOps.exif_transpose(source).convert("RGB")
    except InvalidMedia:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise InvalidMedia("无法读取这张图片，请使用 JPEG、PNG 或静态 WebP。") from e


def positions(stamps,count=8):
    import numpy as np
    t = np.array(stamps,dtype=float)
    if count<2 or len(t)<count or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise InvalidMedia(f"视频需要至少 {count} 帧，且时间戳必须递增。")
    t -= t[0]
    if t[-1]>MAX_SECONDS+.001:
        raise InvalidMedia(f"请截取 {MAX_SECONDS} 秒以内的片段。")
    targets = np.linspace(0, t[-1], count)
    pick = np.argmin(abs(targets[:,None]-t[None,:]),axis=1)
    if len(set(pick))<count:
        pick = np.linspace(0,len(t)-1,count).round().astype(int)
    return pick.tolist(), t[pick].tolist()


def decode_video(data, *, adaptive=False, progress=None, uniform_count=8, sampling=None):
    import av
    if sampling is not None:
        if sampling not in ("adaptive", "fixed8", "matched", "pool"):
            raise InvalidMedia("无法识别抽帧方式。")
        adaptive = sampling in ("adaptive", "matched")
        uniform_count = 8
    report = adaptive or sampling is not None
    if adaptive:
        from .keyframes import fingerprint, select
    if data[4:8] == b"ftyp":
        fmt = "mov"
    elif data.startswith(b"\x1aE\xdf\xa3"):
        fmt = "matroska"
    else:
        raise InvalidMedia("无法识别视频，请使用 MP4、MOV 或 WebM。")

    def open_stream():
        return av.open(BytesIO(data),format=fmt,options={"protocol_whitelist":"pipe"})

    try:
        stamps = []
        features = []
        pixels = 0
        with open_stream() as movie:
            if not movie.streams.video:
                raise InvalidMedia("此文件中没有可播放的视频轨道。")
            stream = movie.streams.video[0]
            if stream.duration is not None and float(stream.duration*stream.time_base)>MAX_SECONDS+.001:
                raise InvalidMedia(f"请截取 {MAX_SECONDS} 秒以内的片段。")
            if stream.width*stream.height > 3840*2160:
                raise InvalidMedia("视频分辨率过高，请转换为 1080p 后重试。")
            for i, frame in enumerate(movie.decode(video=0)):
                if frame.time is None:
                    raise InvalidMedia("视频缺少时间戳，请重新导出为 MP4。")
                stamp = float(frame.time)
                if i>=MAX_FRAMES or (stamps and stamp-stamps[0]>MAX_SECONDS+.001):
                    raise InvalidMedia(f"请使用 {MAX_SECONDS} 秒以内、最多 {MAX_FRAMES} 帧的视频。")
                pixels += frame.width*frame.height
                if pixels>2_000_000_000:
                    raise InvalidMedia("视频解码量太大，请截短或改用 720p。")
                stamps.append(stamp)
                if adaptive:
                    features.append(fingerprint(frame))
                    if progress and i%100==0:
                        progress(i+1)
        if sampling=="pool":
            from .question_frames import POOL, BUDGET
            if len(stamps)<BUDGET:
                raise InvalidMedia("按问题选帧至少需要 8 帧。更短的视频请选按内容自适应。")
            pick,times=positions(stamps,min(POOL,len(stamps)))
            analysis=dict(indices=pick,total=len(stamps),duration=round(stamps[-1]-stamps[0],4))
        elif adaptive:
            pick,times,analysis=select(stamps,features)
            if sampling == "matched":
                pick, times = positions(stamps, len(pick))
        else:
            pick, times = positions(stamps,uniform_count)
        if sampling in ("matched", "fixed8"):
            analysis = dict(indices=pick, total=len(stamps), duration=round(stamps[-1]-stamps[0],4),
                            reasons=["等距采样"]*len(pick))
        if sampling:
            analysis["mode"] = sampling
        frames = []
        with open_stream() as movie:
            for i, frame in enumerate(movie.decode(video=0)):
                if i in pick:
                    image = frame.to_image().convert("RGB")
                    angle = getattr(frame, "rotation", 0) % 360
                    if angle in (90,180,270):
                        image = image.rotate(angle, expand=True)
                    if report:
                        image.thumbnail((1024,1024))
                    frames.append(image)
        if len(frames)!=len(pick):
            raise InvalidMedia("视频解码不完整，请换一个文件。")
        if report:
            return frames,times,analysis
        return frames, times
    except (InterruptedError,ConnectionError,TimeoutError):
        raise
    except InvalidMedia:
        raise
    except (ValueError, OSError, av.error.FFmpegError, OverflowError) as e:
        raise InvalidMedia("视频解码失败，请使用可正常播放的 MP4、MOV 或 WebM。") from e


def decode(kind, data):
    if kind not in LIMITS or not 0 < len(data) <= LIMITS[kind]:
        raise InvalidMedia("请上传非空文件，图片不超过 8 MB，视频不超过 32 MB。")
    return ([decode_image(data)], [0.]) if kind=="image" else decode_video(data)
