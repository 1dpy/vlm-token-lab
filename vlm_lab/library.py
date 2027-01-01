"""Local visual search. The studio's frozen QA/selection paths are not involved."""
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
import uuid

import numpy as np
from PIL import Image, ImageOps

from .studio_io import InvalidMedia

PHOTOS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
VIDEOS = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
          ".webm": "video/webm", ".mkv": "video/x-matroska"}
EXAMPLES = Path("runs/search-examples")
FRAMES_PER_BATCH = 12


class Cancelled(Exception):
    pass


def check(stop):
    if stop.is_set():
        raise Cancelled


def regular(path, folder=False):
    """Never follow a junction or symlink while indexing or opening a result."""
    s = path.lstat()
    if (getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or
            not (stat.S_ISDIR if folder else stat.S_ISREG)(s.st_mode)):
        raise OSError("Not a regular local file")
    return (s.st_size, s.st_mtime_ns)


def original(root, relative):
    path = Path(root)
    if not path.is_absolute() or str(path).startswith(("//", "\\\\")):
        raise OSError("Local files only")
    if relative:
        regular(path, True)
        other = Path(relative)
        if other.anchor or ".." in other.parts or other.suffix.lower() not in PHOTOS:
            raise OSError("Invalid photo")
        for part in other.parts[:-1]:
            path /= part
            regular(path, True)
        path /= other.name
    elif path.suffix.lower() not in VIDEOS:
        raise OSError("Invalid movie")
    return path, regular(path)


def photos(root, stop):
    regular(root, True)
    files = []
    def fail(err):
        raise err
    for base, dirs, names in os.walk(root, onerror=fail):
        check(stop)
        keep = []
        for d in sorted(dirs):
            if not d.startswith("."):
                try:
                    regular(Path(base)/d, True)
                    keep.append(d)
                except OSError:
                    continue
        dirs[:] = keep
        for name in sorted(names):
            if name.startswith(".") or Path(name).suffix.lower() not in PHOTOS:
                continue
            file = Path(base)/name
            try:
                files.append((str(file.relative_to(root)), regular(file)))
            except OSError:
                continue
    return files


def photo(path, edge=768):
    with Image.open(path) as im:
        if im.width*im.height > 80_000_000:
            raise ValueError("oversized photo")
        im.draft("RGB", (edge, edge))
        im.thumbnail((edge, edge))
        return ImageOps.exif_transpose(im).convert("RGB")


def jpeg(image, edge=352, quality=79):
    buf = BytesIO()
    if max(image.size) > edge:
        image = image.copy()
        image.thumbnail((edge, edge))
    image.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def frames(path, stop):
    """Decode once in presentation order. Keep actual PTS, including VFR gaps."""
    import av
    with av.open(str(path), options={"protocol_whitelist": "file", "enable_drefs": "0"},
                 format={".mp4": "mov", ".mov": "mov", ".m4v": "mov",
                         ".mkv": "matroska", ".webm": "matroska"}[path.suffix.lower()]) as src:
        if not src.streams.video:
            raise InvalidMedia("文件里没有可读取的视频画面。")
        st = src.streams.video[0]
        st.thread_type = "AUTO"
        st.thread_count = 4
        if st.width * st.height > 36_000_000:
            raise InvalidMedia("视频分辨率过大，请换用较低分辨率的文件。")
        length = float(st.duration*st.time_base if st.duration else (src.duration or 0)/1e6)
        start = None
        next_time = 0.
        last = -1.
        for frame in src.decode(st):
            check(stop)
            if frame.pts is None:
                continue
            if start is None:
                start = frame.time
            sec = frame.time-start
            if sec + .0001 < next_time:
                continue
            scale = min(1., 512/max(frame.width, frame.height))
            img = frame.reformat(width=max(1, round(frame.width*scale)),
                                 height=max(1, round(frame.height*scale)), format="rgb24").to_image()
            angle = getattr(frame, "rotation", 0)
            if angle:
                img = img.rotate(angle, expand=True)
            yield round(sec, 4), img, length
            last = sec
            next_time = int(sec+.0001)+1
        if last < 0:
            raise InvalidMedia("无法解码这个视频。")


def query_text(query):
    # Only remove conversational wrappers. Never route based on labels or filenames.
    text = re.sub(r"\s+", " ", query).strip().strip("。！?？,.， ")
    text = re.sub(r"^(?:能不能|可不可以|可以|请你|请问|请|帮我|给我|我想(?:要)?(?:看|找)|找一下|找找|搜一下|搜搜|找出|搜索|查找|找到|找|那(?:张|些|段|个)|有没(?:有)|视频里|相册里|关于|一下|\s)+", "", text)
    text = re.sub(r"(?:在哪(?:一段|里|个时间段)|什么时候出现|的(?:那张|那个|那段)?(?:图片|照片|相片|镜头|画面|视频|片段)|[呢吗呀？?。！ ])+$", "", text)
    return text.strip() or query.strip()


def intervals(times, scores, duration, count=12):
    """Local maxima with a contiguous, bounded context. No probability claim."""
    t = np.asarray(times, float)
    v = np.asarray(scores, float)
    if not len(v):
        return []
    # A light temporal tie-break suppresses isolated peaks without losing brief shots.
    pad = np.pad(v, 1, mode="edge")
    value = .8*v + .1*(pad[:-2]+pad[2:])
    baseline = np.median(v)
    order = np.argsort(-value, kind="stable")
    used = np.zeros(len(t), bool)
    picks = []
    for i in order:
        if used[i]:
            continue
        gate = v[i] - max(.012, (v[i]-baseline)*.46)
        left = right = int(i)
        while (left and not used[left-1] and t[i]-t[left-1] <= 12 and
               t[left]-t[left-1] <= 2.5 and v[left-1] >= gate):
            left -= 1
        while (right+1 < len(v) and not used[right+1] and t[right+1]-t[i] <= 12 and
               t[right+1]-t[right] <= 2.5 and v[right+1] >= gate):
            right += 1
        start = max(0., min(t[left]-.35, t[i]-1.25))
        end = min(duration, max(t[right]+.95, t[i]+1.75))
        picks.append((int(i), float(value[i]), round(start, 2), round(end, 2)))
        used |= (t >= start-2) & (t <= end+2)
        if len(picks) == count:
            break
    return picks


class Index:
    """One transaction per collection. Interrupted refreshes retain the last good state."""
    def __init__(self, folder):
        self.path = Path(folder)/"siglip2-224-v1.sqlite"
        self.guard = threading.RLock()
        self.ready = False
        self.cache = None

    @contextmanager
    def db(self):
        with self.guard:
            if not self.ready:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                con = sqlite3.connect(self.path)
                try:
                    con.executescript("""
                        PRAGMA journal_mode=WAL;
                        CREATE TABLE IF NOT EXISTS sources(
                          id TEXT PRIMARY KEY, root TEXT UNIQUE, kind TEXT, duration REAL, updated REAL);
                        CREATE TABLE IF NOT EXISTS samples(
                          id INTEGER PRIMARY KEY AUTOINCREMENT, src TEXT REFERENCES sources(id)
                          ON DELETE CASCADE, name TEXT, bytes INTEGER, mtime INTEGER,
                          sec REAL, vector BLOB, preview BLOB, UNIQUE(src,name,sec));
                        CREATE TABLE IF NOT EXISTS tracks(
                          src TEXT REFERENCES sources(id) ON DELETE CASCADE, kind TEXT, stamp TEXT,
                          count INTEGER, payload TEXT, PRIMARY KEY(src,kind));
                    """)
                finally:
                    con.close()
                self.ready = True
        con = sqlite3.connect(self.path, timeout=5)
        try:
            con.execute("PRAGMA foreign_keys=ON")
            with con:
                yield con
        finally:
            con.close()

    def sources(self):
        with self.db() as db:
            rows = db.execute("""SELECT s.id,root,kind,duration,count(i.id),updated FROM sources s
                    JOIN samples i ON s.id=i.src GROUP BY s.id ORDER BY updated DESC""").fetchall()
            tracks = {}
            for src,track,count in db.execute("SELECT src,kind,count FROM tracks"):
                tracks.setdefault(src,{})[track]=count
        return [dict(id=k, name=Path(path).name or path, kind=kind, duration=d, count=n, tracks=tracks.get(k,{}),
                     example=Path(path).parent == EXAMPLES.absolute()) for k,path,kind,d,n,_ in rows]

    def source(self, key):
        with self.db() as db:
            row = db.execute("SELECT kind, root FROM sources WHERE id=?", (key,)).fetchone()
        if not row:
            raise InvalidMedia("该来源已移除，请刷新。")
        return row[0], Path(row[1])

    def remove(self, key):
        with self.db() as db:
            db.execute("DELETE FROM sources WHERE id=?", (key,))
        with self.guard:
            self.cache = None

    def build(self, kind, root, encoder, stop, progress):
        root = Path(root).absolute()
        if str(root).startswith(("//", "\\\\")):
            raise InvalidMedia("请选择本机磁盘上的文件。")
        movie = kind == "video"
        key = uuid.uuid4().hex
        with self.db() as db:
            for sid, path, typ in db.execute("SELECT id,root,kind FROM sources"):
                if Path(path) == root:
                    key = sid
                    break
                if not movie and typ == "album" and (root in Path(path).parents or Path(path) in root.parents):
                    raise InvalidMedia("这个文件夹和已有相册重叠。请刷新原相册，或先从索引中移除它。")
            old = {n:(b,m) for n,b,m in db.execute(
                "SELECT DISTINCT name,bytes,mtime FROM samples WHERE src=?", (key,))}
            files = [("", original(root, "")[1])] if movie else photos(root, stop)
            if not files:
                raise InvalidMedia("没有找到可读取的图片，请检查文件夹和格式。")
            unchanged = {n for n,stamp in files if old.get(n) == stamp}
            if len(unchanged) == len(files) == len(old):
                return dict(encoded=0, reused=len(old), skipped=0, removed=0)
            db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?,?,?)",
                       (key, str(root), kind, 0., time.time()))
            if movie:
                db.execute("DELETE FROM tracks WHERE src=?", (key,))
            deleted = set(old)-unchanged
            db.executemany("DELETE FROM samples WHERE src=? AND name=?", [(key,n) for n in deleted])
            batch, meta = [], []
            duration = last = 0.
            done = skipped = 0

            def flush():
                nonlocal done
                check(stop)
                if not batch:
                    return
                vs = encoder().images(batch)
                if len(vs) != len(batch) or not np.isfinite(vs).all():
                    raise InvalidMedia("画面特征计算失败，请重新建立索引。")
                rows = [(key,*item,np.asarray(v,"<f2").tobytes(),jpeg(im))
                        for item,v,im in zip(meta,vs,batch)]
                db.executemany("INSERT INTO samples(src,name,bytes,mtime,sec,vector,preview) VALUES (?,?,?,?,?,?,?)", rows)
                done += len(batch)
                batch.clear()
                meta.clear()
                progress(phase="index", position=last if movie else done+len(unchanged)+skipped,
                         total=duration if movie else len(files), skipped=skipped)
            progress(phase="index", position=0, total=0 if movie else len(files))
            for name, stamp in files:
                check(stop)
                if name in unchanged:
                    continue
                if movie:
                    for last, im, duration in frames(root, stop):
                        batch.append(im)
                        meta.append(("",*stamp,last))
                        if len(batch) == FRAMES_PER_BATCH:
                            flush()
                    if original(root, "")[1] != stamp:
                        raise InvalidMedia("视频在读取中发生变化，请重试。")
                    if duration <= last:
                        duration = last+1.
                    elif duration-last > 5:
                        raise InvalidMedia("视频没有完整解码，请检查原文件。")
                else:
                    try:
                        path, current = original(root, name)
                        if current != stamp:
                            raise OSError("Changed")
                        im = photo(path)
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                        skipped += 1
                        continue
                    batch.append(im)
                    meta.append((name,*stamp,0.))
                    if len(batch) == FRAMES_PER_BATCH:
                        flush()
            flush()
            check(stop)
            if not done and not unchanged:
                raise InvalidMedia("没有可用画面，请检查原文件。")
            db.execute("UPDATE sources SET updated=?,duration=? WHERE id=?", (time.time(),duration,key))
        with self.guard:
            self.cache = None
        return dict(encoded=done, reused=len(unchanged), skipped=skipped,
                    removed=len(deleted-set(dict(files))))

    def preview(self, sid):
        with self.db() as db:
            row = db.execute("SELECT preview FROM samples WHERE id=?", (sid,)).fetchone()
        if not row:
            raise InvalidMedia("预览已移除。")
        return row[0]

    def neighbors(self, sid):
        """Show the indexed frame and nearby frames, even if the browser cannot decode the file."""
        with self.db() as db:
            row = db.execute("""SELECT src,sec FROM samples i JOIN sources s
                                ON i.src=s.id WHERE i.id=? AND s.kind='video'""", (sid,)).fetchone()
            if not row:
                raise InvalidMedia("请重新选择一个视频结果。")
            key,point = row
            return db.execute("""SELECT id,sec FROM samples WHERE src=? AND name=''
                                 AND sec BETWEEN ? AND ? ORDER BY sec""",
                              (key,point-12,point+12)).fetchall()

    def item(self, sid):
        with self.db() as db:
            row = db.execute("""SELECT root,name,bytes,mtime FROM samples i JOIN sources s
                                ON s.id=i.src WHERE i.id=?""", (sid,)).fetchone()
        if not row:
            raise InvalidMedia("该条目已移除，请刷新。")
        path, stamp = original(*row[:2])
        if stamp != row[2:]:
            raise InvalidMedia("原文件已变更，请刷新这个来源。")
        return path, stamp[0]

    def banks(self):
        with self.guard, self.db() as db:
            if self.cache is not None:
                return self.cache
            db.execute("BEGIN")
            banks = []
            for key,root,kind,duration in db.execute(
                    "SELECT id,root,kind,duration FROM sources ORDER BY updated DESC"):
                rows = db.execute("""SELECT id,name,sec,vector FROM samples
                                    WHERE src=? ORDER BY sec,name""", (key,)).fetchall()
                if rows:
                    ids,names,times,vec = zip(*rows)
                    matrix = np.frombuffer(b"".join(vec), "<f2").reshape(len(rows), -1).astype(np.float32)
                    banks.append((key, Path(root).name, kind, duration, ids, names, times, matrix))
            self.cache = banks
            return banks

    def rank(self, text_vector=None, scope="all", source="", *, photo_vector=None, mode="balanced"):
        results = []
        for key,title,kind,duration,ids,names,times,vectors in self.banks():
            if scope not in ("all",kind) or source and key != source:
                continue
            query = photo_vector if kind=="album" and photo_vector is not None else text_vector
            scores = (np.einsum("ij,j->i", vectors, query) if query is not None
                      else np.zeros(len(ids)))
            if kind == "video":
                if text_vector is None:
                    choices = [(0, 0., 0., duration)]
                else:
                    choices = intervals(times,scores,duration)
            else:
                choices = ((i, float(s), None, None) for i,s in enumerate(scores))
            for i,score,start,end in choices:
                results.append((score,dict(id=ids[i], src=key, kind=kind, title=title,
                             name=names[i] or title, point=times[i], start=start, end=end, duration=duration)))
        if text_vector is not None:
            results.sort(key=lambda pair: -pair[0])
        if photo_vector is not None:
            from .library_photos import shortlist
            if scope=="all":
                # Do not fill a mixed album search with unrelated video suggestions.
                # The video-only tab still exposes its full set of candidate intervals.
                from .library_photos import PRESETS
                floor,gap,_=PRESETS[mode]
                best=next((s for s,r in results if r["kind"]=="video"),0.)
                results=[(s,r) for s,r in results if r["kind"]!="video" or s>=max(floor,best-gap)]
            return shortlist(results, mode)
        return [r for _,r in results]
