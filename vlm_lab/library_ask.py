"""One optional clarification from contrasts in the current, visible photo shortlist."""
from dataclasses import dataclass
from io import BytesIO
import re

import numpy as np
from PIL import Image

from .library_rerank import MAX_LEAD


@dataclass(frozen=True)
class Axis:
    key: str
    title: str
    yes: str
    no: str
    mentioned: str
    low: float
    high: float
    weight: float = 1.


# Dead bands keep ambiguous candidates out of both groups. Scores are not probabilities.
AXES = (
    Axis("inside", "还记得是在室内还是室外拍的吗？", "室内", "室外",
         "室内|室外|屋里|屋外|户外|房间里|房间内|家里", -28, 3),
    Axis("people", "画面里能看到人吗？", "能看到人", "没有人",
         "人|男|女|孩|小朋友|游客|骑手|司机|乘客|大伙|小哥|姑娘|宝宝", -16, 5),
    Axis("water", "照片里能看到一片水面吗？", "有水面", "没看到水面",
         "水|海|河|湖|池|江|溪|浪|沙滩", -15, 20),
    Axis("shape", "这张照片是横图还是竖图？", "横图", "竖图",
         "横图|竖图|横着|竖着|横拍|竖拍|横版|竖版|横屏|竖屏", .87, 1.15, .91),
    Axis("green", "画面里有一大片绿色吗？", "有大片绿色", "很少或没有", "绿|草坪|草地", .025, .15, .86),
    Axis("blue", "画面里有一大片蓝色吗？", "有大片蓝色", "很少或没有", "蓝|蔚蓝", .022, .15, .86),
    Axis("red", "还记得有大块红色吗？", "有大块红色", "很少或没有", "红", .012, .10, .86),
    Axis("light", "照片整体看起来偏暗还是偏亮？", "偏暗", "偏亮",
         "暗|亮|夜|明亮|昏|黑天", 100, 164, .76),
    Axis("mono", "这是一张黑白照片吗？", "黑白照片", "彩色照片", "黑白|彩色", .005, .18, 1.02),
)
# Contrasts chosen on development photos, encoded once with the existing local matcher.
PROMPTS = (
    "a photo taken inside a room indoors", "a photo taken outside outdoors",
    "a photo with people in it", "a photo with nobody in it",
    "a photo with visible water lake river or sea", "a photo taken on dry land without water",
)


def pixels(jpeg):
    with Image.open(BytesIO(jpeg)) as im:
        ratio = im.width/im.height
        im.draft("RGB", (64, 64))
        rgb = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BOX), dtype=np.float32)
    r, g, b = rgb.transpose(2, 0, 1)
    spread = rgb.max(2) - rgb.min(2)
    green = (g >= b+18) & (g >= r+5) & (g > 55)
    blue = (b >= r+25) & (b >= g+6) & (b > 65)
    red = (r >= g+45) & (r >= b+35) & (r > 85)
    light = (.299*r+.587*g+.114*b).mean()
    return ratio, green.mean(), blue.mean(), red.mean(), light, float((spread > 20).mean())


def measurements(index, ids, probes):
    slots = ",".join("?" for _ in ids)
    with index.db() as db:
        rows = {i:(v, p) for i, v, p in db.execute(
            f"SELECT id,vector,preview FROM samples WHERE id IN ({slots})", ids)}
    if len(rows) != len(ids):
        return None
    values = np.array([pixels(rows[i][1]) for i in ids])
    if probes is None:
        semantic = np.full((len(ids), 3), np.nan)
    else:
        vectors = np.array([np.frombuffer(rows[i][0], "<f2") for i in ids], dtype=np.float32)
        semantic = np.einsum("if,jf->ij", vectors, probes)*1000
    return np.column_stack((semantic, values))


def contrast(values, query):
    """Rank useful splits by cross-group mass, discounting later ranks and abstentions."""
    weights = 1/np.arange(1, len(values)+1, dtype=float)**.75
    weights /= weights.sum()
    options = []
    for axis, col in zip(AXES, values.T):
        if re.search(axis.mentioned, query):
            continue
        vote = np.where(col >= axis.high, 1, np.where(col <= axis.low, -1, 0))
        if axis.key in ("mono", "light"):
            vote = -vote
        yes, no = weights[vote == 1].sum(), weights[vote == -1].sum()
        if not yes or not no or vote[0] == 0 or not np.any(vote[:4] == -vote[0]):
            continue
        score = 4*yes*no*axis.weight
        if score >= .25:
            priority = score * (1.5 if vote[1] == -vote[0] else 1)
            options.append((float(priority), axis, vote.tolist()))
    return sorted(options, key=lambda opt:-opt[0])


def order(votes, side):
    # Move supported candidates ahead without erasing the existing ranking or any photo.
    return sorted(range(len(votes)), key=lambda j:j-2*side*votes[j])


def choose(index, rows, query, probes):
    values = measurements(index, [x["id"] for x in rows], probes)
    return contrast(values, query) if values is not None else []


def eligible(rows, query, weak=False):
    return (not weak and bool(query) and 2 <= len(rows) <= 16
            and all(r["kind"] == "album" for r in rows)
            and rows[0]["similarity"]-rows[1]["similarity"] <= MAX_LEAD+1e-7)


def prompts(lib):
    if lib.ask_probes is None and lib.app.lock.acquire(blocking=False):
        try:
            if lib.ask_probes is None:
                text = lib.text_worker.submit(lambda:lib.encoder().texts(list(PROMPTS))).result()
                lib.ask_probes = text[::2] - text[1::2]
        finally:
            lib.app.lock.release()
    return lib.ask_probes


def cards(options):
    out = []
    for _, axis, vote in options[:2]:
        out.append(dict(key=axis.key, question=axis.title, yes=axis.yes, no=axis.no,
                        yesOrder=order(vote, 1), noOrder=order(vote, -1)))
    return out


def suggest(lib, rows, query, weak=False):
    if not eligible(rows, query, weak):
        return []
    try:
        return cards(choose(lib.index, rows, query, prompts(lib)))
    except Exception as exc:
        # A stale thumbnail or a busy encoder must never block an otherwise valid result.
        print("Photo clarification:", type(exc).__name__, flush=True)
        return []
