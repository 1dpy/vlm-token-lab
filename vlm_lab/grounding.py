"""Bilingual object prompts and spatial ranking for the optional local detector."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from .get_grounding import MODEL
from .visual_help import absolute_box

NAMES = json.loads(Path(__file__).with_name("object_names.json").read_bytes())
COLORS = dict(zip("红黄蓝绿紫黑白粉橙灰棕", "red yellow blue green purple black white pink orange gray brown".split()))
SIDES = {"左": (0, -1), "右": (0, 1), "上": (1, -1), "下": (1, 1)}
PREFIX = r"(?:请问|麻烦你|帮我|请你|请|能不能|可以|能|给我|一下|把|这张|这个|那个|这只|那只|图中|图片中|图里|图片里|画面中|照片里|图上的|图上|的)*"
FIND = r"(?:定位|找一找|找找|找到|找出|标注出?|标出|圈出|圈一下|框出|框一下|指出)"


@dataclass(frozen=True)
class Target:
    name: str
    phrase: str
    side: str = ""
    color: bool = False
    ordinal: int = 0
    zone: tuple = ()


NUMBERS = "一二三四五六七八九十"
ZONES = ("左上方","中上方","右上方","左侧中间","正中间","右侧中间","左下方","中下方","右下方")
ZONE = re.compile(r"(左上|右上|左下|右下|中上|中下|左侧中间|右侧中间|正中间|正中央|左中|右中)(?:角|方|边|部)?(?:的|那[个只辆位])?")
ORDINAL = re.compile(r"(?:从)?([左右上下])(?:边|侧|面|方)?(?:往[左右上下]|向[左右上下]|到[左右上下])?"
                     r"(?:数起?|算起?)?第([一二三四五六七八九十]|10|[1-9])(?:个|只|辆|台|扇|件|朵|把|位|名|张|棵|匹|瓶|条|架|支|座|双|块|顶|根|头)?(?:的)?")


def target(question):
    """Only strip the outer request. Do not collapse relational phrases to a noun."""
    q = re.sub(r"[呀啊吗呢吧？?！!.。 ]+$", "", question.strip())
    en = re.fullmatch(r"(?:where (?:is|are)|locate|find|show me|point to) (?:the |a |an )?([a-z][a-z -]{0,47})", q, re.I)
    if en:
        phrase = en[1].strip().lower()
        if not re.search(r"\b(left|right|behind|between|above|below|next|under|and|or|of|it|them)\b", phrase):
            return Target(phrase, phrase)
        return None
    q = re.sub("^" + PREFIX, "", q)
    action = re.match(FIND, q)
    if action:
        q = re.sub("^" + PREFIX, "", q[action.end():])
    match = re.fullmatch(r"(.+?)(?:在(?:这张图|画面|照片|图)?(?:里|的|中)?(?:哪[儿里边侧]|什么位置|哪个位置)|的位置)", q)
    if not action and not match:
        return None
    label = match[1] if match else q
    name = label
    side = ""
    ordinal = 0
    zone = ()
    cell = ZONE.match(name)
    ordered = ORDINAL.match(name)
    direction = (re.match(r"最([左右上下])的", name) or
                 re.match(r"(?:最)?([左右上下])(?:边|侧|方|面|端)(?:的|那[个只辆位])?", name))
    if cell:
        part = cell[1]
        zone = (0 if "左" in part else 2 if "右" in part else 1,
                0 if "上" in part else 2 if "下" in part else 1)
        name = name[cell.end():]
    elif ordered:
        side, n = ordered.groups()
        ordinal = int(n) if n.isdecimal() else NUMBERS.index(n)+1
        name = name[ordered.end():]
    elif direction:
        side, name = direction[1], name[direction.end():]
        if direction[0].startswith("最"):
            ordinal = 1
    color = ""
    if name not in NAMES:
        m = re.match(r"([红黄蓝绿紫黑白粉橙灰棕])色?的?", name)
        if m:
            color, name = COLORS[m[1]] + " ", name[m.end():]
    noun = NAMES.get(name)
    if noun is None and re.fullmatch("[a-zA-Z][a-zA-Z -]{0,39}", name):
        noun = name.lower()
    if not noun:
        return None
    return Target(label, color + noun, side, bool(color), ordinal, zone)


def iou(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((r[2]-r[0])*(r[3]-r[1]) for r in (a, b))
    return w*h / (area-w*h) if w*h else 0.


def describe(boxes):
    """Read out the displayed boxes, in order, in original-image coordinates."""
    def where(item):
        x, y, u, v = item["box"]
        cx, cy = (x + u)/2, (y + v)/2
        h = "左" if cx < .45 else "右" if cx > .55 else ""
        t = "上" if cy < .40 else "下" if cy > .60 else ""
        place = (h + t + "方") if t else (h + "侧" if h else "中央")
        return f"{place}（中心距左 {cx:.0%}、距顶 {cy:.0%}）"
    label = boxes[0]["text"]
    if len(boxes) == 1:
        return f"{label}的候选框在原图{where(boxes[0])}。"
    locations = "，".join(f"{i} 号在{where(box)}" for i, box in enumerate(boxes, 1))
    return f"在原图中找到 {len(boxes)} 处可能的“{label}”。{locations}。"


def rank(items, request, roi=None):
    """Suppress overlapping duplicates before applying the requested direction."""
    choices = []
    for score, coords in sorted(items, key=lambda r: -r[0]):
        if not math.isfinite(score) or score < .20 or not all(map(math.isfinite, coords)):
            continue
        box = [min(1., max(0., c)) for c in coords]
        if box[2]-box[0] < .005 or box[3]-box[1] < .005:
            continue
        if any(iou(box, prev) > .45 for _, prev in choices):
            continue
        choices.append((score, box))
    if not choices:
        return []
    if request.side:
        axis, sign = SIDES[request.side]
        def center(pair):
            return (pair[1][axis] + pair[1][axis+2]) / 2
        valid = [pair for pair in choices if sign*(center(pair)-.5) >= -.10
                 and pair[0] >= .35*choices[0][0]]
        if not valid:
            return []
        choices = [max(valid, key=lambda p: (sign*center(p), p[0]))]
    else:
        choices = [pair for pair in choices if pair[0] >= .65*choices[0][0]][:6]
    return [dict(text=request.name, box=absolute_box(box, roi), source="model",
                 detector="grounding-dino-tiny", score=round(score, 5)) for score, box in choices]


class Grounder:
    def __init__(self, device="cuda", model=MODEL):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.proc = AutoProcessor.from_pretrained(model, local_files_only=True, use_fast=False)
        self.net = AutoModelForZeroShotObjectDetection.from_pretrained(
            model, local_files_only=True, use_safetensors=True, disable_custom_kernels=True
        ).eval().to(device)
        self.device = device

    def locate(self, image, request, roi=None):
        return rank(self.detect(image, request), request, roi)

    def detect(self, image, request):
        import torch
        with torch.inference_mode():
            batch = self.proc(images=image, text=request.phrase + ".", return_tensors="pt").to(self.device)
            out = self.net(**batch)
            prob = out.logits[0].sigmoid()
            scores = prob.max(dim=1).values
            # For a color-qualified noun require evidence for the adjective and noun.
            if request.color:
                scores = (prob[:, 1] * prob[:, 2:batch.input_ids.shape[1]-2].amax(1)).sqrt()
            xy, wh = out.pred_boxes[0].chunk(2, dim=1)
            boxes = torch.cat((xy - wh*.5, xy + wh*.5), dim=1)
            return [(s, b) for s, b in zip(scores.tolist(), boxes.tolist()) if s >= .10]
