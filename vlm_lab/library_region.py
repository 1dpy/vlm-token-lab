"""Optional research scorer. Query-independent boxes; no scene-graph access."""
import re

import numpy as np

from .grounding import iou

COLORS = dict(zip("红蓝黄绿黑白橙粉紫灰棕",
                  "red blue yellow green black white orange pink purple gray brown".split()))
KINDS = {
    "top": ("shirt", "上衣|衣服|上装|衬衣|衬衫|短袖|球衣|外套|夹克|毛衣|卫衣|T恤|背心|大衣"),
    "bottom": ("pants", "长裤|短裤|裤子|牛仔裤|裤"),
    "car": ("car", "轿车|汽车|小汽车|小轿车|出租车"),
    "truck": ("truck", "卡车|货车|皮卡"),
    "bus": ("bus", "巴士|公交车|大巴车|大巴|公共汽车|客车|校车"),
    "train": ("train", "火车|列车|机车"),
    "helmet": ("helmet", "头盔|安全帽"),
    "hat": ("hat", "帽子|帽|棒球帽|鸭舌帽"),
    "bag": ("bag", "皮包|手提包|背包|书包|包|挎包"),
    "umbrella": ("umbrella", "雨伞|伞|遮阳伞"),
}
TERMS = {word: k for k, (_, names) in KINDS.items() for word in names.split("|")}
BIND = re.compile("(["+"".join(COLORS)+"])色?的?("+"|".join(sorted(TERMS, key=len, reverse=True))+")")
UNSURE = re.compile(r"没|不|可能|好像|大概|似乎|记错|忘了|应该|印象|也许|或者|还是|貌似|仿佛|或是|大概率|别找|排除|并非|猜")
DETECT = {"shirt":"top", "jacket":"top", "coat":"top", "pants":"bottom", "shorts":"bottom",
          **{k:k for k in KINDS if k not in ("top", "bottom")}, "backpack":"bag"}
LIMIT = .024


def attribute(text):
    found = BIND.findall(text)
    if len(found) != 1 or UNSURE.search(text):
        return None
    color, name = found[0]
    return TERMS[name], color


def pixels(crop):
    """Centre-weighted colour occupancy. Fractions are not confidence estimates."""
    import cv2
    h, s, v = cv2.split(cv2.cvtColor(np.asarray(crop.resize((40, 40))), cv2.COLOR_RGB2HSV))
    vivid = (v >= 55) & (s >= 66)
    masks = [
        vivid & ((h <= 6) | (h >= 173)),
        vivid & (h >= 92) & (h < 131),
        vivid & (h >= 21) & (h <= 35),
        vivid & (h > 35) & (h < 92),
        (v <= 58) & (s < 150),
        (v >= 175) & (s <= 55),
        vivid & (h > 6) & (h < 21) & (v > 145),
        (s >= 48) & (h >= 155) & (h < 173) & (v > 120),
        vivid & (h >= 131) & (h < 155),
        (s <= 55) & (v > 58) & (v < 175),
        vivid & (h > 6) & (h < 21) & (v <= 145),
    ]
    area = np.stack(masks)
    return .65*area[:, 7:33, 7:33].mean((1, 2)) + .35*area.mean((1, 2))


def prototypes(matcher):
    return {kind: matcher.texts([f"a photo of a {color} {noun}" for color in COLORS.values()])
            for kind, (noun, _) in KINDS.items()}


def evidence(vector, coverage, texts):
    """Compare within a noun, to avoid rewarding just the presence of that noun."""
    sims = texts @ vector
    rival = np.where(np.arange(len(sims)) == sims.argmax(), np.partition(sims, -2)[-2], sims.max())
    semantic = np.clip((sims-rival)/.045, -1., 1.)
    chroma = np.clip((coverage-.35*coverage.max())/.28, -1., 1.)
    return np.round(LIMIT*(.62*semantic+.38*chroma), 6).tolist()


def boxes(detector, image):
    """Class probabilities correspond to spans of tokens between period delimiters."""
    import torch
    caption = ". ".join(DETECT) + "."
    with torch.inference_mode():
        batch = detector.proc(images=image, text=caption, return_tensors="pt").to(detector.device)
        dot = detector.proc.tokenizer.convert_tokens_to_ids(".")
        ends = (batch.input_ids[0] == dot).nonzero().flatten().tolist()
        if len(ends) != len(DETECT):
            raise ValueError("Unexpected detector tokenizer")
        out = detector.net(**batch)
        prob = out.logits[0].sigmoid()
        scores = torch.stack([prob[:, a+1:b].amax(1)
                              for a, b in zip([0]+ends[:-1], ends)], dim=1)
        confidence, labels = scores.max(1)
        center, size = out.pred_boxes[0].chunk(2, dim=1)
        coords = torch.cat((center-.5*size, center+.5*size), 1).clamp(0., 1.)
        keep = confidence >= .25
        items = zip(confidence[keep].tolist(), labels[keep].tolist(), coords[keep].tolist())
    selected = []
    for score, pos, box in sorted(items, reverse=True):
        kind = list(DETECT.values())[pos]
        others = [b for k, b in selected if k == kind]
        if len(others) >= 3 or any(iou(old, box) > .5 for old in others):
            continue
        if min((box[2]-box[0])*image.width, (box[3]-box[1])*image.height) < 8:
            continue
        selected.append((kind, box))
        if len(selected) == 12:
            break
    return selected


def describe(image, vector, matcher, detector, texts):
    regions = boxes(detector, image)
    coverage = pixels(image)
    full = {k: evidence(vector, coverage, matrix) for k, matrix in texts.items()}
    local = {}
    if regions:
        crops = [image.crop(tuple(round(p*size) for p, size in zip(box, image.size*2)))
                 for _, box in regions]
        for (kind, _), crop, embedding in zip(regions, crops, matcher.images(crops)):
            scores = evidence(embedding, pixels(crop), texts[kind])
            if kind in local:
                scores = np.maximum(scores, local[kind]).tolist()
            local[kind] = scores
    return {"whole":full, "local":local, "count":len(regions)}


def delta(item, key, features, method="local"):
    if key is None:
        return 0.
    kind, color = key
    scores = features.get(item["name"], {}).get(method, {}).get(kind)
    return scores[list(COLORS).index(color)] if scores is not None else 0.


def order(pool, original, key, features, method="local"):
    """Never increase exposure or create a result for a previously empty search."""
    if not original or key is None:
        return original
    if len(pool) < len(original) or pool[:len(original)] != original:
        raise ValueError("Inconsistent retrieval pools")
    if method == "global":
        return pool[:len(original)]
    def score(item):
        return item["similarity"] + delta(item, key, features, method)
    return sorted(pool, key=score, reverse=True)[:len(original)]
