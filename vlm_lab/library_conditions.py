"""Bounded second-stage checks for explicit photo constraints only."""
import hashlib
import math
import re

from PIL import ImageOps

from . import library_memory as memory, library_rerank as rr
from .library_photos import WORDS

CUT = -2.
LIMIT = 4
KINDS = ("object", "color", "action", "scene")
UNCERTAIN = re.compile(r"估计|应该|差不多|大概率|大约|或者|也可能|好像|大致|貌似|不太记得|忘记|说不清|未必")
COLOR = r"(?:浅|深)?[红橙黄绿青蓝紫粉黑白灰棕褐金银]色?"
APPAREL = "上衣 衣服 T恤 短袖 外套 马甲 背心 衬衫 衬衣 球衣 卫衣 裙子 裤子 短裤 长裤 帽子 帽 头盔 鞋子 鞋 围巾 项圈 背包 包 伞 毛发 皮毛"
ITEMS = ("滑板 雪板 自行车 单车 摩托车 电动车 滑雪板 冲浪板 公共汽车 公交车 双层巴士 巴士 大巴 大巴车 客车 "
         "校车 汽车 轿车 出租车 货车 卡车 列车 火车 船 飞机 气球 狗 小狗 大狗 猫 小猫 马 小马 牛 羊 鹿 "
         "大象 长颈鹿 动物 人 男子 女人 男人 男孩 女孩 小孩 孩子 运动员 骑手 选手 球 足球 篮球 飞盘 "
         "玩具 棍子 木棍 梯子 长椅 沙发 椅子 床 餐桌 电脑 手机 行李箱 栏杆 垃圾桶 水瓶 相机 旗子 路牌 红绿灯").split()


def words(names):
    return "|".join(map(re.escape, sorted(set(names), key=lambda x: (-len(x), x))))


NOUN = re.compile(words(ITEMS))
COLOR_ITEM = words(ITEMS + APPAREL.split() + list(WORDS))
TINT = re.compile(rf"(?:{COLOR}的?(?:{COLOR_ITEM})|(?:{COLOR_ITEM})(?:是|为|呈){COLOR})")
ACT = re.compile(r"(?:正在|正)?(?:跳过|跃过|跳跃|跳起|腾空|飞跃|翻转|滑行|骑着|骑上|骑行|骑|奔跑|奔向|跑步|追逐|追着|游泳|冲浪|"
                 r"滑雪|滑滑板|玩滑板|打网球|打棒球|投篮|踢球|踢足球|跳舞|走路|奔腾|散步|奔跑|摔倒|跳到|扑向|睡觉|躺在|趴在|蹲在|站在|坐在|开过|行驶|停靠|停在|停着|转弯|过马路|经过|穿过|爬上|拉着|拖着|"
                 r"拿着|举着|打着|背着|戴着|穿着|抱着|牵着|叼着|吃着|吃草|喝水|玩耍|散步|遛狗|打球|拍照|挥手|排队|接吻|做饭|弹琴)")
PLACE = re.compile(r"(?:草地|草坪|雪地|雪山|雪场|海滩|沙滩|海边|海里|水里|水中|河边|湖边|山坡|树林|森林|公园|田野|农场|沙漠|"
                   r"路口|马路|街头|街上|街道|公路|路边|人行道|桥上|桥下|车站|站台|停车场|球场|赛场|广场|室内|室外|户外|"
                   r"客厅|卧室|厨房|浴室|教室|商店|餐厅|夜晚|夜里|傍晚|白天|下雨|下雪|天空|水面|沙地|车里|沙发上|床上)")
CONTEXT = re.compile(r"(?:背景(?:里|中)?|远处|旁边|边上|前面|后面|身后|附近|左边|右边|周围|(?<!草|雪|沙)地上|画面中|还有|同时有)(.+)")


def plan(text):
    """Use only the certain part of the actual search, never a reference class."""
    hints = memory.describe(text)
    q = hints.main
    if (not q or len(q) > 180 or memory.NEGATION.search(q) or memory.HEDGE.search(q)
            or (not hints.optional and memory.HEDGE.search(text))
            or UNCERTAIN.search(q) or re.search(r"没有|不穿|不戴|不是|无论|要么|或是|还是", q)):
        return hints, ()
    parts = [p.strip() for p in memory.SPLIT.split(q) if p.strip()]
    if not parts:
        return hints, ()
    choices = {}
    tint = TINT.search(q)
    if tint:
        choices["color"] = tint[0]
    # Preserve attached action text. Avoid turning a colour into a standalone requirement.
    for i, part in enumerate(parts):
        context = CONTEXT.search(part)
        if context and len(context[1]) >= 2:
            choices.setdefault("object", re.sub(r"^(?:还)?(?:有|是|能看到)", "", context[1]))
        place = PLACE.search(part)
        if place:
            choices.setdefault("scene", place[0])
        act = ACT.search(part)
        if act:
            end = context.start() if context and context.start() > act.start() else len(part)
            action = part[:end]
            if action == q:
                action = part[act.start():end]
                if action == q or len(action) < 2:
                    action = act[0]
            choices.setdefault("action", action)
        elif not context and i > 0 and not place and not TINT.search(part):
            choices.setdefault("object", part)
    actor = NOUN.search(parts[0])
    if actor:
        choices.setdefault("object", actor[0])
    # If two explicit clauses share a category, retain the second as a complete statement.
    out = []
    for k in KINDS:
        value = choices.get(k, "").strip()
        if value and value != q and len(value)<=52 and value not in [v for _,v in out]:
            out.append((k, value))
    if len(out) < 2:
        for part in parts:
            if 2 <= len(part) <= 52 and part != q and part not in [v for _,v in out]:
                out.append(("clause", part))
            if len(out) >= 2:
                break
    return hints, tuple(out) if len(out) >= 2 else ()


def grade(chat, pairs):
    """Up to four independent image/text prompts per forward; no generated explanations."""
    import torch
    proc = chat.proc
    labels = [proc.tokenizer.encode(s, add_special_tokens=False) for s in ("是","否")]
    if any(len(x) != 1 for x in labels):
        raise ValueError("Expected single-token answers")
    labels = [x[0] for x in labels]
    values = []
    for i in range(0, len(pairs), LIMIT):
        texts, photos = [], []
        for image, clause in pairs[i:i+LIMIT]:
            safe = clause.replace("<", "＜").replace(">", "＞")
            text = ("检查照片是否符合下面这一项描述。颜色必须属于指定物体，动作必须是照片中正在发生的。"
                    "不要推测画面外的内容。只回答是或否。\n要核对的内容：" + safe)
            turns = [dict(role="user",content=[dict(type="image"),dict(type="text",text=text)])]
            texts.append(proc.apply_chat_template(turns, tokenize=False, add_generation_prompt=True))
            photos.append(ImageOps.pad(image, (336,336), color=(128,128,128)))
        batch = proc(text=texts, images=photos, padding=True, return_tensors="pt")
        # Last-token scoring requires left padding. Do not mutate the shared tokenizer.
        if not batch.attention_mask[:, -1].all():
            for j, mask in enumerate(batch.attention_mask):
                if not mask[-1]:
                    shift = int((mask == 0).sum())
                    for key in ("input_ids", "attention_mask"):
                        batch[key][j] = torch.roll(batch[key][j], shift)
        if not batch.attention_mask[:, -1].all():
            raise ValueError("Cannot locate answer token")
        with torch.inference_mode():
            out = chat.net(**batch.to("cuda"), use_cache=False, logits_to_keep=1, return_dict=True)
            logits = out.logits[:, -1, labels].float()
            values.extend((logits[:,0]-logits[:,1]).cpu().tolist())
    if len(pairs) != len(values) or not all(math.isfinite(x) for x in values):
        raise ValueError("Bad condition scores")
    return values


def decide(order, whole, checks):
    """Indices into the original global list. Preserve the full list for manual expansion."""
    if (not whole or len(whole) != min(len(order), LIMIT) or sorted(order) != list(range(len(order)))
            or not all(math.isfinite(x) for x in whole)):
        raise ValueError("Invalid whole-query scores")
    passed = [i for i,s in enumerate(whole) if s >= 0]
    if not passed or not checks:
        return order, not passed
    if len(checks) != len(passed) or not 2 <= len(checks[0]) <= LIMIT or any(
            len(row) != len(checks[0]) or not all(math.isfinite(x) for x in row) for row in checks):
        raise ValueError("Invalid condition matrix")
    valid = {i for i, row in zip(passed, checks) if min(row) > CUT}
    if not valid:
        return order, True
    # Stable partition only if one of the otherwise viable candidates conflicts.
    if len(valid) == len(passed):
        return order, False
    return sorted(order, key=lambda i: i not in valid), False


def review(lib, rows, text, ranked, meta):
    """Consume an immediately preceding successful verify() on these exact photos."""
    hints, clauses = plan(text)
    record = dict(used=0, batches=0, cache=False, reason="", checks=[], clauses=clauses)
    if not rows or not clauses or meta.get("weak") or meta.get("reason"):
        return ranked, bool(meta.get("weak")), dict(record, reason="skip")
    app = lib.app
    if not app.lock.acquire(blocking=False):
        return ranked, False, dict(record, reason="busy")
    try:
        ids = tuple(row["id"] for row in rows[:LIMIT])
        key = ("qwen", hashlib.sha256(hints.main.encode()).digest(), ids)
        memo = lib.reranker.memo
        scores = memo.get(key)
        if scores is None:
            return ranked, False, dict(record, reason="missing")
        passed = [i for i,v in enumerate(scores) if v >= 0]
        cache_key = ("conditions-v1", key, tuple(passed), hashlib.sha256(repr(clauses).encode()).digest())
        checks = memo.get(cache_key)
        if checks is None:
            chat, reason = rr.qwen_engine(app)
            if reason:
                return ranked, False, dict(record, reason=reason)
            images = rr.pictures(lib.index, [rows[i] for i in passed])
            pairs = [(image, c) for image in images for _,c in clauses]
            results = grade(chat, pairs)
            step = len(clauses)
            checks = [results[i:i+step] for i in range(0, len(results), step)]
            record.update(used=len(pairs), batches=math.ceil(len(pairs)/LIMIT))
        else:
            memo.move_to_end(cache_key)
            record["cache"] = True
        idx = [rows.index(x) for x in ranked]
        order, weak = decide(idx, scores, checks)
        memo[cache_key] = checks
        if len(memo)>128:
            memo.popitem(last=False)
        return [rows[i] for i in order], weak, dict(record, checks=checks)
    except Exception as exc:
        return ranked, False, dict(record, reason=type(exc).__name__)
    finally:
        app.lock.release()
