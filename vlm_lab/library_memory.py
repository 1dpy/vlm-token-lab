"""Optional Chinese recall-by-description path for photos only."""
from dataclasses import dataclass
import re

import numpy as np

from .library import query_text
from .library_photos import encode, expansion

# These patterns remove conversational framing, never negative conditions.
PREFIX = re.compile(
    r"^(?:(?:你还记得|我记不太清了|我记不清了|印象比较深的是|有一张是|有张是|我记得是|隐约记得|能不能帮我|嗯+|呃+|诶|哎|那个|就是|大概是说|怎么说呢|麻烦(?:你)?|请你|能不能|能否|能帮我|"
    r"帮忙|帮我|给我|你能|能帮忙|我想(?:要)?(?:看|找)|找一找|找下|找一下|找找|翻一翻|翻一下|翻翻|搜一搜|搜下|搜一下|"
    r"能找到|还有没有|有没有|看一下|查一下|我(?:就|只|还|好像|依稀|隐约)*记得|我印象中|印象里|印象中|记得|"
    r"我记忆里|我记忆中|我能想起来的(?:就)?是|记得最清楚的是|大致印象是|能确定的是|我确定|"
    r"(?:我的|我)?(?:相册|照片)(?:里头|里面|里)?(?=找|搜|翻|有一张|那张|$)|(?:手机|相册|照片)(?:里头|里面|里)|(?:之前|上次|那次|以前|去年|前几天)(?:出去玩|旅游|旅行)?(?:的时候|时)?(?:拍的|拍过|照的)|"
    r"(?:我|我们)?(?:之前|上次|那次|以前|去年|前几天)?(?:我|我们)?(?:拍过|拍了|拍的)(?:一张|那张)?(?:是)?|"
    r"(?:有|是)?(?:一张|那张|那几张)(?:照片|相片|图片|图)?(?:上面|里面|里|上)?(?:是)?"
    r")[啊呀呢吧\s]*)+")
SUFFIX = re.compile(r"(?>的?那(?:一)?(?:张|个)(?:照片|图|相片)?|的?照片|的?相片|在哪儿|在哪里|还有吗|能找到吗|找得到吗|来着|吧|呀|啊|呢|吗|哈|哦|嘛|嘞)+$")
SPLIT = re.compile(r"[,，。；;！？?!\n]+|(?:但是|不过|然后|另外|还有就是|我还记得|但我确定|我确定的是)")
HEDGE = re.compile(r"好像|似乎|兴许|大概|也许|可能|没准|有点像|应该是|仿佛|不一定|不(?:是很|太|大)?确定|"
                   r"记不(?:清|准|太清|得)|记错|说不准|忘了|搞不清|(?<=色)还是")
HEDGED_TAIL = re.compile(r"^(?:好像|大概|可能|也许|似乎|应该|我)?(?:也|就|真|实在|有点|还)?(?:我)?"
                         r"(?:不(?:是很|太|大)?确定|记不(?:清|准|太清|得)|忘了|搞不清|记错|说不准).{0,5}$")
CERTAIN = re.compile(r"^(?:肯定|确定|一定|反正|只知道|我只知道|就记得)(?:是|有)?")
NONVISUAL = re.compile(r"^(?>(?:上次|那次|之前|去年|上个月|前几天|我们|我|一起|出去玩|旅游|旅行|拍照|拍|照|的时候|时候|时|的|了|有|还|在|去|过|张|照片|相册|里|那天|那会儿|之前|有点|一个|样子|这样|其他的|别的|具体|什么|我只|细节|时间|颜色|记不清|记不得|忘了|模糊|太|不太|清楚|是|我想找|找|应该|大概|可能|不确定|好像|特别|已经)*)$")
WORDS = {"狗子":"狗","狗狗":"狗","汪星人":"狗","小狗狗":"小狗","猫猫":"猫","喵星人":"猫",
         "小朋友":"小孩","小娃娃":"小孩","娃儿":"小孩","小哥":"男人","小姐姐":"女人",
         "骑单车":"骑自行车","脚踏车":"自行车","机车":"摩托车","摩托儿":"摩托车",
         "大巴士":"公交车","公车":"公交车","旁边儿":"旁边","跟前儿":"旁边",
         "水边儿":"水边","海边儿":"海边","一堆人":"一群人","一帮人":"一群人",
         "俩人":"两个人","俩小孩":"两个小孩","仨人":"三个人","一块儿":"一起",
         "大伙儿":"一群人","正搁那儿":"正在","搁那儿":"在","在那儿":"在","边儿上":"旁边"}
ALIAS = re.compile("|".join(map(re.escape,sorted(WORDS,key=len,reverse=True))))
NEGATION = re.compile(r"不是|没有|并非|别找|不含|不要|没穿|没戴|不带|不在|不能|排除|除外")


@dataclass(frozen=True)
class Hints:
    main:str
    optional:str=""

    @property
    def full(self):
        return self.main+("，"+self.optional if self.optional else "")


def trim(text):
    return SUFFIX.sub("",PREFIX.sub("",text.strip())).strip(" ，。:：")


def parse(text):
    raw=query_text(text)
    # Preserve explicit negation and the user's complete fall-back when unsure.
    if NEGATION.search(raw):
        return Hints(raw)
    # A later correction can explicitly disclaim a colour that was stated earlier.
    colours=re.compile(r"(?:浅|深)?[红橙黄绿青蓝紫黑白灰粉棕]色(?:的)?")
    unsure_colour=re.compile(r"颜色.{0,6}(?:记不|不确定|不太确定|记错|忘了)|(?:记不清|记错|不确定).{0,5}颜色")
    uncertain=bool(unsure_colour.search(raw))
    strong,soft=[],[]
    last=None
    for clause in SPLIT.split(raw):
        part=trim(clause)
        if not part:
            continue
        if uncertain and unsure_colour.fullmatch(part):
            continue
        if HEDGED_TAIL.fullmatch(part) and last=="strong" and len(strong)>1:
            soft.append(strong.pop())
            last="soft"
            continue
        if NONVISUAL.fullmatch(part) or HEDGED_TAIL.fullmatch(part):
            continue
        is_soft=bool(HEDGE.search(part))
        if uncertain and not is_soft and colours.search(part):
            soft.extend(colours.findall(part))
            part=colours.sub("",part)
        part=CERTAIN.sub("",part)
        if is_soft:
            part=re.sub(r"(?:这点|这个|我)?(?:不太确定|不确定|记不清了?|可能记错了?)$","",part)
            part=re.sub(r"^(?:好像|可能|也许|似乎|大概|应该|兴许|没准)(?:是)?","",part)
            part=re.sub(r"好像是|可能是|似乎是|也许是|大概是","是",part)
        part=ALIAS.sub(lambda m:WORDS[m[0]],part.strip())
        if not part:
            continue
        dest=soft if is_soft else strong
        if part not in dest:
            dest.append(part)
        last="soft" if is_soft else "strong"
    if len("".join(strong))<3:
        return Hints("，".join(strong+soft) or raw)
    return Hints("，".join(strong),"，".join(x for x in soft if x not in strong))


def describe(text,detail=""):
    hints=parse(text)
    clue=detail.strip(" ，。")
    if not clue:
        return hints
    return Hints(hints.main+"，"+clue,hints.optional)


def vectors(matcher,hints):
    if not hints.optional:
        return encode(matcher,hints.main)
    extra=expansion(hints.main)
    batch=[hints.main,hints.full]+([extra] if extra else [])
    vec=matcher.texts(batch)
    core=vec[0] if not extra else .80*vec[0]+.20*vec[2]
    return vec[0],np.asarray(.85*core+.15*vec[1],dtype=np.float32)
