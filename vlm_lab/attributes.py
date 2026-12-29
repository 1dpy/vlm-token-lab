"""Parse appearance and activity constraints without dropping unknown modifiers."""
from dataclasses import dataclass
import re

from .attribute_words import ACT, WEAR, HELD, HUMAN
from .grounding import COLORS, NAMES, PREFIX, FIND, ZONE, Target, target

PEOPLE={v:k for k,v in HUMAN.items()}
PEOPLE.update({"男子":"man","男士":"man","女士":"woman","女子":"woman","男生":"boy","女生":"girl",
               "小朋友":"child","小孩":"child","球员":"player","运动员":"athlete","行人":"pedestrian"})
CLOTHES={v:k for k,v in WEAR.items()}
CLOTHES.update({"上衣":"top","衣服":"top","衣":"top","T恤衫":"t-shirt","短袖":"t-shirt","长袖":"long sleeved shirt",
                "裙子":"skirt","背心":"tank top","卫衣":"hoodie","西服":"suit","羽绒服":"down coat",
                "长裤":"pants","眼镜":"glasses","墨镜":"sunglasses","鞋":"shoes","围巾":"scarf","背包":"backpack"})
ACTIONS={v:k for k,v in ACT.items()}
ACTIONS.update({"站立":"standing","站":"standing","坐":"sitting","奔跑":"running","跑着":"running",
                "坐下":"sitting","坐在椅子上":"sitting on a chair","站起来":"standing up","站立着":"standing",
                "在走":"walking","迈步":"walking","行走着":"walking","走":"walking","散步":"walking",
                "笑着":"smiling","在笑":"smiling","笑":"smiling","蹲下":"squatting","半蹲":"squatting",
                "跳着":"jumping","举着手":"raising a hand","挥着手":"waving","抬手":"raising a hand",
                "推车":"pushing a cart","滑滑板":"skateboarding","踢球":"kicking a ball","打球":"playing ball",
                "吃饭":"eating","喝东西":"drinking","拍照片":"taking a photo","玩手机":"using a phone",
                "跑":"running","走着":"walking","行走":"walking","跳起来":"jumping","骑车":"riding a bike",
                "打电话":"talking on a phone","打网球":"playing tennis","举手":"raising a hand","拍照":"taking a photo",
                "看手机":"looking at a phone","挥手":"waving","蹲着":"squatting","打篮球":"playing basketball"})
PROPS={v:k for k,v in HELD.items()}
PROPS.update({"伞":"umbrella","网球拍":"tennis racket","篮球":"basketball","足球":"soccer ball","滑雪杖":"ski pole",
              "袋子":"bag","水瓶":"water bottle","水杯":"cup","照相机":"camera","雨伞":"umbrella",
              "行李":"luggage","羽毛球拍":"badminton racket","棍子":"stick","摩托":"motorcycle","单反":"camera"})
COL=r"[红黄蓝绿紫黑白粉橙灰棕]"
def alternatives(words):
    return "|".join(map(re.escape,sorted(words,key=len,reverse=True)))

GARMENT=re.compile(r"(穿着?|戴着?|系着?|身穿|头戴|背着?)?(?:一[件顶条副双])?(?:深|浅)?("+COL+r")?色?(?:的)?("+alternatives(CLOTHES)+")",re.I)
VERBS={"拿":"holding","手拿":"holding","手持":"holding","手上拿":"holding","手里拿":"holding","举":"holding up","握":"holding",
       "撑":"holding","抱":"holding","提":"carrying","扛":"carrying","骑":"riding","带":"carrying","推":"pushing"}
INTERACT=re.compile("("+alternatives(VERBS)+r")(?:着|了)?(?:一[个把只辆匹部支])?("+COL+r")?色?的?("+alternatives(PROPS)+")")
MOVING=re.compile("("+alternatives(ACTIONS)+")")
ZONE_TERMS=re.compile(r"(?:最)?[左右上下](?:边|侧|面|方|端)的?")
OBJ_COLOR=re.compile(r"(?:浅|深)?("+COL+r")色?的?")
QUESTION=re.compile(r"(.+?)(?:在(?:这张图|画面|照片|图)?(?:里|的|中)?(?:哪[儿里边侧]|什么位置|哪个位置)|的位置|是哪一?[个位]|在哪里面)$")


@dataclass(frozen=True)
class Description:
    label: str
    noun: Target
    phrase: str
    hue: str = ""
    clothing: str = ""
    activity: str = ""
    zone: tuple = ()
    side: str = ""


def description(question):
    q=re.sub(r"[呀啊吗呢吧？?！!.。 ]+$","",question.strip())
    q=re.sub("^"+PREFIX,"",q)
    action=re.match(FIND,q)
    if action:
        q=re.sub("^"+PREFIX,"",q[action.end():])
    match=QUESTION.fullmatch(q)
    if not action and not match:
        return None
    label=match[1] if match else q
    body=label
    zone=()
    side=""
    spatial=ZONE.match(body) or ZONE_TERMS.match(body)
    if spatial:
        spec=target(spatial[0]+"人在哪里？")
        if not spec:
            return None
        zone,side=spec.zone,spec.side
        body=body[spatial.end():]
    body=re.sub(r"^(?:那|这)(?:个|位|名|只|辆)","",body)
    # A lexical noun such as a traffic light must not be split into a color and noun.
    if body in NAMES:
        return None
    tint=OBJ_COLOR.match(body)
    if tint and body[tint.end():] in NAMES:
        name=body[tint.end():]
        color=COLORS[tint[1]]
        noun=Target(name,NAMES[name])
        return Description(label,noun,color+" "+noun.phrase,color,zone=zone,side=side)
    name=next((n for n in sorted(PEOPLE,key=len,reverse=True) if body.endswith(n)),None)
    if not name:
        return None
    prefix=body[:-len(name)]
    prefix=re.sub(r"(?:的)?(?:那|这)?(?:一?[个位名])?$","",prefix)
    if re.fullmatch(r"(?:身穿|穿着?)"+COL+"色?",prefix):
        prefix+="上衣"
    noun=Target(name,PEOPLE[name])
    activity=garment=color=""
    while prefix:
        prefix=re.sub(r"^(?:正在|正|在|还|的|并且|并|而且|同时|、|，|,|\s)+","",prefix)
        if not prefix:
            break
        wear=GARMENT.match(prefix)
        prop=INTERACT.match(prefix)
        motion=MOVING.match(prefix)
        if wear and not garment and (wear[1] or wear[2]):
            garment=next(val for key,val in CLOTHES.items() if key.lower()==wear[3].lower())
            color=COLORS.get(wear[2],"")
            prefix=prefix[wear.end():]
        elif prop and not activity:
            tint=COLORS.get(prop[2],"")
            what=(tint+" "+PROPS[prop[3]]).strip()
            article="an" if what[0] in "aeiou" else "a"
            activity=" ".join((VERBS[prop[1]],article,what))
            prefix=prefix[prop.end():]
        elif motion and not activity:
            activity=ACTIONS[motion[1]]
            prefix=prefix[motion.end():]
        else:
            return None
    if not (activity or garment):
        return None
    words=[noun.phrase]
    if garment:
        words.extend(["wearing",color,garment])
    if activity:
        words.append(activity)
    return Description(label,noun," ".join(w for w in words if w),color,garment,activity,zone,side)


def follow_up(question,subject):
    if not subject or not re.search("呢[？?]?$",question):
        return None
    tail=re.sub(r"^(?:那么|那)","",question).rstrip("呢？?")
    tail=re.sub(r"(?:的)?那[个只位名辆]$","",tail).rstrip("的")
    if not tail:
        return None
    if subject in PEOPLE and re.fullmatch(COL+"色?",tail):
        tail="穿"+tail+"上衣"
    new=tail+"的"+subject+"在哪里？"
    return new if description(new) else None
