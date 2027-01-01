"""Query expansion and result cutoffs for the album UI only."""
import json
from pathlib import Path
import re

import numpy as np


def vocabulary():
    words = json.loads(Path(__file__).with_name("object_names.json").read_bytes())
    # A fallback for the common objects, settings and activities in personal albums.
    for line in """
        客车|大巴车|大巴|巴士|公交车 bus
        小汽车|轿车|汽车 car
        货车|卡车 truck
        面包车 van
        出租车|的士 taxi
        火车|列车 train
        地铁 subway
        飞机 airplane
        船只|轮船 ship
        摩托车 motorcycle
        自行车|单车 bicycle
        电动车 scooter
        三轮车 tricycle
        自行车手|骑车人|骑行 cyclist
        车站 station
        高速公路|马路|公路 road
        街道|街头 street
        红绿灯 traffic light
        路灯 street lights
        商店|店铺|店门 storefront
        超市 supermarket
        厨房 kitchen
        客厅 living room
        卧室|房间 bedroom
        卫生间|浴室 bathroom
        书房 study
        阳台 balcony
        床铺|小床|大床 bed
        桌子|桌面|餐桌 table
        沙发 sofa
        电脑 computer
        笔记本电脑 laptop
        电视 television
        手机 cellphone
        毛绒玩具 stuffed animal
        小狗|狗狗|狗 dog
        小猫|猫咪|猫 cat
        大象 elephant
        大熊猫|熊猫 panda
        海豚 dolphin
        斑马 zebra
        企鹅 penguin
        猴子 monkey
        小鸟|鸟 bird
        小马|匹马 horse
        马匹 horse
        牛群|奶牛 cow
        动物园 zoo
        雪地|积雪 snow
        海边|沙滩 beach
        海水|大海|海面 ocean
        夕阳|晚霞|日落 sunset
        日出 sunrise
        阳光 sunlight
        湖边|湖面 lake
        河边|河流 river
        山谷 valley
        雪山 snowy mountains
        天空 sky
        草坪|草地 grass
        树林|森林 forest
        花园 garden
        公园 park
        生日 birthday
        婚礼 wedding
        毕业 graduation
        合影|合照 group photo
        烟花 fireworks
        冲浪板 surfboard
        冲浪 surfing
        滑雪板 snowboard
        滑雪 skiing
        滑板 skateboard
        篮球 basketball
        足球 soccer
        羽毛球 badminton
        棒球 baseball
        网球 tennis
        跑步 running
        游泳 swimming
        跳舞 dancing
        聚餐 dinner
        冰箱 refrigerator
        烤箱 oven
        盘子|餐盘 plate
        菜板|砧板 cutting board
        胡萝卜 carrot
        黄瓜 cucumber
        蔬菜 vegetables
        西红柿|番茄 tomato
        苹果 apple
        水果 fruit
        香蕉 banana
        橙子|橘子|桔子 oranges
        面包 bread
        蛋糕 cake
        三明治 sandwich
        汉堡 hamburger
        热狗 hot dog
        薯条 french fries
        披萨|比萨 pizza
        咖啡 coffee
        酒杯 wine glasses
        饭盒 lunch box
        雨伞|遮阳伞|把伞 umbrella
        眼镜 glasses
        帽子 hat
        衣服|上衣|衬衣 shirt
        裙子 dress
        条纹 striped
        鞋子 shoes
        小孩|孩子|儿童 child
        婴儿 baby
        男生|男子|男士 man
        女生|女子|女士 woman
        黑白照|黑白照片 black and white photo
    """.strip().splitlines():
        names,value=line.strip().split(" ",1)
        for name in names.split("|"):
            words[name]=value
    for ch,en in zip("红黄蓝绿紫黑白粉橙灰棕", "red yellow blue green purple black white pink orange gray brown".split()):
        words[ch+"色"]=en
    return {k:v for k,v in words.items() if len(k)>1 or k in "狗猫鸟"}


WORDS = vocabulary()
PATTERN = re.compile("|".join(map(re.escape,sorted(WORDS,key=len,reverse=True))))
# (minimum weighted similarity, allowed gap from best, maximum number of photos)
PRESETS = {"strict": (.105, .015, 4), "balanced": (.080, .030, 8), "wide": (.055, .045, 16)}


def expansion(text):
    terms = list(dict.fromkeys(WORDS[s] for s in PATTERN.findall(text)))
    if any(x not in "red yellow blue green purple black white pink orange gray brown".split()
           for x in terms):
        return "a photo of " + " ".join(terms[:10])
    return ""


def encode(matcher, text):
    extra = expansion(text)
    vectors = matcher.texts([text, extra] if extra else [text])
    # Keep most of a long description's weight on the original wording.
    weight = .5 if len(text) <= 7 else .2
    photo = vectors[0] if len(vectors) == 1 else (1-weight)*vectors[0]+weight*vectors[1]
    return vectors[0], photo


def shortlist(results, mode):
    """Apply one album-wide limit after sorting, independent of the number of folders."""
    floor, band, limit = PRESETS[mode]
    kept = []
    count = 0
    best = None
    for score, row in results:
        if row["kind"] == "album":
            if best is None:
                best = score
            if score < max(floor, best-band) or count >= limit:
                continue
            row["similarity"] = round(float(score), 4)
            count += 1
        kept.append(row)
    return kept
