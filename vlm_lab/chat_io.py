"""Stateless turn protocol. UTF-8 metadata followed by the original media bytes."""
import json
from .studio_io import LIMITS, InvalidMedia

MAX_METADATA = 96 * 1024
HISTORY = 6
LENGTHS = (96, 256, 512)


def check_text(value, max_chars):
    if not isinstance(value, str):
        raise InvalidMedia("请输入文字。")
    text = value.strip().replace("\r\n", "\n")
    if not 1 <= len(text) <= max_chars:
        raise InvalidMedia(f"请输入 1 至 {max_chars} 字。")
    if "<|" in text or any((ord(c)<32 and c not in "\n\t") or
                            0xD800<=ord(c)<=0xDFFF for c in text):
        raise InvalidMedia("请去掉模型保留符号或控制字符。")
    return text


def unpack(data, size, kind):
    if kind not in LIMITS or not 0 < size <= MAX_METADATA or not 0 < len(data)-size <= LIMITS[kind]:
        raise InvalidMedia("素材或对话长度超出限制。")
    try:
        turn = json.loads(data[:size].decode("utf8"))
    except (UnicodeError, ValueError, RecursionError) as e:
        raise InvalidMedia("对话内容无法读取，请刷新页面。") from e
    if not isinstance(turn,dict) or set(turn)!={"question","history","limit","compare"}:
        raise InvalidMedia("对话请求格式错误。")
    if type(turn["compare"]) is not bool or type(turn["limit"]) is not int or turn["limit"] not in LENGTHS:
        raise InvalidMedia("请选择有效的回答长度和对比模式。")
    past = turn["history"]
    if not isinstance(past,list) or len(past)>HISTORY:
        raise InvalidMedia("仅支持最近六轮上下文。")
    history = []
    for pair in past:
        if not isinstance(pair,list) or len(pair)!=2:
            raise InvalidMedia("无法识别历史对话。")
        history.append((check_text(pair[0],800),check_text(pair[1],8192)))
    return data[size:], dict(question=check_text(turn["question"],800), history=history,
                             limit=turn["limit"], compare=turn["compare"])


def messages(kind, question, history, times):
    system = ("你是视觉问答助手。根据当前素材和对话回答用户的问题，默认使用简体中文。"
              "先直接回答，再按需要解释。区分画面中可见的事实与推测。"
              "结合上文判断用户在指哪个物体或部件。描述位置时以观看者看到的整幅画面为准。"
              "只在用户要求时复述问题。看不清的文字、数字和细节请明确说明，不要猜测。")
    if kind=="video":
        system += ("你看到按时间顺序抽取的八帧，没有音频。采样时间（秒）为"
                   + "、".join(f"{s:.2f}" for s in times)+"。")
    result = [dict(role="system",content=system)]
    for q,a in [*history,(question,None)]:
        content = [{"type":kind},{"type":"text","text":q}] if len(result)==1 else q
        result.append(dict(role="user",content=content))
        if a is not None:
            result.append(dict(role="assistant",content=a))
    return result
