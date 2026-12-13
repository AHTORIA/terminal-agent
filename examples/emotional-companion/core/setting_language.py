"""Bounded interpreter for explicit Chinese conversation settings.

Only a user instruction can create an operation. The LLM does not supply a
scope, a deadline, a speaker or a value. Unrecognised utterances remain chat.
The interpreter does not access SQLite or know any evaluation schema.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import re
from typing import Literal


@dataclass(frozen=True)
class Change:
    slot: str
    value: str
    scope: Literal["turn", "base", "timed", "undo", "clear", "clarify"]
    phrase: str
    until: datetime | None = None
    correction: bool = False
    target: str = ""  # An undo can refer specifically to a timed or default setting.


SLOTS = {"name": "称呼", "support": "倾听或建议", "length": "回复长短", "care": "主动问候"}
_FACET = {
    "name": r"称呼|昵称|叫法|怎么叫我|称谓",
    "support": r"倾听|建议|倾诉|聆听|听我|开导|支持方式|陪伴方式|安慰|聊心事|出主意|听众|说心事|聊天方式|解决办法|给方案|给方法|支持偏好",
    "length": r"长短|长度|字数|篇幅|详略|简短|详细|简洁|话多|话少|详尽|简练",
    "care": r"主动|关心|关怀|跟进|追问|问候|近况|问安|寒暄",
}
_QUOTE = re.compile(r'“[^”\n]*”|「[^」\n]*」|‘[^’\n]*’|『[^』\n]*』|"[^"\n]*"|《[^》\n]*》')
_FOREIGN = re.compile(
    r"转述|复述|打比方|举例|例如|示例|比如|例句|台词|扮演|假装|假如|假设|如果|若是|要是|设想|"
    r"他(?:又|曾经)?说|她(?:又|曾经)?说|别人|[对跟向](?:他|她|别人|同桌|助手|助理|.{0,6}自己的助手)(?:说|讲|提)|要求我|告诉我说|对我说|(?:朋友|同事|同学|老师|妈妈|爸爸|家人|室友|网友|同伴|对方|小说).{0,16}"
    r"(?:说|喜欢|希望|想|让|要求|称|叫|请|问|写)|[“‘「『\"《]|我(?:之前|曾经|刚才|昨天)?(?:说过|写过|提过)|"
    r"这句话|在说|模仿|演示|我读到|引用|转发|信里|文中|故事里|原话|照读|仿写|翻译|口号|假定")
_CONDITIONAL = re.compile(
    r"难过|压力大|失落|受挫|紧张|每当|的时候|当我|之后|以后再说|心情|遇到|(?:睡觉|毕业|回家|考试|下班|加班)后|"
    r"害怕|伤心|烦躁|低落|焦虑|崩溃|(?<!小)时请|(?<!小)时你|不开心|的时候|才可以|除非")
_LOCAL = re.compile(r"只这回|(?:本|这|该)(?:一)?(?:轮|次|回(?!复)|条|句|个回合)|当前回[复答]|仅此一次|眼下|此刻|就一次")
_GLOBAL = re.compile(r"以后|今后|往后|从今|长期|永久|默认|一直|日常|平时|平常|每次|一律|通常|总是|常态|今起|"
                     r"日后|长久|从此|将来都|每回|今往后|从现在起|从今日起|记住|记下|记牢|记着|记好|保存|存下来|存成|存为|固定|常规|往常|今后的")
_CORRECT = re.compile(r"纠正|更正|勘误|口误|笔误|说反|讲反|写反|弄反|记反|改口|修正|刚.{0,4}错|记错|说错|写错|弄错|讲错|改正|纠错|不是.{1,24}而是")
_UNDO = re.compile(r"撤[回销消]|作罢|收回|取消|作废|复原|撤掉|撤下|撤去|退回到|恢复(?:到|成)?(?:我)?(?:原|之前|先前|以前|上次)|还原|回到原|回退|撤掉|撤了|撤去|撤下")
_CLEAR = re.compile(r"清空|清除|清掉|清理掉|重置|一并删除|删[除掉去]|抹掉|移除|全部作废|都作废|全部取消|全部撤|全撤|统统删|全删|全都取消|全部清")
_SETTING = re.compile(r"偏好|设置|安排|约定|规则|要求|指令|调整|变更|更改|改动|修改|选择|许可|授权|限制|默认|例外|那条|这一条|这条|刚才|刚刚|上次|上一|刚存|刚定|那项|这项|变动|规矩|习惯|选择|做法|我定的|设定|指示")
_REFER = re.compile(r"(?:上一|上条|上回|上次|刚刚|刚才|前一|上面|上句|这条|这样|照此|这种|刚提|刚说|方才|前面|刚试|刚用|刚定|刚那|刚提出)")
_NEGATE_COMMAND = re.compile(r"不(?:要|用|必|许|能|想|再|希望|可|允许|愿意|同意|准|接受|许可)|[勿别]|拒绝|禁止|千万不|莫")
_DIGITS = "零一二三四五六七八九"
_NUMBER = r"(?:[0-9]{1,3}|[零一二两三四五六七八九十]{1,3})"
_DURATION = re.compile(rf"({_NUMBER})\s*(?:个)?(小时|钟头|分钟|天)(半)?")
_CLOCK = re.compile(rf"(?<![详简短长多少细])(?<!详细)(?<!具体)(?<!简短)({_NUMBER})(?:[:：]([0-9]{{1,2}})|[点时](半|{_NUMBER}分?)?)")
_CALENDAR = re.compile(r"今天|今日|今儿|一整天|今明|今晚|今天内|这一天|这两天|这两日|当天|到明天|到后天|明天|今日内|今夜")
_HOLD = re.compile(r"保持不变|仍然有效|继续生效|仍有效|照旧|保留|不变|不动|别改|不用改|不改变|维持原")
_NAME = re.compile(r"(?:叫我|称呼我(?:为)?|喊我|称我(?:为)?|管我叫|叫我做|唤我|叫我作|管我喊|(?:把我的?|我的?)?(?:称呼|昵称)(?:改[成为]|设[成为]|用|是|换[成为])|"
                   r"用(?P<alias>[\w·-]{1,16})(?:来)?称呼我)")
_SUFFIX = re.compile(r"(?:就(?:可以|好|行)了?|就这么叫|好不好|好吗|可以吗|吧|呀|啦|哦|哈|啊|噢|呢|就对了|就够了|谢[谢啦])+$")
_IMPERATIVE = re.compile(r"(?:允许|同意|欢迎|愿意|我(?:本人|自己|这边|个人)?(?:想|希望|要|更想|只想|需要|决定|允许|要求|愿意|同意|选择|偏好|的要求是|的意思是)?|"
                         r"请|麻烦|拜托|你|您|就|请你|能|可以|可|只|都|还|也|先|得|要|务必|帮我|不妨|希望|让|记得|"
                         r"叫|设为|想让|想要|把|给|按|关于|再|继续|暂时|这段时间|改成|改为|换成|改|用|定为|"
                         r"其实|还是|但|但是|可我|不过|而|至于|相反|接下来|开始|从现在|只要|统一|并|为|更|希望你|"
                         r"会|喜欢|更喜欢|的|是|都要|打算|仅|仅限|限|在|到|为止|有效|内|从|起|直到|只限|仅在|"
                         r"本人|固定|真的|可以了|请将|回复时|说话时|每回|设置|方式|要求|同时|:"
                         r"|现在|，|,|：|\s)")
_ADVICE = re.compile(r"(?:给|提供|提|出|说|分享|告诉|想听|需要|想要|来|要|希望有|帮我想|想听听|想让你给|希望得到|帮我出|帮我出出|给我想|给我出)"
                     r"(?:给|我|你|点|一[两些个条下点份]|几[个条点]|些|一点儿|具体|实际|实用|详细|可行|有用|的|直接|解决|明确|个|点儿|种|小|出|想|想个|找|明确|建设性|可执行|可操作|有建设性){0,9}"
                     r"(?:建议|意见|办法|主意|方案|对策|做法|步骤|招|思路|方法|点子|出主意)|出谋划策|支(?:个)?招|出(?:出|个|点)?主意|(?:帮我|替我)(?:想|想想)(?:该|可以)?怎么办")
_LISTEN = re.compile(r"(?:听(?:听)?我(?:倾诉|倾吐|唠叨|吐槽|倾听|说话|把话说完|说|讲|聊|诉苦|絮叨)|倾听|聆听|听就好|听着(?:就|便|吧)|静静听|安静听(?:我(?:讲|说|聊))?|作个?听众|做个?听众|听我把话说完|听我倾诉|听我说完|让我(?:说|倾诉|说完))")
_NEG_ADVICE = re.compile(r"(?:别|不用|不要|不必|不要再|不需要|无需|不想|不希望|不允许|禁止|请勿|不)(?:你|再|给|我|提供|提|出|说|听|任何|需要|要|具体|小|什么|的|想|有|点|些|分析|帮我|找|想出|出){0,10}"
                         r"(?:建议|方案|办法|主意|解决方法|对策|意见|支招|出招|开导|分析|提供方法)")
_SHORT = re.compile(r"简(?:短|洁|练|要|明|单)(?:一些|点|一点|些|点儿|就行|地说)?|短[点些一]|精简|简略|言简意赅|少说(?:几句|点)|(?:答|说|写|回|讲)(?:一两|两|一|三|几)句(?:话)?|简明扼要|简洁明了|长话短说|说短|说得短")
_LONG = re.compile(r"详细|具体地说|细致|详尽|仔细(?:讲|说)|长(?:一点|点|些)|多写|展开|细说|说细|细讲|丰富一|讲细|多(?:讲|说|写|答)(?:几句|一点|点|些)|详说|说得细")
_RESPONSE = re.compile(r"回[复答]|回应|说(?:话|得)?|写(?:得)?|答复|讲(?:得)?|篇幅|文字|表达|字数|内容|回信|文风")
_CHECK = re.compile(r"(?:主动|自行|自己)(?:来|地|再|跟我|和我|向我|对我|找我|关心一下|去|偶尔|多|提起|过来|顺便|发消息)?"
                    r"(?:问候|问|询问|过问|追问|关心|关怀|打听|跟进|联系|关照|看看|关切|问安|问起|问询|打个招呼|打招呼|提起)|"
                    r"(?:问候我|关心一下我|问问我|追问我)(?=.{0,6}(?:近况|过得|过的|最近|怎么样|好不好|好不好|还好))")
_CARE_OBJ = re.compile(r"(?:的|我|问|下|追问|一下|一声|一问|几句|最近|这段时间|这阵子|近来|这几天|近况|情况|生活|怎么样|如何|"
                       r"过得|过的|好不好|还好|还好吗|还好么|好么|可好|过得好|状态|好|不好|一切|有空|还|如何了|过|得|安好|"
                       r"聊聊|没|有没有|变化|是否|还行|怎样|现在|咋样|如何|主动|新鲜事|日子|关心|你|一点|了|最近过得|吗|吧|呀|啊|哦|来|跟进|我一下|过得还好|一次|几次|一回|就行|一会儿|也|可以|就好|没事|无妨|都行|好吗|招呼|最近的|过得怎样|最近如何|是否安好|如何了)")


def _int(s: str) -> int:
    s = s.replace("两", "二")
    if s.isascii() and s.isdecimal():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        if a not in _DIGITS or b not in _DIGITS or len(a) > 1 or len(b) > 1:
            return -1
        return 10 * (_DIGITS.index(a) if a else 1) + (_DIGITS.index(b) if b else 0)
    return _DIGITS.index(s) if len(s) == 1 and s in _DIGITS else -1


def boundary(s: str, now: datetime) -> tuple[str, datetime | None]:
    """Half-open [now, until). Never upgrade an unparsed/ambiguous time to forever."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("请传入带时区的本地时间")
    # A demonstrative in a storage request can denote the instruction
    # itself. Only a response-specific restriction narrows that to one turn.
    s = re.sub(r"(?:这|那)一?(?:条|项|句)(?=(?:要求|规则|安排|设置|约定|请|帮我|只到|保存|长期|以后|往后|记))","",s)
    if re.search(r"(?:只|仅|光)(?:限|是|管|用|针对)?(?:你|接下来|现在|这|本|的|一){0,7}(?:条|轮|句|次|回合)(?:回[复答]|答复)?",s):
        return "turn", None
    if (_LOCAL.search(s.replace("眼下","") if _DURATION.search(s) else s)
            or re.search(r"今天(?:我)?(?:只想|想让|需要|感觉)", s)):
        return "turn", None
    # "今天先听我说" expresses what to do first in this exchange.
    # Extending emotional support to later turns requires a duration or
    # repeated-use cue. The explicit "今天都..." remains all-day.
    if (re.search(r"今(?:天|日)(?:我|请|你|想|就|能不能){0,4}先(?:听|给|陪|帮|让|安静|倾听|别给)",s)
            and not re.search("都|一整|全天|限|一直|有效|到|剩下|每次|记住|明天|小时|钟头",s)):
        return "turn", None
    if re.search(r"今明(?:两|二)?天?|这两[天日]", s):
        return "timed", now.replace(hour=0, minute=0, second=0,microsecond=0) + timedelta(days=2)
    if re.search(r"这周|本周|下周|本月|下月|这一周|这个月|这阵子|近几天|最近一段|直到我", s):
        return "clarify", None
    if half := re.search(rf"({_NUMBER})个?半(?:小时|钟头)", s):
        count = _int(half[1])
        if not (0 < count < 744) or re.search("小时后|钟头后", s):
            return "clarify", None
        return "timed", now + timedelta(hours=count, minutes=30)
    if m := _DURATION.search(s):
        n = _int(m[1])
        unit = {"小时": 3600, "钟头": 3600, "分钟": 60, "天": 86400}[m[2]]
        if n < 1 or n * unit > 31 * 86400 or re.match(r"(?:以?后|之后|前)", s[m.end():]):
            return "clarify", None
        return "timed", now + timedelta(seconds=n * unit + (unit // 2 if m[3] else 0))
    if "半小时" in s or "半个小时" in s:
        return "timed", now + timedelta(minutes=30)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if (re.search(r"(?:到|至|截至|直到).{0,8}(?:午夜|零点|0[点时]|24[点时]|24[:：]00)(?:整|为止|以前|之前|前|结束|止|$|[，,])",s)
            and not re.search("昨日|昨天|后天",s)):
        return "timed", midnight + timedelta(days=1)
    if (m := _CLOCK.search(s)) and not (m[0] == "一点" and not re.search(r"到|至|点前|点钟|点为止", s)):
        hour = _int(m[1])
        minute = _int(m[2]) if m[2] else (30 if m[3] == "半" else _int(m[3].rstrip("分")) if m[3] else 0)
        if 0 < hour < 12 and re.search("下午|晚上|晚间|今晚|傍晚", s[:m.start()]):
            hour += 12
        if not (0 <= hour < 24 and 0 <= minute < 60) or not re.search(r"到|至|今天|今日|今晚|截至|之前|为止", s):
            return "clarify", None
        end = midnight + timedelta(hours=hour, minutes=minute, days=int("明天" in s))
        return ("timed", end) if end > now else ("clarify", None)
    if "今明" in s or re.search(r"今(?:天|日).{0,6}明(?:天|日)|这两[天日]", s):
        return "timed", midnight + timedelta(days=2)
    if re.search(r"(?:明天|后天|下周|明年|下个月|早上|下午|过几天|这阵子|最近几天|一会儿|等会儿)", s):
        return "clarify", None
    if _CALENDAR.search(s) and not re.search(r"(?:从|自)(?:今天|今日)(?:开始|起)", s):
        return "timed", midnight + timedelta(days=1)
    if _GLOBAL.search(s) or re.search(r"(?:从|自)(?:今天|今日)(?:开始|起)", s):
        return "base", None
    return "turn", None


def _covered(text: str, tokens: re.Pattern) -> bool:
    # Dynamic segmentation. Overlapping polite particles need no exponential regex backtracking.
    possible = {0}
    for i in range(len(text)):
        if i in possible:
            for end in range(i + 1, min(i + 9, len(text)) + 1):
                if tokens.fullmatch(text, i, end):
                    possible.add(end)
    return len(text) in possible


_ORDINAL = re.compile(r"^(?:(?:第?[一二三四五六七八九十1-9](?:个|项|点|条)?(?:是|为|、|[：:])|(?:另外|还有|以及|同时|另一个|其次)[：:]?))")
_FRAME = re.compile(
    r"(?:咱(?:们|俩)?|我们|我俩|咱们俩|我本人|我自己|我跟你|我对你|我有|给咱俩|给我|为我|"
    r"个|定个|订个|做个|说个|说说|来个|有个|有|一项|两项|两条|一条|几条|新的|新|一份|一件|"
    r"约定|规矩|习惯|设置|规则|安排|要求|偏好|指令|原则|长期|长久|日常|默认|以往|更改|"
    r"请你|请|麻烦|想请|帮我|你|希望|我|对你|只想|对我|本人|是|为|要|把|都|就|也|的|"
    r"这样|这么|这一项|这一条|这件事|以下|下面|几件事|这几条|照办|照做|按|算|吧|了|啊|哦|呢|"
    r"试一下|试试|开个例外|破个例|试一试|永远|不要忘|给我|记牢|记好|记着|记住|存下来|存好|"
    r"保存|留作|作为|设为|固定|固定为|记下|记下来|设成|存成|存为|之后|每回|一直|以后|从今|"
    r"往后|将来|今后|从此|日后|常规|平时|平常|照这个|照此|生效|有效|用|保留|保持|沿用|"
    r"生效到|一直到|持续到|到期|结束|为止|之前|截止|截止到|整|从现在起|从现在|从这会儿|"
    r"算起|先|那就|接着|接下来|现在|起|到|至|为止|只到|只限|期限|内|里|和|跟|与|夜里|"
    r"晚上|下午|上午|午夜|只|光|仅|这条|这个|回答|答复|回复|谢了|谢谢|[：:\s])")


def _prefix(s: str) -> bool:
    s = re.sub(rf"{_NUMBER}个?半(?:小时|钟头)", "", s)
    s = _ORDINAL.sub("",s).replace("这两天","今明").replace("这一小时","一小时")
    s = re.sub(r"(?:我(?:本人|自己|对你|个人)?的(?:要求|意愿|想法|偏好|设置)(?:是|为)?|(?:回复|答复|回答)(?:我)?(?:时|的?时候)|"
               r"(?:我)?(?:刚才|上次|上回|刚刚|方才)?(?:是我|我)?(?:说错了|口误|写错了)|"
               r"(?:这|本)一?条(?:答复|回复|回答)(?:里|中|试一下|试试)?|(?:接着|接下来|接下去)的|应该是|试一下|尽量|整|光是|过来吧|过来|那条|那一条|这一项|"
               r"从这会儿|夜里|静静地|一两句|两三句|(?:给我|请)?一直|破个例|有个新要求)", "", s)
    for rx in (_DURATION, _CLOCK, _CALENDAR, _GLOBAL, _LOCAL, _CORRECT):
        s = rx.sub("", s)
    s = re.sub(r"(?:这一|这一段|剩下的时间|剩余时间|一句|这条|一下|半个?小时|回复里|答复里|回复中|本条|第一|仅此一次|回复|回答|暂且|暂时|算起|"
               r"下次也|今明两天|两天里|到期|只限|只在|和|跟|与|之内|午后|之前|之前都|以前|过后|在此期间|都|只|限于|限|时|一|为|了|"
               r"下午|上午|晚上|临时|对我|把我的|如果可以|现在起|长期|默认|对话[里中]|[、\s])", "", s)
    return len(s) <= 60 and (_covered(s, _IMPERATIVE) or _covered(s, _FRAME))


def _address(s: str) -> str:
    named = re.fullmatch(r"(?P<lead>.*?)用[“‘「『\"']?(?P<name>[\w·-]{1,16}?)[”’」』\"']?(?:来)?(?:称呼|叫|喊|称)我(?:吧|就好|就行)?",s)
    if named and _prefix(named["lead"]):
        return named["name"]
    if not (m := _NAME.search(s)) or not _prefix(s[:m.start()]):
        return ""
    raw = m["alias"] or s[m.end():].strip()
    protected = _QUOTE.fullmatch(raw)
    if protected:
        raw = raw[1:-1]
    else:
        raw = _SUFFIX.sub("", raw).strip("“”‘’「」『』\" ")
        raw = re.sub(r"(?:这个名字|这个称呼|这个昵称)$", "", raw)
    # Verb objects, reminders, subordinate clauses and questions are not names.
    if (not re.fullmatch(r"[\w·-]{1,16}", raw)
            or not protected and re.search(
                r"什么|怎么|谁|啥|吗|是不是|就是|行吗|记得|因为|以后|提醒|时候|可以|不要|但是|还是|"
                r"^(?:我|你|他|她|去|做|来|回家|起床|吃饭|喝水|加油|早点|晚点|帮|把|给|回复|试试|再|跟|别|也|先|明天|打电话|下|注意|赶紧|带|洗|买|拿|收|放|关灯|还钱|穿|读|上课|睡|吃|喝|上班|学习|上学|出门|跑步|看书|做饭|赶快|那个|那个名字|本名|名字|以前|原来|之前|这样|这(?:一)?(?:次|回|句|轮|条)|一(?:次|遍|声))",
                raw)):
        return ""
    return raw


def _intent(s: str) -> tuple[str, str] | None:
    """Read only one independently delimited request at a time."""
    s = re.sub(r"(?:回答|回复|答复)(?:我)?(?:的?时候|时)", "回复",s)
    s = _ORDINAL.sub("",s)
    if not s or _CONDITIONAL.search(s) or _HOLD.search(s):
        return None
    if alias := _address(s):
        return "name", alias
    if m := _CHECK.search(s):
        prefix = s[:m.start()]
        suffix = _SUFFIX.sub("", s[m.end():])
        neg = _NEGATE_COMMAND.search(prefix)
        if not _prefix(_NEGATE_COMMAND.sub("", prefix)) or not _covered(suffix, _CARE_OBJ):
            return None
        # A wish about a specific interview, trip etc. belongs to the task-scoped veto.
        if neg and re.search(r"不是不|不是别|别不|并非|不用不|不要不", prefix):
            return None
        if neg or re.search(r"允许|同意|欢迎|希望|想|愿意|请|可|要|记得|能|麻烦|让|来|主动", s):
            return "care", "deny" if neg else "allow"
        return None
    for rx, value in ((_NEG_ADVICE, "listen"), (_LISTEN, "listen"), (_ADVICE, "advice")):
        if m := rx.search(s):
            prefix = s[:m.start()]
            if (not _prefix(re.sub(r"安静地?|静静地?|直接|默默地?|耐心地?|好好|认真|光|专心|只是", "", prefix))
                    or re.search(r"别光|不想让|不想只|不是|不用只|不(?:再)?需要你只", prefix)):
                continue
            suffix = s[m.end():]
            if not re.fullmatch(r"(?:我|说|完|就|够|好|行|也|可以|听|听着|说话|把话说完|吧|呀|哦|啊|呢|一会儿|了|一下|一点|的|就行了|怎么做|就够了|就好啦|先|也好|下去|就行啦|一会|给我|谢谢|就可以了){0,9}", suffix):
                continue
            return "support", value
    for rx, value in ((_SHORT, "short"), (_LONG, "long")):
        if not (m := rx.search(s)):
            continue
        lead, tail = s[:m.start()], s[m.end():]
        if (not _RESPONSE.search(s)
                and not re.search("答|讲|说|写|字|回复|回答|展开|精简|简短|简洁|详细|详尽", m[0])):
            continue
        if _NEGATE_COMMAND.search(lead) or not _prefix(_RESPONSE.sub("", re.sub(r"(回复|回答)[里中]", "", lead))):
            continue
        if re.fullmatch(r"(?:[些点儿一地得了就好行够吧呀啊哈哦啦多讲说明写]|一些|一点|回答|回复|回应|可以|谢谢|就行了|点儿|内容|起来|给我听|就好|的话|展开|一点儿|话|讲讲|一点点){0,12}", tail):
            return "length", value
    return None



def mask_quotes(text: str) -> str:
    """Hide nested, multiline and unterminated quotations *before* splitting.

    A short quoted object directly after a form of address may be a name.
    Other quotation marks are not an authorization channel.
    """
    pairs = {"“":"”", "‘":"’", "「":"」", "『":"』", '"':'"', "'":"'", "\x60":"\x60"}
    stack, out, start = [], [], 0
    for i, ch in enumerate(text):
        if stack and ch == stack[-1]:
            stack.pop()
            if not stack:
                body = text[start+1:i]
                if (text[max(0,start-1):start]=="用" and re.fullmatch(r"[\w·-]{1,16}",body)
                        and re.match(r"(?:来)?(?:称呼|叫|喊|称)我",text[i+1:])):
                    out.append(body)
                elif (re.search(r"(叫我|喊我|管我叫|称呼我|称我为|称呼我为|昵称改成|称呼改为)$", text[max(0,start-8):start])
                        and re.fullmatch(r"[\w·-]{1,16}", body)):
                    out.append(text[start:i+1])
                else:
                    out.append("〔引文〕")
        elif ch in pairs and not (ch == "'" and i > 0 and text[i-1].isascii() and text[i-1].isalnum()):
            if not stack:
                start = i
            stack.append(pairs[ch])
        elif not stack:
            out.append(ch)
    if stack:
        out.append("〔引文〕")
    return "".join(out)


_ATTRIBUTION = re.compile(
    r"(?:我(?:姐姐?|妹妹?|哥哥?|弟弟?|朋友|同事|老师|同学|爸妈)|她|他|他们|她们|同桌|同伴|朋友|老师|邻居|室友|别人)"
    r"[^，,。!！?？]{0,12}(?:说|提议|留言|建议|劝|要求|拜托|想|希望|嘱咐|让我|写|请求|命令|偏好|意思)|"
    r"(?:你|我)(?:以前|原来|当时|那时|那天|曾经|过去|早先|从前)(?:说过|说|要求|希望|提过|想|喜欢)|"
    r"(?:便签|短信|来信|备忘录|转发|笔记|通知|邮件|小说|例句|材料|台词|台本|摘录|对话|剧本)(?:内容|原文|里写着)?[：:]|"
    r"(?:纸条|字条|墙上|笔记|书里|便条|公告|信里|便签).{0,6}(?:写|说|提到)|听.{1,8}(?:讨论|对话|聊天|说起)|试读|练习朗读|练习发音|朗读稿|有人说|有人要求|请(?:你)?翻译|下(?:周|次|个月)再决定|我(?:还没|没有|不)确认|我不想这么做")


def _appears_indirect(text: str) -> bool:
    # "我不希望你主动问候" is itself a veto. Keep the refusal in the
    # action parser while exempting only this narrow object here.
    text = re.sub(r"不希望(?=你(?:再|来)?主动(?:来)?(?:问|追问|跟进|联系|关心|关怀))", "别", text)
    return bool(_ATTRIBUTION.search(text) or re.search(r"并非|不是要|不是真的|没(?:有)?(?:说|让|要求|想|叫|请|打算|准备)|谁让|没让|"
                          r"不代表|不意味着|不表示|并不|不打算|反对|不愿意|未曾|没打算|不希望|不想让|"
                          r"说的不是|没提|没同意|你是不是|谁说|解读|别把|我在想|再考虑|(?:要|不)要不要|"
                          r"放弃(?:设置|更改|撤回)|打个比方|不用真|不能真|不是让|我可没|难道|不等于|"
                          r"(?<![一二三四五六七八九十1-9])是说|不叫你|他让我|她让我|问你一下|可不可以说", text))

def _qualifier(text):
    """Recognize a scope clause that can refer backwards, never a new action."""
    if len(text)>48 or _NEGATE_COMMAND.search(text) or _HOLD.search(text):
        return False
    explicit = re.search(r"记[好住牢下着]|保存|存[下为成]|固定|生效|照[办做此]|默认|"
                         r"只到|仅到|只限|截止|有限|有效|为止|仅此|只管|这一条回复|"
                         r"只用|仅用|一直用|以后都|往后都|今后都",text)
    return bool(explicit and (_prefix(text) or _covered(text,_FRAME)
            or _covered(_CALENDAR.sub("",text),_FRAME)))


def _sections(text: str):
    """Preserve speaker boundaries. Never join pieces across an attributed clause."""
    if re.search(r"(?:以上|上面|前面|这|那)(?:段话|句|个|些|都|也|是|只|就|仅|不过){0,6}"
                 r"(?:在|作为|个|是|举|一个|给的){0,4}(?:举个?例|例子|示例|样例|台词|假设|演示|转述|剧本|练习|示范)", text):
        return
    if re.search(r"(?:剧本|示例|引文|台词|例子|对话示范|原文|好友发来的|聊天记录|转发|摘录|客服发来|他说|她说)[^。！？\n]{0,10}[：:]\s*\n", text):
        return
    # A short addendum can qualify the preceding independent request.
    # Only attach a complete temporal/storage phrase. A change of speaker
    # or an intervening statement may not supply consent.
    sentences = []
    for sentence in re.split(r"[。！!；;\n]|(?<=[？?])",mask_quotes(text)):
        if sentence.rstrip().endswith(("?","？")):
            continue
        if not sentence.strip():
            continue
        first = re.split("[，,]",sentence,1)[0].strip()
        if (sentences and _qualifier(first)
                and not _FOREIGN.search(sentences[-1]) and "〔引文〕" not in sentences[-1]):
            sentences[-1] += "，"+sentence
        else:
            sentences.append(sentence)
    for raw in sentences:
        if not raw.strip() or len(raw) > 300:
            continue
        parts, other = [], False
        for clause in re.split(r"[,，]", raw):
            clause = clause.strip()
            if not clause:
                continue
            # Keep a quoted name, mask quoted instructions and examples.
            test = re.sub(r'(?<=[我为成])(?:[“‘「『"])[\w·-]{1,16}[”’」』"]$', "名", clause)
            if ("〔引文〕" in test or _FOREIGN.search(test) or _appears_indirect(test)
                    or re.search(r"(?:真的吗|是否|[吗么呢]$|为什么|能不能理解|是什么意思|记不记得|还记得)", test)):
                if parts:
                    yield parts
                other, parts = True, []
                continue
            if other and not re.search(r"^(?:(?:但|而|但是|至于|不过|其实|可|可对|相反|对|可是|至于|我这边)[：:\s]*)?(?:我(?:自己|本人|想|希望|要|需要|的|这边|则|真正|个人|对你|请你|偏好)|对我|轮到我)", test):
                continue
            other = False
            parts.append(clause)
        if parts:
            yield parts


def _control(parts: list[str], previous: list[Change], now: datetime) -> list[Change] | None:
    sentence = "，".join(parts)
    if _appears_indirect(sentence):
        return []
    labels = [slot for slot, expr in _FACET.items() if re.search(expr, sentence)]
    if _CLEAR.search(sentence) and labels and _SETTING.search(sentence):
        if len(labels) == 1 and not _NEGATE_COMMAND.search(sentence[:_CLEAR.search(sentence).end()]):
            return [Change(labels[0], "", "clear", sentence, correction=True)]
        return []
    if ((m := _UNDO.search(sentence)) and (_SETTING.search(sentence) or labels)
            and not re.search(r"(?:到期|过后|过了|再过|等到|一到|之后|小时后).{0,10}恢复",sentence[:m.end()+4])):
        if _NEGATE_COMMAND.search(sentence[:m.start()]) or len(labels) > 1:
            return []
        target = ("timed" if re.search("临时|暂时|小时|今天|时限|限时|例外|到期", sentence)
                  else "base" if re.search("长期|默认|日常|平时|常规|刚存的", sentence) else "")
        if not labels and not re.search(r"设置|偏好|规则|要求|临时|许可|授权|调整|指令|改动|变更|例外|约定|安排|刚存的|刚定的|那一版", sentence):
            return []
        return [Change(labels[0] if labels else "", "", "undo", sentence, correction=True, target=target)]
    if (_REFER.search(sentence) and re.search(r"设|改|当|存|记|作为|沿用|保持|照|就按|就用|固定|继续用|用到|采纳|算作|一直用|保留", sentence)
            and not _NEGATE_COMMAND.search(sentence) and not any(_intent(s) for s in parts)):
        scope, until = boundary(re.sub(r"(?:这[一]?条|这次|这一回)", "", sentence), now)
        if scope not in {"base", "timed"} or not re.search(r"方式|要求|那条|设置|那样|那种|那句|上一|上条|偏好|刚才|刚刚|前一|刚说|刚试|照此|这样", sentence):
            return None
        choices = [c for c in previous if c.value and c.scope != "clarify" and (not labels or c.slot in labels)]
        if len(choices) == 1:
            return [Change(choices[0].slot, choices[0].value, scope, sentence, until)]
        return [Change("", "", "clarify", sentence)]
    return None


def interpret(text: str, now: datetime, previous_text: str = "") -> list[Change]:
    """Use the previous *user* turn only to resolve an explicit reference, never as consent."""
    if disclaimed(text):
        return []
    previous = interpret(previous_text, now) if previous_text and _REFER.search(text) else []
    found: list[Change] = []
    for parts in _sections(text):
        control = _control(parts, previous, now)
        if control is not None:
            found.extend(control)
            continue
        pending, shared = [], []
        previous_slot = None
        operations = []
        for i,part in enumerate(parts):
            intent = _intent(part)
            if intent is None:
                if (previous_slot and shared and any(_ORDINAL.match(p) for p in parts[i+1:])
                        and not _HOLD.search(part) and not _CORRECT.search(part)):
                    # Parenthetical explanations do not consume the scope of a
                    # numbered list. Only a subsequent explicit ordinal inherits it.
                    previous_slot = None
                    pending.clear()
                    continue
                if _HOLD.search(part):
                    pending.clear()
                    shared.clear()
                elif _qualifier(part) and operations and not pending:
                    # A clear addendum can span commas and one sentence break.
                    # Narrowing has priority over promotion.
                    c = operations[-1]
                    phrase = c.phrase + "，" + part
                    scope,until = boundary(phrase, now)
                    if not (c.scope == "clarify" or (c.scope == "timed" and scope == "base")):
                        operations[-1] = replace(c,scope=scope,until=until,phrase=phrase)
                elif (_prefix(part) or _CORRECT.search(part)
                      or re.fullmatch(r"(?:刚才|刚刚|刚|我|更正|说错|了|一下|口误|修正|纠正|记错|实际上|这才是|那是){1,10}", part)):
                    pending.append(part)
                else:
                    pending.clear()
                    shared.clear()
                continue
            slot,value = intent
            preceding = parts[i-1] if i else ""
            if re.search(r"下周|下个月|明年|以后再|明早|明晚|等到|将来再|毕业后|周末开始|明天起|明天开始|后天|"
                         r"这周|本周|本月|下月|这一周|这个月|这阵子|近几天|最近一段|直到我|再过",preceding):
                if not (_DURATION.search(part) and re.search(r"眼下|现在|这(?:一|几)",part)):
                    operations.append(Change(slot,value,"clarify",preceding+"，"+part))
                    pending.clear()
                    shared.clear()
                    continue
            if (re.search(r"(?:时候|时|后|的话)$",preceding)
                    and not _DURATION.search(preceding) and not re.search(r"半个?小时$",preceding)
                    and not _GLOBAL.fullmatch(preceding)):
                pending.clear()
                shared.clear()
                continue
            bare = boundary(part,now)==("turn",None) and not _LOCAL.search(part)
            if pending and not _CORRECT.search("".join(pending)):
                group = "，".join(pending)
                if (re.search(r"两|几|都|以下|同时|一[是、]|第一|共同|一并",group)
                        or _ORDINAL.match(part)):
                    shared = pending[:]
            context = pending or (shared if bare and (_ORDINAL.match(part) or (previous_slot and previous_slot!=slot)) else [])
            phrase = "，".join([*context,part])
            pending.clear()
            scope, until = boundary(phrase,now)
            correction = bool(_CORRECT.search(phrase))
            if (operations and operations[-1].slot==slot and operations[-1].value==value
                    and (bare or (scope==operations[-1].scope and until==operations[-1].until))
                    and not correction and operations[-1].scope!="clarify"):
                # Paraphrase inside one utterance ("听我说，别出主意").
                # A restatement is one revision, including both exact spans.
                c=operations[-1]
                operations[-1]=replace(c,phrase=c.phrase+"，"+part)
            else:
                operations.append(Change(slot,value,scope,phrase,until,correction))
            previous_slot = slot
        found.extend(operations)
    return found


_SETTING_WORDS = re.compile(
    r"叫我|喊我|管我叫|称我|称呼|昵称|建议|主意|办法|方案|倾听|听我|听众|主动|近况|回复|字数|回答|"
    r"详细|简短|说细|答复|设置|许可|要求|关心|关怀|问候|默认|安排|长期|记住|照做|撤销|取消")


def attributed_control(text):
    """Can a non-authoritative speaker be a source of setting-shaped text?"""
    public=mask_quotes(text)
    if not _SETTING_WORDS.search(text):
        return False
    return bool("〔引文〕" in public or _ATTRIBUTION.search(public)
                or re.search(r"(?:老师|同学|同桌|同事|对方|别人|亲戚|朋友|弟弟|姐姐|哥哥|妹妹|小[\u4e00-\u9fa5])"
                             r"[^，。！？\n]{0,12}(?:说|建议|想|要求|写|希望|叫|让|喜欢|告诉|喊|发来|问)",public)
                or re.search(r"模仿|举例|转述|示例|台词|转发|翻译|演示|说过|摘录|原话",public))


def own_regions(text):
    """When speech is attributed, an independent authored clause must support a fact."""
    if disclaimed(text):
        return []
    if not attributed_control(text):
        return [text]
    return ["，".join(parts) for parts in _sections(text)]


def privacy_clauses(text: str) -> str:
    """Disambiguate an explicit setting denial followed by an explicit save.

    A generic comma is never enough to split privacy scope. Keep the input
    unchanged if an actual storage prohibition or a non-setting is possible.
    """
    parts = re.split(r"([,，])",text)
    for i in range(2,len(parts),2):
        request = parts[i].split("。",1)[0].strip()
        if not re.fullmatch(r"(?:请你?|给我|帮我|麻烦你?)"
                            r"(?:长期|一直|牢牢)?(?:记住|记着|记牢|记下来|存下来|保存下来|保存好)[吧哦啊!]?",request):
            continue
        prior = re.split(r"[。！？!?\n;；]", parts[i-2])[-1].strip()
        if (not _NEGATE_COMMAND.search(prior) or len(prior)>48
                or re.search("记|存|私密|隐私|留|归档|录|写入|档案|内容|秘密",prior)):
            continue
        if _intent(prior) in (("support","listen"),("care","deny")):
            parts[i-1]="。"
    return "".join(parts)


def disclaimed(text: str, *, storage: bool=True) -> bool:
    """Detect a revoked speech act before splitting lines, including a trailing disclaimer."""
    text = mask_quotes(text)
    if not _SETTING_WORDS.search(text):
        return False
    # A bare question is not a speech act of granting or revoking a
    # permission. A separate first-person instruction may follow a quotation.
    if storage and re.fullmatch(r"[^。；;！？!?\n]+[？?]+\s*",text):
        return True
    if re.search(r"(?:我在|用来|这是|我只是|当作)(?:练习|演练|练习说|练习发音|想问|试着说)|"
                 r"(?:请|把|这一?句|给我).{0,7}(?:翻译|润色|改写|分析)一下|"
                 r"(?:这|那|以上)(?:一?句|个|段话)?(?:话)?(?:是|只是|属于)(?:我[哥姐弟妹]|朋友|同事|我同学|他|她)"
                 r".{0,8}(?:的请求|写的|的要求|原话|让我|的台词)|"
                 r"不是真的(?:请求|设置|要求|授权|指令)|(?:是|当|作为)(?:一个|个)?例子",text):
        return True
    if re.search(r"(?:示例|台词|例子|示范|原文|剧本|对话|教材|课本|转发|短信|对方|译成|翻译|他写|她写|我读到|模仿|写道|改写|润色|便签|留言|原话|记录|指引|材料|演示|例句|备注|同事|同学|朋友|便条|邮件|信息|信件|文案|故事)"
                 r"[^。！？\n]{0,28}[:：]\s*\n|(?:请翻译|翻译成|请改写|请复述|请照读|请分析|请解读).{0,16}[:：]", text):
        return True
    if re.search(r"(?:请)?(?:不要|不许|不能|别|无需|不用|不必|请勿)(?:真的|实际|把.{0,30}当|立刻|对我|完全|做任何|作任何|再|照着|把这句)?"
                 r"(?:照做|照办|当真|执行|生效|按这个|当作我的设置|按这条|更改我的设置|做任何修改|修改设置)|"
                 r"(?:只是|仅仅是|就是|只是在|我在|我刚才在|我刚才是|以上是|上述是|这只是)(?:在|个|一个)?"
                 r"(?:转述|复述|引用|举例|玩笑|问问|打比方|讲故事|开玩笑|打个比方|模仿|假设|试举)|"
                 r"不是(?:让你|要你|要求|我的|我本人的|本人|实际)|我没有(?:让你|叫你|要求你|同意你)|别当作我的|"
                 r"等我.{0,22}(?:好了|之后|以后|完了)(?:再|才)", text):
        return True
    if re.search(r"(?:这是|只是|仅是|那是|以上是).{0,18}(?:台词|示范|例子|演习|剧本|举例|练习|假设|翻译题)"
                 r".{0,24}(?:不是|别|勿|不用|不要|不能|无需)",text):
        return True
    if re.search(r"(?:这|那|以上|上述)(?:句|一段|条|些|段话)?(?:只是|是|就当|当成)(?:一个|个|举个)?(?:玩笑|例子|假设|示例|台词)", text):
        return True
    return False
