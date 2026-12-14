"""Differentiate a one-turn privacy request from withdrawal of an earlier source.

This layer can withhold data. It cannot grant access or delete stored text.
The caller must still honor manual and one-shot privacy controls.
"""
from __future__ import annotations

import re
import unicodedata

from .setting_language import mask_quotes

_EXPLICIT = re.compile(
    r"不(?:要|用|能|许|再|须|想|准|必|应该|得|可以|需要|希望|同意|允许)?"
    r"(?:再|被|长期|继续|给我|你|帮我|自动|私自|偷偷|让你|做|作|任何|把它|把这些|做任何){0,5}"
    r"(?:保留(?!意见|看法|态度|判断)|留(?:底|存|档|痕|记录|下记录|副本)|落[盘库]|入(?:库|档|记忆)|保存|存(?:档|储|起来|入|进|下|到|为|留|[。!,?;]|$)|"
    r"写(?:进|入|到)(?:你的?)?(?:长期)?(?:记忆|历史|档案|资料|个人|记录|数据库)|"
    r"做记录|记录(?:下来|在案|[。!,?;]|$)|收录|备份|归档|持久化|记(?:下来|下这|入|录在|进)|建立档案)"
    r"|(?:请勿|禁止|无须|无需|谢绝|拒绝|免于|不做|不作|不要有|不允许有|勿|别|不准|不得|不许)"
    r"(?:任何|生成|在本地|长期|再|自动|私下|直接){0,3}(?:保留(?!意见|看法|态度|判断)|留存|存储|保存|记录|备份|存档|留档|留底|留痕|归档|记忆|落盘|写入|持久化)"
    r"|(?:这|本|此)(?:条|次|段|轮|句)(?:消息|话)?(?:免存|免记|不落地)"
    r"|(?:免去|取消|不要有|不允许|不准有|避免|不接受|请免|略过|跳过)"
    r"[^。!?;,]{0,16}(?:记录|保存|存档|存储|留档|留痕|归档|入库|留存|备案|留底)")
_LIMITED = re.compile(
    r"(?:仅(?:限于?|供|作|用|用于|在|可|对)?|只(?:限于?|供|作|用|用于|在|对|能|可以|允许)?)"
    r"(?:今天这|我们这|当前这|这|本|当|单|眼前这|此|当前|本次|这次|此次|本段|这段)"
    r"(?:一)?(?:个|次|条|段|轮|场)?(?:消息|聊天|谈话|对话|交谈|会话|窗口|页面|交流|问答|回合|(?:回复|回答)(?=中|里|内|有效|使用|处理|讨论))"
    r"(?:里|内|中|有效|用|使用|就好|理解|回答|讨论|作参考|处理|为限|[。!,?;]|$)"
    r"|(?:只|仅)(?:限|供|能|允许)?(?:这一?次|本次|这一?回|这一?轮|这一?条)"
    r"(?:用(?:一下|来)?|使用|听一听|听听|听|参考|处理|知道|了解|理解|有效|保留).{0,18}(?:[。!,?;]|$)"
    r"|(?:只|仅)(?:(?:授权|允许|让|给)(?:你|模型|系统)(?:在)?(?:临时|现在|此刻|当下|本次|这次)"
    r"|(?:跟|和|对)你(?:讲|说|提)(?:这|那么)?一(?:遍|次|回))"
    r"|(?:这次|本次|这话|这段|这条|这些话)?(?:说|听|看|聊|读)完(?:就|后就)?(?:算了|忘掉|清掉|删掉|不留)"
    r"|(?:阅后即焚|不进(?:你的?)?(?:档案|历史|记忆)|不作长期记忆|临时聊天|无痕(?:聊天|会话|模式))")
_CROSS = re.compile(r"跨(?:次|天|日|月|聊天|会话|对话|窗口|轮)|新(?:的)?(?:会话|对话|窗口)|"
                    r"(?:重开|关掉|离开|结束|换个?).{0,8}(?:对话|会话|窗口|页面|聊天)|"
                    r"(?:本次|这次|本轮)(?:对话|聊天|会话)?(?:结束|之后|以外|外)|"
                    r"下次(?:新开|打开|再来|对话|会话|聊天)")
_PREVIOUS = re.compile(r"上回|之前|以前|从前|刚才|刚刚|曾经|前面|先前|原先|上次|上一[条段轮次]|"
                       r"旧(?:事|话|经历|消息|对话|经历|记录|原话)|过去(?:的|说过|聊过|谈过|讲过)|历史(?:内容|原话|记忆|记录|发言|消息|对话)|那(?:段|条|件|回|次|句)|那份|昨[天晚]|既往|原话|上句|上条|上面那|刚说的|上一个")
_AFTER = re.compile(r"以后|之后|往后|今后|从此|将来|下一?次|后面|后续|未来|任何时候|再也|长期|不再|别再|不要再")
_BAN = re.compile(r"(?:不(?:要|用|能|许|准|必|再|想|希望|需要|该|得|应|可以|允许|接受|希望你|想让你)"
                  r"|别(?!人|处|的|家|样|扭|致)|请勿|勿|禁止|停止|拒绝|切勿|不必|无需|勿把|不同意|不授权|不作|不能|不得)"
                  r"[^。!?;\n]{0,26}?"
                  r"(?:使用|复用|调用|沿用|拿.{0,7}(?:说|聊|举例|开场|分析|套)|"
                  r"再用|用来|当作|当成|作(?:为)?.{0,8}(?:依据|背景|素材|例子|参考)|带到|带进|带入|带上|关联|联想到|提起|"
                  r"谈及|重提|引用|套(?:用|在)|说起|调取|检索|联系到|猜测|推断|续聊|追溯|回看|"
                  r"参考|交给|传给|传入|发给|发送到|发送给|展示给|提供给|转给|递交|转达|保留|留着|留存|"
                  r"拿.{0,16}(?:当|做|作)|带到|用(?:它|这|那|我|[。!,?;]|$))")
_SPECIFIC = re.compile(r"当成?例子|举例|续聊|调取|引用|带进|拿.{0,10}说|联系到|回看|重提|作为(?:素材|背景|依据)")
_ENGLISH = re.compile(
    r"\b(?:off[ -]?the[ -]?record|no (?:logging|saving|retention|notes|recording)|"
    r"for (?:this|the current) (?:chat|session|conversation|turn) only|"
    r"(?:don['’]?t|do not|never) (?:keep|reuse|retain|store|save|recall|log|memorize)(?:\b|$))", re.I)


def normalized(text: str) -> str:
    return re.sub(r"[\s\u200b-\u200f\u2060\ufeff]", "", unicodedata.normalize("NFKC", text))


def isolate(text: str) -> bool:
    """No persistent record or later transcript, even for an ambiguous storage denial."""
    value = normalized(text)
    if _EXPLICIT.search(value) or _LIMITED.search(value) or _ENGLISH.search(text):
        return True
    return bool(_CROSS.search(value) and _BAN.search(value) and not _PREVIOUS.search(value))


_REPORT = re.compile(
    r"(?:我(?:并|可|也|根本)?(?:没(?:有)?|不是|从未|从没(?:有)?|未曾)(?:说|要求|叫|让|希望|告诉)"
    r"|(?:她|他|他们|对方|朋友|同学|室友|同事|家人|爸爸|妈妈|哥哥|姐姐|老师|有人)"
    r"(?:刚|刚刚|曾|之前|老|会|总|一直|还|又)?(?:跟我|对我)?(?:说|讲|写道|要求|发来一句|回复|发消息说|让我|让我去)"
    r"|(?:我)?(?:听见|听到|听人说|听说|有人跟我说|据说|我会跟|我要跟)[^,。!?;]{0,15}?(?:说|讲|聊|转述)"
    r"|(?:问|采访).{1,6}能不能|(?:如果|假如|假设|假使|万一).{0,10}(?:让|叫|要求)我)"
    r"[^,。!?;\n]{0,60}")
_MOMENT = re.compile(r"这(?:一?轮|一?回|次|条|会儿)|今天|今日|现在|目前|暂时|眼下|此刻|"
                     r"本(?:轮|次|条|回合)|当下|先别|先不|暂不")
_DURABLE = re.compile(r"往后|以后|下次|从此|永久|永远|再也|此后|将来|今后|后续|任何时候|"
                      r"忘掉|删除|删掉|移除|撤回|封存|收起来|藏起来|抹掉|停用|不再允许")


_NARRATIVE = re.compile(
    r"(?:差点儿?|差一点|险些|我不(?:会|想|愿|能|可以)|怕我|担心我|我怕|怕|担心|没(?:有)?|防止|以免|为了不)"
    r"(?:再|又|就|把.{0,16})?(?:忘记|忘了|忘掉|删掉|丢掉|删除|封存|再问(?!你))"
    r"|(?:她|他|我|大家|他们)(?:刚|还|都|已经|之前|刚刚)?(?:把|将)[^,。!?;]{1,23}(?:封存|抹掉|删除|删掉|藏起来|收起来)了"
    r"|(?:的时候|当时|大概|可能|估计是我)忘了吧"
    r"|我不想再(?:问|跟|对|和)(?!你|您|自己)[^,。!?;]{1,12}(?:同一|问题|打听|什么)")
_HARD = re.compile(
    r"(?:收回|取消|撤回|撤销|中止|终止|停止|暂停|关闭|不再授予|拒绝|反对|不授权|不同意|不接受)"
    r"[^,。!?;]{0,32}(?:授权|访问|读取|许可|使用|复用|再用|转述|引用|存储|留存|沿用|调用|回看|调取|检索|续聊|记忆|原话)"
    r"|(?:原话|旧事|记忆|续聊|引用|聊天记录|旧记录|旧内容|既往对话).{0,14}(?:停用|关掉|撤销|先封存|别再用|不再用|暂停使用)"
    r"|(?:撤回|取消|停掉|停止|收回|禁止|不准|不许|不授权|暂停|终止|关掉?|关闭|去掉|剔除|关一下|移出|移除|停用)"
    r"[^。!?;,]{0,28}(?:调用|复用|用作|使用|借用|转给|发给|交给|发送给|带给|带到|用来|原话|续聊|上下文|举例|例子|许可|授权|引用|访问)"
    r"|(?:引用|续聊|原话|授权|抓取|取用|许可|权限|原文|那句|那一?条|那一?段|上句|上一?条|之前|以前|刚才|历史)"
    r"[^,。!?;]{0,26}(?:收回|撤回|撤销|取消|关掉|停用|不许再用|不准再用|暂停|关闭|移出|移除)"
    r"|(?:撤回|移除|禁用|封存)(?:之前|所有|全部|刚才|那条|上一条|这条|这段)"
    r"|(?:先前|之前|那条|前面|上次|旧的?).{0,22}(?:不作|不能作为|不能交给|不许给|不再是).{0,10}(?:证据|依据|参考|模型|系统|背景)"
    r"|\b(?:stop (?:using|recalling|mentioning)|withdraw (?:my )?(?:consent|permission)|"
    r"(?:do not|don't|never) (?:reuse|refer to|bring up|talk about|mention|recall))\b", re.I)
_NOW_ONLY = re.compile(r"(?:先?当(?:成|作)?(?:是|完全|压根)?(?:不认识|新见面|没见过|初次|初见)"
                       r"|(?:单独|独立|就这|仅这|只这)(?:一)?(?:条|句|轮|回答|回我|答复|回应)"
                       r"|(?:只|仅)(?:听|看|聊|讲|关注|处理)(?:我|眼前|此刻|刚才|现在|当下|目前|这句话)"
                       r"|(?:不要|别|不许|不用|先不|不必)(?:再)?(?:看|用|参考|翻)(?:我|之前|过去|先前|从前|以前|上次|旧的?|历史)"
                       r"|独立回答|只聊眼前|当成?(?:是)?第一次|当作(?:是)?第一次|从头聊|重新开始聊|"
                       r"新的一页|从零开始|不看以前|不要参考|别参考|别联系以前|不联系过去|不翻旧账)")


# A reported instruction separated by a comma needs a clear request for
# help interpreting the speaker. Preserve any subsequent first-person ban.
_QUOTED_QUERY = re.compile(
    r"(?P<lead>^|[。!?;\n])(?:我的?|我那个)?(?:她|他|他们|对方|朋友|同学|室友|同事|家人|爸爸|妈妈|哥哥|姐姐|老师|有人)"
    r"(?:刚|刚刚|曾|一直|还|又)?(?:跟我|对我)?(?:说|讲|写道|要求|发来一句|回复|发消息说)[,:]"
    r"(?![^,。!?;\n]*(?:但我|那我|而我|至于我|我也|另外|我现在|我希望你))"
    r"[^,。!?;\n]{1,48}[,。](?:那|你说|现在)?(?:我(?:该|应该|可以|要)?(?:怎么|如何)(?:回|答|安慰|回应|接话|理解)"
    r"|(?:他|她|这话|这|这句话)(?:是)?什么意思)")


def actionable(text: str) -> str:
    unreported = _QUOTED_QUERY.sub(r"\g<lead>〔转述〕", unquoted(text))
    clean = _REPORT.sub("〔转述〕", unreported)
    return _NARRATIVE.sub("〔叙述〕", clean)


def temporary(text: str) -> bool:
    """'This time' can narrow a refusal. An explicit lasting ban overrides it."""
    return bool(_MOMENT.search(text) and not (_DURABLE.search(text) or _CROSS.search(text)))


def withdrawal(text: str) -> bool:
    """Prior reference and future disallowance must be interpreted in the user's own scope."""
    clean = actionable(text)
    if _HARD.search(clean):
        return True
    if (_PREVIOUS.search(clean) and _BAN.search(clean)
            and re.search(r"不许|禁止|不同意|不再授权|不授权|不能再|不保留|不要保留|不再保留|发给模型|发送给模型", clean)
            and not temporary(clean)):
        return True
    if temporary(clean) or not _BAN.search(clean):
        return False
    return bool(_PREVIOUS.search(clean) and (_AFTER.search(clean) or _CROSS.search(clean))
                or _AFTER.search(clean) and _SPECIFIC.search(clean))


def addresses_history(text: str) -> bool:
    """A storage restriction alone must not modify existing records."""
    clean = actionable(text)
    return bool(_PREVIOUS.search(clean) or _HARD.search(clean)
                or re.search(r"(?:全部|所有|全都|既有).{0,12}(?:记录|记忆|对话|往事|资料)", clean))


def one_time(text: str) -> bool:
    return bool(_NOW_ONLY.search(text) or _BAN.search(text) or _HARD.search(text))


def unquoted(text: str) -> str:
    return normalized(mask_quotes(text))
