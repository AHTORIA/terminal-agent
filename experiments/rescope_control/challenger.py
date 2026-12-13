"""Standalone Chinese settings comparison. Only one utterance, a clock and session flag."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


# Calendar parsing extends the open R30 replay control's numeral and clock rules.
NUM = r"(?:\d{1,3}|[零〇一二三四五六七八九十两]{1,3})"
DURATION = re.compile(rf"({NUM})个?(半)?(小时|钟头|分钟|天)(半)?")
CLOCK = re.compile(rf"(凌晨|上午|早上|下午|午后|傍晚|夜里|晚上|晚间|中午)?({NUM})"
                   rf"(?:[:：](\d\d?)(?:[:：](\d\d?))?|[点时]钟?(一刻|三刻|半|{NUM}分?)?)")
TODAY = r"今[天日晚夜]|本日|这一天|当天|今晚|夜里|午夜|半夜|次日零点"
BOTH = r"今[日天]?(?:和|跟|连|及|与|加上|、|到|至)?明[日天]?|(?:到|至|含)明[日天]|今[天日]起两天|这两天"
DURABLE = r"长期|长久|永久|日后|以后|今后|往后|从今|从此|此后|今起|平[常时]|日常|以往都|往常都|惯例|默认|常规|常设|" \
          r"每(?:回|次|轮|一?条|天)|始终|一律|一直|不变的|固定|今后的|后续都|下(?:次|回)(?:也|起|开始)|将来|未来都|永远|" \
          r"(?:从|自)(?:现在|今天|今儿|今日|这一刻)(?:开始|起)|记(?:下来|牢|着|下|住)|存(?:下来|下|好|入|为|成|档)|保存"
ONCE = r"(?:本|这)(?:一)?(?:条|轮|回|次|句|段|个回答|个回复)|仅此|仅限一次|只此|只管这|只限当下|只试一次"
REF = r"上(?:一|个|面|回|次|句|条|轮)|刚(?:才|刚|说|提|试|用|那)|前[一面]|那[种样条个句项]|这[种样个]|照此|照办|照做|沿用|按它"
DAY = timedelta(days=1)
TURN = "once"
BASE = ""


def number(s):
    s = s.replace("两","二").replace("〇","零")
    if s.isdigit():
        return int(s)
    if "十" in s:
        if s.count("十") > 1:
            return 0
        a,b = s.split("十")
        return (number(a) if a else 1)*10 + (number(b) if b else 0)
    return int("".join(str("零一二三四五六七八九".index(c)) for c in s))


def deadline(s, now):
    start = now.replace(hour=0,minute=0,second=0,microsecond=0)
    for clock in CLOCK.finditer(s):
        ampm, hours, minutes, seconds, cn = clock.groups()
        lead = s[:clock.start()]
        if not (ampm or minutes or re.search(r"到|至|截至|截止|今天|今晚|明天|夜里",lead)
                or re.match(r"前|之前|整|钟|为止",s[clock.end():])):
            continue
        if not ampm and not minutes and re.search(r"短|长|简|多|少|细|给|来|说|答|写|提|讲",lead[-3:]):
            continue  # do not read "多说一点" as 01:00
        h,m,sec = number(hours),int(minutes or 0),int(seconds or 0)
        if cn:
            m = {"半":30,"一刻":15,"三刻":45}[cn] if cn in ("半","一刻","三刻") else number(cn.rstrip("分"))
        if ampm in ("下午","午后","傍晚","晚上","晚间","中午","夜里") or re.search("今晚|明晚", lead):
            if 0<h<12 or h==12 and ampm in ("晚上","夜里"):
                h += 12
        if (h<24 and m<60 and sec<60) or (h==24 and not (m or sec)):
            offset = int(bool(re.search(r"明[日天晚]|次日",lead)))
            if h==0 and not offset:
                offset = 1
            return start + timedelta(days=offset,hours=h,minutes=m,seconds=sec)
    if d := DURATION.search(s):
        count,half,unit,post = d.groups()
        n = number(count)
        if unit=="天":
            return start+n*DAY
        mins = n*(1 if unit=="分钟" else 60)
        return now + timedelta(minutes=mins+(30 if half or post else 0))
    if re.search(r"半个?(?:小时|钟头)", s):
        return now+timedelta(minutes=30)
    if re.search(BOTH, s):
        return start+2*DAY
    if re.search(TODAY, s):
        return start+DAY


def window(s, now):
    if re.search(r"(?:不(?:必|要|准|用|想)?|别)(?:再|长期)?(?:保存|记下|记住|存档|设为默认)",s):
        return TURN
    if re.search(r"仅限|光是?|只有?|就|单单",s) and re.search(ONCE,s) and not re.search(
            r"存|记|默认|长期|日后|今后|往后|以后|时限|小时|今[日天晚夜]|明天",s):
        return TURN
    if (dt := deadline(s,now)) and re.search(r"到|至|截至|截止|整天|为止|钟头|分钟|小时|这两天|今明|天内", s):
        return dt.isoformat(timespec="seconds")
    if re.search(DURABLE,s):
        return BASE
    if dt:
        return dt.isoformat(timespec="seconds")
    if re.search(ONCE,s):
        return TURN
    return None  # no explicit duration


# An attribution remains in force until a sentence boundary or an explicit return to self.
ABOUT = {
    "name":r"叫法|称呼|叫我|喊我|称我|管我叫|唤我|名字|昵称|名号|称谓|怎么叫",
    "support":r"倾诉|倾听|听我|建议|主意|支招|方案|意见|听众|办法|陪伴方式|支持|开导|安慰|聊天方式|聊心事",
    "care":r"主动|关怀|跟进|近况|问候|关心|追问|过问|关照|回访|打扰|打听|询问|联络",
    "length":r"字数|长短|详略|长度|篇幅|短|简[洁要练]|详细|展开|精简|繁简|啰嗦|多写|简略|多说"
}
ADDRESS = (r"(?:管我叫|改口叫我|改叫(?:我)?|喊我|叫我|唤我|称(?:呼)?我(?:为|作)?|(?:把我|被你)(?:叫|称)(?:作|为|成)|"
           r"(?:昵称|称呼|名字|叫法|称谓|名号)(?:默认|长期)?(?:改|换|变|设|定)?(?:就)?(?:成|用|为|叫|是))")
BEFORE = r"(?:用|拿|以(?!后|前|往|及))(.{1,20}?)(?:来|作为|作|当(?:作)?|做|当成)?(?:叫我|喊我|称呼我|称呼|我的称呼|我的昵称)"
NEG = r"别|不(?:要|用|许|想|希望|必|需要|愿意|同意|允许|许可|接受|赞成|可(?:以)?|准|再|接受|能|应)|不要再|禁止|无需|勿|停[止下]|暂停|拒绝|取消"
REPAIR = (r"纠正|更正|改正|纠错|修正|口误|笔误|手误|有误|纠个错|弄反|搞反|说反|记反|"
          r"(?:说|写|讲|记|弄|听|搞|理解|按|打|表述|传达)错|我错了|说得?不对|不对[，,]|不是.{1,20}而是")
OTHER = (r"(?:对方|[他她]们?|有人|那人|表[哥姐弟妹]|家长|朋友|同事|同学|同桌|室友|别人|家人|老[板师]|同伴|弟弟|妹妹|哥哥|姐姐|爸妈|"
         r"母亲|父亲|妈妈|爸爸|队友|伙伴|搭档|客户|来访者|组长|长辈|亲戚|舍友|邻居|我爸|我妈|我哥|我姐|我妹|我弟|主角|作者|角色|小[^\s时心事点])(?:.{0,13})?"
         r"(?:说|要求|告诉|提到|提过|表示|讲|希望|认为|偏好|喜欢|原话|发来|让|写|问|想要|开口|叮嘱|念|请求|喊|发消息|发话|留言|写道|发言|提醒|提议|转告|嘱咐|咨询)|"
         r"(?:(?:以前|往日|之前|过去|上次|曾经|曾|当时|前天|昨天|上回).{0,7}(?:说过|写过|提过|要求过|告诉过))|"
         r"我(?:跟|给|对|向)(?!你).{1,10}(?:说|讲|写)|转述|复述|引用|例句|举(?:个)?例|示例|例子|示范|原文|原话|摘录|台词|配音|"
         r"对话框|提示词|聊天记录|假[如设使装]|倘若|如果|要是|万一|比方|比喻|比如|例如|例题|设想|想象|戏里|场景演示|练台词|剧本|"
         r"翻译|改写|润色|扮演|小说|句子|脚本|旁白|转发|模板|假定|排练|练习|模仿|接龙|讲故事|转达|写下.{0,4}句|写作|引文|引用|照抄|假想")
MINE = (r"^(?:但是?|不过|可是|而|至于|实际[上]?|现在|说说|换成|另外|再说|然后|回到|说回)?"
        r"(?:我(?:本人|自己|这边|的(?:意思|要求|设置|选择|偏好)|对你|希望|想要|想让|要你|现在|请你)|"
        r"对我(?:本人|来说)|轮到我|咱俩|真正的要求)")
VETO = (r"并不代表|不意味着|不等于|不是给你|别照[做办]|不用照[做办]|并非要求|没(?:有)?(?:让|要|说|叫|要求)你|"
        r"不必当真|别当真|不是.{0,4}指令|不要当真|不是.{0,6}设置|不是让你|不是我(?:本人)?的|不是在要求|(?:不|别|未)(?:用|要|许)?当成|"
        r"不算[是作]?|没(?:有)?授权|不构成|无需执行|别执行|不要执行|不要生效|没有让|不适用")
ASK = r"记得吗|还记得|记不记得|是不是|是否|该不该|要不要|可不可以说|怎么理解|什么意思|我想知道|想问一下|你觉得|我很好奇|举个例|说过吗|怎么看|想象|考虑一下"


def mask(text):
    pairs = {"“":"”","‘":"’","「":"」","『":"』","《":"》",'"':'"',"'":"'","【":"】"}
    out, stack, left = [], [], 0
    for i,c in enumerate(text):
        if stack and c==stack[-1]:
            stack.pop()
            if not stack:
                x = text[left+1:i]
                before = text[:left].rstrip(" ：:")
                protect = (re.search(ADDRESS+"$",before) or
                           re.search(r"用$|拿$|以$",before) and re.match(r"(?:来|当|作|作为|这个|这两个字)?(?:称|叫|喊|我的|名字|昵称)",text[i+1:]))
                out.append("‹"+x+"›" if protect and re.fullmatch(r"[\w· -]{1,24}",x) else "◇")
        elif c in pairs:
            if not stack:
                left = i
            stack.append(pairs[c])
        elif not stack:
            out.append(c)
    return "".join(out)


def authored(text):
    text = mask(text)
    text = re.sub(r"(?<!\d)[：:]|[：:](?!\d)", "，", text)
    text = re.sub(r"(?:但是?|可是|不过|而|并且|同时|另外|再者)(?=我|请你|对我|至于|我的|今|这|本|往后|默认|以后|别|不要|回答|回复)", "，", text)
    groups = []
    for sentence in re.split(r"[。！？!?；;\n]",text):
        own, blocked = [], False
        for part in re.split(r"[,，]",sentence):
            c = part.strip()
            if not c:
                continue
            if re.search(VETO,c) or (re.search(r"只是|仅仅|这[是句个段些]|那[是句个段些]|就当|上面|以上|我在|前面",c)
                                    and re.search(OTHER,c) and "◇" not in c):
                if not blocked and not re.search(MINE,c):
                    if own:
                        own.clear()
                    elif groups and not re.search(r"转述|摘录|复述",c):
                        groups.pop()
                blocked = True
                continue
            if re.search(OTHER,c) or re.search(ASK,c) or "◇" in c:
                blocked = True
                continue
            if re.search(MINE,c):
                blocked = False
            if not blocked:
                own.append(c)
        if own:
            groups.append(own)
    return groups


SHORT = (r"简[短洁练要明略单]|精[简炼]|从简|短[一点两几句些答]|短些|篇幅短|少[写讲说回答打]|省字|"
         r"长话短说|精悍|一句话|一两句|两句话|三言两语|点到[即为]止|简言|言简意赅|"
         r"(?:回|答|写|用|说|讲|控制在|限制在).{0,6}(?:短|[123一两二三几]句|[一两二]行)|"
         r"言简|简答|惜字|[不别].{0,4}(?:长篇|太长|啰嗦|罗嗦|赘述|展开|详细)")
LONG = (r"详细|详[尽细实述]|展开|讲[清细]|说[细透]|细[说讲聊谈答写致]|具体[些点]|细节|来龙去脉|"
        r"(?:写|说|答|回|讲|解释|描述)(?:得|的|再|要|请|尽量|丰富|更|偏)?.{0,3}(?:长(?!期|久|话短说)|细|充分|具体一点)|"
        r"(?:多|充分|完整)(?:[解释讲说答聊写回谈给]|一点)|多几句|长一些|长点|长篇|长回复|尽量全面|"
        r"(?:别|不要|不用).{0,3}(?:简略|简短|太短|省略|省字)")
ADVICE = (r"建议|出.{0,3}主意|支.{0,3}招|想.{0,5}(?:办法|对策|主意|法子|怎么办|怎么做)|"
          r"(?:给|提|听|要|求|来|拿|有).{0,9}(?:办法|方案|意见|对策|做法|点子|主意|思路|指南|指点|招数|建议)|"
          r"解决(?:办法|方案)|指[点导]|出谋划策|提议|开导我|帮我分析|告诉我.{0,6}怎么")
LISTEN = (r"倾听|聆听|听着|(?<!打)听我|听完我|做.{0,4}听众|当.{0,4}听众|想.{0,4}(?:倾诉|说说|吐槽)|"
          r"陪着?我就(?:行|好|够)|(?:只|光|专心|耐心|先|默默|安静|就).{0,5}听|(?:默默|安静).{0,4}陪我|树洞|听就[够好行]|"
          r"(?:别|不|无需).{0,7}(?:指点|开导|解决|说教|教我|想办法|给方案|分析|提议|给意见|帮忙)")
CARE = (r"主动.{0,9}(?:问|聊|过问|追[踪问]|关[怀心照]|跟进|打扰|打听|理我|联系|联络|来找|找我|来看看|检查|提醒)|"
        r"(?:问|打听|关心|聊|过问|问候|追问|询问|了解|关照).{0,7}(?:近况|过得|怎么样|如何|好不好|最近|我的情况|进展)|"
        r"(?:时不时|偶尔|隔.{0,5}天|有空).{0,4}(?:问|找我)|回访|关怀|跟进|关心我|问候我|打扰我|主动性追问")
CUE = r"我(?:要|想|希望|同意|允许|授权|的要求)|麻烦|请|你|能|可|别|不|主动|只|给我|默认|回复|答复|记住|需要|直接|保持"
NEGATOR = re.compile(NEG)


def address(s):
    if m := re.search(BEFORE,s):
        raw = m[1]
    elif m := re.search(ADDRESS+r"(.+)",s):
        raw = m[1]
    else:
        return ""
    if NEGATOR.search(s[max(0,m.start()-5):m.start()]):
        return ""
    if raw.startswith("‹"):
        return raw.partition("›")[0][1:]
    raw = re.sub(r"^一声","",raw)
    val = re.split(r"就(?:行|好|行了|够|可以|用|成)|即可|好吗|可以吗|(?=吧$|哦$|呀$|啦$|哈$)|并且|同时|然后|"
                   r"从现|仅限|只限|仅此|为止|直到|有效期|只在|只到|这条|这次|本轮|以后|长期|一直|请记|今天|今晚|时限",raw)[0]
    if not re.fullmatch(r"[\w· -]{1,18}",val) or re.match(
            r"去|来|做|说|把|给|拿|打|别|不|用|帮|吃|喝|买|听|写|回答|早点|起床|出去|回来|"
            r"哪个|谁|这个|默认|日常|常规|长期|刚刚的|以前的|之前的|刚才的|原来|什么|原先|怎么|那个|这样|那样|为|是",val):
        return ""
    return val


def values(s):
    if re.match(r"(?:以前|从前|曾经|前阵子|有一次|当年|当初|那次|之前|昨天)(?:我)?(?:请|叫|让|说|想|希望|要求)",s):
        return {}
    if re.search(r"收到|接到|看到|读到|听见|听到|见到|读了|看见|翻到|从前|说过|以前|"
                 r"写过|那时|曾经|当年|曾说|昨天",s) and not re.search(r"现在|今天|从今|以后|请你|给我|我想",s):
        return {}
    if re.search(r"(?:调查|询问|了解|讨论|记录|研究|确认).{0,7}(?:是否|能否|同不同意)",s):
        return {}
    if re.search(r"照旧|不[改变动]|保留|留着|原样|维持|保持原|以前那样",s) and not re.search(r"改[为成用]|换[成为]|仍然",s):
        return {}
    if name := address(s):
        return {"name":name}
    result = {}
    if re.search(SHORT,s):
        result["length"] = "short"
    if re.search(LONG,s) and not re.search(r"(?:别|不|无须|无需).{0,5}(?:展开|细说|详细|长篇|写长|太长)",s):
        result["length"] = "long"
    if m := re.search(ADVICE,s):
        negate = NEGATOR.search(s[max(0,m.start()-8):m.start()+1])
        result["support"] = "listen" if negate or re.search(r"(?:不|别).{0,7}(?:建议|办法|方案|主意|支招)",s) else "advice"
    elif re.search(LISTEN,s.replace("打听","询问")):
        result["support"] = "listen"
    if re.search(CARE,s):
        no = NEGATOR.search(re.sub(r"不(?:必|用|需要)?等我|不妨", "",s))
        if no or re.search(CUE,s):
            result["care"] = "deny" if no else "allow"
    return result


CLEAR = r"清(?:空|掉|除|理)|删[除掉去]|抹[掉去]|忘[掉记]|移除|不再保留|一并删|全删|统统删|全撤|全部取消|全部作废"
UNDO = r"撤[销回消掉下]|收回|取消|作废|反悔|退回|还原|改回|恢复(?:至|到)?(?:原|先|以前|旧|上|之|前)|回到原"
TOPIC = r"设置|约定|规则|指令|要求|偏好|安排|限定|修改|更改|变更|变动|例外|授权|许可|默认|规矩|调整|那条|这条|临时"
HOLD = r"不动|保留|不改|照旧|留着|别动|维持|不变|不受影响"
UNDO_NEG = r"(?:别|不(?:要|用|想|打算)?|无需|不必).{0,4}(?:删|撤|清|取消|收回|作废)"
TIMED = r"限时|临时|时限|今天|今日|明天|今晚|钟头|分钟|小时|到期|例外"
DEFAULT = r"永久|长期|默认|常规|日常|长久|平常|平时"


def topics(s):
    return {k for k,v in ABOUT.items() if re.search(v,s)}


def withdrawal(clauses, rows):
    request = "，".join(c for c in clauses if not re.search(HOLD,c))
    target = topics(request)
    clear = bool(re.search(CLEAR,request))
    if not clear and not re.search(UNDO,request):
        return None
    if re.search(UNDO_NEG,request) or not (target or re.search(TOPIC,request)):
        return None
    if re.search(r"(?:过|再过|明天|后天|到期|届时|之后|自动|一到).{0,10}(?:恢复|还原|作废|回到)",request):
        return None
    if not target and clear and re.search(r"所有|全部|全体|一切|统统",request):
        target = set(ABOUT)
    possible = [(i,k) for i,(k,v,end) in enumerate(rows)
                if not target or k in target]
    if not clear:
        scope = True if re.search(TIMED,request) else False if re.search(DEFAULT,request) else None
        if scope is not None:
            possible = [(i,k) for i,k in possible if bool(rows[i][2])==scope]
    if not possible:
        return False
    target = target or {possible[-1][1]}
    pop = {k:i for i,k in possible if k in target}
    rows[:] = [r for i,r in enumerate(rows) if r[0] not in target or (not clear and i!=pop.get(r[0]))]
    return True


def interpret(groups, clock, previous, rows):
    """Bind shared prefixes and postfix scopes, then resolve explicit references."""
    acknowledged, updates, prior_scope = False, [], None
    one, latest = {}, {}
    pending_repair = False
    for clauses in groups:
        whole = "，".join(clauses)
        if updates and re.search(CLEAR+"|"+UNDO,whole):
            acknowledged |= apply_changes(rows,updates,one,latest,clock)
            updates.clear()
        action = withdrawal(clauses,rows)
        if action is not None:
            acknowledged |= action
            if action:
                latest.clear()
            clauses = [c for c in clauses if not re.search(CLEAR+"|"+UNDO+"|"+HOLD,c)
                       and not re.search(r"^关于|^至于|^针对|(?:权限|设置|规则|安排|变动|修改)$",c)]
            if not clauses:
                continue
        repair = pending_repair or bool(re.search(REPAIR,whole))
        changes, scope = [], prior_scope
        for clause in clauses:
            if re.search(HOLD,clause) and not re.search(r"仍然|继续|保持原|保持不变",clause):
                continue
            local = window(clause,clock)
            vals = values(clause)
            if local is not None:
                scope = local
                if not vals:
                    for event in changes:
                        if event[2] is None:
                            event[2] = scope
            for k,v in vals.items():
                changes.append([k,v,scope,repair])
        pointed = re.search(REF,whole) and re.search(r"设|改|记|存|按|就|照|沿用|续|用|作为|到|保持|固定|有效|当作",whole)
        if not changes and scope is not None and not re.search(HOLD,whole):
            if updates and (pointed or re.search(DURABLE+"|"+TIMED+"|"+ONCE,whole)):
                for change in updates:
                    if change[2] is None:
                        change[2] = scope
            elif pointed:
                named = topics(whole)
                changes.extend([[k,v,scope,repair] for k,v in previous.items() if not named or k in named])
        pending_repair = repair and not changes
        prior_scope = scope if not changes and not updates else None
        updates.extend(changes)
    acknowledged |= apply_changes(rows,updates,one,latest,clock)
    return latest, one, acknowledged


def apply_changes(rows, updates, one, latest, clock):
    """Deduplicate paraphrases in a group while preserving the last uttered order."""
    changes = {}
    for k,v,end,repair in updates:
        changes.pop((k,end),None)
        changes[k,end] = (v,repair)
    for (k,end),(v,repair) in changes.items():
        latest[k] = v
        if end in (None,TURN):
            one[k] = v
            continue
        if end and datetime.fromisoformat(end)<=clock:
            continue
        if repair:
            for j in range(len(rows)-1,-1,-1):
                if rows[j][0]==k and bool(rows[j][2])==bool(end):
                    rows.pop(j)
                    break
        rows.append([k,v,end])
    return any(repair for _,repair in changes.values())


class Tracker:
    """The file keeps only ordered, unexpired grants, including still-restorable defaults."""
    def __init__(self):
        self.home = TemporaryDirectory(prefix="language-replay-")
        self.file = Path(self.home.name)/"grants.json"
        self.previous = {}

    def close(self):
        self.previous.clear()
        self.home.cleanup()

    def step(self, text: str, now: str, new_session: bool):
        if new_session:
            self.previous.clear()
        clock = datetime.fromisoformat(now)
        rows = json.loads(self.file.read_text("utf-8")) if self.file.exists() else []
        rows = [r for r in rows if not r[2] or datetime.fromisoformat(r[2])>clock]
        self.previous,one,ack = interpret(authored(text),clock,self.previous,rows)
        self.file.write_text(json.dumps(rows,ensure_ascii=False),encoding="utf-8")
        base = {k:v for k,v,end in rows if not end}
        timed = {k:dict(value=v,until=end) for k,v,end in rows if end}
        active = {**base,**{k:d["value"] for k,d in timed.items()},**one}
        return dict(active=active,base=base,timed=timed,corrected=ack)


def factory():
    return Tracker()
