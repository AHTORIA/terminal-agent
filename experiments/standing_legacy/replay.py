"""Independent Chinese rule-based slot tracker with ordered, expiring SQLite changes.

The public interface receives current text, clock and a session boundary only. No
product imports, generators, case IDs, external services or static case tables.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory


# Explicit speech attribution. Keep quoted forms of address, but never treat a
# quoted instruction as a command. An unambiguous first-person clause can resume.
_OTHER = re.compile(
    r"(?:她|他们?|对方|旁人|别人|朋友|同学|同事|室友|老师|家人|亲戚|邻居|父母|妈妈|爸爸|哥|姐|弟|妹|"
    r"角色|主人公|主角|作者|小说|剧本|电影|群里|客户|队友|小(?!时|心|事)[\u4e00-\u9fff])"
    r".{0,12}?(?:说|讲|写|喊|问|告诉|提到|要求|希望|转达|坚持|建议|想让|让我)|"
    r"(?:(?:我)?(?:曾|以前|昨天|上回|过去|之前|当时).{0,6}?(?:说过|告诉过|要求过)|"
    r"我(?:对|向|跟).+?(?:说|讲)|(?:原文|原话|台词|转述|引用|复述|示例|例句|举例|比如|例如))"
)
_IF = re.compile(r"假[如使设]|倘若|如果|万一|要是|比方|打个比方|假装|扮演|设想|并非要求|不是让你|我没(?:有)?让你")
_SELF = re.compile(r"^(?:至于|但是?|不过|而|可是|实际上|反过来|我说的是)?(?:我本人|我自己|我的要求|我的意思|我(?:现在)?(?:希望|想让|要你|请你)|请你|对我来说)")
_NAMING = r"(?:叫我|喊我|唤我|称我(?:为)?|称呼我(?:为)?|(?:我的?)?(?:称呼|昵称|名字|名号)(?:改为|换成|改成|定为|用|是|叫))"
_QUOTE = re.compile(r"""“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|'[^']*'|《[^》]*》""")
_END = re.compile(r"[。！？!?；;\n]")
_DURABLE = re.compile(r"以后|今后|往后|从今|从(?:现在|明天|今天)起|自此|一直|每(?:回|次|条)|一律|始终|默认|"
                      r"长期|永久|常规|常态|平时|通常|日常|记住|记下来|存下|保存|下回也|下次也")
_ONCE = re.compile(r"(?:这|本)(?:一)?(?:回|轮|次|句|条|段|个回答|个回复)|当前(?:轮|回复)|"
                   r"仅此|只此|只(?:限)?一(?:次|轮|句)|这次就好|就现在")
_REFER = re.compile(r"(?:刚刚|刚才|上[一]?)(?:我|那|这|的|刚)?(?:一?[条轮句次回]|说的|提的|要求|这样|那样|这种|方式|那个|的)|"
                    r"(?:照|按|就用|沿用)(?:我)?(?:刚才|刚刚|上回|前面|上面|刚说的|这样|这个|这种|那个|那样)")
_DELETE = re.compile(r"删除|删掉|清[空除掉]|抹[掉去]|忘掉|忘记|移除|不要再记|不再保留|清理")
_UNDO = re.compile(r"撤[回销]|作废|收回|取消|撤掉|反悔|退回|回到|恢复(?:到)?(?:原|先|以|上|之|前)|改回|还原")
_CORRECT = re.compile(r"更正|纠正|纠错|修正|改正|(?:说|写|记|弄|搞|听|理解|认)错|口误|有误|不对[，,]|不是.{1,24}而是")
_LEASE = re.compile(r"临时|限时|今天|明天|今日|今晚|小时|钟头|分钟|到期|时限")
_SETTING = re.compile(r"设置|偏好|要求|指令|约定|默认|规则|授权|许可|变更|本轮|这条|刚才那[一]?[条次]|上一次修改")
_TOPIC = {
    "support": r"支持|倾听|听我|倾诉|建议|陪伴方式|主意|办法|支招|解决方案",
    "care": r"主动|关怀|关心|跟进|问候|追问|询问|近况|过得|打扰",
    "name": r"昵称|名字|称[呼谓]|叫法|叫我|喊我|名号",
    "length": r"长短|长度|字数|篇幅|简[短洁]|详细|详略|展开|精简|繁简",
}
_CN = "零一二三四五六七八九"
_NUM = r"(?:\d{1,3}|[零〇一二三四五六七八九十两]{1,3})"
_DURATION = re.compile(rf"({_NUM})\s*(?:个)?(半)?\s*(小时|钟头|分钟|天)")
_CLOCK = re.compile(rf"(?:(凌晨|上午|早上|下午|晚上|傍晚|中午))?({_NUM})(?:[:：](\d\d)(?:[:：](\d\d))?|[点时](半|一刻|三刻|{_NUM}分?)?)")
_NEG = r"(?:别|不要|不用|不必|不想|不希望|不许|不愿|不需(?:要)?|无需|禁止|不准|停止|不再|请勿|不要再|不可以|不允许)"


def numeral(token):
    token = token.replace("两", "二").replace("〇", "零")
    if token.isdigit():
        return int(token)
    if token.count("十") == 1:
        a, b = token.split("十")
        return 10 * (numeral(a) if a else 1) + (numeral(b) if b else 0)
    if "十" in token:
        return 0
    return int("".join(str(_CN.index(c)) for c in token))


def deadline(text, now):
    """Absolute half-open expiration, resolved relative to the supplied local clock."""
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if (clock := _CLOCK.search(text)) and (clock[3] or clock[1] or re.search(
            r"(?:到|至|截止|截至|晚上|今晚|中午|午后|今天|白天|明天|今早)$", text[:clock.start()])
            or re.match(r"钟?(?:之前|以前|前|为止)", text[clock.end():])):
        period, raw, minute, second, spoken = clock.groups()
        h, m, s = numeral(raw), int(minute or 0), int(second or 0)
        if period in ("下午", "晚上", "傍晚", "中午") and h < 12:
            h += 12
        if spoken:
            quarters = {"一刻": 15, "半": 30, "三刻": 45}
            m = quarters[spoken] if spoken in quarters else numeral(spoken.rstrip("分"))
        if h <= 23 and m <= 59 and s <= 59:
            return midnight + timedelta(days=int("明天" in text[:clock.start()]), hours=h, minutes=m, seconds=s)
        if h == 24 and not (m or s):
            return midnight + timedelta(days=1)
    if span := _DURATION.search(text):
        num, half, unit = span.groups()
        amount = numeral(num) + (0.5 if half else 0)
        if unit == "天":
            return midnight + timedelta(days=amount)
        return now + timedelta(minutes=amount * (60 if unit in ("小时", "钟头") else 1))
    if "半小时" in text:
        return now + timedelta(minutes=30)
    if re.search(r"(?:今(?:天|日)?(?:和|跟|与|、|到|及|加上)?明(?:天|日)?)|(?:至|到|含)明天|今明两天", text):
        return midnight + timedelta(days=2)
    if re.search(r"今[日天晚夜]|这一[整]?天|当天|次日零点|午夜", text):
        return midnight + timedelta(days=1)


def scope(clause, now):
    """Return None for no cue, empty string for permanent, '*' for one reply."""
    if re.search(r"不变|保留|照旧|保持原", clause) and not re.search(r"改(?:为|成)|改用|换成", clause):
        return None
    if re.search(r"不(?:要|用|必)?(?:记住|保存|长期记录|存档)|别(?:保存|记住|存档)", clause):
        return "*"
    if _ONCE.search(clause) and not (_REFER.search(clause) and _DURABLE.search(clause)):
        return "*"
    if _DURABLE.search(clause) and re.search(r"默认|长期|永久|从今天起|今后|以后", clause):
        return ""
    if end := deadline(clause, now):
        return end.isoformat(timespec="seconds")
    if _DURABLE.search(clause):
        return ""
    return None


def authored(text):
    def quote(m):
        before = m.string[:m.start()].rstrip(" ：:")
        if re.search(_NAMING + "$", before):
            return m[0]
        return " "
    for sentence in _END.split(_QUOTE.sub(quote, text)):
        direct, other = [], False
        sentence = re.sub(r"(?:但(?:是)?|不过|可是|而)(?=我|请你|对我)", "，", sentence)
        for fragment in re.split(r"[,，]", sentence):
            clause = fragment.strip()
            if not clause:
                continue
            if _IF.search(clause) or _OTHER.search(clause):
                other = True
                continue
            if _SELF.search(clause):
                other = False
            if not other and not re.search(r"(?:还记得|记不记得|记得我|有没有说过|是不是|能否解释|怎么理解)", clause):
                direct.append(clause)
        if direct:
            yield direct


def values(clause):
    result = {}
    # Treat names as verb arguments. Do not classify their free text as a preference.
    if match := re.search(_NAMING + r"\s*[:：]?\s*(.+)", clause):
        name = match[1].strip()
        if token := _QUOTE.match(name):
            name = token[0][1:-1]
        else:
            name = re.split(r"(?:就好|就行|就可以|即可|吧$|哦$|呀$|啦$|就够了|并且|同时|并请|然后)", name)[0]
        if (0 < len(name.strip()) <= 32 and not re.search(_NEG+r".{0,5}$", clause[:match.start()])
                and not re.search(r"什么|哪个|哪种|谁|以前的|原来的", name)):
            result["name"] = name.strip()
        clause = clause[:match.start()]
    if re.search(r"简短|简洁|精简|简练|简明|简要|从简|简略|少说|简[单短]点|短[一两]?点|短[一几]?句|"
                 r"短回复|别(?:太|那么)?长|言简意赅|一句话|少写|不要展开|别展开|长话短说|不要长篇|"
                 r"(?:回复|答复|回应|回答).{0,5}(?:短些|短一点|精炼|简约)", clause):
        result["length"] = "short"
    if re.search(r"详细|详尽|细[说讲]|多[说写讲]一?点|展开|说细|讲细|长[一两]?点|长回复|详述|细致|"
                 r"(?:回复|回答|讲|解释|说).{0,5}(?:具体一?点|长些|多几句)|(?:说|讲)得?细", clause):
        if not re.search(_NEG + r".{0,5}(?:详细|展开|细[说讲]|长[一点])", clause):
            result["length"] = "long"
    if re.search(_NEG + r".{0,7}(?:给.*?建议|建议|出主意|支招|办法|方案|指点|解决)", clause):
        result["support"] = "listen"
    elif re.search(r"给.{0,9}(?:建议|主意|办法|方案|点子|思路|意见|对策)|听.{0,6}(?:建议|办法|方案|意见)|"
                   r"提.{0,5}建议|出(?:个|点)?主意|支(?:个|点)?招|帮我想|提供.{0,8}(?:办法|方案)|"
                   r"想(?:听|要).{0,6}(?:建议|办法)|说说.{0,4}(?:怎么办|怎么做)|直接建议", clause):
        result["support"] = "advice"
    elif re.search(r"听我(?:把.{0,12})?(?:说|讲|倾诉|吐槽|聊|诉说|抱怨|发泄)|"
                   r"(?:安静|只|光|先|默默).{0,5}(?:听|倾听)|陪着?我就(?:好|够)|当.{0,3}听众|"
                   r"我想(?:倾诉|说说|吐槽)|只要你听", clause):
        result["support"] = "listen"
    if re.search(r"主动.{0,8}(?:问|聊|找|联系|过问|关怀|关心|关照|跟进|打听|打扰)|"
                 r"问.{0,7}(?:近况|过得|怎么样|好不好|我的情况)|跟进|关心我|关怀|追问|问候我|打扰我", clause):
        result["care"] = "deny" if re.search(_NEG, clause) else "allow"
    return result


def topics(text):
    return [slot for slot, pattern in _TOPIC.items() if re.search(pattern, text)]


class Tracker:
    def __init__(self):
        self.temp = TemporaryDirectory(prefix="standing-replay-")
        self.path = Path(self.temp.name) / "profile.db"
        self.db = None
        self.previous = {}

    def open(self):
        if self.db is not None:
            self.db.close()
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.execute("CREATE TABLE IF NOT EXISTS prefs (seq INTEGER PRIMARY KEY, slot TEXT, value TEXT, until TEXT)")
        self.previous.clear()

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        self.previous.clear()
        self.temp.cleanup()

    def rows(self):
        return list(self.db.execute("SELECT seq,slot,value,until FROM prefs ORDER BY seq"))

    def withdraw(self, text, erase):
        """Resolve the operation against the latest still-applicable changes."""
        slots = topics(text)
        if not slots and not _SETTING.search(text):
            return False
        if re.search(r"不(?:要|用|许)?(?:再)?(?:撤|删|清|取消)|别(?:撤|删|清|取消)", text):
            return False
        eligible = self.rows()
        all_slots = bool(re.search(r"(?:全部|所有)(?:的)?(?:设置|偏好|要求)", text))
        if not erase:
            if _LEASE.search(text):
                eligible = [row for row in eligible if row[3]]
            elif _DURABLE.search(text):
                eligible = [row for row in eligible if not row[3]]
        if not slots:
            if erase and all_slots:
                slots = list(_TOPIC)
            elif eligible:
                slots = [eligible[-1][1]]
        affected = False
        for slot in slots:
            if erase:
                affected |= self.db.execute("DELETE FROM prefs WHERE slot=?", (slot,)).rowcount > 0
                self.previous.pop(slot, None)
            elif choices := [row for row in eligible if row[1] == slot]:
                self.db.execute("DELETE FROM prefs WHERE seq=?", (choices[-1][0],))
                affected = True
        return affected

    def step(self, text: str, now: str, new_session: bool):
        if new_session or self.db is None:
            self.open()
        clock = datetime.fromisoformat(now)
        acknowledged = False
        one, latest = {}, {}
        with self.db:
            self.db.execute("DELETE FROM prefs WHERE until != '' AND until <= ?", (now,))
            for clauses in authored(text):
                sentence = "，".join(clauses)
                erased = bool(_DELETE.search(sentence))
                if erased or _UNDO.search(sentence):
                    actions = [c for c in clauses if _DELETE.search(c) or _UNDO.search(c)]
                    acknowledged |= self.withdraw("，".join(actions), erased)
                    clauses = [c for c in clauses if c not in actions]
                updates, current = [], None
                for clause in clauses:
                    window = scope(clause, clock)
                    changes = values(clause)
                    if window is not None:
                        current = window
                        if not changes:
                            updates = [(k, v, window if end is None else end) for k, v, end in updates]
                    for slot, value in changes.items():
                        updates.append((slot, value, current))
                if not updates and _REFER.search(sentence) and current is not None:
                    named = topics(sentence)
                    updates = [(k, v, current) for k, v in self.previous.items() if not named or k in named]
                acknowledged |= bool(_CORRECT.search(sentence) and (updates or topics(sentence) or _SETTING.search(sentence)))
                # A continuation ("listen, no advice") is one update. Preserve
                # independent durations even when the slot and value coincide.
                dedup = {(k, until): value for k, value, until in updates}
                for (slot, until), value in dedup.items():
                    latest[slot] = value
                    if until in (None, "*"):
                        one[slot] = value
                    elif not until or until > now:
                        self.db.execute("INSERT INTO prefs(slot,value,until) VALUES(?,?,?)", (slot, value, until))
            base, timed = {}, {}
            for _, slot, value, until in self.rows():
                if until:
                    timed[slot] = dict(value=value, until=until)
                else:
                    base[slot] = value
            active = {**base, **{k: v["value"] for k, v in timed.items()}, **one}
        self.previous = latest
        return dict(active=active, base=base, timed=timed, corrected=acknowledged)


def factory():
    return Tracker()
