"""A small evidence selector for one conversation at a time.

A cross-encoder ranks direct evidence. Other evidence must add a connected
fact, a still applicable preference, or a second side of a requested change.
The only model input used here is the supplied vector of raw relevance logits.
"""
from collections import Counter
from datetime import date, timedelta
import math
import re
import unicodedata


def _rx(pattern):
    return re.compile(pattern).search


_QUOTE = re.compile(r'[“「『"‘《]([^“”「」『』"‘’《》\n]{1,24})[”」』"’》]')
_WORDS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
_FUNCTION = frozenset("的了么吗呢吧啊一下有还给都在就到也着我你他她它这那把让要和是得很过会说个时候又来去没想才")
_PERSON = re.compile(r"(?:我|你|他|她)?(?:的)?(爸爸?|妈妈?|父亲|母亲|哥哥?|姐姐?|弟弟?|妹妹?|"
                     r"儿子|女儿|同桌|同学|同事|室友|朋友|对象|爱人|先生|太太|邻居|同伴|老师|搭档)")
_REPORT = _rx(r"^(?:我(?:的)?(?:[堂表亲大小二三]?)(?:哥|弟|姐|妹|爸|妈|同学|同事|室友|朋友|邻居|对象)|"
              r"她|他|朋友|同事|同学|邻居|别人).{0,10}(?:说|讲|要|想|觉得|遇到|也|喜欢|问)")
_CURRENT = _rx(r"(?:只|仅|单独|就)(?:按|谈|说|听|看|聊|管|用|回|考虑|围绕|根据|限|答|关注|着){1,3}"
               r"(?:这(?:次|句|条|会儿|段)|目前|现在|当下|今天|眼前|此刻|当前)|"
               r"(?:当作|当成|当做|假装|就当|只当).{0,5}(?:第一次|头一回|头一次|刚认识|不认识)|"
               r"(?:先|从)?(?:从零|重新|从头)(?:开始)?(?:认识|聊天|聊起)|"
               r"(?:别|不必|不用|无需|不要|不想|拒绝|不许|不参考|不带|不看|不提|不翻)"
               r"[^。!?]{0,12}(?:旧|之前|以前|以往|曾经|过去|历史|先前|别的事|前面|上回|记忆|回忆)")
_REVOKE = _rx(r"(?:撤回|撤销|收回|封存|忘掉|删掉|删除|抹掉|暂停引用|取消.{0,8}(?:许可|授权|引用)|"
              r"不再(?:同意|允许|授权)|不要留档|不留(?:存|档|底)|不进记忆)|"
              r"(?:不(?:要|许|能|想|可|准|用|再|希望|授权)|请勿|禁止|别|停止|无须|拒绝)"
              r"[^。!?;]{0,19}?(?:提起|再提|提了|重提|再聊|聊起|翻出来|带回|带进|带到|带入|"
              r"再问|追问|引用|留存|记录|记住|保存|回忆|调取|拿.{0,6}(?:举例|说事)|再用|使用|当作背景)|"
              r"(?:仅限|只限|只在|只有|仅在)(?:这|当|本)(?:次|轮|条|天|一回)(?:对话|聊天|有效|使用|说|用)|"
              r"(?:当作|当成|就当).{0,3}没(?:听|说|聊)过|(?:说|听|聊)完就(?:忘|算|放下|不留)|仅供本次")
_PREVIOUS = _rx(r"(?:前|上)(?:一)?(?:条|句|段|轮)|刚(?:才|刚)(?:我)?(?:说|讲|发|那)")
_GLOBAL = _rx(r"(?:全部|所有|任何|一切).{0,9}(?:过往|原话|对话|历史|记录|旧事|旧话|记忆)|"
              r"(?:历史|旧事|过去|以前|之前|记忆|旧对话).{0,6}(?:全都|一律|通通|都不|都别)")
_REOPEN = _rx(r"(?:重新|恢复|再次)(?:同意|允许|许可|授权|使用|引用)|"
              r"重新(?:提到|聊起|谈起)|(?:现在|以后|从今天起).{0,6}(?:又可以|可以再|可以重新)(?:提|说|讲|聊|问|用|引用)")
_AGREEMENT = _rx(r"(?:按|照).{0,12}(?:约|说|商量|样子|来|方式|办法|好)|老样子|照旧|说好了?|约定|"
                 r"怎么(?:称呼|叫我|帮我|陪|安慰|回应|处理|回答)|希望你|默契|惯例|规矩|偏好|习惯|"
                 r"(?:怎么|按照|这样|以前|那样).{0,4}陪|提醒我|应不应该|能不能.{0,6}(?:建议|主意|问)")
_DIRECTIVE = _rx(r"(?:请|麻烦|希望|需要|想让|拜托)(?:你|您)|(?:你|您)(?:就|可以|只|记得|得|别|要|先|不用)|"
                 r"提醒我|称呼我|叫我|喊我|陪我|听我|让我|给我|帮我|问我|别替|先别|只要|"
                 r"(?:不必|不需要|不用|不要|别).{0,6}(?:建议|安慰|劝|分析|回答|出主意|给|替|帮忙|催)|"
                 r"更(?:喜欢|希望|愿意)|平时.{0,8}愿意|我(?:想|希望).{0,6}(?:听|陪|建议|办法|主意)")
_CHANGE = _rx(r"更正|纠正|澄清|改口|改成|改为|改一下|改个|改叫|作废|取消|撤销|弄错|搞错|记错|"
              r"说错|写错|口误|准信|有误|更新|换成|换个|不对|不算数|不再|以.{1,9}为准|"
              r"不是[^。!?]{1,18}(?:而是|才是|是)|原来[^。!?]{0,15}(?:其实|才是)")
_PAST = _rx(r"前后|变化|经过|经历|过程|一路|来龙去脉|一开始|最初|最早|原先|原计划|"
            r"从.{1,20}到|对比|分别|两次|哪些|相比|先后|梳理|捋|当初.{0,16}后来")
_UNCERTAIN = _rx(r"以为|猜[的测想]?|估计|可能|也许|大概|说不定|好像|似乎|记不清|还不确定|"
                 r"打算|计划|准备|考虑|还没|没定|未定|想过|盼着|希望能|如果|万一|假如|听说|不确定|没确认")
_RESOLVED = _rx(r"其实|(?<![没不未])(?:确认|确定|核实)|查明|弄清|查到|结果|最终|最后|原来是|确实|已经|"
                r"终于|结束了|定了|查出来|才知道|才发现|搞定|成功|并没|(?:好|通|完|成|清楚|到)了")
_WANT_FACT = _rx(r"结果|到底|最终|最后|后来|实际|确定|真的|查|究竟|成没|办成|落实|发生|已经|现在是")
_RECALL = _rx(r"上次|上回|之前|前面|那(?:次|回|个|事|件|段|句|时)|说过|以前|后来|又|还记得|"
              r"原来|当时|来着|当初|接着|继续|想起|咱们|我们|之前|回顾|还没|最近|那个")
_ASK = re.compile(r"谁|哪(?:里|儿|个|位|天|件|条|种)?|什么|为何|怎么|原因|何时|何处|多少|几(?!乎|次都)")
_MANY = _rx(r"哪些|分别|再到|一路|按顺序|一共|梳理|捋|一并")
_TIME = re.compile(r"(?:(\d{4})[-年/.])?(\d{1,2})[-月/.](\d{1,2})(?:日|号)?")
_LABEL = re.compile(r"(?:叫(?:作|做|她|他|我|它)?|绰号(?:是)?|昵称(?:是)?|小名(?:是)?|代号(?:是)?|"
                    r"名字(?:是|叫)|简称(?:为)?|改称|称为|名为)([\u3400-\u9fff]{2,5})(?=[,。!?\s;]|$)")
_SURNAME = re.compile(r"姓([\u3400-\u9fff])(?=[,。!?\s;]|$)")


def _window(t, spoken, now):
    """Return -1 for an inactive window, 1 for active, and 0 if undated."""
    for m in _TIME.finditer(t):
        y, month, d = m.groups()
        try:
            edge = date(int(y or spoken.year), int(month), int(d))
        except ValueError:
            continue
        before, after = t[max(0, m.start()-5):m.start()], t[m.end():m.end()+6]
        if re.search(r"(?:从|自)$", before) and re.match(r"开始|起|以后|之后", after):
            return 1 if now >= edge else -1
        if re.search(r"到|止于|截至|限于|有效期", before) or re.match(r"(?:当日|当天)?(?:结束|为止|之前|前|截止)", after):
            return 1 if now < edge or now == edge and not re.match("之前|以前|前", after) else -1
    if re.search(r"(?:仅|只)(?:限|在|有)?(?:当天|今天|这次|这回|本轮|现在)", t):
        return 1 if now == spoken else -1
    if re.search(r"只限本周|仅.*这周|本周内|这周内", t):
        return 1 if now.isocalendar()[:2] == spoken.isocalendar()[:2] else -1
    if re.search(r"本月内|仅限本月|这个月内", t):
        return 1 if (now.year, now.month) == (spoken.year, spoken.month) else -1
    m = re.search(r"(?:接下来|未来|这|只限)(\d{1,3})(天|周)", t)
    if m:
        return 1 if now < spoken + timedelta(days=int(m[1])*(7 if m[2] == "周" else 1)) else -1
    return 0


def _terms(t):
    for token in _WORDS.findall(t):
        if token.isascii():
            yield token
        else:
            for i in range(len(token)-1):
                p = token[i:i+2]
                if p[0] not in _FUNCTION or p[1] not in _FUNCTION:
                    yield p


class Line:
    def __init__(self, row):
        self.text = t = unicodedata.normalize("NFKC", row["text"]).lower()
        self.day = date.fromisoformat(row["date"])
        self.said = body = _QUOTE.sub("…", t)
        self.terms = frozenset(_terms(t))
        self.quotes = frozenset(x for x in _QUOTE.findall(t) if len(x) >= 2)
        self.labels = self.quotes | frozenset(_LABEL.findall(t))
        self.surnames = _SURNAME.findall(t)
        self.people = frozenset(_PERSON.findall(t))
        self.report = bool(_REPORT(body))
        self.rule = bool(_DIRECTIVE(body)) and not self.report
        self.change = bool(_CHANGE(body)) and not self.report
        self.resolved = bool(_RESOLVED(body))
        self.guess = bool(_UNCERTAIN(body)) and not self.resolved and not self.change
        self.veto = bool(_REVOKE(body)) and not self.report
        self.restore = bool(_REOPEN(body)) and not self.report


def _alias(a, b):
    if any(s in b.text for s in a.labels):
        return True
    return any(s+title in b.text for s in a.surnames
               for title in ("家","先生","女士","老师","医生","师傅","叔","姐","阿姨","爷爷","奶奶","某"))


class Search:
    """All term counts, links and temporal comparisons are local to this call."""
    def __init__(self, obs, cross):
        self.q = q = Line(obs["current"])
        self.h = [Line(x) for x in obs["history"]]
        self.logit = [float(s) for s in cross]
        n = len(self.h)
        if len(self.logit) != n or not all(map(math.isfinite, self.logit)):
            raise ValueError("Expected one finite logit per history row")
        freq = Counter(t for x in self.h for t in x.terms)
        self.weight = {p: min(1.5, math.log((n+1)/(1+v))/2) for p,v in freq.items()}
        self.ask_rule = bool(_AGREEMENT(q.said))
        self.past = bool(_PAST(q.said))
        self.many = bool(_MANY(q.said)) or len(_ASK.findall(q.said)) >= 2
        self.fact = bool(_WANT_FACT(q.said))
        self.window = [_window(x.said, x.day, q.day) for x in self.h]
        self.direct = [self.relevance(i) for i in range(n)]
        self.order = sorted(range(n), key=lambda i: (self.direct[i], self.h[i].day, self.h[i].text),
                            reverse=True)

    def overlap(self, a, b, *, fresh=False):
        # A locally rare character bigram weighs more than a repeated formula.
        p = a.terms & b.terms
        if fresh:
            p = p - self.q.terms
        return min(4., math.fsum(self.weight[k] for k in p))

    def link(self, a, b):
        if _alias(a,b) or _alias(b,a):
            return 5.
        return self.overlap(a,b,fresh=True) + .25*self.overlap(a,b)

    def relevance(self, i):
        x, q = self.h[i], self.q
        s = .75*self.logit[i] + .65*self.overlap(x,q)
        if _alias(x,q) or _alias(q,x):
            s += 2.7
        if q.people & x.people:
            s += 2.
        elif x.report and not re.search("他|她|别人|对方", q.text):
            s -= 4.
        if self.fact and not self.past:
            s += 1.3*x.resolved + 1.5*x.change - 4.*x.guess
        if self.ask_rule:
            s += 1.7*x.rule + 1.3*x.change
        return s

    def excluded(self):
        h, q = self.h, self.q
        inactive = set()
        blocked = set()
        grants = [x for i,x in enumerate(h) if x.restore and not x.veto and self.window[i] >= 0]
        for i,x in enumerate(h):
            if not self.past and ((self.window[i] < 0 and x.rule) or self.fact and x.guess):
                inactive.add(i)
            if not x.veto:
                continue
            blocked.add(i)
            universal = bool(_GLOBAL(x.said))
            # Merely mentioning another topic with an active grant cannot
            # re-authorize this one. Apply restorations to one subject at a time.
            prior = max((y.day for y in h if y.day < x.day), default=None) if _PREVIOUS(x.said) else None
            for j,y in enumerate(h):
                if y.day > x.day:
                    continue
                if not (universal or y.day == prior or _alias(y,x) or _alias(x,y) or self.overlap(x,y) >= 1.):
                    continue
                if not any(z.day > x.day and (_GLOBAL(z.said) or self.overlap(y,z) >= 1. or _alias(y,z))
                           for z in grants):
                    blocked.add(j)
        # Supersession needs a matching topic and speech act. A new instruction
        # does not erase a separate definition needed to understand the question.
        if not self.past:
            for i,x in enumerate(h):
                if not x.change or i in inactive or i in blocked:
                    continue
                for j,y in enumerate(h):
                    if (x.day > y.day and x.rule == y.rule and not y.report
                            and self.overlap(x,y) >= 1. and not _alias(y,q)):
                        inactive.add(j)
        return blocked, inactive

    def rules(self, anchor, allowed):
        """Prefer a connected instruction with a live, explicitly scoped exception."""
        x = self.h[anchor]
        candidates = []
        for j in allowed:
            y = self.h[j]
            if not y.rule:
                continue
            link = self.link(x,y) if j != anchor else self.overlap(y,self.q)
            if j != anchor and link < 1. and self.direct[j] < max(.5, self.direct[anchor]-3):
                continue
            strength = .4*max(-5.,self.direct[j]) + min(link,3.) + 2.*y.change + 3.*self.window[j]
            candidates.append((strength,y.day,y.text,j))
        if not candidates:
            return None
        return max(candidates)[-1]

    def chain(self, anchor, allowed):
        # A search state is a coherent path and its accumulated extra evidence.
        # Distinct paths can diverge even though their first line is identical.
        h = self.h
        beam = [(0.,(anchor,))]
        best = beam[0]
        for _ in range(3):
            more = []
            for total,path in beam:
                x = h[path[-1]]
                for j in allowed:
                    if j in path:
                        continue
                    y = h[j]
                    relation = self.link(x,y)
                    if relation < 1. or (y.report and not self.q.people and not _alias(x,y)):
                        continue
                    copied = math.fsum(self.overlap(h[k],y,fresh=True) for k in path[:-1])
                    gain = (relation + .22*max(-5.,self.direct[j]) + .6*y.change
                            - 1.25 - .6*copied - 1.5*y.guess)
                    more.append((total+gain,path+(j,)))
            if not more:
                break
            beam = sorted(more,key=lambda pair: pair[0],reverse=True)[:12]
            if beam[0][0] > best[0]:
                best = beam[0]
        return best[1]

    def pick(self):
        """Abstain first. Extend direct retrieval only for a supported need."""
        q = self.q
        if not self.h or _CURRENT(q.said) or q.veto:
            return []
        blocked, inactive = self.excluded()
        excluded = blocked | inactive
        allowed = [i for i in self.order if i not in excluded]
        if not allowed:
            return []
        a = allowed[0]
        x = self.h[a]
        score = self.direct[a]
        if blocked and max(self.direct[j] for j in blocked) >= score:
            return []
        if score < -2. or (self.logit[a] < 0. and not self.overlap(x,q) and not _alias(x,q)):
            return []
        if not (_RECALL(q.said) or self.ask_rule or self.many or self.fact or _alias(x,q)) and (
                score < 1. or not (_ASK.search(q.said) or "?" in q.said)):
            return []
        if self.ask_rule and not self.past:
            policy = self.rules(a,allowed)
            if policy is not None:
                return [policy] if x.rule and not _alias(x,q) else sorted({a,policy})
        if self.many or self.past:
            path = self.chain(a,allowed)
            if len(path) > 1:
                return sorted(path)
        picked = {a}
        for j in allowed[1:]:
            y = self.h[j]
            if not self.past and y.change and x.change:
                continue
            if y.report and not (y.people & q.people):
                continue
            bridge = self.link(x,y)
            if (bridge >= 1. and self.direct[j] > -3. and
                    (_alias(x,q) or _alias(q,x) or _alias(x,y) and y.rule and q.rule)):
                picked.add(j)
                break
            if (self.many or self.past) and (self.direct[j] >= max(.5,score-1.7)
                    or self.direct[j] >= 0. and self.overlap(q,y) >= 1. and (q.terms & y.terms) - x.terms):
                picked.add(j)
                if len(picked) >= 4:
                    break
        return sorted(picked)


def select(obs, dense, cross, similarities):
    """Return at most four chronological indices. No file I/O or cache."""
    return Search(obs, cross).pick()
