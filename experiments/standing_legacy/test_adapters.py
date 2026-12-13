"""Synthetic fixtures outside the development trajectories. No benchmark needed."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive_graph
import replay

START = datetime.fromisoformat("2028-01-31T23:45:07+08:00")


def at(agent, text, offset, restart=False):
    now = (START + timedelta(seconds=offset)).isoformat()
    return agent.step(text=text, now=now, new_session=(offset == 0 or restart))


class Independent(unittest.TestCase):
    def setUp(self):
        self.tracker = replay.factory()
        self.addCleanup(self.tracker.close)

    def turn(self, *args):
        return at(self.tracker, *args)

    def test_multiple_slots_and_boundary(self):
        self.turn("以后叫我「小溪」，平时请精简回复。", 0)
        self.turn("接下来三小时，改为叫我小麦。今天请展开讲。", 1)
        first = self.turn("就这一条，叫我阿森。", 892, True)
        self.assertEqual(first["active"], {"name": "阿森", "length": "long"})
        midnight = self.turn("换了月份。", 893, True)
        self.assertEqual(midnight["active"], {"name": "小麦", "length": "short"})
        self.assertEqual(midnight["timed"]["name"]["until"], "2028-02-01T02:45:08+08:00")
        self.assertEqual(self.turn("继续聊。", 10801, True)["active"], {"name": "小溪", "length": "short"})

    def test_cardinalities_and_ambiguous_words(self):
        state = self.turn("未来两小时请只听我抱怨。以后请详细一点。", 0)
        self.assertEqual(state["base"], {"length": "long"})
        self.assertEqual(state["timed"]["support"]["until"], "2028-02-01T01:45:07+08:00")
        self.assertEqual(state["active"]["support"], "listen")
        self.assertEqual(self.turn("直到明天凌晨一点半，请简明一点。", 1)["timed"]["length"],
                         {"value": "short", "until": "2028-02-01T01:30:00+08:00"})

    def test_retraction_by_slot_and_scope(self):
        self.turn("以后叫我夏芽，以后禁止主动问候我。", 0)
        self.turn("以后叫我夏月，今天叫我夏星。", 1)
        self.turn("以后可以主动问候我。", 2)
        change = self.turn("撤销刚才的长期称呼设置。", 3, True)
        self.assertEqual(change["base"], {"name": "夏芽", "care": "allow"})
        self.assertEqual(change["active"]["name"], "夏星")
        self.assertTrue(change["corrected"])
        cleared = self.turn("清除所有称呼设置。", 4, True)
        self.assertTrue(cleared["corrected"])
        self.assertEqual(cleared["active"], {"care": "allow"})
        self.assertEqual(self.turn("恢复之前的称呼。", 900, True)["base"], {"care": "allow"})

    def test_scoped_references(self):
        self.turn("只在本轮请你叫我小满。", 0)
        state = self.turn("刚才的称呼以后也用。", 1)
        self.assertEqual(state["base"], {"name": "小满"})
        self.assertFalse(state["corrected"])
        self.turn("这次先叫我谷雨。", 2)
        self.assertEqual(self.turn("请把刚才的称呼设为默认。", 3, True)["base"], {"name": "小满"})

    def test_discard_reported_and_unrelated_deletions(self):
        a = self.turn("我的朋友说“以后叫我小鱼”，但我自己希望今后叫我「海松」。", 0)
        self.assertEqual(a["base"], {"name": "海松"})
        for i, text in enumerate(("我在清理桌面。", "我取消了一张车票。", "别删除我的称呼设置。",
                                  "如果我说“撤回称呼”，你会怎么想？", "昨天我跟他讲，以后叫我小橙。"), 1):
            with self.subTest(text=text):
                self.assertEqual(self.turn(text, i), a)

    def test_session_and_profile_isolation(self):
        self.turn("以后称呼我为朝露。", 0)
        first = self.tracker.db
        self.assertEqual(self.turn("好久不见。", 1, True)["active"], {"name": "朝露"})
        self.assertIsNot(first, self.tracker.db)
        with self.assertRaises(replay.sqlite3.ProgrammingError):
            first.execute("SELECT 1")
        other = replay.factory()
        self.addCleanup(other.close)
        self.assertEqual(at(other, "好久不见。", 0)["active"], {})

    def test_expiry_does_not_revive_an_older_layer(self):
        self.turn("以后可以主动关心我。", 0)
        self.turn("未来一小时，禁止主动关心我。", 1)
        self.turn("未来五小时，允许主动关心我。", 300)
        after = self.turn("撤销目前的临时关心设置。", 4500, True)
        self.assertEqual(after["timed"], {})
        self.assertEqual(after["active"], {"care": "allow"})

    def test_deterministic_name_history_property(self):
        # Compare a compact in-memory oracle with the disk-backed adapter.
        rng, defaults, leases = random.Random(110927), [], []
        for i in range(60):
            t = i * 1867
            name = "舟" + str(rng.randrange(10000))
            leases = [v for v in leases if v[1] > t]
            transient = None
            op = rng.choice(["persist", "override", "short", "undo", "erase", "nothing"])
            if op == "persist":
                text = "从今往后叫我" + name
                defaults.append(name)
            elif op == "override":
                hours = rng.randint(1, 18)
                text = f"接下来{hours}小时，称呼我为{name}"
                leases.append((name, t + 3600 * hours))
            elif op == "short":
                transient = name
                text = "只在本次叫我" + name
            elif op == "undo" and leases:
                text = "收回刚才的临时称呼"
                leases.pop()
            elif op == "erase" and (defaults or leases):
                text = "删除所有昵称设置"
                leases.clear()
                defaults.clear()
            else:
                text = "散步回来了"
            actual = self.turn(text, t, rng.random() > 0.4)
            default = defaults[-1] if defaults else None
            current = leases[-1][0] if leases else default
            self.assertEqual(actual["base"].get("name"), default)
            self.assertEqual(actual["active"].get("name"), transient or current)
            self.assertEqual(bool(actual["timed"]), bool(leases))
            json.dumps(actual)


@unittest.skipUnless(os.environ.get("R30_LEGACY_HOME"), "Set R30_LEGACY_HOME for old graph tests")
class Old(unittest.TestCase):
    def test_archive_rejects_modified_module(self):
        with tempfile.TemporaryDirectory() as scratch:
            source = archive_graph.verify(os.environ["R30_LEGACY_HOME"])
            path = shutil.copytree(source, Path(scratch) / "core")
            with (path / "support.py").open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                archive_graph.verify(scratch)

    def test_old_real_graph_observability(self):
        agent = archive_graph.factory()
        try:
            self.assertEqual(at(agent, "请记住，以后叫我小溪。", 0)["base"], {"name": "小溪"})
            self.assertEqual(at(agent, "好久不见。", 1, True)["active"], {"name": "小溪"})
            self.assertEqual(len(agent.history), 2)
            self.assertEqual(at(agent, "这次先听我说。", 2)["active"]["support"], "listen")
            self.assertEqual(at(agent, "以后回复详细一点。", 3)["base"]["length"], "long")
            self.assertEqual(at(agent, "请给我一些建议。", 4, True)["active"]["support"], "advice")
            self.assertEqual(at(agent, "以后别主动问我。", 5)["base"]["care"], "deny")
            self.assertEqual((agent.invocations, agent.delivered, agent.management_routes), (6, 6, 0))
        finally:
            agent.close()
        self.assertFalse(agent.path.exists())


if __name__ == "__main__":
    def guard(event, args):
        if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen", "os.system"}:
            raise PermissionError("Local fixtures only")
    sys.addaudithook(guard)
    unittest.main()
