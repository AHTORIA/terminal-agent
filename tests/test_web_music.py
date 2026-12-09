import hashlib
import unittest

from web_music import PASSACAGLIA, player_reply


class WebMusicTests(unittest.TestCase):
    def test_named_request_then_direct_listen(self):
        first = player_reply("今天想听帕萨卡利亚", None)
        self.assertIs(first.recording, PASSACAGLIA)
        second = player_reply("直接听", first.recording)
        self.assertIs(second.recording, first.recording)
        self.assertIn("▶", second.text)

    def test_shortcut_asks_for_a_title_even_after_a_previous_selection(self):
        for previous in (None, PASSACAGLIA):
            for text in ("放首歌吧。", "听首歌", "播放音乐"):
                with self.subTest(text=text, previous=previous):
                    reply = player_reply(text, previous)
                    self.assertEqual(reply.text, "你想听哪一首？")
                    self.assertIsNone(reply.recording)

    def test_replay_uses_only_the_supplied_session_selection(self):
        for text in ("再放一遍", "直接听"):
            with self.subTest(text=text):
                empty = player_reply(text, None)
                self.assertEqual(empty.text, "你想听哪一首？")
                self.assertIsNone(empty.recording)
                self.assertIs(player_reply(text, PASSACAGLIA).recording, PASSACAGLIA)

    def test_answering_the_picker_with_just_a_title(self):
        for title in ("帕萨卡利亚", "《Passacaglia》"):
            self.assertIsNone(player_reply(title, None))
            self.assertIs(player_reply(title, None, choosing=True).recording, PASSACAGLIA)
        self.assertIsNone(player_reply("我们先聊点别的", None, choosing=True))
        self.assertIsNone(player_reply("直接听", PASSACAGLIA, choosing=True).recording)
        self.assertIs(player_reply("再放一遍", PASSACAGLIA, choosing=True).recording, PASSACAGLIA)

    def test_unavailable_song_does_not_recommend_a_substitute(self):
        reply = player_reply("播放《另一首曲子》", PASSACAGLIA)
        self.assertIsNone(reply.recording)
        self.assertNotIn(PASSACAGLIA.title, reply.text)

    def test_music_discussion_and_mixed_intents_stay_in_graph(self):
        for text in ("不要放帕萨卡利亚", "他说“直接听”是什么意思？", "我想听你讲讲帕萨卡利亚",
                     "我明天考高数，好紧张，放首歌吧", "播放《帕萨卡利亚》是什么意思？"):
            with self.subTest(text=text):
                self.assertIsNone(player_reply(text, PASSACAGLIA))

    def test_aliases_resolve_to_shipped_recording(self):
        for text in ("请播放《Passacaglia》", "我想听帕萨卡里亚"):
            with self.subTest(text=text):
                self.assertIs(player_reply(text, None).recording, PASSACAGLIA)
        digest = hashlib.sha256(PASSACAGLIA.path.read_bytes()).hexdigest()
        self.assertEqual(digest, "3ea3514fa27a0dfcf463684ee0d79439a29dee5c91abea0c6c2d3f3b372c299c")
