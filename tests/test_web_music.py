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

    def test_confirm_requires_context_and_unknown_title_is_not_substituted(self):
        self.assertIsNone(player_reply("直接听", None).recording)
        self.assertIsNone(player_reply("播放《另一首曲子》", PASSACAGLIA).recording)

    def test_music_discussion_and_mixed_intents_stay_in_graph(self):
        for text in ("不要放帕萨卡利亚", "他说“直接听”是什么意思？", "我想听你讲讲帕萨卡利亚",
                     "我明天考高数，好紧张，放首歌吧", "播放《帕萨卡利亚》是什么意思？"):
            with self.subTest(text=text):
                self.assertIsNone(player_reply(text, PASSACAGLIA))

    def test_aliases_and_shortcut_resolve_to_shipped_recording(self):
        for text in ("请播放《Passacaglia》", "放首歌吧。", "我想听帕萨卡里亚"):
            with self.subTest(text=text):
                self.assertIs(player_reply(text, None).recording, PASSACAGLIA)
        digest = hashlib.sha256(PASSACAGLIA.path.read_bytes()).hexdigest()
        self.assertEqual(digest, "3ea3514fa27a0dfcf463684ee0d79439a29dee5c91abea0c6c2d3f3b372c299c")
