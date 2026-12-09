import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class MusicSessionTests(unittest.TestCase):
    def test_only_the_conversation_that_picked_a_song_can_replay_it(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        # Player commands run locally. A model connection is never needed.
        with patch.dict(os.environ, OPENAI_MODEL="music-session-test", OPENAI_BASE_URL="http://127.0.0.1:1/v1"):
            first, second = (AppTest.from_file(str(app), default_timeout=20).run() for _ in range(2))

            def last_reply(page):
                self.assertFalse(page.exception)
                return page.session_state["history"][-1].content

            def send(page, text):
                page.chat_input[0].set_value(text).run()
                return last_reply(page)

            first.button(key="topic_1").click().run()
            self.assertEqual(last_reply(first), "你想听哪一首？")
            self.assertIn("帕萨卡利亚", send(first, "帕萨卡利亚"))

            second.button(key="topic_1").click().run()
            self.assertEqual(last_reply(second), "你想听哪一首？")
            self.assertEqual(send(second, "再放一遍"), "你想听哪一首？")
            self.assertIsNone(second.session_state["selected_recording"])

            self.assertEqual(send(first, "放首歌吧。"), "你想听哪一首？")
            self.assertIsNone(first.session_state["player_message"])
            self.assertIn("帕萨卡利亚", send(first, "再放一遍"))
            first.button(key="new_chat").click().run()
            self.assertEqual(send(first, "再放一遍"), "你想听哪一首？")
