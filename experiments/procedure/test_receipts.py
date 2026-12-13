"""No model or private data. The simulated server only implements poll."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilot_live as live


class Tests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)/"row.json"
        self.server=Mock()
        self.server.poll.return_value=None
        self.result=dict(arm="gradient",scenario="case",http=[])
        self.call=patch.object(live,"run_one",return_value=self.result)
        self.mock=self.call.start()
        self.addCleanup(self.call.stop)

    def checkpoint(self):
        return live.checkpoint(self.path,None,None,self.server,"case",[],"gradient")

    def test_single_attempt(self):
        self.assertEqual(self.checkpoint(),self.result)
        self.assertEqual(self.checkpoint(),self.result)
        self.mock.assert_called_once()

    def test_unknown_status(self):
        self.mock.side_effect=RuntimeError("loss before write")
        with self.assertRaisesRegex(RuntimeError,"loss"):
            self.checkpoint()
        with self.assertRaisesRegex(RuntimeError,"Unresolved"):
            self.checkpoint()
        self.mock.assert_called_once()

    def test_server_lost(self):
        self.server.poll.side_effect=[None,1]
        with self.assertRaisesRegex(RuntimeError,"recorded separately"):
            self.checkpoint()
        self.assertEqual(json.loads(self.path.with_suffix(".interrupted").read_bytes()),self.result)
        with self.assertRaisesRegex(RuntimeError,"Unresolved"):
            self.checkpoint()
        self.mock.assert_called_once()

    def test_legacy_partial(self):
        for suffix in (".writing",".interrupted",".pending"):
            with self.subTest(suffix=suffix):
                old=self.path.with_suffix(suffix)
                old.touch()
                with self.assertRaisesRegex(RuntimeError,"Unresolved"):
                    self.checkpoint()
                old.unlink()
        self.mock.assert_not_called()

    def test_export(self):
        category=live.numeric([dict(http=200,functions=["think","name-from-raw","another"])])
        self.assertEqual(category["functions"],{"think":1,"other":2})


if __name__=="__main__":
    unittest.main()
