"""Exercise the input gate without fetching or fitting provider data."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / 'examples/health-study'
spec = importlib.util.spec_from_file_location('study', ROOT/'reproduce.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class StudyTests(unittest.TestCase):
    def test_input_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            records = []
            for i in range(32):
                path = base/str(i)
                path.write_bytes(b'abc')
                records.append(dict(local_path=path.name, bytes=3,
                                    sha256=hashlib.sha256(b'abc').hexdigest()))
            manifest = base/'inputs.json'
            manifest.write_text(json.dumps(records))
            with patch.object(study, 'INPUTS', manifest):
                self.assertEqual(study.verify_inputs(base), records)
                path.write_bytes(b'xyz')
                with self.assertRaisesRegex(SystemExit, 'SHA-256'):
                    study.verify_inputs(base)
                path.unlink()
                with self.assertRaisesRegex(SystemExit, 'Missing'):
                    study.verify_inputs(base)

    def test_provider_inventory(self):
        records = json.loads(study.INPUTS.read_text())
        self.assertEqual(sum(item['bytes'] for item in records), 818829975)
        self.assertEqual(len({item['local_path'] for item in records}), 32)
        for item in records:
            self.assertRegex(item['sha256'], '^[0-9a-f]{64}$')
            self.assertTrue(item['local_path'].startswith('data/raw_large/'))
