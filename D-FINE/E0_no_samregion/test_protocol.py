"""Dependency-free checks; they do not assert any ML runtime behavior."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

protocol, summary = load('protocol'), load('summarize')


class ProtocolTests(unittest.TestCase):
    def test_identity_rejects_swapped_or_unmarked_weights(self):
        for experiment in ('E0', 'E1'):
            good = {'ablation': protocol.identity(experiment, 'DUO')}
            protocol.validate_identity(good, experiment, 'DUO')
            for wrong, dataset in [('E1' if experiment == 'E0' else 'E0', 'DUO'), (experiment, 'UTDAC2020')]:
                with self.assertRaises(ValueError):
                    protocol.validate_identity(good, wrong, dataset)
        with self.assertRaises(ValueError):
            protocol.validate_identity({'model': {}}, 'E0', 'DUO')

    def test_hash_tracks_content(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            p = Path(folder) / 'weights'
            p.write_bytes(b'abc')
            first = protocol.sha256(p)
            p.write_bytes(b'abd')
            self.assertNotEqual(first, protocol.sha256(p))

    def test_missing_results_are_unmeasured(self):
        tables = summary.render([])
        self.assertEqual(tables.count('未测'), 62)
        self.assertIn('UTDAC2020', tables)
        self.assertIn('DUO', tables)
        self.assertNotIn('0.0000', tables)


if __name__ == '__main__':
    unittest.main()
