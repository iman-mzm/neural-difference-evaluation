import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from nd.data import fixed_reference, hex_diff
from nd.experiments import reference_role, guard
from nd.report import paired
from run import DEFAULT_ROUNDS, config, run_all


class ExperimentTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(list(DEFAULT_ROUNDS['speck']), [5, 6, 7, 8, 9])
        self.assertEqual(list(DEFAULT_ROUNDS['gift']), [4, 5, 6, 7, 8, 9])
        self.assertEqual(config()['eval_passes'], 2)
        self.assertEqual(config()['epochs'], 10)
        args = SimpleNamespace(cipher='both', rounds=None, no_ablations=False,
                               seeds='11001,11002,11003', eval_seeds='12001,12002,12003',
                               out='results', passes=2, allow_cpu=False, epochs=50,
                               budget_seeds='11001', budget_cases='speck:6,gift:5')
        with patch('run.subprocess.run') as execute:
            run_all(args)
        commands = [call.args[0] for call in execute.call_args_list]
        self.assertEqual(len(commands), 15)
        self.assertEqual([cmd[2] for cmd in commands[-4:]],
                         ['confirmation', 'budget', 'shortlist', 'report'])
        for cmd in commands[:11]:
            self.assertIn('--defer-report', cmd)
            self.assertEqual(cmd[cmd.index('--passes')+1], '2')

    def test_references(self):
        self.assertEqual(hex_diff('speck', fixed_reference('speck', 6)), '0x00400000')
        self.assertEqual(reference_role('gift', 4, 0xe0000), 'local_fixed_control')
        self.assertEqual(reference_role('gift', 4, 0xa), 'published_literal')

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'manifest.json'
            guard(path, {'epochs': 10})
            guard(path, {'epochs': 10})
            with self.assertRaises(RuntimeError):
                guard(path, {'epochs': 50})
            self.assertEqual(json.loads(path.read_text()), {'epochs': 10})

    def test_paired(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            y = np.array([0, 1, 0, 1], np.uint8)
            np.savez(root/'a.npz', labels=y, probabilities=[.1, .9, .2, .8])
            np.savez(root/'b.npz', labels=y, probabilities=[.1, .9, .8, .2])
            a = dict(cipher='speck', rounds=5, diff='0x00400000', seed=1,
                     test_samples=4, features='raw', test_hash='same', prediction_file='a.npz')
            b = dict(a, prediction_file='b.npz')
            self.assertEqual(paired(root, a, b)['delta'], .5)
            with self.assertRaises(ValueError):
                paired(root, a, dict(b, test_hash='different'))
            with self.assertRaises(ValueError):
                paired(root, a, dict(b, diff='0x00000001'))
