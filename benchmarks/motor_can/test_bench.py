"""Offline regressions, no sockets required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench as b

ROOT = Path(__file__).resolve().parent
T = 2_000_000
LIVE = dict(mode='passive', period_ns=T, hz=500)
SIM = dict(LIVE, mode='vcan')


def reply(j, seq, state=1):
    return bytes([state * 16 + j, 128, 0, 128]) + seq.to_bytes(4, 'big')


def tag(n):
    return b'BEN1' + n.to_bytes(4, 'big')


class MonitorTests(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(b.quantiles(range(1, 101))['p99'], .099)
        self.assertIsNone(b.quantiles([])['max'])

    def test_filter(self):
        self.assertIsNone(b.feedback(17, reply(2, 0)))
        self.assertIsNone(b.feedback(25, reply(1, 0)))
        self.assertIsNone(b.feedback(17, b''))
        self.assertEqual(b.feedback(24, reply(8, 0, 11)).state, 11)

    def test_silent_deadline_without_frames(self):
        w = b.Watch(T)
        w.tick(3*T-1)
        self.assertFalse(w.events)
        w.tick(3*T)
        w.tick(4*T)
        self.assertEqual(len(w.events), 8)
        self.assertEqual(w.events[0], (3*T, 1, 'silence', 'alarm'))

    def test_independent_alarms(self):
        w = b.Watch(T)
        w.update(T, 1, 11)
        w.update(2*T, 1, 11)
        w.tick(5*T)
        self.assertIn((1, 'silence'), w.alarms)
        self.assertIn((1, 'status'), w.alarms)
        self.assertNotIn((2, 'status'), w.alarms)
        self.assertEqual(len(w.events), 9)

    def test_recovery_resets(self):
        for bad in [0, 4, 8, 9, 10, 11, 12, 13, 14]:
            w = b.Watch(T)
            for i, state in enumerate([11, 1, 1, bad, 1, 1, 1]):
                w.update(i*T, 6, state)
            self.assertEqual(w.events, [(0, 6, 'status', 'alarm'),
                                        (6*T, 6, 'status', 'clear')])

    def test_missing_first_and_last(self):
        rows = [(0, 1, tag(0)), (T, 1, tag(1)), (T+10, 17, reply(1,1)), (2*T, 1, tag(2))]
        self.assertEqual(b.analyse(SIM, rows)['missing_keys'], [(1,0),(1,2)])

    def test_duplicate_orphan_and_late(self):
        rows = [(0, 1, tag(0)), (T, 1, tag(1)), (T+50, 17, reply(1,1)),
                (T+60, 17, reply(1,0)), (T+70, 17, reply(1,1)), (T+80, 18, reply(2,1))]
        r = b.analyse(SIM, rows)
        self.assertEqual((r['duplicates'], r['orphan'], r['missing']), (1,1,0))
        self.assertEqual(r['latency_us']['max'], 2000.06)

    def test_passive_no_exact_loss_claim(self):
        rows = [(0, 2, tag(0)), (T, 2, tag(1)), (T+10000, 18, reply(2,0)),
                (T+10005, 17, reply(2,0)), (2*T, 1, tag(2))]
        r = b.analyse(LIVE, rows)
        self.assertIsNone(r['missing'])
        self.assertEqual((r['superseded'],r['pending'],r['invalid']), (1,1,1))
        self.assertEqual(r['motors'][2]['latency_us']['p50'], 10)

    def test_no_time_travel(self):
        with self.assertRaises(ValueError):
            b.analyse(LIVE, [(20,0,b''),(1,0,b'')])

    def test_guard(self):
        for links in [[], [dict(ifname='vcanbench',linkinfo=dict(info_kind='can'))],
                      [dict(ifname='vcanbench',linkinfo=dict(info_kind='vcan')),dict(ifname='can0')]]:
            with patch.object(b.subprocess, 'check_output', return_value=json.dumps(links)):
                with self.assertRaises(RuntimeError):
                    b.require_virtual()

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'trace.gz'
            rows = [(0, 0, b''), (100, 17, reply(1,0))]
            b.save(path, LIVE, rows)
            self.assertEqual(b.load(path), (LIVE, rows))
            with self.assertRaises(FileExistsError):
                b.save(path, LIVE, rows)

    def test_published_traces(self):
        for hz in (100,250,500):
            for rep in (1,2,3):
                name = ROOT / 'results' / f'{hz}-{rep}'
                r = b.analyse(*b.load(name.with_suffix('.csv.gz')))
                self.assertEqual(json.loads(json.dumps(r)), json.loads(name.with_suffix('.json').read_text()))
                expected = {(4,n) for n in range(hz,hz+8)} | {(2,hz//2+k*hz) for k in range(4)}
                self.assertEqual(set(r['missing_keys']), expected)
                self.assertEqual(r['requests'], 32*hz)
                self.assertEqual(r['meta']['requests_seen'], r['requests'])
                self.assertEqual(r['meta']['replies_sent'], r['replies'])
                self.assertEqual(r['meta']['rx_queue_drops']+r['orphan']+r['duplicates']+r['invalid'], 0)
                for f in r['faults'].values():
                    self.assertGreater(f['detect_us'], 0)
                    self.assertGreater(f['recover_us'], 0)

    def test_gap_is_not_loss(self):
        r = b.analyse(*b.load(ROOT / 'results/500-1.csv.gz'))
        self.assertEqual(sum(m['gap_slots_est'] for m in r['motors'].values()), 60)
        self.assertEqual(r['missing'],12)
        self.assertEqual(sum(e[3]=='alarm' for e in r['alarms']),9)


if __name__ == '__main__':
    unittest.main()
