import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
import requests
import result_store as rs


def snapshot(date='2026-12-03T11:00:00+00:00'):
    return {'schema_version': 1, 'saved_at': date, 'strategy_version': 'bb_lower_v1',
            'settings': {}, 'target_count': 1, 'analyzed_count': 1, 'unavailable_count': 0,
            'rows': [{'コード': '2809', '判定': '👀 監視', 'スコア': 5}]}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.object(rs, 'CACHE', Path(self.tmp.name) / 'data' / 'latest.json')
        p.start(); self.addCleanup(p.stop)

    def test_no_token_explicitly_local_and_recovers_after_new_session(self):
        self.assertEqual(rs.save_snapshot(snapshot()), 'local')
        with patch.object(rs, 'read_remote', return_value=(None, None)):
            value, where, _ = rs.load_snapshot()
        self.assertEqual(value, snapshot())
        self.assertEqual(where, 'local')

    def test_github_roundtrip_survives_loss_of_local_files(self):
        state = {}
        def get(*args, **kwargs):
            response = Mock()
            response.status_code = 200 if state else 404
            response.json.return_value = state
            return response
        def put(*args, **kwargs):
            payload = kwargs['json']
            self.assertEqual(payload['branch'], 'analysis-results')
            self.assertNotIn('secret-token', base64.b64decode(payload['content']).decode())
            state.update(content=payload['content'], sha='new-blob')
            return Mock()
        with patch.object(rs.requests, 'get', side_effect=get), patch.object(rs.requests, 'put', side_effect=put):
            self.assertEqual(rs.save_snapshot(snapshot(), 'secret-token'), 'github')
            rs.CACHE.unlink()
            value, location, error = rs.load_snapshot('secret-token')
            self.assertEqual(value, snapshot()); self.assertEqual(location, 'github')
            self.assertFalse(error)

    def test_remote_failure_keeps_previous_cache(self):
        rs.save_local(snapshot())
        with patch.object(rs, 'read_remote', side_effect=requests.Timeout):
            value, where, error = rs.load_snapshot('secret-token')
            with self.assertRaises(requests.Timeout):
                rs.save_snapshot(snapshot('2026-12-04T11:00:00+00:00'), 'secret-token')
        self.assertEqual(value, snapshot()); self.assertEqual(where, 'local'); self.assertTrue(error)
        self.assertEqual(json.loads(rs.CACHE.read_text(encoding='utf-8')), snapshot())

    def test_older_scan_does_not_overwrite_newer_scan(self):
        newer = snapshot('2026-12-04T11:00:00+00:00')
        with patch.object(rs, 'read_remote', return_value=(newer, 'sha')), patch.object(rs.requests, 'put') as put:
            with self.assertRaises(ValueError): rs.save_snapshot(snapshot(), 'secret-token')
            put.assert_not_called()

    def test_failed_verification_never_claims_saved(self):
        with patch.object(rs, 'read_remote', side_effect=[(None, None), (None, None)]), patch.object(rs.requests, 'put', return_value=Mock()):
            with self.assertRaises(ValueError): rs.save_snapshot(snapshot(), 'secret-token')

    def test_partial_and_full_results_survive_independently(self):
        full = snapshot()
        partial = snapshot('2026-12-04T11:00:00+00:00')
        partial.update(target_count=786, unavailable_count=785, scan_status='partial',
                       diagnostics={'failures': [{'種別': 'rate_limit'}], 'unprocessed': 784})
        self.assertEqual(rs.save_snapshot(full), 'local')
        self.assertEqual(rs.save_snapshot(partial), 'local')
        with patch.object(rs, 'read_remote', return_value=(None, None)):
            self.assertEqual(rs.load_snapshot()[0], full)
            self.assertEqual(rs.load_snapshot(slot='partial')[0], partial)
        self.assertFalse(any('買い候補' in row['判定'] for row in full['rows']))

    def test_all_failed_cannot_replace_previous_result(self):
        rs.save_snapshot(snapshot())
        failed = snapshot('2026-12-04T11:00:00+00:00')
        failed.update(analyzed_count=0, unavailable_count=1, rows=[])
        with patch.object(rs, 'read_remote') as remote:
            with self.assertRaises(ValueError):
                rs.save_snapshot(failed, 'secret-token')
            remote.assert_not_called()
        self.assertEqual(rs.read_local('full'), snapshot())

    def test_401_fallback_reads_public_result_without_claiming_new_save(self):
        unauthorized = requests.Response()
        unauthorized.status_code = 401
        public = Mock(status_code=200)
        public.json.return_value = {
            'content': base64.b64encode(json.dumps(snapshot()).encode()).decode(),
            'sha': 'old',
        }
        with patch.object(rs.requests, 'get', side_effect=[unauthorized, public, unauthorized]) as get, \
                patch.object(rs.requests, 'put') as put:
            value, location, error = rs.load_snapshot('invalid-token')
            self.assertEqual((value, location), (snapshot(), 'github'))
            self.assertEqual(error.response.status_code, 401)
            self.assertNotIn('Authorization', get.call_args.kwargs['headers'])
            with self.assertRaises(requests.HTTPError):
                rs.save_snapshot(snapshot('2026-12-04T11:00:00+00:00'), 'invalid-token')
            put.assert_not_called()
        self.assertEqual(rs.read_local('full'), snapshot())

    def test_malformed_snapshot_rejected(self):
        with self.assertRaises(ValueError): rs.save_snapshot({'rows': []})
        s = snapshot(); s['analyzed_count'] = 0
        with self.assertRaises(ValueError): rs.save_snapshot(s)


if __name__ == '__main__':
    unittest.main()
