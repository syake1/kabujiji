"""Versioned result snapshots; GitHub is durable, local cache is a fallback."""
import base64
import json
import os
from pathlib import Path
import requests

BRANCH = 'analysis-results'
URL = 'https://api.github.com/repos/syake1/kabujiji/contents/data/analysis_latest.json'
CACHE = Path(__file__).resolve().parent / 'data' / 'analysis_latest.json'


def validate(snapshot):
    if (not isinstance(snapshot, dict) or snapshot.get('schema_version') != 1
            or not isinstance(snapshot.get('rows'), list)
            or not isinstance(snapshot.get('saved_at'), str)
            or not snapshot.get('strategy_version')):
        raise ValueError('Invalid snapshot')
    if any(not isinstance(snapshot.get(k), int) or snapshot[k] < 0
           for k in ('target_count', 'analyzed_count', 'unavailable_count')):
        raise ValueError('Invalid snapshot counts')
    if snapshot['analyzed_count'] != len(snapshot['rows']):
        raise ValueError('Invalid result count')
    if snapshot['target_count'] != snapshot['analyzed_count'] + snapshot['unavailable_count']:
        raise ValueError('Invalid total count')
    if any(not isinstance(r, dict) or '判定' not in r or 'コード' not in r
           for r in snapshot['rows']):
        raise ValueError('Invalid result rows')
    return snapshot


def headers(token):
    result = {'Accept': 'application/vnd.github+json'}
    if token:
        result['Authorization'] = f'Bearer {token}'
    return result


def read_remote(token=''):
    response = requests.get(URL, params={'ref': BRANCH}, headers=headers(token), timeout=15)
    if response.status_code == 404:
        return None, None
    response.raise_for_status()
    value = response.json()
    snapshot = validate(json.loads(base64.b64decode(value['content'])))
    return snapshot, value['sha']


def save_local(snapshot):
    validate(snapshot)
    CACHE.parent.mkdir(exist_ok=True)
    from tempfile import NamedTemporaryFile
    temp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=CACHE.parent,
                                delete=False, suffix='.tmp') as stream:
            temp = stream.name
            json.dump(snapshot, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temp, CACHE)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def load_snapshot(token=''):
    remote_error = False
    try:
        remote, _ = read_remote(token)
    except (requests.RequestException, ValueError, KeyError):
        remote, remote_error = None, True
    try:
        local = validate(json.loads(CACHE.read_text(encoding='utf-8')))
    except (OSError, ValueError):
        local = None
    if remote is not None and (local is None or remote['saved_at'] >= local['saved_at']):
        return remote, 'github', remote_error
    return local, 'local' if local is not None else None, remote_error


def save_snapshot(snapshot, token=''):
    validate(snapshot)
    # A local cache must not be required for the durable save to succeed.
    if token:
        old, sha = read_remote(token)
        if old is not None and old['saved_at'] > snapshot['saved_at']:
            raise ValueError('A newer result is already saved; reload before saving.')
        payload = {'message': 'Save completed analysis ' + snapshot['saved_at'],
                   'branch': BRANCH,
                   'content': base64.b64encode(json.dumps(snapshot, ensure_ascii=False,
                                                        allow_nan=False).encode()).decode()}
        if sha:
            payload['sha'] = sha
        response = requests.put(URL, headers=headers(token), json=payload, timeout=20)
        response.raise_for_status()
        # Confirm stored content before claiming a durable save.
        saved, _ = read_remote(token)
        if saved != snapshot:
            raise ValueError('Saved result could not be confirmed')
        try:
            save_local(snapshot)
        except OSError:
            pass
        return 'github'
    save_local(snapshot)
    return 'local'
