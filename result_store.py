"""Versioned result snapshots; GitHub is durable, local cache is a fallback."""
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import requests

BRANCH = 'analysis-results'
URL = 'https://api.github.com/repos/syake1/kabujiji/contents/data/analysis_latest.json'
CACHE = Path(__file__).resolve().parent / 'data' / 'analysis_latest.json'
LOCAL_WRITE_LOCK = RLock()
SLOTS = {
    'full': 'analysis_latest.json',
    'partial': 'analysis_partial.json',
    'upload': 'analysis_uploaded.json',
}


def slot_for(snapshot):
    if snapshot.get('scope') == 'upload':
        return 'upload'
    if snapshot.get('scan_status') == 'partial' or snapshot['unavailable_count']:
        return 'partial'
    return 'full'


def slot_url(slot):
    return URL if slot == 'full' else URL.rsplit('/', 1)[0] + '/' + SLOTS[slot]


def cache_path(slot):
    return CACHE if slot == 'full' else CACHE.with_name(SLOTS[slot])


def saved_time(snapshot):
    value = datetime.fromisoformat(snapshot['saved_at'])
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def get_remote(token, slot):
    return read_remote(token) if slot == 'full' else read_remote(token, slot=slot)


def validate(snapshot):
    if (not isinstance(snapshot, dict) or snapshot.get('schema_version') != 1
            or not isinstance(snapshot.get('rows'), list)
            or not isinstance(snapshot.get('saved_at'), str)
            or not snapshot.get('strategy_version')):
        raise ValueError('Invalid snapshot')
    saved_time(snapshot)
    if any(not isinstance(snapshot.get(k), int) or snapshot[k] < 0
           for k in ('target_count', 'analyzed_count', 'unavailable_count')):
        raise ValueError('Invalid snapshot counts')
    if snapshot['analyzed_count'] != len(snapshot['rows']):
        raise ValueError('Invalid result count')
    if snapshot['target_count'] != snapshot['analyzed_count'] + snapshot['unavailable_count']:
        raise ValueError('Invalid total count')
    diagnostics = snapshot.get('diagnostics')
    if diagnostics is not None:
        if not isinstance(diagnostics, dict):
            raise ValueError('Invalid diagnostics')
        failures = diagnostics.get('failures')
        unprocessed = diagnostics.get('unprocessed')
        if (not isinstance(failures, list) or type(unprocessed) is not int or unprocessed < 0
                or len(failures) + unprocessed != snapshot['unavailable_count']):
            raise ValueError('Invalid diagnostic counts')
    if any(not isinstance(r, dict) or '判定' not in r or 'コード' not in r
           for r in snapshot['rows']):
        raise ValueError('Invalid result rows')
    return snapshot


def headers(token):
    result = {'Accept': 'application/vnd.github+json'}
    if token:
        result['Authorization'] = f'Bearer {token}'
    return result


def read_remote(token='', *, slot='full'):
    response = requests.get(slot_url(slot), params={'ref': BRANCH}, headers=headers(token), timeout=8)
    if response.status_code == 404:
        return None, None
    response.raise_for_status()
    value = response.json()
    if value.get('encoding') == 'none':
        # The Contents API omits inline content for files larger than 1 MB.
        blob_url = URL.split('/contents/', 1)[0] + '/git/blobs/' + value['sha']
        blob = requests.get(blob_url, headers=headers(token), timeout=8)
        blob.raise_for_status()
        content = blob.json()['content']
    else:
        content = value['content']
    snapshot = validate(json.loads(base64.b64decode(content)))
    return snapshot, value['sha']


def read_local(slot):
    try:
        return validate(json.loads(cache_path(slot).read_text(encoding='utf-8')))
    except (OSError, ValueError, AttributeError):
        return None


def save_local(snapshot, *, slot=None):
    validate(snapshot)
    if snapshot['analyzed_count'] == 0:
        raise ValueError('A failed scan cannot replace a result')
    slot = slot or slot_for(snapshot)
    with LOCAL_WRITE_LOCK:
        write_local(snapshot, slot)


def write_local(snapshot, slot):
    path = cache_path(slot)
    # Preserve a legacy partial snapshot stored at the original path.
    old = read_local(slot)
    if old and slot == 'full' and slot_for(old) == 'partial':
        write_local(old, 'partial')
    elif old and saved_time(old) > saved_time(snapshot):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                delete=False, suffix='.tmp') as stream:
            temp = Path(stream.name)
            json.dump(snapshot, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_snapshot(token='', *, slot='full'):
    remote_error = None
    try:
        remote, _ = get_remote(token, slot)
    except (requests.RequestException, ValueError, KeyError) as exc:
        remote, remote_error = None, exc
        if token and isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code in (401, 403):
            try:
                remote, _ = get_remote('', slot)
            except (requests.RequestException, ValueError, KeyError):
                pass
    local = read_local(slot)
    if remote and (local is None or saved_time(remote) >= saved_time(local)):
        try:
            save_local(remote, slot=slot_for(remote))
        except (OSError, ValueError):
            pass
        return remote, 'github', remote_error
    return local, 'local' if local is not None else None, remote_error


def save_snapshot(snapshot, token=''):
    validate(snapshot)
    if snapshot['analyzed_count'] == 0:
        raise ValueError('A failed scan cannot replace a result')
    slot = slot_for(snapshot)
    if not token:
        save_local(snapshot)
        return 'local'

    old, sha = get_remote(token, slot)
    if old == snapshot:
        try:
            save_local(snapshot)
        except OSError:
            pass
        return 'github'
    if old and slot == 'full' and slot_for(old) == 'partial':
        partial, _ = get_remote(token, 'partial')
        if partial is None or saved_time(partial) < saved_time(old):
            save_snapshot(old, token)
    elif old and saved_time(old) >= saved_time(snapshot):
        raise ValueError('A newer result is already saved; reload before saving.')
    payload = {'message': 'Save completed analysis ' + snapshot['saved_at'],
               'branch': BRANCH,
               'content': base64.b64encode(json.dumps(snapshot, ensure_ascii=False,
                                                    allow_nan=False).encode()).decode()}
    if sha:
        payload['sha'] = sha
    response = requests.put(slot_url(slot), headers=headers(token), json=payload, timeout=20)
    response.raise_for_status()
    saved, _ = get_remote(token, slot)
    if saved != snapshot:
        raise ValueError('Saved result could not be confirmed')
    try:
        save_local(snapshot)
    except OSError:
        pass
    return 'github'
