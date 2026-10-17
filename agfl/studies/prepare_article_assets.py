"""Prepare pinned recordings for the ATCNet/ECG article experiments.

Downloads and verifies data only: no model, recording preprocessing, training,
inference or score evaluation is performed. Converted subject-specific ATCNet
NPZ weights must already have been transferred with the project. Existing
files with different bytes are rejected instead of overwritten.

This file can also be run directly using Python 3.7+ with only the standard
library, independently of the Python 3.12+ environment used for training.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BCI_BASE = 'https://lampx.tugraz.at/~bci/database/001-2014/'
ECG_BASE = 'https://physionet.org/files/mitdb/1.0.0/'
ECG_MANIFEST_SHA256 = 'b61158a96d5f2ca80edfb354a9a66a6324836c390a84e1966dcee2b907d6be43'
CONVERTED_SHA256 = {
    1: '7fa3f3ce102a58db5a34f3da719c6a2c7f669e12d2516890afa43e657046949a',
    2: 'be22f26ac5b04ecbbcbe323fbb6b02c31ea739e1c26c6ddb446c394c0e971330',
    3: 'c3e4a753782168829a3897f0c27d7c504dc4d30edd9954f4bd2e73e91c448af2',
    4: '7155747ec1c2aee50006d6bb03a712682331aa040124050344dbcdb235a5bf72',
    5: '83bdfc8970cde4f279569181fcf2a71e5afc8acf617a27bf87bca6eb5f74b03e',
    6: 'fd25ab41960e03fe28ce7761c26c6adbe8c6b96b7b55b78fe4fd3dec902240b7',
    7: 'ce0611bb9ffec89a468cab6d6129b6f23118dd8006a8b361b59be61d0f0bf6ec',
    8: '8fb4c97370827f466f577a20fd47d53db639201290262c2a4693be1e7c101016',
    9: 'fd8841f38c22e0ae2dc69ce56d4a6f0c2d056b379374c46c883f7f8a6e468288',
}


def _literal_constant(path, name):
    """Read a data constant without importing its project/model package."""
    tree = ast.parse(Path(path).read_text(encoding='utf8'), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name
                                                for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'Required literal constant {name} was not found in {path}')


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _connect_ipv4(address, timeout=None, source_address=None):
    """Use supported IPv4 sockets while retaining normal HTTPS verification."""
    last_error = None
    for family, kind, protocol, _, endpoint in socket.getaddrinfo(
            address[0], address[1], socket.AF_INET, socket.SOCK_STREAM):
        connection = None
        try:
            connection = socket.socket(family, kind, protocol)
            connection.settimeout(timeout)
            if source_address:
                connection.bind(source_address)
            connection.connect(endpoint)
            return connection
        except OSError as error:
            last_error = error
            if connection is not None:
                connection.close()
    if last_error is not None:
        raise last_error
    raise OSError('No IPv4 address available for asset host: ' + address[0])


def _https_opener():
    """Return native HTTPS only when this Python was built with SSL support.

    Both classes are absent from the standard library on SSL-less builds.
    Resolve them lazily so offline verification never requires SSL or curl.
    """
    connection = getattr(http.client, 'HTTPSConnection', None)
    handler = getattr(urllib.request, 'HTTPSHandler', None)
    if connection is None or handler is None:
        return None

    class IPv4HTTPSConnection(connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._create_connection = _connect_ipv4

    class IPv4HTTPSHandler(handler):
        def https_open(self, request):
            # Python 3.12 removed the old check_hostname constructor argument.
            # The SSL context retains certificate and hostname verification.
            return self.do_open(IPv4HTTPSConnection, request, context=self._context)

    class HTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, request, response, code, message, headers, newurl):
            if not newurl.lower().startswith('https://'):
                raise urllib.error.URLError('Refusing a non-HTTPS asset redirect: ' + newurl)
            return super().redirect_request(request, response, code, message, headers, newurl)

    return urllib.request.build_opener(IPv4HTTPSHandler, HTTPSRedirectHandler)


def _fetch_python(opener, temporary, url):
    request = urllib.request.Request(url, headers={'User-Agent': 'AGFL-article-assets/1'})
    with opener.open(request, timeout=120) as response, temporary.open('xb') as output:
        content_length = response.headers.get('Content-Length', '')
        total = int(content_length) if content_length.isdigit() else None
        received, next_progress = 0, 8 * 1024 * 1024
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
            received += len(block)
            if received >= next_progress:
                print(f'{temporary.name}: {received / (1024 * 1024):.1f} MiB received', flush=True)
                next_progress = received + 8 * 1024 * 1024
        if total is not None and received != total:
            raise OSError('Incomplete asset download: ' + url)


def _working_curl():
    """Avoid a broken PATH curl or libraries inherited from an HPC module."""
    environment = os.environ.copy()
    for name in ('LD_LIBRARY_PATH', 'LD_PRELOAD', 'LD_AUDIT'):
        environment.pop(name, None)
    candidates = ['/usr/bin/curl', '/bin/curl', shutil.which('curl')]
    checked, failures = set(), []
    for executable in candidates:
        if not executable or executable in checked:
            continue
        checked.add(executable)
        try:
            probe = subprocess.run(
                [executable, '--disable', '--version'], env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, timeout=10)
            https = any(line.lower().startswith('protocols:') and 'https' in line.split()[1:]
                        for line in probe.stdout.splitlines())
            if probe.returncode == 0 and https:
                return executable, environment
            failures.append(executable + ': ' + (probe.stderr.strip() or 'HTTPS unavailable'))
        except (OSError, subprocess.SubprocessError) as error:
            failures.append(executable + ': ' + str(error))
    raise RuntimeError(
        'Python HTTPS is unavailable and no working HTTPS-capable curl was found. '
        'Run asset preparation with an existing SSL-enabled Python, as in the '
        'launcher --prepare-assets mode. Curl admission: ' + '; '.join(failures))


def _fetch_curl(backend, temporary, url):
    executable, environment = backend
    # Reserve our temporary path exclusively before handing it to curl.
    with temporary.open('xb'):
        pass
    subprocess.run([
        executable, '--disable', '--fail', '--location', '--ipv4',
        '--silent', '--show-error', '--connect-timeout', '30', '--max-time', '900',
        '--proto', '=https', '--proto-redir', '=https',
        '--user-agent', 'AGFL-article-assets/1', '--output', str(temporary), '--', url,
    ], check=True, timeout=930, env=environment)


def _verify_existing(path, expected):
    if path.is_symlink():
        raise ValueError('Refusing a symlinked source file: ' + str(path))
    if path.exists():
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError('Existing source has different bytes; it was not replaced: ' + str(path))
        return True
    return False


def _download(path, url, expected, *, offline):
    if _verify_existing(path, expected):
        return
    if offline:
        raise FileNotFoundError('Required source missing in offline mode: ' + str(path)
                                + '. Transfer it or run asset preparation with network access.')
    if not url.lower().startswith('https://'):
        raise ValueError('Asset downloads require HTTPS: ' + url)
    opener = _https_opener()
    curl = None if opener is not None else _working_curl()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.download-{os.getpid()}')
    backend = 'Python HTTPS' if opener is not None else curl[0] + ' (isolated system libraries)'
    for attempt in range(1, 4):
        print(f'Downloading {path.name} with {backend} (attempt {attempt}/3)', flush=True)
        try:
            if opener is not None:
                _fetch_python(opener, temporary, url)
            else:
                _fetch_curl(curl, temporary, url)
            if _sha256(temporary) != expected:
                raise ValueError('Downloaded source checksum differs from the pinned bytes: ' + url)
            # Install completed bytes atomically without replacing an existing
            # source, including one created after our initial existence check.
            try:
                os.link(temporary, path)
            except FileExistsError:
                _verify_existing(path, expected)
            return
        except (urllib.error.URLError, OSError, http.client.HTTPException,
                subprocess.SubprocessError) as error:
            print(f'{path.name} download failed: {error}', flush=True)
            if attempt == 3:
                raise RuntimeError('Asset download failed after three attempts: ' + url
                                   + '. Download the pinned source elsewhere and transfer it to '
                                   + str(path)) from error
            time.sleep(2 * attempt)
        finally:
            if temporary.exists():
                temporary.unlink()


def _converted_weights(atcnet_dir):
    # Exact NPZ hashes identify the already validated tensor bundles. Keep
    # preparation stdlib-only; GPU admission separately validates every tensor.
    sources = _literal_constant(PROJECT_ROOT / 'agfl/models/atcnet/weights.py', 'SOURCE_SHA256')
    if set(sources) != set(CONVERTED_SHA256):
        raise ValueError('Converted checkpoint/source subject inventories differ')
    result = []
    for subject, expected in CONVERTED_SHA256.items():
        asset = atcnet_dir / f'subject-{subject}.npz'
        if not asset.is_file():
            raise FileNotFoundError('Converted ATCNet weights must be uploaded before submission: ' + str(asset))
        _verify_existing(asset, expected)
        result.append({'subject': f'A{subject:02d}', 'file': asset.name,
                       'sha256': expected, 'source_sha256': sources[subject],
                       'bytes': asset.stat().st_size})
    return result


def _checksum_manifest(path):
    result = {}
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        if name.startswith('./'):
            name = name[2:]
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid SHA256 entry in the pinned ECG manifest')
        if name in result:
            raise ValueError('Duplicate path in the pinned ECG checksum manifest: ' + name)
        result[name] = digest
    return result


def _ecg_sources(ecg_dir, *, offline):
    source = PROJECT_ROOT / 'agfl/datasets/ecg.py'
    train = _literal_constant(source, 'LEGACY_TRAIN_RECORDS')
    validation = _literal_constant(source, 'LEGACY_VALIDATION_RECORDS')
    records = sorted(train + validation)
    if len(records) != 44 or len(set(records)) != 44:
        raise ValueError('The article ECG cohort must contain 44 unique requested records')
    manifest = ecg_dir / 'SHA256SUMS.txt'
    _download(manifest, ECG_BASE + manifest.name, ECG_MANIFEST_SHA256, offline=offline)
    checksums = _checksum_manifest(manifest)
    names = [record + suffix for record in records for suffix in ('.hea', '.dat', '.atr')]
    for name in names:
        if name not in checksums:
            raise ValueError('The pinned ECG manifest does not contain: ' + name)
        _verify_existing(ecg_dir / name, checksums[name])
    result = []
    for name in names:
        path = ecg_dir / name
        _download(path, ECG_BASE + name, checksums[name], offline=offline)
        result.append({'file': name, 'sha256': checksums[name], 'bytes': path.stat().st_size})
        print('Verified ECG source: ' + name, flush=True)
    return {'dataset': 'MIT-BIH Arrhythmia Database 1.0.0', 'base_url': ECG_BASE,
            'manifest_sha256': ECG_MANIFEST_SHA256, 'requested_records': records,
            'source_count': len(result), 'sources': result}


def _write_receipt(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True) + '\n'
    if path.is_symlink():
        raise ValueError('Refusing a symlinked preparation receipt: ' + str(path))
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    try:
        with temporary.open('x', encoding='utf8') as stream:
            stream.write(payload)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _reuse_recording(path, expected, directories):
    """Copy an existing pinned recording without changing the other project."""
    if _verify_existing(path, expected):
        return None
    for directory in directories:
        source = directory / path.name
        if not source.exists():
            continue
        _verify_existing(source, expected)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f'.reuse-{os.getpid()}')
        try:
            with source.open('rb') as incoming, temporary.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            if _sha256(temporary) != expected:
                raise ValueError('Reused recording changed while being copied: ' + str(source))
            try:
                os.link(temporary, path)
            except FileExistsError:
                _verify_existing(path, expected)
        finally:
            if temporary.exists():
                temporary.unlink()
        print('Reused verified EEG recording: ' + str(source), flush=True)
        return str(source)
    return None


def prepare_assets(atcnet_dir, *, ecg_dir=None, offline=False, reuse_recordings_dirs=None):
    atcnet_dir = Path(atcnet_dir).expanduser().resolve()
    weights = _converted_weights(atcnet_dir)
    recordings = _literal_constant(PROJECT_ROOT / 'agfl/datasets/bci_atcnet.py', 'RECORDING_SHA256')
    if len(recordings) != 18:
        raise ValueError('The native EEG protocol must identify all 18 T/E recordings')
    recording_dir = atcnet_dir / 'recordings'
    reuse_dirs = ([PROJECT_ROOT.parent / 'AGFL-inm/assets/published-covariance/recordings']
                  if reuse_recordings_dirs is None else reuse_recordings_dirs)
    reuse_dirs = [Path(directory).expanduser().resolve() for directory in reuse_dirs]
    receipt_path = atcnet_dir / 'data_receipt.json'
    if receipt_path.is_symlink():
        raise ValueError('Refusing a symlinked preparation receipt: ' + str(receipt_path))
    previous = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    old_sources = {entry['file']: entry for entry in previous.get('native_eeg', {}).get('sources', [])}
    for name, expected in recordings.items():
        _verify_existing(recording_dir / name, expected)
    sources = []
    for name, expected in sorted(recordings.items()):
        path = recording_dir / name
        reused = None if offline else _reuse_recording(path, expected, reuse_dirs)
        _download(path, BCI_BASE + name, expected, offline=offline)
        entry = {'file': name, 'sha256': expected, 'bytes': path.stat().st_size}
        if reused is not None:
            entry['reused_from'] = reused
        elif old_sources.get(name, {}).get('sha256') == expected and 'reused_from' in old_sources[name]:
            entry['reused_from'] = old_sources[name]['reused_from']
        sources.append(entry)
        print('Verified native EEG source: ' + name, flush=True)
    ecg = None if ecg_dir is None else _ecg_sources(Path(ecg_dir).expanduser().resolve(), offline=offline)
    receipt = {'schema_version': 1, 'purpose': 'article-atcnet-spatial-and-ecg-v1',
               'converted_atcnet_weights': weights,
               'native_eeg': {'base_url': BCI_BASE, 'source_count': len(sources), 'sources': sources},
               'ecg': ecg, 'models_executed': False}
    _write_receipt(receipt_path, receipt)
    print('Asset preparation complete: nine converted weights, 18 EEG recordings'
          + (', 132 ECG sources.' if ecg is not None else '. ECG preparation was not requested.'), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atcnet-dir', type=Path, default=Path('assets/atcnet'))
    parser.add_argument('--ecg-dir', type=Path,
                        help='Also verify/download the 132 files in the existing 44-record ECG cohort')
    parser.add_argument('--offline', action='store_true', help='Verify local files without any download')
    parser.add_argument('--reuse-recordings-dir', action='append', type=Path,
                        help='Reuse matching native MAT files from this directory; default checks the sibling AGFL-inm project')
    args = parser.parse_args()
    prepare_assets(args.atcnet_dir, ecg_dir=args.ecg_dir, offline=args.offline,
                   reuse_recordings_dirs=args.reuse_recordings_dir)


if __name__ == '__main__':
    main()
