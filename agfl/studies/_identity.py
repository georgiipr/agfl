"""Keep one output session bound to one explicit experiment/source identity."""
import hashlib
import json
from pathlib import Path


def ensure_study_identity(path, *, version, configs, provenance):
    payload={'version':version,'configs':configs,'source_sha256':provenance['source_sha256'],
             'packages':provenance['packages']}
    signature=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    path=Path(path)
    if path.exists():
        previous=json.loads(path.read_text())
        if previous.get('signature')!=signature:
            raise ValueError('This output contains a different study/source/configuration. '
                             'Keep the old research artifacts and use a new output directory; '
                             'the batch launcher creates a fresh job-ID directory by default.')
    else:
        temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps({'signature':signature,**payload},indent=2,allow_nan=False)+'\n')
        temporary.replace(path)
    return signature
