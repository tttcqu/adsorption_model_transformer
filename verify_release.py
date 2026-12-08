"""Verify released file integrity without retraining."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'SHA256SUMS.json').read_text(encoding='utf-8'))
for name,expected in manifest.items():
    path=ROOT/name
    if not path.is_file():raise FileNotFoundError(name)
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:raise ValueError('SHA256 mismatch: '+name)
print('PASS:',len(manifest),'released files match SHA256SUMS.json')
