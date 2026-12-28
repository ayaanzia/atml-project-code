"""Atomic runtime output and stable scientific configuration hashes."""
import json
import hashlib
from pathlib import Path


def sha(value):
    """A/B prefix-keyed RNG hash; do not substitute digest's JSON convention."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def digest(value):
    """Supporting-study hash convention, including spaces and default=str."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    temporary.replace(path)
save_json = write_json


def ensure_manifest(root, config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(config))
    path = root / 'manifest.json'
    if path.exists() and read_json(path) != config:
        raise ValueError(f'Configuration mismatch in {root}; select a new output directory')
    write_json(path, config)
    return root


def save_table(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    df.to_csv(temporary, index=False, float_format='%.9g')
    temporary.replace(path)
