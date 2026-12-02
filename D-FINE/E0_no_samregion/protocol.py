"""Pure-stdlib provenance and checkpoint identity guards."""
import hashlib
import json
from pathlib import Path

DIRECTORIES = {'E0': 'E0_no_samregion', 'E1': 'E1_samregion_no_regionloss',
               'E2': 'D_FINE_N_UIE_Ours_6'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(experiment, dataset):
    if experiment not in DIRECTORIES or dataset not in ('DUO', 'UTDAC2020'):
        raise ValueError((experiment, dataset))
    return dict(schema=1, experiment=experiment, dataset=dataset,
                region_strategy='single_region' if experiment == 'E0' else 'sam_regions',
                region_loss=experiment == 'E2')


def validate_identity(checkpoint, experiment, dataset):
    expected = identity(experiment, dataset)
    actual = checkpoint.get('ablation')
    if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Checkpoint identity mismatch: expected {expected}, got {actual}')
    return actual


def source_manifest(root):
    files = []
    for folder in ('D_FINE_N_UIE_Ours_6', 'src', 'configs', 'E0_no_samregion',
                   'E1_samregion_no_regionloss'):
        files.extend(p for p in (Path(root) / folder).rglob('*')
                     if p.suffix in ('.py', '.yml', '.sh'))
    return {str(p.relative_to(root)).replace('\\', '/'): sha256(p) for p in sorted(files)}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
