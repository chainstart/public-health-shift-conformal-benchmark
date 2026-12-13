"""Health study support 1.4.23. All modes use local inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / 'primary-protocol'
ARCHIVE = PRIMARY / 'archived-release'
INPUTS = ROOT / 'results/data_preparation/provider-inputs.json'


def run(folder, script, *args):
    subprocess.run([sys.executable, '-B', script, *args], cwd=folder, check=True,
                   env=dict(os.environ, MPLBACKEND='Agg'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_inputs(base):
    records = json.loads(INPUTS.read_text())
    if len({x['local_path'] for x in records}) != 32 or len(records) != 32:
        raise ValueError('Invalid provider inventory')
    errors = []
    for item in records:
        path = base / item['local_path']
        if not path.is_file():
            errors.append(f'Missing {path}')
        elif path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            errors.append(f'Unexpected size or SHA-256 for {path}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print('Verified 32 provider files.')
    return records


def quick(out):
    from check_tables import check
    for line in (ARCHIVE/'CHECKSUMS.sha256').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        if digest(ARCHIVE/name) != checksum:
            raise ValueError(f'Archive checksum mismatch for {name}')
    run(ARCHIVE, 'scripts/validate_release.py')
    run(ROOT, 'reproduction/benchmark/check_contract.py')
    run(PRIMARY, 'audit_primary.py', '--release', ARCHIVE, '--out', out/'audit')
    receipt = json.loads((out/'audit/audit-receipt.json').read_text())
    if receipt['checks'] != 58 or receipt['matching_checks'] != 58:
        raise ValueError('See audit/audit-receipt.json')
    check(out)
    run(PRIMARY, 'render_primary_figures.py', '--output-dir', out/'figures')
    # Rebuild subgroup fields in a private copy so reference files stay untouched.
    folder = out/'subgroups'
    folder.mkdir()
    for name in ['subgroup-source.json', 'fetch_and_rebuild_subgroups.py']:
        shutil.copy(PRIMARY/name, folder)
    rel = json.loads((folder/'subgroup-source.json').read_text())['local_path']
    (folder/rel).parent.mkdir(parents=True)
    shutil.copy(PRIMARY/rel, folder/rel)
    run(folder, 'fetch_and_rebuild_subgroups.py')
    print('Offline checks complete. No models were trained.')


def full_primary(base, records, out):
    import pandas as pd
    shutil.copytree(ARCHIVE/'scripts', out/'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    for item in records:
        rel = item['local_path']
        target = out/rel.replace('public_benchmark_v2/', 'public_benchmark/')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base/rel, target)
        if digest(target) != item['sha256']:
            raise ValueError(target)
    run(out, 'scripts/run_public_shift_benchmark.py', '--force-preprocess')
    for name in ['dataset_audit', 'shift_audit', 'conformal_results', 'subgroup_coverage']:
        filename = f'public_benchmark_{name}.csv'
        ref = pd.read_csv(ARCHIVE/'results'/filename)
        actual = pd.read_csv(out/'results/public_benchmark'/filename)
        pd.testing.assert_frame_equal(actual, ref, check_exact=False, atol=1e-8, rtol=1e-8)
        print(f'Matched {filename} ({len(ref)} rows)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['quick', 'verify-inputs', 'full-primary'])
    parser.add_argument('--inputs', type=Path, help='Directory containing data/raw_large')
    parser.add_argument('--out', type=Path, help='New output directory')
    args = parser.parse_args()
    if args.mode != 'quick':
        if not args.inputs:
            parser.error('--inputs is required')
        records = verify_inputs(args.inputs)
        if args.mode == 'verify-inputs':
            return
    if not args.out:
        parser.error('--out is required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == 'quick':
        quick(out)
    else:
        full_primary(args.inputs, records, out)


if __name__ == '__main__':
    main()
