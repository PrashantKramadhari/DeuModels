"""Tiny copies of every training file, for stepping through training in a debugger.

    python tools/make_debug_data.py            # 64 training rows + 16 validation rows per file
    python tools/make_debug_data.py --rows 16
    python tools/make_debug_data.py --if_missing   # what VS Code runs before each debug entry: only missing files

Writes dataset/<mode>/debug/<same file name> (and <name>_val.<ext> next to it), taking the first rows of the real
files. The VS Code "Run and Debug" entries (tools/make_launchers.py) train on these, so one epoch takes seconds and
a breakpoint is reached at once. The real data is only read. Safe to run again; delete dataset/*/debug/ to remove.
"""
import argparse, itertools, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from make_launchers import debug_data_files, debug_path  # noqa: E402


def head_jsonl(src, dst, n, skip=0):
    with open(src, encoding='utf-8') as f, open(dst, 'w', encoding='utf-8') as g:
        g.writelines(itertools.islice(f, skip, skip + n))


def head_parquet(src, dst, n, skip=0):
    import pyarrow as pa, pyarrow.parquet as pq
    rows, got = [], 0
    for batch in pq.ParquetFile(src).iter_batches(batch_size=max(n + skip, 1)):  # reads only the first batches
        rows.append(batch)
        got += batch.num_rows
        if got >= n + skip:
            break
    pq.write_table(pa.Table.from_batches(rows).slice(skip, n), dst)


def copy_head(src, dst, n, skip=0):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    (head_parquet if src.endswith('.parquet') else head_jsonl)(src, dst, n, skip)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', type=int, default=64, help='training rows per file (validation gets a quarter)')
    ap.add_argument('--if_missing', action='store_true',
                    help='only make files that do not exist yet (VS Code runs this before every debug entry)')
    args = ap.parse_args()
    os.chdir(ROOT)
    n_val = max(args.rows // 4, 2)
    for src in debug_data_files():
        if not os.path.exists(src):
            print(f'skip (not here): {src}')
            continue
        dst = debug_path(src)
        if args.if_missing and os.path.exists(dst):
            continue
        copy_head(src, dst, args.rows)
        base, ext = os.path.splitext(src)
        dbase, _ = os.path.splitext(dst)
        # Validation rows: from the real _val file when there is one, else the rows right after the training rows.
        if base.endswith('_val'):          # a validation file itself (e.g. --val_data_path): no _val of its own
            pass
        elif os.path.exists(f'{base}_val{ext}'):
            copy_head(f'{base}_val{ext}', f'{dbase}_val{ext}', n_val)
        else:
            copy_head(src, f'{dbase}_val{ext}', n_val, skip=args.rows)
        print(f'{dst}  ({args.rows} rows' + ('' if base.endswith('_val') else f', +{n_val} validation') + ')')


if __name__ == '__main__':
    main()
