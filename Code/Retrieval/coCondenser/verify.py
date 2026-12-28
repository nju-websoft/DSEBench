from pathlib import Path

folder = Path.cwd()
root = folder.parent
for stage in ['s1', 's2']:
    model = f'retriever_model_{stage}'
    digest = (folder / model / 'SHA256SUMS').read_text().split()[0]
    for other in root.glob(f'fold_*/{model}/SHA256SUMS'):
        if other.parent.parent == folder or not (other.parent.parent / 'complete').exists():
            continue
        if other.read_text().split()[0] == digest:
            raise RuntimeError(f'Identical {stage} weights in {folder} and {other}')
