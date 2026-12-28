import os
import json
import subprocess
import sys
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = Path.cwd()
source = Path(os.environ['COCONDENSER_INPUT'])


def run(folder, fold, lr, batch, merge, smoke=False):
    qrels = source / f'fold_{fold}'
    if not smoke and (folder / 'complete').exists():
        return evaluate(folder, qrels, merge)
    if folder.exists():
        from datetime import datetime
        folder.rename(folder.with_name(folder.name + '.failed-' + datetime.now().strftime('%Y%m%d-%H%M%S')))
    folder.mkdir(parents=True)
    for name in ['query_info_encoded.json', 'dataset_info_encoded.json']:
        (folder / name).symlink_to(source / name)
    if smoke:
        qrels = folder / 'sample'
        qrels.mkdir()
        for split, size in [('train', 16), ('valid', 4), ('test', 4)]:
            data = json.loads((source / 'fold_0' / f'{split}.json').read_text())
            sample = dict(list((q, docs) for q, docs in data.items() if any(docs.values()))[:size])
            (qrels / f'{split}.json').write_text(json.dumps(sample))
        corpus = folder / 'bert/corpus'
        corpus.mkdir(parents=True)
        with open(source / 'bert/corpus/split00.json') as src, open(corpus / 'split00.json', 'w') as dst:
            for _ in range(1200):
                dst.write(next(src))
    else:
        (folder / 'bert').mkdir()
        (folder / 'bert/corpus').symlink_to(source / 'bert/corpus')
    args = ['bash', str(scripts / 'pipeline.sh'), 'bert', 'encoding', str(qrels),
            str(lr), str(batch), str(merge), '20' if merge else '10']
    print(folder, args)
    if not smoke:
        initial = folder / 'encoding/initial'
        initial.mkdir(parents=True)
        shared = root / 'initial_corpus'
        if (shared / 'SHA256SUMS').exists():
            subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=shared, check=True)
            (initial / 'corpus').symlink_to(shared)
    with open(folder / 'run.log', 'w') as log:
        subprocess.run(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)


    if not smoke and not shared.exists():
        import shutil
        shutil.copytree(initial / 'corpus', shared)
        with open(shared / 'SHA256SUMS', 'w') as f:
            subprocess.run(['sha256sum', *(p.name for p in sorted(shared.glob('split*.pt')))], cwd=shared, stdout=f, check=True)
    result = evaluate(folder, qrels, merge)
    (folder / 'complete').touch()
    return result


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def mean(scores):
    return {m: sum(row[m] for row in scores.values()) / len(scores)
            for m in next(iter(scores.values()))}


def evaluate(folder, qrels, merge, filename='dev.rank.tsv'):
    import pytrec_eval
    truth = json.loads((qrels / ('test.json' if merge else 'valid.json')).read_text())
    ranks = {}
    with open(folder / filename) as f:
        for line in f:
            q, doc, score = line.split()
            ranks.setdefault(q, {})[doc] = float(score)
    assert ranks.keys() == truth.keys()
    assert all(len(docs) == (20 if merge else 10) for docs in ranks.values())
    metrics = [f'{metric}_{k}' for k in (5, 10) for metric in ('map_cut', 'ndcg_cut', 'recall')]
    scores = pytrec_eval.RelevanceEvaluator(truth, metrics if merge else ['ndcg_cut_10']).evaluate(ranks)
    assert scores.keys() == truth.keys()
    save(folder / 'metrics.json', mean(scores))
    save(folder / 'per_case.json', scores)
    print(folder, len(scores), mean(scores))
    return ranks, scores


def experiment():
    from itertools import product
    for group, folds in [('5_fold', range(5)), ('annotators', [100])]:
        results = []
        for lr, batch in product([5e-6, 1e-5], [8, 16]):
            scores = []
            for fold in folds:
                folder = root / 'grid' / group / f'lr{lr}_bs{batch}' / f'fold_{fold}'
                _, values = run(folder, fold, lr, batch, 0)
                scores.extend(row['ndcg_cut_10'] for row in values.values())
            results.append(dict(lr=lr, batch=batch, cases=len(scores), ndcg_cut_10=sum(scores)/len(scores)))
            save(root / f'{group}_validation.json', results)
        best = max(results, key=lambda row: row['ndcg_cut_10'])
        save(root / f'{group}_best.json', best)
        print(group, 'selected', best)
        combined, scores = {}, {}
        for fold in folds:
            folder = root / 'final' / f'fold_{fold}'
            ranks, values = run(folder, fold, best['lr'], best['batch'], 1)
            assert not combined.keys() & ranks.keys()
            combined.update(ranks)
            scores.update(values)
        assert len(combined) == len(scores) == 141
        save(root / f'coCondenser_{group}_results.json', combined)
        save(root / f'{group}_metrics.json', mean(scores))
        print(group, mean(scores))


if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        run(root / 'smoke', 0, 5e-6, 16, 1, True)
    elif sys.argv[1] == 'without_ft':
        folder = root / 'without_ft'
        folder.mkdir()
        (folder / 'query_info_encoded.json').symlink_to(source / 'query_info_encoded.json')
        (folder / 'bert').mkdir()
        (folder / 'bert/corpus').symlink_to(source / 'bert/corpus')
        qrels = source / 'fold_100'
        subprocess.run(['bash', str(scripts / 'encode_and_index_search_without_ft.sh'),
                        'bert', str(qrels), 'encoding', 'Luyu/co-condenser-marco-retriever', '20'],
                       cwd=folder, check=True)
        ranks, _ = evaluate(folder, qrels, True, 'test.rank.tsv')
        save(root / 'coCondenser_without_ft_result.json', ranks)
    elif sys.argv[1] == 'full':
        experiment()
