import json
import sys
from pathlib import Path

from datasets import load_dataset


def read(path):
    return json.loads(path.read_text())


def check(qrels, merge, stage):
    train = read(qrels / 'train.json')
    if merge:
        train.update(read(qrels / 'valid.json'))
    queries = read(Path('query_info_encoded.json'))
    docs = read(Path('dataset_info_encoded.json'))
    expected = {q: [docs[d] for d, score in rel.items() if score > 0]
                for q, rel in train.items() if any(rel.values())}
    paths = list(Path('bert/train' if stage == 's1' else 'bert/train-hn').glob('*.json'))
    assert len(paths) == (1 if stage == 's1' else 2)
    for path in paths:
        data = load_dataset('json', 'default', data_files={'train': [str(path.resolve())]})['train']
        ids = list(expected)
        if '.hn.' in path.name:
            ids = list(dict.fromkeys(line.split('\t')[0] for line in open('hn.rank.tsv')))
        assert len(data) == len(expected) == len(ids) and set(ids) == expected.keys()
        positives = 0
        for q, row in zip(ids, data):
            assert row['query'] == queries[q] and row['positives'] == expected[q], q
            assert row['negatives'], q
            positives += len(row['positives'])
            if q == 'l1_77':
                print(q, len(train[q]), len(row['positives']))
        print(path, len(data), 'rows', positives, 'positives, zero-score positives 0')
        if merge and qrels.name == 'fold_100':
            assert (len(data), positives) == (4029, 47121)


if __name__ == '__main__':
    check(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
