import json

from check import read
from grid_search import source

queries = read(source / 'query_info_encoded.json')
docs = read(source / 'dataset_info_encoded.json')
ids = set()
for part in sorted((source / 'bert/corpus').glob('*.json')):
    for line in part.open():
        row = json.loads(line)
        doc = row['text_id']
        assert doc not in ids and row['text'] == docs[doc]
        ids.add(doc)
assert len(ids) == 46615 and ids == docs.keys()
print(len(queries), 'encoded queries,', len(ids), 'unique corpus entries')
test_ids = set()
for fold, n, k in zip([0, 1, 2, 3, 4, 100], [98, 101, 103, 101, 101, 4029], [28, 28, 28, 28, 29, 141]):
    path = source / f'fold_{fold}'
    train, valid, test = [read(path / f'{split}.json') for split in ('train', 'valid', 'test')]
    assert not train.keys() & valid.keys() and not (train | valid).keys() & test.keys()
    for q, rel in (train | valid | test).items():
        assert q in queries and rel.keys() <= ids and min(rel.values()) >= 0
    merged = train | valid
    assert sum(any(rel.values()) for rel in merged.values()) == n and len(test) == k
    count = sum(score > 0 for rel in merged.values() for score in rel.values())
    print(fold, len(train), len(valid), len(test), n, count)
    if fold == 100:
        assert count == 47121 and sum(v > 0 for v in train['l1_77'].values()) == 1
    else:
        assert not test_ids & test.keys()
        test_ids.update(test)
assert len(test_ids) == 141
