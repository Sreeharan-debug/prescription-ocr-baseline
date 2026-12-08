"""Build a reproducible split with disjoint normalized drug names."""
import hashlib
import random
import re
import numpy as np
import pyarrow.parquet as pq
from data_rx import split, additional_words, prepare, cv2

WIDTH = 256


def normalize(text):
    return re.sub('[^a-z]', '', text.lower())


def build(primary, secondary, iam=None, additional=None):
    seen = set()
    groups = {}
    for part in ('training', 'validation', 'testing'):
        rows = []
        for key, image, text in split(primary, part):
            if key not in seen:
                seen.add(key)
                rows.append((prepare(image, WIDTH), text))
        groups[part] = rows
    primary_words = {normalize(t) for rows in groups.values() for _, t in rows}
    extra = list(additional_words(secondary, seen, 'train', WIDTH))
    test = list(additional_words(secondary, seen, 'test', WIDTH))
    candidates = sorted({normalize(t) for _, _, t in test} - primary_words)
    reserved = set(random.Random(42).sample(candidates, 40))
    groups['extra'] = [(x,t) for _, x,t in extra if normalize(t) not in reserved]
    familiar = {normalize(t) for _, t in groups['extra']}
    groups['secondary'] = [(x,t) for _,x,t in test if normalize(t) in familiar]
    groups['unseen'] = [(x,t) for _,x,t in test if normalize(t) in reserved]
    if additional:
        import csv, io, zipfile
        with zipfile.ZipFile(additional) as archive:
            data = archive.read('doctor_handwriting_labels.csv').decode('utf-8-sig')
            before = len(groups['extra'])
            for row in csv.DictReader(io.StringIO(data)):
                text = row['label'].lower().strip()
                if not re.fullmatch('[a-z]+(?: [a-z]+)*', text) or len(text)>16:
                    continue
                if any(word in normalize(text) for word in reserved):
                    continue
                raw = archive.read('img/img/' + row['filename'])
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
                if image is None:
                    continue
                key = hashlib.sha256(image.tobytes()).hexdigest()
                if key not in seen:
                    seen.add(key)
                    groups['extra'].append((prepare(image, WIDTH), text))
            print('Additional prescription crops', len(groups['extra'])-before)
    print('Reserved names:', sorted(reserved))
    if not iam:
        return groups
    words = []
    for batch in pq.ParquetFile(iam).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            text = row['text'].strip().lower()
            if not re.fullmatch('[a-z]{3,20}', text) or text in reserved:
                continue
            image = cv2.imdecode(np.frombuffer(row['image']['bytes'], np.uint8), 0)
            if image is None:
                continue
            key = hashlib.sha256(image.tobytes()).hexdigest()
            if key not in seen:
                seen.add(key)
                words.append((prepare(image, WIDTH), text))
    groups['iam'] = words
    for part, rows in groups.items():
        print(part, len(rows), len(set(t for _, t in rows)))
        if part in ('training','extra','iam','validation'):
            assert not reserved.intersection(normalize(t) for _, t in rows)
    return groups
