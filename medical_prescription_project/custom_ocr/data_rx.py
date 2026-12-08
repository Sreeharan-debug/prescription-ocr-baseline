import csv
import io
import zipfile
import hashlib
import cv2
import numpy as np


def split(archive, name):
    with zipfile.ZipFile(archive) as z:
        path = next(p for p in z.namelist() if p.endswith('/'+name+'_labels.csv'))
        folder = path.rsplit('/', 1)[0] + '/' + name + '_words/'
        for row in csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig'))):
            raw = z.read(folder + row['IMAGE'])
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            yield hashlib.sha256(image.tobytes()).hexdigest(), image, row['MEDICINE_NAME'].strip().lower()


def prepare(image, width=160):
    resized = cv2.resize(image, (width, 32), interpolation=cv2.INTER_AREA)
    return (127.5 - resized.astype(np.float32)) / 127.5


def additional_words(archive, seen, partition='train', width=160):
    import re
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        rows = csv.DictReader(io.StringIO(z.read(partition + '2.csv').decode('latin1')))
        for row in rows:
            text = row['IDENTITY'].strip().lower()
            path = f'images/images/{partition}/' + row['FILENAME']
            if path not in names or not re.fullmatch('[a-z]+(?:[ -][a-z]+)*', text):
                continue
            if len(text) + sum(a == b for a, b in zip(text, text[1:])) > width // 8:
                continue
            image = cv2.imdecode(np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            key = hashlib.sha256(image.tobytes()).hexdigest()
            if key not in seen:
                seen.add(key)
                yield key, prepare(image, width), text
