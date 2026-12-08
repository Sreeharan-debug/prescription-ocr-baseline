import os
import sys
import json
from pathlib import Path
from data_rx import split, cv2
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
from paddleocr import TextRecognition

reader = TextRecognition(model_name='PP-OCRv6_medium_rec', device='gpu:0')
rows = list(split(sys.argv[1], 'training'))
scores = {}
for start in range(0, len(rows), 32):
    batch = rows[start:start+32]
    images = [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) for _, image, _ in batch]
    results = reader.predict(images, batch_size=len(images))
    for (key, _, label), result in zip(batch, results, strict=True):
        if result['rec_text'].strip().lower() == label:
            scores[key] = float(result['rec_score'])
    if start % 512 == 0:
        print(start, len(scores))
Path(sys.argv[2]).write_text(json.dumps(scores))
print('Teacher matches', len(scores))
