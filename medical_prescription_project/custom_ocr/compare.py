"""Evaluate held-out word crops from the second dataset, excluding pixel duplicates."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from data_rx import additional_words, split
from model import load

primary, secondary = sys.argv[1:]
seen = {key for part in ('training', 'validation', 'testing')
        for key, _, _ in split(primary, part)}
train_words = {text for _, _, text in additional_words(secondary, seen)}
_, images, labels = zip(*additional_words(secondary, seen, 'test'))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
inputs = torch.tensor(np.stack(images), device=device).unsqueeze(1)
folder = Path(__file__).parent
report = {'total': len(labels), 'names': len(set(labels)),
          'crops_with_names_seen_in_secondary_training': sum(t in train_words for t in labels)}
with torch.inference_mode():
    for name in ('supervised', 'control', 'expanded'):
        model = load(folder / (name + '.pt'), device)
        guesses = [word for batch in inputs.split(32) for word in model.decode(model(batch))]
        report[name] = sum(a == b for a,b in zip(guesses, labels, strict=True))
print(report)
(folder / 'secondary_test.json').write_text(json.dumps(report, indent=2))
