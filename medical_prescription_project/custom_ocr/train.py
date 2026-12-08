import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data_rx import split, prepare, additional_words
from model import PrescriptionCRNN, load

archive, score_file = sys.argv[1:3]
scores = json.loads(Path(score_file).read_text())
device = 'cuda' if torch.cuda.is_available() else 'cpu'
out = Path(__file__).parent
seen = set()


def dataset(name):
    rows = []
    for key, image, text in split(archive, name):
        if key not in seen:
            seen.add(key)
            rows.append((key, prepare(image), text))
    print(name, len(rows))
    keys, images, texts = zip(*rows)
    return keys, torch.tensor(np.stack(images), device=device).unsqueeze(1), texts


keys, images, labels = dataset('training')
_, validation, val_labels = dataset('validation')
_, test, test_labels = dataset('testing')
primary_size = len(labels)
control = sys.argv[3:] == ['--control']
expanded = len(sys.argv) > 3 and not control
if expanded:
    extra_keys, extra_images, extra_labels = zip(*additional_words(sys.argv[3], seen))
    print('Additional crops and unique names', len(extra_keys), len(set(extra_labels)))
    keys += extra_keys
    labels += extra_labels
    images = torch.cat([images, torch.tensor(np.stack(extra_images), device=device).unsqueeze(1)])
alphabet = ''.join(sorted(set(''.join(labels))))
targets = nn.utils.rnn.pad_sequence([torch.tensor([alphabet.index(c)+1 for c in s])
                                     for s in labels], batch_first=True).to(device)
lengths = torch.tensor(list(map(len, labels)))
criterion = nn.CTCLoss(reduction='none')


@torch.no_grad()
def predict(model, data):
    model.eval()
    return [text for batch in data.split(64) for text in model.decode(model(batch))]


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(x != y)))
    return row[-1]


def evaluate(predictions, truth):
    pairs = list(zip(predictions, truth, strict=True))
    correct = sum(a == b for a, b in pairs)
    cer = sum(distance(a,b) for a,b in pairs) / sum(map(len, truth))
    return dict(correct=correct, total=len(truth), accuracy=correct/len(truth), cer=cer)


def train(name, assisted):
    torch.manual_seed(42)
    model = PrescriptionCRNN(alphabet).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    epochs = 45 if expanded or control else 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    weights = torch.tensor([1 + 0.5*scores.get(k, 0) if assisted else 1.0 for k in keys], device=device)
    weights /= weights.mean()
    best = float('inf')
    checkpoint = out / (name + '.pt')
    for epoch in range(epochs):
        model.train()
        # Finish on the primary dataset to adapt to its handwriting and shorter names.
        count = primary_size if expanded and epoch >= 30 else len(labels)
        for idx in torch.randperm(count).split(32):
            x = images[idx]
            x = x + torch.randn_like(x)*0.04
            logits = model(x)
            sizes = torch.full((len(idx),), logits.size(0), dtype=torch.long)
            losses = criterion(logits, targets[idx], sizes, lengths[idx])
            loss = (weights[idx]*losses / lengths[idx].to(device)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        scheduler.step()
        metrics = evaluate(predict(model, validation), val_labels)
        print(name, epoch+1, round(metrics['accuracy'],4), round(metrics['cer'],4))
        if metrics['cer'] < best:
            best = metrics['cer']
            torch.save(dict(weights=model.state_dict(), alphabet=alphabet, epoch=epoch+1), checkpoint)
    return checkpoint


if expanded or control:
    experiment = 'expanded' if expanded else 'control'
    paths = [train(experiment, False)]
else:
    paths = [train('supervised', False), train('assisted', True)]
results = {p.stem: evaluate(predict(load(p,device), test), test_labels) for p in paths}
print(results)
report = f'{experiment}_results.json' if expanded or control else 'results.json'
(out / report).write_text(json.dumps(results, indent=2))
