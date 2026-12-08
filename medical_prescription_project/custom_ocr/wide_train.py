"""Train a fresh CRNN on IAM, then balance two prescription sources."""
import json
import sys
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from model import PrescriptionCRNN, load
from wide_data import build, WIDTH

folder = Path(__file__).parent
device = 'cuda' if torch.cuda.is_available() else 'cpu'
alphabet = 'abcdefghijklmnopqrstuvwxyz -'
checkpoint = folder / 'wide.pt'


def augment(x):
    # Use light borders, small writing slopes, horizontal slant and ink variation.
    n = len(x)
    noise = torch.rand(n, 7, device=device) * 2 - 1
    matrix = torch.eye(2, 3, device=device).repeat(n, 1, 1)
    matrix[:, 0, 0] += noise[:, 0] * .07
    matrix[:, 1, 1] += noise[:, 1] * .10
    matrix[:, 0, 1] = noise[:, 2] * .035
    matrix[:, 1, 0] = noise[:, 3] * .13
    matrix[:, 1, 2] = noise[:, 4] * .07
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode='border', align_corners=False)
    contrast = 1 + noise[:, 5, None, None, None] * .22
    return (x * contrast + noise[:, 6, None, None, None] * .08 + torch.randn_like(x)*.035).clamp(-1,1)


def errors(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(x != y)))
    return row[-1]


@torch.inference_mode()
def evaluate(model, rows):
    model.eval()
    truth = [t for _, t in rows]
    guesses = []
    for start in range(0, len(rows), 64):
        batch = np.stack([x for x,_ in rows[start:start+64]])
        guesses.extend(model.decode(model(torch.from_numpy(batch[:,None]).to(device))))
    pairs = list(zip(guesses, truth, strict=True))
    correct = sum(a == b for a,b in pairs)
    return dict(correct=correct, total=len(rows), accuracy=correct/len(rows),
                cer=sum(errors(a,b) for a,b in pairs)/sum(map(len,truth)))


def stage(model, groups, sources, epochs, lr, attention=False):
    rows = [row for src in sources for row in groups[src]]
    images = torch.from_numpy(np.stack([x for x,_ in rows])[:,None]).to(device)
    targets = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([alphabet.index(c)+1 for c in t]) for _,t in rows], batch_first=True).to(device)
    lengths = torch.tensor([len(t) for _,t in rows])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr*.08)
    best = float('inf')
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(rows))
        if len(sources) == 2:
            n = len(groups[sources[0]])
            m = len(rows)-n
            extra = torch.cat([torch.randperm(m) for _ in range((n+m-1)//m)])[:n]
            order = torch.stack((torch.randperm(n), extra+n), 1).flatten()
        for idx in order.split(64):
            x = augment(images[idx])
            logits = model(x)
            sizes = torch.full((len(idx),), logits.size(0), dtype=torch.long)
            loss = F.ctc_loss(logits, targets[idx], sizes, lengths[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        schedule.step()
        metrics = evaluate(model, groups['validation'])
        print(sources, epoch+1, round(loss.item(),3), metrics)
        if len(sources) == 2 and metrics['cer'] < best:
            best = metrics['cer']
            torch.save(dict(weights=model.state_dict(), alphabet=alphabet, width=WIDTH,
                            attention=attention, epoch=epoch+1), checkpoint)


if __name__ == '__main__':
    torch.manual_seed(42)
    groups = build(*sys.argv[1:])
    attention = len(sys.argv) == 5
    if attention:
        checkpoint = folder / 'attention.pt'
    model = PrescriptionCRNN(alphabet, attention).to(device)
    stage(model, groups, ['iam'], 8, .001)
    stage(model, groups, ['training','extra'], 30, .0006, attention)
    best_model = load(checkpoint, device)
    report = {part:evaluate(best_model, groups[part]) for part in ('testing','secondary','unseen')}
    report['reserved'] = sorted(set(t for _,t in groups['unseen']))
    report['counts'] = {k:len(v) for k,v in groups.items()}
    print(report)
    checkpoint.with_name(checkpoint.stem + '_results.json').write_text(json.dumps(report, indent=2))
