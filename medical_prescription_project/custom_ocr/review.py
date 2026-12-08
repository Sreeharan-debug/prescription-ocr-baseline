from pathlib import Path
import json
from difflib import SequenceMatcher
import cv2
import numpy as np
import torch
from .data_rx import prepare
from .decoder import beam_search, suggest
from .model import load

ROOT = Path(__file__).parent


def similarity(left, right):
    return SequenceMatcher(None, left.strip().casefold(), right.strip().casefold()).ratio()


def agreement(left, right):
    if any(word.strip() in ('', '—') for word in (left, right)):
        return 'Insufficient readings', None
    score = similarity(left, right)
    if score == 1:
        return 'Exact agreement', score
    return ('Partial agreement' if score >= .8 else 'Disagreement'), score


def readers(device):
    models = [load(ROOT / filename, device) for filename in ('wide.pt', 'attention.pt')]
    return models, json.loads((ROOT / 'vocabulary.json').read_text())


def name_parts(crop, reference):
    """Align OCR words to the largest whitespace gaps, ignoring stray ink at line edges."""
    import re
    tokens = reference.split()
    eligible = [bool(re.search(r'[a-zA-Z]{2}', token)) and
                not re.fullmatch(r'[0-9.,/]*(?:mg|mcg|ml|gm|kg|iu|g|units?)', token, re.I)
                for token in tokens]
    if not any(eligible):
        return
    if len(tokens) == 1:
        yield crop, reference
        return
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if np.median(gray) < 128:
        gray = 255-gray
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    h, w = gray.shape
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    parts = [(x,y,x+width,y+height) for x,y,width,height,area in stats
             if area >= max(3,h*w*.00020) and .12*h < y+height/2 < .85*h]
    if not parts:
        return
    columns = np.zeros(w, dtype=bool)
    for left, _, right, _ in parts:
        columns[left:right] = True
    cols = np.flatnonzero(columns)
    gaps = sorted(np.flatnonzero(np.diff(cols) > max(2,h*.05)),
                  key=lambda i: cols[i+1]-cols[i], reverse=True)
    if len(gaps) < len(tokens)-1:
        return
    cuts = [0] + sorted((cols[i]+cols[i+1])//2 for i in gaps[:len(tokens)-1]) + [w]
    for i, token in enumerate(tokens):
        if not eligible[i]:
            continue
        pieces = [box for box in parts if cuts[i] <= box[0] < cuts[i+1]]
        if pieces and max(b-y for _,y,_,b in pieces) >= .12*h:
            x,y = np.min(pieces,axis=0)[:2]
            r,b = np.max(pieces,axis=0)[2:]
            pad = max(2,int((b-y)*.06))
            yield crop[max(0,y-pad):b+pad,max(cuts[i],x-pad):min(cuts[i+1],r+pad)], token


def regions(image, boxes):
    """Prefer complete lines before considering partially overlapping fragments."""
    height, width = image.shape[:2]
    candidates = []
    for polygon, reference in boxes:
        points = np.asarray(polygon).reshape(-1, 2)
        x, y = np.maximum(points.min(0).astype(int), 0)
        right, bottom = np.minimum(points.max(0).astype(int)+1, [width,height])
        if right-x >= 4 and bottom-y >= 4 and reference.strip():
            candidates.append((x,y,right,bottom,reference))
    found = []
    for x,y,right,bottom,reference in sorted(candidates,key=lambda box: box[2]-box[0],reverse=True):
        if any(max(0,min(right,r)-max(x,l))*max(0,min(bottom,b)-max(y,t))
               > .60*(right-x)*(bottom-y) for l,t,r,b,_ in found):
            continue
        found.append((x,y,right,bottom,reference))
    for x,y,right,bottom,reference in sorted(found,key=lambda box:(box[1],box[0])):
        yield from name_parts(image[y:bottom,x:right],reference)


@torch.inference_mode()
def recognize(crops, resources, device):
    models, vocabulary = resources
    rows = []
    for start in range(0,len(crops),32):
        chunk = crops[start:start+32]
        images = np.stack([prepare(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),256)
                           for crop,_ in chunk])
        inputs = torch.from_numpy(images[:,None]).to(device)
        predictions = []
        scores = []
        for model in models:
            logits = model(inputs)
            probabilities = logits.exp().transpose(0,1).cpu().numpy()
            words = [beam_search(p,model.alphabet) for p in probabilities]
            predictions.append(words)
            # Sum all CTC paths for each decoded sequence, including repeats.
            targets = [model.alphabet.index(c)+1 for word in words for c in word]
            losses = torch.nn.functional.ctc_loss(
                logits.cpu(), torch.tensor(targets, dtype=torch.long),
                torch.full((len(words),), logits.size(0)), torch.tensor(list(map(len,words))),
                reduction='none')
            scores.append((-losses).exp().clamp(max=1).tolist())
        for i, (wide, attention) in enumerate(zip(*predictions)):
            candidate = suggest(wide,vocabulary)
            rows.append({'Wide CRNN':wide or '—','Attention CRNN':attention or '—',
                         'Spelling suggestion':candidate if candidate != wide else '—',
                         'scores': [scores[0][i], scores[1][i]]})
    return rows
