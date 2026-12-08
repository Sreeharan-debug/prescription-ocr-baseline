"""Read a single, tightly cropped handwritten medicine name."""
import argparse
import json
from decoder import beam_search, suggest
from pathlib import Path
import torch
import cv2
import numpy as np
from data_rx import prepare
from model import load

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', choices=['supervised', 'assisted', 'expanded', 'control', 'wide', 'attention'], default='supervised')
    parser.add_argument('--beam', action='store_true')
    parser.add_argument('--suggest', action='store_true', help='Show a separate spelling candidate')
    args = parser.parse_args()
    image = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error('Cannot decode the supplied image')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(Path(__file__).with_name(args.model+'.pt'), device)
    with torch.inference_mode():
        width = 256 if args.model in ('wide','attention') else 160
        inputs = torch.from_numpy(prepare(image, width))[None, None].to(device)
        logits = model(inputs)
        text = model.decode(logits)[0]
        if args.beam:
            text = beam_search(logits.exp().squeeze(1).cpu().numpy(), model.alphabet)
        print(text or '[blank]')
        if args.suggest:
            vocabulary = json.loads(Path(__file__).with_name('vocabulary.json').read_text())
            candidate = suggest(text, vocabulary)
            if candidate != text:
                print('Unverified spelling suggestion:', candidate)
