"""Compare word recognizers and decoding, without using test labels for corrections."""
import csv
import json
import sys
import time
import numpy as np
from wide_train import evaluate, errors, device, torch, folder, load
from wide_data import build, split, prepare
from decoder import beam_search, suggest


def metrics(pairs):
    correct = sum(a == b for a,b in pairs)
    return {'correct':correct,'total':len(pairs),'accuracy':correct/len(pairs),
            'cer':sum(errors(a,b) for a,b in pairs)/sum(len(b) for _,b in pairs)}


def test(model, rows, vocabulary, name, part, writer, legacy_text):
    results = {key:[] for key in ('greedy','beam','dictionary')}
    timing = []
    fixed = harmed = 0
    for i, (x,label) in enumerate(rows):
        start = time.perf_counter()
        logits = model(torch.from_numpy(x)[None,None].to(device))
        raw = model.decode(logits)[0]
        direct = time.perf_counter()
        beam = beam_search(logits.exp().squeeze(1).cpu().numpy(), model.alphabet)
        corrected = suggest(beam, vocabulary)
        if i:
            timing.append([(direct-start)*1000,(time.perf_counter()-start)*1000])
        fixed += beam != label and corrected == label
        harmed += beam == label and corrected != label
        for key, value in zip(results,(raw, beam, corrected)):
            results[key].append((value,label))
        writer.writerow([name,part,i,label,raw,beam,corrected,legacy_text[i] if part=='testing' else ''])
    scores = {key:metrics(pairs) for key,pairs in results.items()}
    scores.update(fixed=fixed,harmed=harmed,median_ms=np.median(timing,axis=0).tolist())
    return scores


@torch.inference_mode()
def run(primary, secondary, extra, legacy):
    groups = build(primary,secondary,additional=extra)
    old = json.loads(open(legacy).read())
    seen = set()
    narrow = []
    ids = []
    for part in ('training','validation','testing'):
        for key, img, t in split(primary,part):
            if key in seen:
                continue
            seen.add(key)
            if part == 'testing':
                narrow.append((prepare(img),t))
                ids.append(key)
    assert ids == list(old) and all(old[k][0]==t for k,(_,t) in zip(ids,narrow))
    report = {'legacy':metrics([(v[1].lower().strip(),v[0]) for v in old.values()])}
    report['legacy'].update(median_ms=1000*np.median([v[3] for v in list(old.values())[1:]]),
                            warnings=sum(v[4] for v in old.values()),
                            contains_exact_word=sum(' '+v[0]+' ' in ' '+v[1].lower()+' ' for v in old.values()))
    for name in ('supervised','assisted','control','expanded'):
        report[name] = evaluate(load(folder/(name+'.pt'),device),narrow)
    vocabulary = sorted({t for k in ('training','extra') for _,t in groups[k]})
    (folder/'vocabulary.json').write_text(json.dumps(vocabulary,indent=2))
    with (folder/'predictions.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['model','split','index','reference','greedy','beam','suggestion','legacy_merged'])
        for name in ('wide','attention'):
            model = load(folder/(name+'.pt'),device)
            report[name] = {}
            for part in ('testing','secondary','unseen'):
                report[name][part] = test(model,groups[part],vocabulary,name,part,writer,
                                          [old[key][1] for key in ids])
    (folder/'benchmark.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    run(*sys.argv[1:])
