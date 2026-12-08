"""CTC prefix search. Keep separate probabilities for blank and nonblank endings."""
from collections import defaultdict


def beam_search(probabilities, alphabet, width=8):
    beam = {'': (1., 0.)}
    for row in probabilities.tolist():
        if row[0] > .9999:
            beam = {s: (blank + end, 0.) for s, (blank, end) in beam.items()}
            continue
        choices = sorted(range(1, len(row)), key=row.__getitem__, reverse=True)[:8]
        candidates = defaultdict(lambda: [0., 0.])
        for prefix, (blank, end) in beam.items():
            total = blank + end
            candidates[prefix][0] += total * row[0]
            for k in choices:
                char = alphabet[k-1]
                if prefix.endswith(char):
                    candidates[prefix][1] += end * row[k]
                    candidates[prefix + char][1] += blank * row[k]
                else:
                    candidates[prefix + char][1] += total * row[k]
        beam = dict(sorted(candidates.items(), key=lambda item: sum(item[1]), reverse=True)[:width])
    return next(iter(beam))


def one_edit(a, b):
    if len(a) > len(b):
        a, b = b, a
    if len(a) == len(b):
        return sum(x != y for x,y in zip(a,b)) == 1
    if len(b) != len(a)+1:
        return False
    i = next((i for i, pair in enumerate(zip(a,b)) if pair[0]!=pair[1]), len(a))
    return a[i:] == b[i+1:]


def suggest(word, vocabulary):
    if len(word) < 5 or word in vocabulary:
        return word
    matches = [candidate for candidate in vocabulary if one_edit(word, candidate)]
    return matches[0] if len(matches) == 1 else word
