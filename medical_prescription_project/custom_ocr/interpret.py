"""Conservative dictionary matching for prescription summaries."""
import re
from difflib import SequenceMatcher


def exact_matches(text, database):
    found = {}
    occupied = []
    aliases = [(alias, med) for med, info in database.items()
               for alias in [med, *info.get('brands', [])] if alias.strip()]
    for alias, med in sorted(aliases, key=lambda item: -len(item[0])):
        for match in re.finditer(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', text, re.I):
            if any(a <= match.start() and match.end() <= b and match.span() != (a,b)
                   for a,b in occupied):
                continue
            occupied.append(match.span())
            found[med] = match.group()
    return found


def consensus(readings, database):
    """Vote on a single crop, rejecting weak or ambiguous generic-name matches."""
    votes = {}
    for engine, raw in readings.items():
        word = raw.strip(' .,').casefold()
        exact = exact_matches(word, database)
        if len(exact) > 1:
            return None
        if exact:
            name, score = next(iter(exact)), 1.0
        else:
            if len(word) < 6 or not word.isalpha():
                continue
            ranked = sorted(((SequenceMatcher(None, word, name.casefold()).ratio(), name)
                             for name in database if len(name) >= 6), reverse=True)
            if not ranked:
                continue
            score, name = ranked[0]
            if score < .72 or (len(ranked) > 1 and score - ranked[1][0] < .10):
                continue
        votes.setdefault(name, {})[engine] = {'reading':raw, 'similarity':round(score, 4)}
    if len(votes) != 1:
        return None
    name, evidence = next(iter(votes.items()))
    if len(evidence) >= 2 and max(v['similarity'] for v in evidence.values()) >= .80:
        return name, evidence
    return None


def summarize(outputs, database, candidates=None):

    matches = {}
    strengths, schedules = set(), set()
    for engine, tokens in outputs.items():
        text = ' '.join(tokens or [])
        for med, evidence in exact_matches(text, database).items():
            matches.setdefault(med, {})[engine] = evidence
        strengths.update(re.findall(r'(?<![\w.])\d+(?:\.\d+)?\s*(?:mcg|µg|μg|ng|mg|g|ml|iu)\b', text, re.I))
        schedules.update(re.findall(r'\b\d\s*-\s*\d\s*-\s*\d\b', text))
    names = set(matches).union(candidates or {})
    candidate = next(iter(names)) if len(names) == 1 else None
    return {'suggested_medicine': candidate.capitalize() if candidate else None,
            'verification_required': True, 'exact_dictionary_matches': matches,
            'same_crop_consensus': candidates or {},
            'strength_text_unverified': sorted(strengths),
            'schedule_text_unverified': sorted(schedules)}
