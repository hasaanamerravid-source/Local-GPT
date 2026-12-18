import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from chatbot import TfidfRetriever, STOPWORDS          # noqa: E402
from chatbot import words_and_grams, _bigrams          # noqa: E402

kb_path = os.path.join(HERE, "knowledge.json")
try:
    with open(kb_path, "r", encoding="utf-8") as handle:
        entries = json.load(handle).get("entries", [])
except (OSError, json.JSONDecodeError) as exc:
    print(f"cannot read {kb_path}: {exc}")
    sys.exit(1)

r = TfidfRetriever(entries)

for q in sys.argv[1:]:
    print('=' * 70)
    print('QUERY:', q)
    # word ranking
    w, g = words_and_grams(q)
    print('content words:', w)
    ranked = []
    for i, e in enumerate(entries):
        for qv in e.get('q', []):
            qw = [x for x in words_and_grams(qv)[0]]
            shared = set(w) & set(qw)
            if shared:
                ranked.append((len(shared), i, qv, sorted(shared)))
    ranked.sort(reverse=True)
    for row in ranked[:5]:
        print('  WORD', row)
    # phrase ranking
    qg = _bigrams(q)
    pr = []
    for i, e in enumerate(entries):
        for qv in e.get('q', []):
            dg = _bigrams(qv)
            s = 2 * sum((qg & dg).values()) / (sum(qg.values()) + sum(dg.values()))
            pr.append((round(s, 3), i, qv))
    pr.sort(reverse=True)
    for row in pr[:5]:
        print('  PHRASE', row)
    idx, combined, ws, gs = r.query(q)
    pi, ps = r.phrase_query(q)
    print(f'  BEST word_idx={idx} word_score={ws:.3f} | phrase_idx={pi} phrase_score={ps:.3f}')