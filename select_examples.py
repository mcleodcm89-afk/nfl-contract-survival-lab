"""Choose about 20 varied example contracts for the public page, so the full hand-collected data set is not published.
Deterministic greedy cover within quotas (five per contract length, at most three per position group, seven completed): each pick adds the most not-yet-covered categories (position group, contract length,
outcome, signing year, age band, draft band, new team); ties go to the larger contract (share of cap).
Run after analysis.py:  python3 select_examples.py full_contracts.json site/contracts.json"""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
C = [c for c in json.load(open(src)) if 2 <= c['yrs'] <= 5]
def cats(c):
    out = 'completed' if not c['event'] else 'ended in year %d' % (c['met'] + 1)
    age = 'age<=26' if c['age'] <= 26 else 'age27-29' if c['age'] <= 29 else 'age30-32' if c['age'] <= 32 else 'age33+'
    draft = 'round1' if c['draft'] in ('T10', 'LATE1') else 'undrafted' if c['draft'] == 'UD' else 'rounds2-7'
    return {('pos', c['grp']), ('yrs', c['yrs']), ('out', out), ('yrs-out', c['yrs'], bool(c['event'])), ('year', c['year']), ('age', age), ('draft', draft), ('new', c['new_tm'])}
size = lambda c: sum(c['cap']) / c['yrs'] / c['sal_cap']
N, chosen, covered, teams = 20, [], set(), set()
while len(chosen) < N:
    cnt = lambda f: sum(1 for x in chosen if f(x))
    pool = [c for c in C if c['name'] not in {x['name'] for x in chosen}
            and cnt(lambda x: x['yrs'] == c['yrs']) < 5                    # five contracts of each length
            and cnt(lambda x: x['grp'] == c['grp']) < 3                    # at most three per position group
            and cnt(lambda x: x['event'] == c['event']) < (13 if c['event'] else 7)]   # about one third completed, as in the data
    best = max(pool, key=lambda c: (len(cats(c) - covered), c['team'] not in teams, size(c), -c['id']))
    chosen.append(best); covered |= cats(best); teams.add(best['team'])
chosen.sort(key=lambda c: (c['grp'], c['name']))
open(dst, 'w').write('[\n' + ',\n'.join(json.dumps(c, separators=(',', ':')) for c in chosen) + '\n]\n')
for c in chosen:
    print('%-22s %d %-3s %-4s %-3s %dy age %d %-7s %s  %.1f%% cap' % (c['name'], c['year'], c['team'], c['pos'], c['grp'], c['yrs'], c['age'], c['draft'], 'completed' if not c['event'] else 'ended yr %d' % (c['met'] + 1), 100 * size(c)))
import collections
for k in ('grp', 'yrs', 'year'): print(k, dict(sorted(collections.Counter(c[k] for c in chosen).items())))
print('completed', sum(1 - c['event'] for c in chosen), 'of', len(chosen), '| teams', len(teams))
