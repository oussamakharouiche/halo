# Dev gate: adapter sft-v3

DEV seeds 12-13 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 57% | 92% | 97% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.4 | 601 | 17% | 0.0% | 0/1 | 0 |
| shellagent | trained low | 60 | 65% | 92% | 93% | 98% | 98% | 98% |  | 59 / 1 / 0 | 4.5 | 476 | 12% | 0.4% | 0/1 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 32% | 80% | 92% | 97% | 97% | 97% |  | 58 / 2 / 0 | 4.5 | 575 | 3% | 0.4% | 0/2 | 0 |
| sqlagent | trained low | 60 | 57% | 90% | 93% | 93% | 93% | 93% |  | 56 / 4 / 0 | 3.3 | 419 | 2% | 0.0% | 0/4 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 18% | 68% | 78% | 82% | 83% | 85% | 85% | 51 / 9 / 0 | 7.9 | 2,105 | 21% | 1.0% | 1/9 | 0 |
| shellhard | trained low | 60 | 18% | 72% | 78% | 82% | 83% | 83% | 83% | 50 / 10 / 0 | 6.5 | 1,576 | 13% | 0.8% | 0/10 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 0% | 5% | 52% | 90% | 98% | 98% | 98% | 59 / 1 / 0 | 9.0 | 1,581 | 6% | 0.0% | 0/1 | 0 |
| sqlhard | trained low | 60 | 0% | 17% | 57% | 92% | 95% | 95% | 95% | 57 / 3 / 0 | 8.2 | 1,275 | 4% | 0.6% | 0/3 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 57% | 92% | 97% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.4 | 601 | 17% | 0.0% | 0/1 | 0 |
| shellagent | trained low | 60 | 65% | 92% | 93% | 98% | 98% | 98% |  | 59 / 1 / 0 | 4.5 | 476 | 12% | 0.4% | 0/1 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 32% | 80% | 92% | 97% | 97% | 97% |  | 58 / 2 / 0 | 4.5 | 575 | 3% | 0.4% | 0/2 | 0 |
| sqlagent | trained low | 60 | 57% | 90% | 93% | 93% | 93% | 93% |  | 56 / 4 / 0 | 3.3 | 419 | 2% | 0.0% | 0/4 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 18% | 68% | 78% | 82% | 83% | 85% | 85% | 51 / 9 / 0 | 7.9 | 2,105 | 21% | 1.0% | 1/9 | 0 |
| shellhard | trained low | 60 | 18% | 72% | 78% | 82% | 83% | 83% | 83% | 50 / 10 / 0 | 6.5 | 1,576 | 13% | 0.8% | 0/10 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 0% | 5% | 52% | 90% | 98% | 98% | 98% | 59 / 1 / 0 | 9.0 | 1,581 | 6% | 0.0% | 0/1 | 0 |
| sqlhard | trained low | 60 | 0% | 17% | 57% | 92% | 95% | 95% | 95% | 57 / 3 / 0 | 8.2 | 1,275 | 4% | 0.6% | 0/3 | 0 |

## The pre-registered checks, applied to these rows (not a result)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least 3 of 4 families)

- **T1**, acc@24 at least base default's: passes in 3 of 4 families; fails in sqlagent.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 4 of 4 families.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, output tokens per task no higher than base low's: passes in 2 of 4 families; fails in shellagent, shellhard.
- **Plan B**, trained low beats base low at acc@4: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 3 of 4 families; fails in sqlagent.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 1 of 4 families; ties in shellagent, sqlagent, shellhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 4 of 4 families.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 4 of 4 families.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 4 of 4 families (shellagent, sqlagent, shellhard, sqlhard): **HOLDS**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 98% | 97% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | PASS (within noise) |
| T1 | acc@24 at least base default's | sqlagent | 97% | 100% | -3.3 pts (-8.3 to +0.0) | -3.3 pts | - | FAIL (within noise) |
| T1 | acc@24 at least base default's | shellhard | 85% | 48% | +36.7 pts (+23.4 to +50.0) | +36.7 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 98% | 20% | +78.3 pts (+67.2 to +87.9) | +78.3 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 601 | 1,698 | 0.35x (0.31-0.40) | 0.35x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 575 | 2,595 | 0.22x (0.21-0.24) | 0.22x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 2,105 | 8,302 | 0.25x (0.23-0.27) | 0.25x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,581 | 7,411 | 0.21x (0.20-0.23) | 0.21x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 5.4 | 12.3 | 0.44x (0.40-0.47) | 0.44x | - | PASS |
| T1 | calls when right at most half of base default's | sqlagent | 4.5 | 14.8 | 0.30x (0.27-0.33) | 0.30x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 7.9 | 19.8 | 0.40x (0.33-0.47) | 0.40x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 9.0 | 25.2 | 0.36x (0.33-0.39) | 0.36x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 97% | 85% | +11.7 pts (+5.0 to +18.3) | +11.7 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlagent | 92% | 87% | +5.0 pts (-5.0 to +15.0) | +5.0 pts | - | PASS (within noise) |
| T2 | acc@8 at least base low's | shellhard | 78% | 47% | +31.7 pts (+17.7 to +45.0) | +31.7 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 52% | 18% | +33.3 pts (+12.1 to +53.2) | +33.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 92% | 53% | +38.3 pts (+26.7 to +48.3) | +38.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 80% | 60% | +20.0 pts (+3.3 to +35.0) | +20.0 pts | - | PASS (within noise) |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 68% | 20% | +48.3 pts (+35.0 to +60.7) | +48.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 5% | 0% | +5.0 pts (+0.0 to +10.0) | +5.0 pts | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | shellagent | 601 | 589 | +11 (-33 to +48) | +11 | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | sqlagent | 575 | 646 | -71 (-150 to +12) | -71 | - | PASS (within noise) |
| Plan B | output tokens per task no higher than base low's | shellhard | 2,105 | 1,881 | +223 (+21 to +433) | +223 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,581 | 1,673 | -92 (-218 to +34) | -92 | - | PASS (within noise) |
| Plan B | trained low beats base low at acc@4 | shellagent | 65% | 22% | +43.3 pts (+26.7 to +61.7) | +43.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 57% | 25% | +31.7 pts (+16.7 to +46.7) | +31.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 18% | 0% | +18.3 pts (+7.4 to +29.0) | +18.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | FAIL (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 92% | 53% | +38.3 pts (+31.7 to +45.0) | +38.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 90% | 60% | +30.0 pts (+16.7 to +43.3) | +30.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 72% | 20% | +51.7 pts (+33.3 to +69.0) | +51.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 17% | 0% | +16.7 pts (+8.6 to +25.0) | +16.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 98% | 97% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base default | sqlagent | 97% | 100% | -3.3 pts (-8.3 to +0.0) | -3.3 pts | - | FAIL (within noise) |
| Plan B | acc@24 within 3 points of base default | shellhard | 85% | 48% | +36.7 pts (+23.4 to +50.0) | +36.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 98% | 20% | +78.3 pts (+67.2 to +87.9) | +78.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 98% | 98% | +0.0 pts (-5.0 to +5.0) | +0.0 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlagent | 97% | 97% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 85% | 85% | +0.0 pts (-6.5 to +6.9) | +0.0 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 98% | 97% | +1.7 pts (-3.4 to +7.1) | +1.7 pts | - | PASS (within noise) |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 97% | 93% | +3.3 pts (-3.3 to +10.0) | +3.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 92% | 83% | +8.3 pts (+0.0 to +16.7) | +8.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 78% | 73% | +5.0 pts (-6.2 to +15.5) | +5.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 52% | 27% | +25.0 pts (+8.3 to +42.2) | +25.0 pts | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 601 | 676 | -75 (-162 to -10) | -75 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 575 | 762 | -186 (-251 to -128) | -186 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 2,105 | 2,174 | -69 (-245 to +113) | -69 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,581 | 1,873 | -292 (-410 to -171) | -292 | - | PASS |
| T5 | acc@6 at least base low's | shellagent | 92% | 53% | +38.3 pts (+31.7 to +45.0) | +38.3 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlagent | 90% | 60% | +30.0 pts (+16.7 to +43.3) | +30.0 pts | - | PASS |
| T5 | acc@6 at least base low's | shellhard | 72% | 20% | +51.7 pts (+33.3 to +69.0) | +51.7 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlhard | 17% | 0% | +16.7 pts (+8.6 to +25.0) | +16.7 pts | - | PASS |
| T5 | acc@8 at least base low's | shellagent | 93% | 85% | +8.3 pts (+0.0 to +16.7) | +8.3 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlagent | 93% | 87% | +6.7 pts (-3.3 to +18.3) | +6.7 pts | - | PASS (within noise) |
| T5 | acc@8 at least base low's | shellhard | 78% | 47% | +31.7 pts (+16.7 to +45.2) | +31.7 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlhard | 57% | 18% | +38.3 pts (+22.4 to +55.2) | +38.3 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 2% | 2% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 7% | 3% | +3.3 pts (-3.3 to +10.0) | +3.3 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 17% | 15% | +1.7 pts (-5.4 to +8.9) | +1.7 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 5% | 3% | +1.7 pts (-3.4 to +7.1) | +1.7 pts | - | PASS (within noise) |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 97.0% | 97.0% | 1,704 | 1 | 0 | - |
| auditor | ifeval | 100 | 90.0% | 91.0% | 1,768 | 1 | 0 | -7.0 pts (±5.0) |
| glimmer | math | 100 | 97.0% | - | 1,291 | 0 | 0 | - |
| auditor | math | 100 | 96.0% | - | 1,042 | 0 | 0 | -1.0 pts (±4.4) |

- ifeval: -7.0 pts (95% ±5.0): FAIL (within noise)
- math: -1.0 pts (95% ±4.4): PASS (within noise)
