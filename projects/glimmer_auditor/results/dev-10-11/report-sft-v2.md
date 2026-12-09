# Dev gate: adapter sft-v2

DEV seeds 10-11 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 15% | 62% | 82% | 95% |  | 57 / 0 / 3 | 11.1 | 1,483 | 0% | 1.1% | 1/3 | 0 |
| shellagent | base low | 60 | 17% | 48% | 82% | 98% | 100% | 100% |  | 60 / 0 / 0 | 6.0 | 559 | 0% | 0.0% | 0/0 | 0 |
| shellagent | base low + batch | 60 | 48% | 83% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.7 | 601 | 16% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 62% | 92% | 97% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 582 | 21% | 0.0% | 0/0 | 0 |
| shellagent | trained low | 60 | 60% | 88% | 95% | 98% | 98% | 98% |  | 59 / 1 / 0 | 4.6 | 477 | 12% | 0.0% | 0/1 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 2% | 27% | 77% | 97% |  | 58 / 0 / 2 | 13.4 | 2,422 | 0% | 0.0% | 1/2 | 0 |
| sqlagent | base low | 60 | 15% | 55% | 90% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.2 | 691 | 0% | 0.0% | 0/1 | 0 |
| sqlagent | base low + batch | 60 | 20% | 67% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 686 | 6% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 60 | 38% | 95% | 98% | 100% | 100% | 100% |  | 60 / 0 / 0 | 4.2 | 549 | 5% | 0.0% | 0/0 | 0 |
| sqlagent | trained low | 60 | 58% | 92% | 95% | 97% | 97% | 97% |  | 58 / 2 / 0 | 3.6 | 448 | 3% | 0.0% | 0/2 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 8% | 23% | 48% | 77% | 46 / 1 / 13 | 20.9 | 7,806 | 0% | 4.6% | 1/14 | 0 |
| shellhard | base low | 60 | 2% | 18% | 55% | 73% | 78% | 78% | 80% | 48 / 12 / 0 | 7.4 | 1,844 | 0% | 1.1% | 1/12 | 0 |
| shellhard | base low + batch | 60 | 18% | 52% | 65% | 80% | 82% | 83% | 85% | 51 / 9 / 0 | 8.7 | 2,293 | 17% | 2.3% | 1/9 | 0 |
| shellhard | trained default | 60 | 37% | 63% | 73% | 82% | 82% | 82% | 83% | 50 / 10 / 0 | 8.2 | 2,192 | 24% | 1.5% | 1/10 | 0 |
| shellhard | trained low | 60 | 28% | 68% | 77% | 83% | 83% | 85% | 85% | 51 / 9 / 0 | 6.7 | 1,604 | 15% | 1.0% | 2/9 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 0% | 18% | 68% | 41 / 0 / 19 | 25.6 | 7,531 | 0% | 0.3% | 17/19 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 82% | 98% | 98% | 98% | 59 / 1 / 0 | 9.7 | 1,672 | 0% | 0.7% | 0/1 | 0 |
| sqlhard | base low + batch | 60 | 0% | 7% | 25% | 90% | 97% | 98% | 98% | 59 / 1 / 0 | 10.6 | 1,863 | 10% | 0.2% | 0/1 | 0 |
| sqlhard | trained default | 60 | 2% | 7% | 53% | 98% | 100% | 100% | 100% | 60 / 0 / 0 | 8.6 | 1,548 | 6% | 0.0% | 0/0 | 0 |
| sqlhard | trained low | 60 | 0% | 12% | 58% | 92% | 95% | 95% | 95% | 57 / 3 / 0 | 8.1 | 1,265 | 5% | 0.6% | 0/3 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 15% | 62% | 82% | 95% |  | 57 / 0 / 3 | 11.1 | 1,483 | 0% | 1.1% | 1/3 | 0 |
| shellagent | base low | 60 | 17% | 48% | 82% | 98% | 100% | 100% |  | 60 / 0 / 0 | 6.0 | 559 | 0% | 0.0% | 0/0 | 0 |
| shellagent | base low + batch | 60 | 48% | 83% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.7 | 601 | 16% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 62% | 92% | 97% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 582 | 21% | 0.0% | 0/0 | 0 |
| shellagent | trained low | 60 | 60% | 88% | 95% | 98% | 98% | 98% |  | 59 / 1 / 0 | 4.6 | 477 | 12% | 0.0% | 0/1 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 2% | 27% | 77% | 97% |  | 58 / 0 / 2 | 13.4 | 2,422 | 0% | 0.0% | 1/2 | 0 |
| sqlagent | base low | 60 | 15% | 55% | 90% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.2 | 691 | 0% | 0.0% | 0/1 | 0 |
| sqlagent | base low + batch | 60 | 20% | 67% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 686 | 6% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 60 | 38% | 95% | 98% | 100% | 100% | 100% |  | 60 / 0 / 0 | 4.2 | 549 | 5% | 0.0% | 0/0 | 0 |
| sqlagent | trained low | 60 | 58% | 92% | 95% | 97% | 97% | 97% |  | 58 / 2 / 0 | 3.6 | 448 | 3% | 0.0% | 0/2 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 8% | 23% | 48% | 77% | 46 / 1 / 13 | 20.9 | 7,806 | 0% | 4.6% | 1/14 | 0 |
| shellhard | base low | 60 | 2% | 18% | 55% | 73% | 78% | 78% | 80% | 48 / 12 / 0 | 7.4 | 1,844 | 0% | 1.1% | 1/12 | 0 |
| shellhard | base low + batch | 60 | 18% | 52% | 65% | 80% | 82% | 83% | 85% | 51 / 9 / 0 | 8.7 | 2,293 | 17% | 2.3% | 1/9 | 0 |
| shellhard | trained default | 60 | 37% | 63% | 73% | 82% | 82% | 82% | 83% | 50 / 10 / 0 | 8.2 | 2,192 | 24% | 1.5% | 1/10 | 0 |
| shellhard | trained low | 60 | 28% | 68% | 77% | 83% | 83% | 85% | 85% | 51 / 9 / 0 | 6.7 | 1,604 | 15% | 1.0% | 2/9 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 0% | 18% | 68% | 41 / 0 / 19 | 25.6 | 7,531 | 0% | 0.3% | 17/19 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 82% | 98% | 98% | 98% | 59 / 1 / 0 | 9.7 | 1,672 | 0% | 0.7% | 0/1 | 0 |
| sqlhard | base low + batch | 60 | 0% | 7% | 25% | 90% | 97% | 98% | 98% | 59 / 1 / 0 | 10.6 | 1,863 | 10% | 0.2% | 0/1 | 0 |
| sqlhard | trained default | 60 | 2% | 7% | 53% | 98% | 100% | 100% | 100% | 60 / 0 / 0 | 8.6 | 1,548 | 6% | 0.0% | 0/0 | 0 |
| sqlhard | trained low | 60 | 0% | 12% | 58% | 92% | 95% | 95% | 95% | 57 / 3 / 0 | 8.1 | 1,265 | 5% | 0.6% | 0/3 | 0 |

## The pre-registered checks, applied to these rows (not a result)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (every claim must hold in every family)

- **T1**, acc@24 at least base default's: passes in 4 of 4 families.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 4 of 4 families.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, output tokens per task no higher than base low's: passes in 2 of 4 families; fails in shellagent, shellhard.
- **Plan B**, trained low beats base low at acc@4: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 1 of 4 families; ties in shellagent, sqlagent, shellhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 100% | 95% | +5.0 pts (+0.0 to +13.3) | +5.0 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| T1 | acc@24 at least base default's | shellhard | 82% | 48% | +33.3 pts (+16.7 to +50.0) | +33.3 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 100% | 18% | +81.7 pts (+69.0 to +92.9) | +81.7 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 582 | 1,483 | 0.39x (0.36-0.43) | 0.39x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 549 | 2,422 | 0.23x (0.20-0.25) | 0.23x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 2,192 | 7,806 | 0.28x (0.24-0.32) | 0.28x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,548 | 7,531 | 0.21x (0.20-0.22) | 0.21x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 5.5 | 11.1 | 0.50x (0.45-0.56) | 0.50x | - | PASS (within noise) |
| T1 | calls when right at most half of base default's | sqlagent | 4.2 | 13.4 | 0.31x (0.28-0.35) | 0.31x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 8.2 | 20.9 | 0.39x (0.33-0.47) | 0.39x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 8.6 | 25.6 | 0.33x (0.32-0.35) | 0.33x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 97% | 82% | +15.0 pts (+5.0 to +26.7) | +15.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlagent | 98% | 90% | +8.3 pts (+3.3 to +13.3) | +8.3 pts | - | PASS |
| T2 | acc@8 at least base low's | shellhard | 73% | 55% | +18.3 pts (+0.0 to +33.9) | +18.3 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 53% | 18% | +35.0 pts (+21.0 to +50.0) | +35.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 92% | 48% | +43.3 pts (+30.0 to +56.7) | +43.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 95% | 55% | +40.0 pts (+28.3 to +53.3) | +40.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 63% | 18% | +45.0 pts (+26.6 to +59.7) | +45.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 7% | 0% | +6.7 pts (+1.7 to +12.9) | +6.7 pts | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | shellagent | 582 | 559 | +23 (-20 to +70) | +23 | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | sqlagent | 549 | 691 | -142 (-188 to -95) | -142 | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 2,192 | 1,844 | +348 (+43 to +706) | +348 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,548 | 1,672 | -123 (-196 to -54) | -123 | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellagent | 60% | 17% | +43.3 pts (+25.0 to +63.3) | +43.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 58% | 15% | +43.3 pts (+31.7 to +56.7) | +43.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 28% | 2% | +26.7 pts (+12.5 to +40.4) | +26.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | FAIL (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 88% | 48% | +40.0 pts (+26.7 to +55.0) | +40.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 92% | 55% | +36.7 pts (+25.0 to +51.7) | +36.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 68% | 18% | +50.0 pts (+33.9 to +65.5) | +50.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 12% | 0% | +11.7 pts (+4.8 to +20.0) | +11.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 100% | 95% | +5.0 pts (+0.0 to +13.3) | +5.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellhard | 82% | 48% | +33.3 pts (+16.7 to +50.0) | +33.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 100% | 18% | +81.7 pts (+69.0 to +92.9) | +81.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | sqlagent | 100% | 98% | +1.7 pts (+0.0 to +5.0) | +1.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 82% | 78% | +3.3 pts (-10.0 to +16.7) | +3.3 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 100% | 98% | +1.7 pts (+0.0 to +5.2) | +1.7 pts | - | PASS |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 97% | 95% | +1.7 pts (-6.7 to +11.7) | +1.7 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 98% | 95% | +3.3 pts (+0.0 to +10.0) | +3.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 73% | 65% | +8.3 pts (-3.3 to +20.4) | +8.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 53% | 25% | +28.3 pts (+16.7 to +38.7) | +28.3 pts | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 582 | 601 | -19 (-76 to +30) | -19 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 549 | 686 | -137 (-170 to -102) | -137 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 2,192 | 2,293 | -101 (-321 to +83) | -101 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,548 | 1,863 | -315 (-438 to -185) | -315 | - | PASS |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 97.0% | 97.0% | 1,681 | 0 | 0 | - |
| auditor | ifeval | 100 | 91.0% | 92.0% | 1,412 | 0 | 0 | -6.0 pts (±5.4) |
| glimmer | math | 100 | 98.0% | - | 1,131 | 0 | 0 | - |
| auditor | math | 100 | 97.0% | - | 1,073 | 1 | 0 | -1.0 pts (±3.4) |

- ifeval: -6.0 pts (95% ±5.4): FAIL (within noise)
- math: -1.0 pts (95% ±3.4): PASS (within noise)
