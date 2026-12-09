# Dev gate: adapter sft-v3

DEV seeds 10-11 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 15% | 62% | 82% | 95% |  | 57 / 0 / 3 | 11.1 | 1,483 | 0% | 1.1% | 1/3 | 0 |
| shellagent | base low | 60 | 17% | 48% | 82% | 98% | 100% | 100% |  | 60 / 0 / 0 | 6.0 | 559 | 0% | 0.0% | 0/0 | 0 |
| shellagent | base low + batch | 60 | 48% | 83% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.7 | 601 | 16% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 62% | 88% | 97% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.3 | 543 | 15% | 0.0% | 0/0 | 0 |
| shellagent | trained low | 60 | 62% | 90% | 97% | 100% | 100% | 100% |  | 60 / 0 / 0 | 4.7 | 461 | 10% | 0.0% | 0/0 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 2% | 27% | 77% | 97% |  | 58 / 0 / 2 | 13.4 | 2,422 | 0% | 0.0% | 1/2 | 0 |
| sqlagent | base low | 60 | 15% | 55% | 90% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.2 | 691 | 0% | 0.0% | 0/1 | 0 |
| sqlagent | base low + batch | 60 | 20% | 67% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 686 | 6% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 60 | 42% | 88% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 4.2 | 551 | 2% | 0.0% | 0/0 | 0 |
| sqlagent | trained low | 60 | 65% | 93% | 95% | 95% | 95% | 95% |  | 57 / 3 / 0 | 3.2 | 410 | 2% | 0.0% | 1/3 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 8% | 23% | 48% | 77% | 46 / 1 / 13 | 20.9 | 7,806 | 0% | 4.6% | 1/14 | 0 |
| shellhard | base low | 60 | 2% | 18% | 55% | 73% | 78% | 78% | 80% | 48 / 12 / 0 | 7.4 | 1,844 | 0% | 1.1% | 1/12 | 0 |
| shellhard | base low + batch | 60 | 18% | 52% | 65% | 80% | 82% | 83% | 85% | 51 / 9 / 0 | 8.7 | 2,293 | 17% | 2.3% | 1/9 | 0 |
| shellhard | trained default | 60 | 18% | 65% | 75% | 85% | 88% | 88% | 88% | 53 / 5 / 2 | 8.0 | 2,297 | 18% | 2.6% | 2/7 | 0 |
| shellhard | trained low | 60 | 23% | 68% | 77% | 80% | 82% | 82% | 82% | 49 / 11 / 0 | 6.8 | 1,589 | 15% | 1.2% | 3/11 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 0% | 18% | 68% | 41 / 0 / 19 | 25.6 | 7,531 | 0% | 0.3% | 17/19 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 82% | 98% | 98% | 98% | 59 / 1 / 0 | 9.7 | 1,672 | 0% | 0.7% | 0/1 | 0 |
| sqlhard | base low + batch | 60 | 0% | 7% | 25% | 90% | 97% | 98% | 98% | 59 / 1 / 0 | 10.6 | 1,863 | 10% | 0.2% | 0/1 | 0 |
| sqlhard | trained default | 60 | 0% | 5% | 33% | 92% | 98% | 98% | 98% | 59 / 1 / 0 | 9.0 | 1,560 | 3% | 0.0% | 0/1 | 0 |
| sqlhard | trained low | 60 | 0% | 17% | 60% | 95% | 100% | 100% | 100% | 60 / 0 / 0 | 8.5 | 1,306 | 7% | 0.2% | 0/0 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 15% | 62% | 82% | 95% |  | 57 / 0 / 3 | 11.1 | 1,483 | 0% | 1.1% | 1/3 | 0 |
| shellagent | base low | 60 | 17% | 48% | 82% | 98% | 100% | 100% |  | 60 / 0 / 0 | 6.0 | 559 | 0% | 0.0% | 0/0 | 0 |
| shellagent | base low + batch | 60 | 48% | 83% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.7 | 601 | 16% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 62% | 88% | 97% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.3 | 543 | 15% | 0.0% | 0/0 | 0 |
| shellagent | trained low | 60 | 62% | 90% | 97% | 100% | 100% | 100% |  | 60 / 0 / 0 | 4.7 | 461 | 10% | 0.0% | 0/0 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 2% | 27% | 77% | 97% |  | 58 / 0 / 2 | 13.4 | 2,422 | 0% | 0.0% | 1/2 | 0 |
| sqlagent | base low | 60 | 15% | 55% | 90% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.2 | 691 | 0% | 0.0% | 0/1 | 0 |
| sqlagent | base low + batch | 60 | 20% | 67% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 686 | 6% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 60 | 42% | 88% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 4.2 | 551 | 2% | 0.0% | 0/0 | 0 |
| sqlagent | trained low | 60 | 65% | 93% | 95% | 95% | 95% | 95% |  | 57 / 3 / 0 | 3.2 | 410 | 2% | 0.0% | 1/3 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 8% | 23% | 48% | 77% | 46 / 1 / 13 | 20.9 | 7,806 | 0% | 4.6% | 1/14 | 0 |
| shellhard | base low | 60 | 2% | 18% | 55% | 73% | 78% | 78% | 80% | 48 / 12 / 0 | 7.4 | 1,844 | 0% | 1.1% | 1/12 | 0 |
| shellhard | base low + batch | 60 | 18% | 52% | 65% | 80% | 82% | 83% | 85% | 51 / 9 / 0 | 8.7 | 2,293 | 17% | 2.3% | 1/9 | 0 |
| shellhard | trained default | 60 | 18% | 65% | 75% | 85% | 88% | 88% | 88% | 53 / 5 / 2 | 8.0 | 2,297 | 18% | 2.6% | 2/7 | 0 |
| shellhard | trained low | 60 | 23% | 68% | 77% | 80% | 82% | 82% | 82% | 49 / 11 / 0 | 6.8 | 1,589 | 15% | 1.2% | 3/11 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 0% | 18% | 68% | 41 / 0 / 19 | 25.6 | 7,531 | 0% | 0.3% | 17/19 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 82% | 98% | 98% | 98% | 59 / 1 / 0 | 9.7 | 1,672 | 0% | 0.7% | 0/1 | 0 |
| sqlhard | base low + batch | 60 | 0% | 7% | 25% | 90% | 97% | 98% | 98% | 59 / 1 / 0 | 10.6 | 1,863 | 10% | 0.2% | 0/1 | 0 |
| sqlhard | trained default | 60 | 0% | 5% | 33% | 92% | 98% | 98% | 98% | 59 / 1 / 0 | 9.0 | 1,560 | 3% | 0.0% | 0/1 | 0 |
| sqlhard | trained low | 60 | 0% | 17% | 60% | 95% | 100% | 100% | 100% | 60 / 0 / 0 | 8.5 | 1,306 | 7% | 0.2% | 0/0 | 0 |

## The pre-registered checks, applied to these rows (not a result)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least 3 of 4 families)

- **T1**, acc@24 at least base default's: passes in 4 of 4 families.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 4 of 4 families.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, output tokens per task no higher than base low's: passes in 3 of 4 families; fails in shellhard.
- **Plan B**, trained low beats base low at acc@4: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 0 of 4 families; ties in shellagent, sqlagent, shellhard, sqlhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 3 of 4 families; fails in shellhard.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 4 of 4 families.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 4 of 4 families.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 4 of 4 families (shellagent, sqlagent, shellhard, sqlhard): **HOLDS**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 100% | 95% | +5.0 pts (+0.0 to +13.3) | +5.0 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| T1 | acc@24 at least base default's | shellhard | 88% | 48% | +40.0 pts (+23.4 to +53.2) | +40.0 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 98% | 18% | +80.0 pts (+67.9 to +90.4) | +80.0 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 543 | 1,483 | 0.37x (0.34-0.40) | 0.37x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 551 | 2,422 | 0.23x (0.20-0.25) | 0.23x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 2,297 | 7,806 | 0.29x (0.25-0.37) | 0.29x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,560 | 7,531 | 0.21x (0.20-0.22) | 0.21x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 5.3 | 11.1 | 0.48x (0.44-0.53) | 0.48x | - | PASS (within noise) |
| T1 | calls when right at most half of base default's | sqlagent | 4.2 | 13.4 | 0.32x (0.28-0.35) | 0.32x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 8.0 | 20.9 | 0.38x (0.34-0.43) | 0.38x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 9.0 | 25.6 | 0.35x (0.32-0.38) | 0.35x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 97% | 82% | +15.0 pts (+6.7 to +23.3) | +15.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlagent | 95% | 90% | +5.0 pts (-1.7 to +11.7) | +5.0 pts | - | PASS (within noise) |
| T2 | acc@8 at least base low's | shellhard | 75% | 55% | +20.0 pts (+3.2 to +35.5) | +20.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 33% | 18% | +15.0 pts (+3.6 to +25.8) | +15.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 88% | 48% | +40.0 pts (+21.7 to +56.7) | +40.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 88% | 55% | +33.3 pts (+16.7 to +50.0) | +33.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 65% | 18% | +46.7 pts (+31.7 to +61.3) | +46.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 5% | 0% | +5.0 pts (+0.0 to +10.0) | +5.0 pts | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | shellagent | 543 | 559 | -16 (-97 to +50) | -16 | - | PASS (within noise) |
| Plan B | output tokens per task no higher than base low's | sqlagent | 551 | 691 | -140 (-209 to -75) | -140 | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 2,297 | 1,844 | +453 (+203 to +761) | +453 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,560 | 1,672 | -112 (-201 to -19) | -112 | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellagent | 62% | 17% | +45.0 pts (+28.3 to +63.3) | +45.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 65% | 15% | +50.0 pts (+36.7 to +66.7) | +50.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 23% | 2% | +21.7 pts (+8.9 to +33.3) | +21.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | FAIL (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 90% | 48% | +41.7 pts (+26.7 to +58.3) | +41.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 93% | 55% | +38.3 pts (+23.3 to +53.3) | +38.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 68% | 18% | +50.0 pts (+28.3 to +69.4) | +50.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 17% | 0% | +16.7 pts (+6.7 to +28.3) | +16.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 100% | 95% | +5.0 pts (+0.0 to +13.3) | +5.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellhard | 88% | 48% | +40.0 pts (+23.4 to +53.2) | +40.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 98% | 18% | +80.0 pts (+67.9 to +90.4) | +80.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | sqlagent | 100% | 98% | +1.7 pts (+0.0 to +5.0) | +1.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 88% | 78% | +10.0 pts (-5.0 to +25.8) | +10.0 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 98% | 98% | +0.0 pts (-4.8 to +4.8) | +0.0 pts | - | PASS (within noise) |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 97% | 95% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 95% | 95% | +0.0 pts (-10.0 to +10.0) | +0.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 75% | 65% | +10.0 pts (-3.3 to +24.1) | +10.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 33% | 25% | +8.3 pts (-3.8 to +19.4) | +8.3 pts | - | TIE (interval holds 0) |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 543 | 601 | -58 (-150 to +9) | -58 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 551 | 686 | -135 (-182 to -86) | -135 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 2,297 | 2,293 | +4 (-285 to +372) | +4 | - | FAIL (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,560 | 1,863 | -304 (-392 to -214) | -304 | - | PASS |
| T5 | acc@6 at least base low's | shellagent | 90% | 48% | +41.7 pts (+26.7 to +58.3) | +41.7 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlagent | 93% | 55% | +38.3 pts (+23.3 to +53.3) | +38.3 pts | - | PASS |
| T5 | acc@6 at least base low's | shellhard | 68% | 18% | +50.0 pts (+28.3 to +69.4) | +50.0 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlhard | 17% | 0% | +16.7 pts (+6.7 to +28.3) | +16.7 pts | - | PASS |
| T5 | acc@8 at least base low's | shellagent | 97% | 82% | +15.0 pts (+6.7 to +25.0) | +15.0 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlagent | 95% | 90% | +5.0 pts (-3.3 to +13.3) | +5.0 pts | - | PASS (within noise) |
| T5 | acc@8 at least base low's | shellhard | 77% | 55% | +21.7 pts (+4.0 to +38.7) | +21.7 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlhard | 60% | 18% | +41.7 pts (+25.0 to +56.9) | +41.7 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 5% | 2% | +3.3 pts (-3.3 to +11.7) | +3.3 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 18% | 20% | -1.7 pts (-17.7 to +12.1) | -1.7 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 0% | 2% | -1.7 pts (-5.2 to +0.0) | -1.7 pts | - | PASS |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 94.0% | 95.0% | 1,705 | 0 | 0 | - |
| auditor | ifeval | 100 | 90.0% | 91.0% | 1,529 | 0 | 0 | -4.0 pts (±5.5) |
| glimmer | math | 100 | 96.0% | - | 1,232 | 0 | 0 | - |
| auditor | math | 100 | 97.0% | - | 1,035 | 0 | 0 | +1.0 pts (±3.4) |

- ifeval: -4.0 pts (95% ±5.5): FAIL (within noise)
- math: +1.0 pts (95% ±3.4): PASS
