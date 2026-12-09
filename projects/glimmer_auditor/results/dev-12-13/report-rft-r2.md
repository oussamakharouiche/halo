# Dev gate: adapter rft-r2

DEV seeds 12-13 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 60% | 85% | 95% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.1 | 596 | 15% | 0.0% | 0/1 | 0 |
| shellagent | trained low | 60 | 67% | 82% | 97% | 98% | 100% | 100% |  | 60 / 0 / 0 | 4.4 | 478 | 8% | 0.0% | 0/0 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 43% | 87% | 98% | 100% | 100% | 100% |  | 60 / 0 / 0 | 3.9 | 514 | 2% | 0.4% | 0/0 | 0 |
| sqlagent | trained low | 60 | 63% | 95% | 97% | 97% | 97% | 97% |  | 58 / 2 / 0 | 3.4 | 419 | 4% | 0.0% | 0/2 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 22% | 58% | 82% | 87% | 88% | 88% | 88% | 53 / 7 / 0 | 7.8 | 2,142 | 20% | 1.1% | 0/7 | 0 |
| shellhard | trained low | 60 | 23% | 70% | 75% | 77% | 80% | 80% | 80% | 48 / 12 / 0 | 6.6 | 1,588 | 15% | 0.7% | 1/12 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 0% | 8% | 50% | 90% | 98% | 98% | 98% | 59 / 1 / 0 | 9.3 | 1,677 | 8% | 0.0% | 1/1 | 0 |
| sqlhard | trained low | 60 | 0% | 13% | 52% | 82% | 83% | 83% | 83% | 50 / 10 / 0 | 8.1 | 1,219 | 5% | 0.2% | 0/10 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 60% | 85% | 95% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.1 | 596 | 15% | 0.0% | 0/1 | 0 |
| shellagent | trained low | 60 | 67% | 82% | 97% | 98% | 100% | 100% |  | 60 / 0 / 0 | 4.4 | 478 | 8% | 0.0% | 0/0 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 43% | 87% | 98% | 100% | 100% | 100% |  | 60 / 0 / 0 | 3.9 | 514 | 2% | 0.4% | 0/0 | 0 |
| sqlagent | trained low | 60 | 63% | 95% | 97% | 97% | 97% | 97% |  | 58 / 2 / 0 | 3.4 | 419 | 4% | 0.0% | 0/2 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 22% | 58% | 82% | 87% | 88% | 88% | 88% | 53 / 7 / 0 | 7.8 | 2,142 | 20% | 1.1% | 0/7 | 0 |
| shellhard | trained low | 60 | 23% | 70% | 75% | 77% | 80% | 80% | 80% | 48 / 12 / 0 | 6.6 | 1,588 | 15% | 0.7% | 1/12 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 0% | 8% | 50% | 90% | 98% | 98% | 98% | 59 / 1 / 0 | 9.3 | 1,677 | 8% | 0.0% | 1/1 | 0 |
| sqlhard | trained low | 60 | 0% | 13% | 52% | 82% | 83% | 83% | 83% | 50 / 10 / 0 | 8.1 | 1,219 | 5% | 0.2% | 0/10 | 0 |

## The pre-registered checks, applied to these rows (not a result)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least 3 of 4 families)

- **T1**, acc@24 at least base default's: passes in 4 of 4 families.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 4 of 4 families.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, output tokens per task no higher than base low's: passes in 1 of 4 families; fails in shellagent, shellhard, sqlhard.
- **Plan B**, trained low beats base low at acc@4: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 2 of 4 families; ties in shellagent, shellhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 4 of 4 families.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 2 of 4 families; fails in shellhard, sqlhard.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 2 of 4 families (shellagent, sqlagent): **DOES NOT HOLD**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 98% | 97% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | PASS (within noise) |
| T1 | acc@24 at least base default's | sqlagent | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| T1 | acc@24 at least base default's | shellhard | 88% | 48% | +40.0 pts (+28.1 to +53.6) | +40.0 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 98% | 20% | +78.3 pts (+66.1 to +89.1) | +78.3 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 596 | 1,698 | 0.35x (0.31-0.39) | 0.35x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 514 | 2,595 | 0.20x (0.18-0.22) | 0.20x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 2,142 | 8,302 | 0.26x (0.23-0.29) | 0.26x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,677 | 7,411 | 0.23x (0.22-0.24) | 0.23x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 5.1 | 12.3 | 0.42x (0.36-0.48) | 0.42x | - | PASS |
| T1 | calls when right at most half of base default's | sqlagent | 3.9 | 14.8 | 0.26x (0.24-0.29) | 0.26x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 7.8 | 19.8 | 0.39x (0.36-0.43) | 0.39x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 9.3 | 25.2 | 0.37x (0.34-0.40) | 0.37x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 95% | 85% | +10.0 pts (+3.3 to +16.7) | +10.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlagent | 98% | 87% | +11.7 pts (+3.3 to +20.0) | +11.7 pts | - | PASS |
| T2 | acc@8 at least base low's | shellhard | 82% | 47% | +35.0 pts (+24.1 to +45.0) | +35.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 50% | 18% | +31.7 pts (+19.0 to +46.4) | +31.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 85% | 53% | +31.7 pts (+18.3 to +43.3) | +31.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 87% | 60% | +26.7 pts (+13.3 to +40.0) | +26.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 58% | 20% | +38.3 pts (+20.4 to +55.0) | +38.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 8% | 0% | +8.3 pts (+1.6 to +17.2) | +8.3 pts | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | shellagent | 596 | 589 | +7 (-49 to +68) | +7 | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | sqlagent | 514 | 646 | -132 (-210 to -47) | -132 | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 2,142 | 1,881 | +260 (+71 to +476) | +260 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,677 | 1,673 | +4 (-104 to +129) | +4 | - | FAIL (within noise) |
| Plan B | trained low beats base low at acc@4 | shellagent | 67% | 22% | +45.0 pts (+30.0 to +60.0) | +45.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 63% | 25% | +38.3 pts (+23.3 to +53.3) | +38.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 23% | 0% | +23.3 pts (+10.7 to +38.7) | +23.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | FAIL (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 82% | 53% | +28.3 pts (+16.7 to +38.3) | +28.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 95% | 60% | +35.0 pts (+25.0 to +45.0) | +35.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 70% | 20% | +50.0 pts (+28.1 to +71.2) | +50.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 13% | 0% | +13.3 pts (+6.2 to +21.4) | +13.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 98% | 97% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base default | sqlagent | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellhard | 88% | 48% | +40.0 pts (+28.1 to +53.6) | +40.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 98% | 20% | +78.3 pts (+66.1 to +89.1) | +78.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 98% | 98% | +0.0 pts (-5.0 to +5.0) | +0.0 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 88% | 85% | +3.3 pts (-3.3 to +11.7) | +3.3 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 98% | 97% | +1.7 pts (-3.4 to +7.1) | +1.7 pts | - | PASS (within noise) |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 95% | 93% | +1.7 pts (-5.0 to +8.3) | +1.7 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 98% | 83% | +15.0 pts (+6.7 to +25.0) | +15.0 pts | - | PASS |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 82% | 73% | +8.3 pts (-3.2 to +19.0) | +8.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 50% | 27% | +23.3 pts (+5.6 to +41.4) | +23.3 pts | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 596 | 676 | -80 (-146 to -14) | -80 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 514 | 762 | -247 (-366 to -144) | -247 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 2,142 | 2,174 | -32 (-179 to +118) | -32 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,677 | 1,873 | -196 (-343 to -68) | -196 | - | PASS |
| T5 | acc@6 at least base low's | shellagent | 82% | 53% | +28.3 pts (+16.7 to +38.3) | +28.3 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlagent | 95% | 60% | +35.0 pts (+25.0 to +45.0) | +35.0 pts | - | PASS |
| T5 | acc@6 at least base low's | shellhard | 70% | 20% | +50.0 pts (+28.1 to +71.2) | +50.0 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlhard | 13% | 0% | +13.3 pts (+6.2 to +21.4) | +13.3 pts | - | PASS |
| T5 | acc@8 at least base low's | shellagent | 97% | 85% | +11.7 pts (+3.3 to +21.7) | +11.7 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlagent | 97% | 87% | +10.0 pts (-1.7 to +21.7) | +10.0 pts | - | PASS (within noise) |
| T5 | acc@8 at least base low's | shellhard | 75% | 47% | +28.3 pts (+12.9 to +43.1) | +28.3 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlhard | 52% | 18% | +33.3 pts (+20.4 to +45.3) | +33.3 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 0% | 2% | -1.7 pts (-5.0 to +0.0) | -1.7 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 3% | 3% | +0.0 pts (-6.7 to +6.7) | +0.0 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 20% | 15% | +5.0 pts (-3.7 to +14.5) | +5.0 pts | - | FAIL (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 17% | 3% | +13.3 pts (+1.7 to +25.9) | +13.3 pts | - | FAIL (within noise) |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 93.0% | 94.0% | 1,767 | 1 | 0 | - |
| auditor | ifeval | 100 | 92.0% | 94.0% | 1,549 | 0 | 0 | -1.0 pts (±4.4) |
| glimmer | math | 100 | 98.0% | - | 1,107 | 0 | 0 | - |
| auditor | math | 100 | 99.0% | - | 1,081 | 0 | 0 | +1.0 pts (±2.0) |

- ifeval: -1.0 pts (95% ±4.4): PASS (within noise)
- math: +1.0 pts (95% ±2.0): PASS
