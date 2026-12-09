# Dev gate: adapter grpo-a

DEV seeds 12-13 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 75% | 95% | 97% | 97% | 97% | 97% |  | 58 / 2 / 0 | 3.9 | 470 | 11% | 0.0% | 0/2 | 0 |
| shellagent | trained low | 60 | 78% | 98% | 98% | 98% | 98% | 98% |  | 59 / 1 / 0 | 3.3 | 385 | 6% | 0.0% | 0/1 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 58% | 95% | 95% | 95% | 95% | 95% |  | 57 / 3 / 0 | 3.3 | 421 | 4% | 0.0% | 0/3 | 0 |
| sqlagent | trained low | 60 | 68% | 78% | 78% | 78% | 78% | 78% |  | 47 / 13 / 0 | 2.9 | 342 | 4% | 0.0% | 1/13 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 53% | 70% | 77% | 78% | 78% | 78% | 78% | 47 / 13 / 0 | 5.6 | 1,555 | 18% | 0.9% | 0/13 | 0 |
| shellhard | trained low | 60 | 52% | 70% | 75% | 75% | 75% | 75% | 75% | 45 / 15 / 0 | 5.0 | 1,243 | 17% | 0.0% | 0/15 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 7% | 48% | 83% | 97% | 98% | 98% | 98% | 59 / 1 / 0 | 7.0 | 1,233 | 8% | 3.4% | 0/1 | 0 |
| sqlhard | trained low | 60 | 8% | 63% | 80% | 92% | 92% | 92% | 92% | 55 / 5 / 0 | 6.2 | 969 | 7% | 1.9% | 0/5 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 75% | 95% | 97% | 97% | 97% | 97% |  | 58 / 2 / 0 | 3.9 | 470 | 11% | 0.0% | 0/2 | 0 |
| shellagent | trained low | 60 | 78% | 98% | 98% | 98% | 98% | 98% |  | 59 / 1 / 0 | 3.3 | 385 | 6% | 0.0% | 0/1 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 58% | 95% | 95% | 95% | 95% | 95% |  | 57 / 3 / 0 | 3.3 | 421 | 4% | 0.0% | 0/3 | 0 |
| sqlagent | trained low | 60 | 68% | 78% | 78% | 78% | 78% | 78% |  | 47 / 13 / 0 | 2.9 | 342 | 4% | 0.0% | 1/13 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 53% | 70% | 77% | 78% | 78% | 78% | 78% | 47 / 13 / 0 | 5.6 | 1,555 | 18% | 0.9% | 0/13 | 0 |
| shellhard | trained low | 60 | 52% | 70% | 75% | 75% | 75% | 75% | 75% | 45 / 15 / 0 | 5.0 | 1,243 | 17% | 0.0% | 0/15 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 7% | 48% | 83% | 97% | 98% | 98% | 98% | 59 / 1 / 0 | 7.0 | 1,233 | 8% | 3.4% | 0/1 | 0 |
| sqlhard | trained low | 60 | 8% | 63% | 80% | 92% | 92% | 92% | 92% | 55 / 5 / 0 | 6.2 | 969 | 7% | 1.9% | 0/5 | 0 |

## The pre-registered checks, applied to these rows (not a result)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least 3 of 4 families)

- **T1**, acc@24 at least base default's: passes in 3 of 4 families; fails in sqlagent.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 4 of 4 families.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 4 of 4 families.
- **Plan B**, output tokens per task no higher than base low's: passes in 4 of 4 families.
- **Plan B**, trained low beats base low at acc@4: passes in 4 of 4 families.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 3 of 4 families; fails in sqlagent.
- **Plan B**, acc@24 within 3 points of base low: passes in 3 of 4 families; fails in shellhard.
- **T4**, acc@8 at least base low + batch prompt's: passes in 1 of 4 families; ties in shellagent, sqlagent, shellhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 3 of 4 families; fails in sqlagent.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 2 of 4 families; fails in sqlagent, shellhard.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 2 of 4 families (shellagent, sqlhard): **DOES NOT HOLD**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 97% | 97% | +0.0 pts (-8.3 to +6.7) | +0.0 pts | - | PASS (within noise) |
| T1 | acc@24 at least base default's | sqlagent | 95% | 100% | -5.0 pts (-10.0 to +0.0) | -5.0 pts | - | FAIL (within noise) |
| T1 | acc@24 at least base default's | shellhard | 78% | 48% | +30.0 pts (+18.8 to +42.6) | +30.0 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 98% | 20% | +78.3 pts (+66.1 to +89.1) | +78.3 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 470 | 1,698 | 0.28x (0.24-0.33) | 0.28x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 421 | 2,595 | 0.16x (0.15-0.18) | 0.16x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 1,555 | 8,302 | 0.19x (0.16-0.22) | 0.19x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,233 | 7,411 | 0.17x (0.16-0.18) | 0.17x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 3.9 | 12.3 | 0.31x (0.27-0.37) | 0.31x | - | PASS |
| T1 | calls when right at most half of base default's | sqlagent | 3.3 | 14.8 | 0.22x (0.21-0.24) | 0.22x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 5.6 | 19.8 | 0.28x (0.25-0.32) | 0.28x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 7.0 | 25.2 | 0.28x (0.25-0.31) | 0.28x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 97% | 85% | +11.7 pts (+1.7 to +21.7) | +11.7 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlagent | 95% | 87% | +8.3 pts (-1.7 to +18.3) | +8.3 pts | - | PASS (within noise) |
| T2 | acc@8 at least base low's | shellhard | 77% | 47% | +30.0 pts (+20.0 to +39.1) | +30.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 83% | 18% | +65.0 pts (+53.2 to +77.4) | +65.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 95% | 53% | +41.7 pts (+33.3 to +51.7) | +41.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 95% | 60% | +35.0 pts (+23.3 to +48.3) | +35.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 70% | 20% | +50.0 pts (+35.5 to +63.3) | +50.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 48% | 0% | +48.3 pts (+40.0 to +56.9) | +48.3 pts | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellagent | 470 | 589 | -120 (-205 to -53) | -120 | - | PASS |
| Plan B | output tokens per task no higher than base low's | sqlagent | 421 | 646 | -225 (-295 to -160) | -225 | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 1,555 | 1,881 | -327 (-470 to -164) | -327 | - | PASS |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,233 | 1,673 | -440 (-562 to -322) | -440 | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellagent | 78% | 22% | +56.7 pts (+46.7 to +66.7) | +56.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 68% | 25% | +43.3 pts (+28.3 to +58.3) | +43.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 52% | 0% | +51.7 pts (+33.3 to +68.8) | +51.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 8% | 0% | +8.3 pts (+3.2 to +14.3) | +8.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellagent | 98% | 53% | +45.0 pts (+35.0 to +55.0) | +45.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 78% | 60% | +18.3 pts (+0.0 to +35.0) | +18.3 pts | - | PASS (within noise) |
| Plan B | trained low beats base low at acc@6 | shellhard | 70% | 20% | +50.0 pts (+32.8 to +66.7) | +50.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 63% | 0% | +63.3 pts (+54.7 to +72.4) | +63.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 97% | 97% | +0.0 pts (-8.3 to +6.7) | +0.0 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base default | sqlagent | 95% | 100% | -5.0 pts (-10.0 to +0.0) | -5.0 pts | - | FAIL (within noise) |
| Plan B | acc@24 within 3 points of base default | shellhard | 78% | 48% | +30.0 pts (+18.8 to +42.6) | +30.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 98% | 20% | +78.3 pts (+66.1 to +89.1) | +78.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 97% | 98% | -1.7 pts (-10.0 to +5.0) | -1.7 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlagent | 95% | 97% | -1.7 pts (-8.3 to +5.0) | -1.7 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | shellhard | 78% | 85% | -6.7 pts (-12.5 to -1.6) | -6.7 pts | - | FAIL (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 98% | 97% | +1.7 pts (-3.4 to +6.9) | +1.7 pts | - | PASS (within noise) |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 97% | 93% | +3.3 pts (-6.7 to +13.3) | +3.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 95% | 83% | +11.7 pts (+0.0 to +23.3) | +11.7 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 77% | 73% | +3.3 pts (-13.3 to +20.7) | +3.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 83% | 27% | +56.7 pts (+41.7 to +73.1) | +56.7 pts | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 470 | 676 | -207 (-306 to -127) | -207 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 421 | 762 | -341 (-451 to -244) | -341 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 1,555 | 2,174 | -619 (-819 to -421) | -619 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,233 | 1,873 | -640 (-754 to -522) | -640 | - | PASS |
| T5 | acc@6 at least base low's | shellagent | 98% | 53% | +45.0 pts (+35.0 to +55.0) | +45.0 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlagent | 78% | 60% | +18.3 pts (+0.0 to +35.0) | +18.3 pts | - | PASS |
| T5 | acc@6 at least base low's | shellhard | 70% | 20% | +50.0 pts (+32.8 to +66.7) | +50.0 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlhard | 63% | 0% | +63.3 pts (+54.7 to +72.4) | +63.3 pts | - | PASS |
| T5 | acc@8 at least base low's | shellagent | 98% | 85% | +13.3 pts (+6.7 to +20.0) | +13.3 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlagent | 78% | 87% | -8.3 pts (-20.0 to +1.7) | -8.3 pts | - | FAIL (within noise) |
| T5 | acc@8 at least base low's | shellhard | 75% | 47% | +28.3 pts (+15.6 to +41.1) | +28.3 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlhard | 80% | 18% | +61.7 pts (+48.4 to +75.0) | +61.7 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 2% | 2% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 22% | 3% | +18.3 pts (+10.0 to +28.3) | +18.3 pts | - | FAIL |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 25% | 15% | +10.0 pts (+0.0 to +22.4) | +10.0 pts | - | FAIL (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 8% | 3% | +5.0 pts (-1.7 to +11.7) | +5.0 pts | - | PASS (within noise) |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 95.0% | 95.0% | 1,653 | 0 | 0 | - |
| auditor | ifeval | 100 | 95.0% | 95.0% | 1,638 | 1 | 0 | +0.0 pts (±2.8) |
| glimmer | math | 100 | 98.0% | - | 1,167 | 0 | 0 | - |
| auditor | math | 100 | 96.0% | - | 1,003 | 0 | 0 | -2.0 pts (±3.9) |

- ifeval: +0.0 pts (95% ±2.8): PASS
- math: -2.0 pts (95% ±3.9): PASS (within noise)
