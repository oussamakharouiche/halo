# Dev gate: adapter grpo-wc

DEV seeds 12-13 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 77% | 88% | 93% | 97% | 98% | 98% |  | 59 / 1 / 0 | 4.2 | 499 | 8% | 1.6% | 1/1 | 0 |
| shellagent | trained low | 60 | 78% | 93% | 93% | 93% | 93% | 93% |  | 56 / 4 / 0 | 3.2 | 364 | 6% | 0.0% | 0/4 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 60% | 93% | 93% | 93% | 93% | 93% |  | 56 / 4 / 0 | 3.5 | 435 | 6% | 3.9% | 0/4 | 0 |
| sqlagent | trained low | 60 | 68% | 83% | 87% | 87% | 87% | 87% |  | 52 / 8 / 0 | 3.2 | 364 | 4% | 1.1% | 1/8 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 20% | 52% | 63% | 70% | 72% | 72% | 72% | 43 / 17 / 0 | 6.5 | 1,525 | 11% | 3.3% | 1/17 | 0 |
| shellhard | trained low | 60 | 47% | 63% | 67% | 72% | 72% | 72% | 72% | 43 / 17 / 0 | 5.4 | 1,308 | 15% | 2.2% | 0/17 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 8% | 42% | 68% | 85% | 85% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,253 | 12% | 4.6% | 1/9 | 0 |
| sqlhard | trained low | 60 | 5% | 50% | 80% | 87% | 87% | 87% | 87% | 52 / 8 / 0 | 6.5 | 974 | 9% | 4.3% | 0/8 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 20% | 48% | 68% | 97% |  | 58 / 0 / 2 | 12.3 | 1,698 | 0% | 1.4% | 1/2 | 0 |
| shellagent | base low | 60 | 22% | 53% | 85% | 93% | 98% | 98% |  | 59 / 1 / 0 | 5.7 | 589 | 0% | 0.6% | 1/1 | 0 |
| shellagent | base low + batch | 60 | 55% | 85% | 93% | 98% | 98% | 100% |  | 60 / 0 / 0 | 6.0 | 676 | 18% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 77% | 88% | 93% | 97% | 98% | 98% |  | 59 / 1 / 0 | 4.2 | 499 | 8% | 1.6% | 1/1 | 0 |
| shellagent | trained low | 60 | 78% | 93% | 93% | 93% | 93% | 93% |  | 56 / 4 / 0 | 3.2 | 364 | 6% | 0.0% | 0/4 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 0% | 13% | 58% | 100% |  | 60 / 0 / 0 | 14.8 | 2,595 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base low | 60 | 25% | 60% | 87% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.0 | 646 | 0% | 0.7% | 0/2 | 0 |
| sqlagent | base low + batch | 60 | 27% | 63% | 83% | 97% | 97% | 97% |  | 58 / 2 / 0 | 5.6 | 762 | 5% | 0.0% | 0/2 | 0 |
| sqlagent | trained default | 60 | 60% | 93% | 93% | 93% | 93% | 93% |  | 56 / 4 / 0 | 3.5 | 435 | 6% | 3.9% | 0/4 | 0 |
| sqlagent | trained low | 60 | 68% | 83% | 87% | 87% | 87% | 87% |  | 52 / 8 / 0 | 3.2 | 364 | 4% | 1.1% | 1/8 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 5% | 17% | 48% | 68% | 41 / 3 / 16 | 19.8 | 8,302 | 0% | 4.7% | 3/19 | 0 |
| shellhard | base low | 60 | 0% | 20% | 47% | 80% | 83% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,881 | 0% | 2.2% | 0/9 | 0 |
| shellhard | base low + batch | 60 | 12% | 58% | 73% | 87% | 90% | 90% | 90% | 54 / 6 / 0 | 8.3 | 2,174 | 18% | 1.4% | 0/6 | 0 |
| shellhard | trained default | 60 | 20% | 52% | 63% | 70% | 72% | 72% | 72% | 43 / 17 / 0 | 6.5 | 1,525 | 11% | 3.3% | 1/17 | 0 |
| shellhard | trained low | 60 | 47% | 63% | 67% | 72% | 72% | 72% | 72% | 43 / 17 / 0 | 5.4 | 1,308 | 15% | 2.2% | 0/17 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 2% | 20% | 67% | 40 / 0 / 20 | 25.2 | 7,411 | 0% | 0.1% | 17/20 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 75% | 93% | 97% | 97% | 58 / 2 / 0 | 9.7 | 1,673 | 0% | 0.2% | 0/2 | 0 |
| sqlhard | base low + batch | 60 | 0% | 2% | 27% | 83% | 95% | 97% | 97% | 58 / 2 / 0 | 10.6 | 1,873 | 8% | 0.0% | 0/2 | 0 |
| sqlhard | trained default | 60 | 8% | 42% | 68% | 85% | 85% | 85% | 85% | 51 / 9 / 0 | 7.4 | 1,253 | 12% | 4.6% | 1/9 | 0 |
| sqlhard | trained low | 60 | 5% | 50% | 80% | 87% | 87% | 87% | 87% | 52 / 8 / 0 | 6.5 | 974 | 9% | 4.3% | 0/8 | 0 |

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
- **Plan B**, acc@24 within 3 points of base low: passes in 1 of 4 families; fails in sqlagent, shellhard, sqlhard.
- **T4**, acc@8 at least base low + batch prompt's: passes in 1 of 4 families; ties in shellagent, sqlagent, shellhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 4 of 4 families.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 1 of 4 families; fails in sqlagent, shellhard, sqlhard.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 1 of 4 families (shellagent): **DOES NOT HOLD**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 98% | 97% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | PASS (within noise) |
| T1 | acc@24 at least base default's | sqlagent | 93% | 100% | -6.7 pts (-11.7 to -1.7) | -6.7 pts | - | FAIL |
| T1 | acc@24 at least base default's | shellhard | 72% | 48% | +23.3 pts (+5.0 to +42.6) | +23.3 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 85% | 20% | +65.0 pts (+51.6 to +77.6) | +65.0 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 499 | 1,698 | 0.29x (0.25-0.34) | 0.29x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 435 | 2,595 | 0.17x (0.15-0.19) | 0.17x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 1,525 | 8,302 | 0.18x (0.17-0.20) | 0.18x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,253 | 7,411 | 0.17x (0.16-0.18) | 0.17x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 4.2 | 12.3 | 0.34x (0.30-0.38) | 0.34x | - | PASS |
| T1 | calls when right at most half of base default's | sqlagent | 3.5 | 14.8 | 0.23x (0.22-0.25) | 0.23x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 6.5 | 19.8 | 0.33x (0.28-0.37) | 0.33x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 7.4 | 25.2 | 0.29x (0.27-0.32) | 0.29x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 93% | 85% | +8.3 pts (-3.3 to +20.0) | +8.3 pts | - | PASS (within noise) |
| T2 | acc@8 at least base low's | sqlagent | 93% | 87% | +6.7 pts (-1.7 to +15.0) | +6.7 pts | - | PASS (within noise) |
| T2 | acc@8 at least base low's | shellhard | 63% | 47% | +16.7 pts (+3.7 to +30.4) | +16.7 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 68% | 18% | +50.0 pts (+32.8 to +64.5) | +50.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 88% | 53% | +35.0 pts (+25.0 to +43.3) | +35.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 93% | 60% | +33.3 pts (+21.7 to +46.7) | +33.3 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 52% | 20% | +31.7 pts (+15.0 to +46.7) | +31.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 42% | 0% | +41.7 pts (+29.0 to +55.0) | +41.7 pts | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellagent | 499 | 589 | -91 (-189 to -6) | -91 | - | PASS |
| Plan B | output tokens per task no higher than base low's | sqlagent | 435 | 646 | -211 (-278 to -152) | -211 | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 1,525 | 1,881 | -356 (-509 to -196) | -356 | - | PASS |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,253 | 1,673 | -420 (-529 to -311) | -420 | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellagent | 78% | 22% | +56.7 pts (+43.3 to +70.0) | +56.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 68% | 25% | +43.3 pts (+33.3 to +56.7) | +43.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 47% | 0% | +46.7 pts (+30.6 to +62.5) | +46.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 5% | 0% | +5.0 pts (+0.0 to +10.3) | +5.0 pts | - | PASS (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 93% | 53% | +40.0 pts (+31.7 to +48.3) | +40.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 83% | 60% | +23.3 pts (+8.3 to +38.3) | +23.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 63% | 20% | +43.3 pts (+27.4 to +58.6) | +43.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 50% | 0% | +50.0 pts (+35.0 to +65.0) | +50.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 98% | 97% | +1.7 pts (-3.3 to +6.7) | +1.7 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base default | sqlagent | 93% | 100% | -6.7 pts (-11.7 to -1.7) | -6.7 pts | - | FAIL (within noise) |
| Plan B | acc@24 within 3 points of base default | shellhard | 72% | 48% | +23.3 pts (+5.0 to +42.6) | +23.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 85% | 20% | +65.0 pts (+51.6 to +77.6) | +65.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 98% | 98% | +0.0 pts (-5.0 to +5.0) | +0.0 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlagent | 93% | 97% | -3.3 pts (-8.3 to +3.3) | -3.3 pts | - | FAIL (within noise) |
| Plan B | acc@24 within 3 points of base low | shellhard | 72% | 85% | -13.3 pts (-27.6 to +0.0) | -13.3 pts | - | FAIL (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 85% | 97% | -11.7 pts (-27.4 to +0.0) | -11.7 pts | - | FAIL (within noise) |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 93% | 93% | +0.0 pts (-11.7 to +11.7) | +0.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 93% | 83% | +10.0 pts (+0.0 to +20.0) | +10.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 63% | 73% | -10.0 pts (-21.9 to +3.3) | -10.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 68% | 27% | +41.7 pts (+28.3 to +55.2) | +41.7 pts | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 499 | 676 | -177 (-276 to -76) | -177 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 435 | 762 | -327 (-447 to -218) | -327 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 1,525 | 2,174 | -649 (-772 to -523) | -649 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,253 | 1,873 | -620 (-747 to -484) | -620 | - | PASS |
| T5 | acc@6 at least base low's | shellagent | 93% | 53% | +40.0 pts (+31.7 to +48.3) | +40.0 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlagent | 83% | 60% | +23.3 pts (+8.3 to +38.3) | +23.3 pts | - | PASS |
| T5 | acc@6 at least base low's | shellhard | 63% | 20% | +43.3 pts (+27.4 to +58.6) | +43.3 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlhard | 50% | 0% | +50.0 pts (+35.0 to +65.0) | +50.0 pts | - | PASS |
| T5 | acc@8 at least base low's | shellagent | 93% | 85% | +8.3 pts (+0.0 to +15.0) | +8.3 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlagent | 87% | 87% | +0.0 pts (-11.7 to +11.7) | +0.0 pts | - | PASS (within noise) |
| T5 | acc@8 at least base low's | shellhard | 67% | 47% | +20.0 pts (+4.8 to +35.0) | +20.0 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlhard | 80% | 18% | +61.7 pts (+44.8 to +75.8) | +61.7 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 7% | 2% | +5.0 pts (+0.0 to +10.0) | +5.0 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 13% | 3% | +10.0 pts (+1.7 to +18.3) | +10.0 pts | - | FAIL (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 28% | 15% | +13.3 pts (+4.8 to +22.6) | +13.3 pts | - | FAIL (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 13% | 3% | +10.0 pts (+1.6 to +20.0) | +10.0 pts | - | FAIL (within noise) |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 94.0% | 94.0% | 1,704 | 0 | 0 | - |
| auditor | ifeval | 100 | 92.0% | 92.0% | 1,737 | 1 | 0 | -2.0 pts (±3.9) |
| glimmer | math | 100 | 99.0% | - | 1,263 | 0 | 0 | - |
| auditor | math | 100 | 97.0% | - | 1,175 | 1 | 0 | -2.0 pts (±2.8) |

- ifeval: -2.0 pts (95% ±3.9): PASS (within noise)
- math: -2.0 pts (95% ±2.8): PASS (within noise)
