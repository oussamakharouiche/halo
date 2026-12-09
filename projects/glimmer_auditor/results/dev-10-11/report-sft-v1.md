# Dev gate: adapter sft-v1

DEV seeds 10-11 (not the held-out set; for decisions only); 1,200 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 15% | 62% | 82% | 95% |  | 57 / 0 / 3 | 11.1 | 1,483 | 0% | 1.1% | 1/3 | 0 |
| shellagent | base low | 60 | 17% | 48% | 82% | 98% | 100% | 100% |  | 60 / 0 / 0 | 6.0 | 559 | 0% | 0.0% | 0/0 | 0 |
| shellagent | base low + batch | 60 | 48% | 83% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.7 | 601 | 16% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 23% | 52% | 80% | 95% | 100% | 100% |  | 60 / 0 / 0 | 5.9 | 651 | 0% | 0.3% | 0/0 | 0 |
| shellagent | trained low | 60 | 50% | 93% | 98% | 100% | 100% | 100% |  | 60 / 0 / 0 | 3.7 | 426 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 2% | 27% | 77% | 97% |  | 58 / 0 / 2 | 13.4 | 2,422 | 0% | 0.0% | 1/2 | 0 |
| sqlagent | base low | 60 | 15% | 55% | 90% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.2 | 691 | 0% | 0.0% | 0/1 | 0 |
| sqlagent | base low + batch | 60 | 20% | 67% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 686 | 6% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 60 | 2% | 37% | 63% | 93% | 98% | 100% |  | 60 / 0 / 0 | 7.0 | 1,029 | 0% | 0.5% | 0/0 | 0 |
| sqlagent | trained low | 60 | 62% | 82% | 87% | 88% | 88% | 88% |  | 53 / 7 / 0 | 3.4 | 440 | 0% | 0.0% | 0/7 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 8% | 23% | 48% | 77% | 46 / 1 / 13 | 20.9 | 7,806 | 0% | 4.6% | 1/14 | 0 |
| shellhard | base low | 60 | 2% | 18% | 55% | 73% | 78% | 78% | 80% | 48 / 12 / 0 | 7.4 | 1,844 | 0% | 1.1% | 1/12 | 0 |
| shellhard | base low + batch | 60 | 18% | 52% | 65% | 80% | 82% | 83% | 85% | 51 / 9 / 0 | 8.7 | 2,293 | 17% | 2.3% | 1/9 | 0 |
| shellhard | trained default | 60 | 0% | 15% | 25% | 58% | 75% | 82% | 88% | 53 / 7 / 0 | 10.7 | 3,373 | 0% | 4.0% | 0/7 | 0 |
| shellhard | trained low | 60 | 15% | 42% | 58% | 72% | 72% | 75% | 75% | 45 / 15 / 0 | 5.9 | 1,593 | 0% | 1.9% | 0/15 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 0% | 18% | 68% | 41 / 0 / 19 | 25.6 | 7,531 | 0% | 0.3% | 17/19 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 82% | 98% | 98% | 98% | 59 / 1 / 0 | 9.7 | 1,672 | 0% | 0.7% | 0/1 | 0 |
| sqlhard | base low + batch | 60 | 0% | 7% | 25% | 90% | 97% | 98% | 98% | 59 / 1 / 0 | 10.6 | 1,863 | 10% | 0.2% | 0/1 | 0 |
| sqlhard | trained default | 60 | 0% | 0% | 0% | 25% | 75% | 98% | 100% | 60 / 0 / 0 | 13.9 | 3,123 | 0% | 0.1% | 0/0 | 0 |
| sqlhard | trained low | 60 | 0% | 3% | 35% | 80% | 87% | 88% | 88% | 53 / 7 / 0 | 8.4 | 1,341 | 0% | 0.2% | 0/7 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 60 | 0% | 0% | 15% | 62% | 82% | 95% |  | 57 / 0 / 3 | 11.1 | 1,483 | 0% | 1.1% | 1/3 | 0 |
| shellagent | base low | 60 | 17% | 48% | 82% | 98% | 100% | 100% |  | 60 / 0 / 0 | 6.0 | 559 | 0% | 0.0% | 0/0 | 0 |
| shellagent | base low + batch | 60 | 48% | 83% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.7 | 601 | 16% | 0.6% | 0/0 | 0 |
| shellagent | trained default | 60 | 23% | 52% | 80% | 95% | 100% | 100% |  | 60 / 0 / 0 | 5.9 | 651 | 0% | 0.3% | 0/0 | 0 |
| shellagent | trained low | 60 | 50% | 93% | 98% | 100% | 100% | 100% |  | 60 / 0 / 0 | 3.7 | 426 | 0% | 0.0% | 0/0 | 0 |
| sqlagent | base default | 60 | 0% | 0% | 2% | 27% | 77% | 97% |  | 58 / 0 / 2 | 13.4 | 2,422 | 0% | 0.0% | 1/2 | 0 |
| sqlagent | base low | 60 | 15% | 55% | 90% | 98% | 98% | 98% |  | 59 / 1 / 0 | 5.2 | 691 | 0% | 0.0% | 0/1 | 0 |
| sqlagent | base low + batch | 60 | 20% | 67% | 95% | 100% | 100% | 100% |  | 60 / 0 / 0 | 5.5 | 686 | 6% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 60 | 2% | 37% | 63% | 93% | 98% | 100% |  | 60 / 0 / 0 | 7.0 | 1,029 | 0% | 0.5% | 0/0 | 0 |
| sqlagent | trained low | 60 | 62% | 82% | 87% | 88% | 88% | 88% |  | 53 / 7 / 0 | 3.4 | 440 | 0% | 0.0% | 0/7 | 0 |
| shellhard | base default | 60 | 0% | 0% | 0% | 8% | 23% | 48% | 77% | 46 / 1 / 13 | 20.9 | 7,806 | 0% | 4.6% | 1/14 | 0 |
| shellhard | base low | 60 | 2% | 18% | 55% | 73% | 78% | 78% | 80% | 48 / 12 / 0 | 7.4 | 1,844 | 0% | 1.1% | 1/12 | 0 |
| shellhard | base low + batch | 60 | 18% | 52% | 65% | 80% | 82% | 83% | 85% | 51 / 9 / 0 | 8.7 | 2,293 | 17% | 2.3% | 1/9 | 0 |
| shellhard | trained default | 60 | 0% | 15% | 25% | 58% | 75% | 82% | 88% | 53 / 7 / 0 | 10.7 | 3,373 | 0% | 4.0% | 0/7 | 0 |
| shellhard | trained low | 60 | 15% | 42% | 58% | 72% | 72% | 75% | 75% | 45 / 15 / 0 | 5.9 | 1,593 | 0% | 1.9% | 0/15 | 0 |
| sqlhard | base default | 60 | 0% | 0% | 0% | 0% | 0% | 18% | 68% | 41 / 0 / 19 | 25.6 | 7,531 | 0% | 0.3% | 17/19 | 0 |
| sqlhard | base low | 60 | 0% | 0% | 18% | 82% | 98% | 98% | 98% | 59 / 1 / 0 | 9.7 | 1,672 | 0% | 0.7% | 0/1 | 0 |
| sqlhard | base low + batch | 60 | 0% | 7% | 25% | 90% | 97% | 98% | 98% | 59 / 1 / 0 | 10.6 | 1,863 | 10% | 0.2% | 0/1 | 0 |
| sqlhard | trained default | 60 | 0% | 0% | 0% | 25% | 75% | 98% | 100% | 60 / 0 / 0 | 13.9 | 3,123 | 0% | 0.1% | 0/0 | 0 |
| sqlhard | trained low | 60 | 0% | 3% | 35% | 80% | 87% | 88% | 88% | 53 / 7 / 0 | 8.4 | 1,341 | 0% | 0.2% | 0/7 | 0 |

## The pre-registered checks, applied to these rows (not a result)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (every claim must hold in every family)

- **T1**, acc@24 at least base default's: passes in 4 of 4 families.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 0 of 4 families; fails in shellagent, sqlagent, shellhard, sqlhard.
- **T2**, acc@8 at least base low's: passes in 0 of 4 families; fails in shellagent, sqlagent, shellhard, sqlhard.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 0 of 4 families; fails in shellagent, sqlagent, shellhard, sqlhard.
- **Plan B**, output tokens per task no higher than base low's: passes in 0 of 4 families; fails in shellagent, sqlagent, shellhard, sqlhard.
- **Plan B**, trained low beats base low at acc@4: passes in 3 of 4 families; fails in sqlhard.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 0 of 4 families; ties in shellagent; fails in sqlagent, shellhard, sqlhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 0 of 4 families; fails in shellagent, sqlagent, shellhard, sqlhard.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 100% | 95% | +5.0 pts (+0.0 to +13.3) | +5.0 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| T1 | acc@24 at least base default's | shellhard | 82% | 48% | +33.3 pts (+24.2 to +41.9) | +33.3 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 98% | 18% | +80.0 pts (+67.7 to +90.3) | +80.0 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 651 | 1,483 | 0.44x (0.39-0.49) | 0.44x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 1,029 | 2,422 | 0.42x (0.36-0.48) | 0.42x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 3,373 | 7,806 | 0.43x (0.39-0.49) | 0.43x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 3,123 | 7,531 | 0.41x (0.39-0.44) | 0.41x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 5.9 | 11.1 | 0.53x (0.46-0.60) | 0.53x | - | FAIL (within noise) |
| T1 | calls when right at most half of base default's | sqlagent | 7.0 | 13.4 | 0.52x (0.45-0.59) | 0.52x | - | FAIL (within noise) |
| T1 | calls when right at most half of base default's | shellhard | 10.7 | 20.9 | 0.51x (0.44-0.61) | 0.51x | - | FAIL (within noise) |
| T1 | calls when right at most half of base default's | sqlhard | 13.9 | 25.6 | 0.54x (0.50-0.58) | 0.54x | - | FAIL |
| T2 | acc@8 at least base low's | shellagent | 80% | 82% | -1.7 pts (-13.3 to +8.3) | -1.7 pts | - | FAIL (within noise) |
| T2 | acc@8 at least base low's | sqlagent | 63% | 90% | -26.7 pts (-38.3 to -11.7) | -26.7 pts | - | FAIL |
| T2 | acc@8 at least base low's | shellhard | 25% | 55% | -30.0 pts (-50.0 to -11.3) | -30.0 pts | - | FAIL |
| T2 | acc@8 at least base low's | sqlhard | 0% | 18% | -18.3 pts (-25.8 to -11.1) | -18.3 pts | - | FAIL |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 52% | 48% | +3.3 pts (-16.7 to +21.7) | +3.3 pts | - | FAIL (within noise) |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 37% | 55% | -18.3 pts (-33.3 to -3.3) | -18.3 pts | - | FAIL |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 15% | 18% | -3.3 pts (-16.7 to +8.3) | -3.3 pts | - | FAIL |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | FAIL |
| Plan B | output tokens per task no higher than base low's | shellagent | 651 | 559 | +92 (+56 to +133) | +92 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlagent | 1,029 | 691 | +338 (+213 to +465) | +338 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | shellhard | 3,373 | 1,844 | +1,529 (+1,254 to +1,804) | +1,529 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 3,123 | 1,672 | +1,451 (+1,235 to +1,720) | +1,451 | - | FAIL |
| Plan B | trained low beats base low at acc@4 | shellagent | 50% | 17% | +33.3 pts (+18.3 to +50.0) | +33.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 62% | 15% | +46.7 pts (+31.7 to +61.7) | +46.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 15% | 2% | +13.3 pts (+4.8 to +23.1) | +13.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 0% | 0% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | FAIL (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 93% | 48% | +45.0 pts (+31.7 to +60.0) | +45.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 82% | 55% | +26.7 pts (+11.7 to +41.7) | +26.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 42% | 18% | +23.3 pts (+6.7 to +37.9) | +23.3 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 3% | 0% | +3.3 pts (+0.0 to +8.1) | +3.3 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base default | shellagent | 100% | 95% | +5.0 pts (+0.0 to +13.3) | +5.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlagent | 100% | 97% | +3.3 pts (+0.0 to +8.3) | +3.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellhard | 82% | 48% | +33.3 pts (+24.2 to +41.9) | +33.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 98% | 18% | +80.0 pts (+67.7 to +90.3) | +80.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | sqlagent | 100% | 98% | +1.7 pts (+0.0 to +5.0) | +1.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 82% | 78% | +3.3 pts (-8.3 to +13.8) | +3.3 pts | - | PASS (within noise) |
| Plan B | acc@24 within 3 points of base low | sqlhard | 98% | 98% | +0.0 pts (-4.8 to +4.8) | +0.0 pts | - | PASS (within noise) |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 80% | 95% | -15.0 pts (-30.0 to +0.0) | -15.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 63% | 95% | -31.7 pts (-43.3 to -20.0) | -31.7 pts | - | FAIL |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 25% | 65% | -40.0 pts (-58.3 to -21.0) | -40.0 pts | - | FAIL |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 0% | 25% | -25.0 pts (-36.2 to -13.8) | -25.0 pts | - | FAIL |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 651 | 601 | +50 (-3 to +96) | +50 | - | FAIL (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 1,029 | 686 | +343 (+246 to +456) | +343 | - | FAIL |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 3,373 | 2,293 | +1,080 (+726 to +1,431) | +1,080 | - | FAIL |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 3,123 | 1,863 | +1,260 (+1,083 to +1,487) | +1,260 | - | FAIL |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 100 | 95.0% | 96.0% | 1,627 | 0 | 0 | - |
| auditor | ifeval | 100 | 92.0% | 93.0% | 1,125 | 0 | 0 | -3.0 pts (±5.9) |
| glimmer | math | 100 | 97.0% | - | 1,158 | 0 | 0 | - |
| auditor | math | 100 | 99.0% | - | 830 | 0 | 0 | +2.0 pts (±2.8) |

- ifeval: -3.0 pts (95% ±5.9): PASS (within noise)
- math: +2.0 pts (95% ±2.8): PASS
