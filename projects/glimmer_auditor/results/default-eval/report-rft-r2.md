# Final evaluation: adapter rft-r2

Held-out seeds 2; 1,080 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.

- base/easy_s4: no results yet
- base/hard_s4: no results yet
- rft-r2/easy_s4: no results yet
- rft-r2/hard_s4: no results yet

## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 45 | 0% | 0% | 7% | 36% | 84% | 96% |  | 43 / 0 / 2 | 12.6 | 1,806 | 0% | 1.0% | 1/2 | 0 |
| shellagent | base low | 45 | 16% | 24% | 58% | 91% | 100% | 100% |  | 45 / 0 / 0 | 7.3 | 705 | 0% | 0.3% | 0/0 | 0 |
| shellagent | base default + batch | 45 | 2% | 16% | 27% | 73% | 98% | 100% |  | 45 / 0 / 0 | 12.9 | 1,827 | 13% | 1.0% | 0/0 | 0 |
| shellagent | base low + batch | 45 | 47% | 84% | 89% | 98% | 98% | 100% |  | 45 / 0 / 0 | 7.2 | 840 | 21% | 1.5% | 0/0 | 0 |
| shellagent | trained default | 45 | 56% | 91% | 98% | 98% | 98% | 100% |  | 45 / 0 / 0 | 6.3 | 716 | 19% | 0.4% | 0/0 | 0 |
| shellagent | trained low | 45 | 62% | 96% | 96% | 96% | 96% | 96% |  | 43 / 2 / 0 | 5.0 | 556 | 19% | 0.0% | 0/2 | 0 |
| sqlagent | base default | 45 | 0% | 0% | 0% | 24% | 71% | 98% |  | 44 / 0 / 1 | 13.7 | 2,298 | 0% | 0.0% | 1/1 | 0 |
| sqlagent | base low | 45 | 9% | 67% | 93% | 98% | 98% | 98% |  | 44 / 1 / 0 | 5.0 | 600 | 0% | 0.9% | 0/1 | 0 |
| sqlagent | base default + batch | 45 | 0% | 0% | 7% | 33% | 76% | 100% |  | 45 / 0 / 0 | 14.6 | 2,306 | 7% | 0.0% | 0/0 | 0 |
| sqlagent | base low + batch | 45 | 20% | 69% | 98% | 100% | 100% | 100% |  | 45 / 0 / 0 | 5.4 | 628 | 8% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 45 | 42% | 93% | 98% | 100% | 100% | 100% |  | 45 / 0 / 0 | 3.9 | 472 | 3% | 0.0% | 0/0 | 0 |
| sqlagent | trained low | 45 | 69% | 96% | 96% | 96% | 96% | 96% |  | 43 / 2 / 0 | 3.0 | 346 | 2% | 0.7% | 0/2 | 0 |
| shellhard | base default | 45 | 0% | 0% | 0% | 4% | 20% | 44% | 78% | 35 / 0 / 10 | 21.5 | 8,366 | 0% | 5.1% | 4/10 | 0 |
| shellhard | base low | 45 | 0% | 13% | 49% | 73% | 76% | 78% | 78% | 35 / 10 / 0 | 7.6 | 2,110 | 0% | 0.3% | 0/10 | 0 |
| shellhard | base default + batch | 45 | 0% | 0% | 4% | 16% | 18% | 47% | 67% | 30 / 0 / 15 | 20.5 | 8,789 | 5% | 5.5% | 5/15 | 0 |
| shellhard | base low + batch | 45 | 33% | 62% | 69% | 82% | 84% | 87% | 87% | 39 / 6 / 0 | 8.2 | 2,582 | 20% | 3.1% | 1/6 | 0 |
| shellhard | trained default | 45 | 33% | 73% | 82% | 87% | 91% | 91% | 91% | 41 / 4 / 0 | 7.8 | 2,464 | 25% | 2.1% | 0/4 | 0 |
| shellhard | trained low | 45 | 36% | 80% | 82% | 84% | 84% | 84% | 84% | 38 / 7 / 0 | 6.1 | 1,789 | 18% | 0.0% | 0/7 | 0 |
| sqlhard | base default | 45 | 0% | 0% | 0% | 0% | 0% | 38% | 84% | 38 / 0 / 7 | 23.6 | 6,897 | 0% | 0.3% | 6/7 | 0 |
| sqlhard | base low | 45 | 0% | 0% | 13% | 84% | 100% | 100% | 100% | 45 / 0 / 0 | 9.6 | 1,665 | 0% | 0.2% | 0/0 | 0 |
| sqlhard | base default + batch | 45 | 0% | 0% | 0% | 0% | 0% | 40% | 80% | 36 / 0 / 9 | 26.6 | 7,461 | 4% | 0.2% | 8/9 | 0 |
| sqlhard | base low + batch | 45 | 0% | 2% | 13% | 80% | 93% | 100% | 100% | 45 / 0 / 0 | 11.5 | 1,992 | 8% | 0.0% | 0/0 | 0 |
| sqlhard | trained default | 45 | 2% | 13% | 44% | 93% | 98% | 100% | 100% | 45 / 0 / 0 | 8.9 | 1,584 | 6% | 0.0% | 0/0 | 0 |
| sqlhard | trained low | 45 | 2% | 22% | 60% | 91% | 91% | 91% | 91% | 41 / 4 / 0 | 8.0 | 1,242 | 8% | 0.3% | 0/4 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 45 | 0% | 0% | 7% | 36% | 84% | 96% |  | 43 / 0 / 2 | 12.6 | 1,806 | 0% | 1.0% | 1/2 | 0 |
| shellagent | base low | 45 | 16% | 24% | 58% | 91% | 100% | 100% |  | 45 / 0 / 0 | 7.3 | 705 | 0% | 0.3% | 0/0 | 0 |
| shellagent | base default + batch | 45 | 2% | 16% | 27% | 73% | 98% | 100% |  | 45 / 0 / 0 | 12.9 | 1,827 | 13% | 1.0% | 0/0 | 0 |
| shellagent | base low + batch | 45 | 47% | 84% | 89% | 98% | 98% | 100% |  | 45 / 0 / 0 | 7.2 | 840 | 21% | 1.5% | 0/0 | 0 |
| shellagent | trained default | 45 | 56% | 91% | 98% | 98% | 98% | 100% |  | 45 / 0 / 0 | 6.3 | 716 | 19% | 0.4% | 0/0 | 0 |
| shellagent | trained low | 45 | 62% | 96% | 96% | 96% | 96% | 96% |  | 43 / 2 / 0 | 5.0 | 556 | 19% | 0.0% | 0/2 | 0 |
| sqlagent | base default | 45 | 0% | 0% | 0% | 24% | 71% | 98% |  | 44 / 0 / 1 | 13.7 | 2,298 | 0% | 0.0% | 1/1 | 0 |
| sqlagent | base low | 45 | 9% | 67% | 93% | 98% | 98% | 98% |  | 44 / 1 / 0 | 5.0 | 600 | 0% | 0.9% | 0/1 | 0 |
| sqlagent | base default + batch | 45 | 0% | 0% | 7% | 33% | 76% | 100% |  | 45 / 0 / 0 | 14.6 | 2,306 | 7% | 0.0% | 0/0 | 0 |
| sqlagent | base low + batch | 45 | 20% | 69% | 98% | 100% | 100% | 100% |  | 45 / 0 / 0 | 5.4 | 628 | 8% | 0.0% | 0/0 | 0 |
| sqlagent | trained default | 45 | 42% | 93% | 98% | 100% | 100% | 100% |  | 45 / 0 / 0 | 3.9 | 472 | 3% | 0.0% | 0/0 | 0 |
| sqlagent | trained low | 45 | 69% | 96% | 96% | 96% | 96% | 96% |  | 43 / 2 / 0 | 3.0 | 346 | 2% | 0.7% | 0/2 | 0 |
| shellhard | base default | 45 | 0% | 0% | 0% | 4% | 20% | 44% | 78% | 35 / 0 / 10 | 21.5 | 8,366 | 0% | 5.1% | 4/10 | 0 |
| shellhard | base low | 45 | 0% | 13% | 49% | 73% | 76% | 78% | 78% | 35 / 10 / 0 | 7.6 | 2,110 | 0% | 0.3% | 0/10 | 0 |
| shellhard | base default + batch | 45 | 0% | 0% | 4% | 16% | 18% | 47% | 67% | 30 / 0 / 15 | 20.5 | 8,789 | 5% | 5.5% | 5/15 | 0 |
| shellhard | base low + batch | 45 | 33% | 62% | 69% | 82% | 84% | 87% | 87% | 39 / 6 / 0 | 8.2 | 2,582 | 20% | 3.1% | 1/6 | 0 |
| shellhard | trained default | 45 | 33% | 73% | 82% | 87% | 91% | 91% | 91% | 41 / 4 / 0 | 7.8 | 2,464 | 25% | 2.1% | 0/4 | 0 |
| shellhard | trained low | 45 | 36% | 80% | 82% | 84% | 84% | 84% | 84% | 38 / 7 / 0 | 6.1 | 1,789 | 18% | 0.0% | 0/7 | 0 |
| sqlhard | base default | 45 | 0% | 0% | 0% | 0% | 0% | 38% | 84% | 38 / 0 / 7 | 23.6 | 6,897 | 0% | 0.3% | 6/7 | 0 |
| sqlhard | base low | 45 | 0% | 0% | 13% | 84% | 100% | 100% | 100% | 45 / 0 / 0 | 9.6 | 1,665 | 0% | 0.2% | 0/0 | 0 |
| sqlhard | base default + batch | 45 | 0% | 0% | 0% | 0% | 0% | 40% | 80% | 36 / 0 / 9 | 26.6 | 7,461 | 4% | 0.2% | 8/9 | 0 |
| sqlhard | base low + batch | 45 | 0% | 2% | 13% | 80% | 93% | 100% | 100% | 45 / 0 / 0 | 11.5 | 1,992 | 8% | 0.0% | 0/0 | 0 |
| sqlhard | trained default | 45 | 2% | 13% | 44% | 93% | 98% | 100% | 100% | 45 / 0 / 0 | 8.9 | 1,584 | 6% | 0.0% | 0/0 | 0 |
| sqlhard | trained low | 45 | 2% | 22% | 60% | 91% | 91% | 91% | 91% | 41 / 4 / 0 | 8.0 | 1,242 | 8% | 0.3% | 0/4 | 0 |

## Pre-registered checks (both scales pooled)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least 3 of 4 families)

- **T1**, acc@24 at least base default's: passes in 4 of 4 families.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 4 of 4 families.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 4 of 4 families.
- **Plan B**, output tokens per task no higher than base low's: passes in 2 of 4 families; fails in shellagent, shellhard.
- **Plan B**, trained low beats base low at acc@4: passes in 4 of 4 families.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 1 of 4 families; ties in shellagent, sqlagent, shellhard.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 4 of 4 families.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 3 of 4 families; fails in sqlhard.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 3 of 4 families (shellagent, sqlagent, shellhard): **HOLDS**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 100% | 96% | +4.4 pts (+0.0 to +8.9) | +4.4 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlagent | 100% | 98% | +2.2 pts (+0.0 to +6.7) | +2.2 pts | - | PASS |
| T1 | acc@24 at least base default's | shellhard | 91% | 44% | +46.7 pts (+22.9 to +66.7) | +46.7 pts | - | PASS |
| T1 | acc@24 at least base default's | sqlhard | 100% | 38% | +62.2 pts (+35.6 to +84.4) | +62.2 pts | - | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 716 | 1,806 | 0.40x (0.34-0.45) | 0.40x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 472 | 2,298 | 0.21x (0.17-0.24) | 0.21x | - | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 2,464 | 8,366 | 0.29x (0.26-0.34) | 0.29x | - | PASS |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,584 | 6,897 | 0.23x (0.22-0.24) | 0.23x | - | PASS |
| T1 | calls when right at most half of base default's | shellagent | 6.3 | 12.6 | 0.50x (0.45-0.55) | 0.50x | - | PASS (within noise) |
| T1 | calls when right at most half of base default's | sqlagent | 3.9 | 13.7 | 0.28x (0.25-0.33) | 0.28x | - | PASS |
| T1 | calls when right at most half of base default's | shellhard | 7.8 | 21.5 | 0.36x (0.32-0.40) | 0.36x | - | PASS |
| T1 | calls when right at most half of base default's | sqlhard | 8.9 | 23.6 | 0.38x (0.35-0.41) | 0.38x | - | PASS |
| T2 | acc@8 at least base low's | shellagent | 98% | 58% | +40.0 pts (+31.1 to +48.9) | +40.0 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlagent | 98% | 93% | +4.4 pts (+0.0 to +8.9) | +4.4 pts | - | PASS |
| T2 | acc@8 at least base low's | shellhard | 82% | 49% | +33.3 pts (+15.6 to +50.0) | +33.3 pts | - | PASS |
| T2 | acc@8 at least base low's | sqlhard | 44% | 13% | +31.1 pts (+9.5 to +52.4) | +31.1 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 91% | 24% | +66.7 pts (+48.9 to +84.4) | +66.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 93% | 67% | +26.7 pts (+13.3 to +40.0) | +26.7 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 73% | 13% | +60.0 pts (+43.8 to +75.6) | +60.0 pts | - | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 13% | 0% | +13.3 pts (+4.2 to +22.9) | +13.3 pts | - | PASS (within noise) |
| Plan B | output tokens per task no higher than base low's | shellagent | 716 | 705 | +11 (-59 to +69) | +11 | - | FAIL (within noise) |
| Plan B | output tokens per task no higher than base low's | sqlagent | 472 | 600 | -128 (-209 to -57) | -128 | - | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 2,464 | 2,110 | +354 (+143 to +567) | +354 | - | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,584 | 1,665 | -81 (-222 to +58) | -81 | - | PASS (within noise) |
| Plan B | trained low beats base low at acc@4 | shellagent | 62% | 16% | +46.7 pts (+28.9 to +68.9) | +46.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 69% | 9% | +60.0 pts (+51.1 to +66.7) | +60.0 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 36% | 0% | +35.6 pts (+8.3 to +66.7) | +35.6 pts | - | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 2% | 0% | +2.2 pts (+0.0 to +6.7) | +2.2 pts | - | PASS (within noise) |
| Plan B | trained low beats base low at acc@6 | shellagent | 96% | 24% | +71.1 pts (+53.3 to +88.9) | +71.1 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 96% | 67% | +28.9 pts (+8.9 to +46.7) | +28.9 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 80% | 13% | +66.7 pts (+37.8 to +87.5) | +66.7 pts | - | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 22% | 0% | +22.2 pts (+10.3 to +33.3) | +22.2 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 100% | 96% | +4.4 pts (+0.0 to +8.9) | +4.4 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlagent | 100% | 98% | +2.2 pts (+0.0 to +6.7) | +2.2 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | shellhard | 91% | 44% | +46.7 pts (+22.9 to +66.7) | +46.7 pts | - | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 100% | 38% | +62.2 pts (+35.6 to +84.4) | +62.2 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | sqlagent | 100% | 98% | +2.2 pts (+0.0 to +6.7) | +2.2 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 91% | 78% | +13.3 pts (+4.4 to +22.9) | +13.3 pts | - | PASS |
| Plan B | acc@24 within 3 points of base low | sqlhard | 100% | 100% | +0.0 pts (+0.0 to +0.0) | +0.0 pts | - | PASS |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 98% | 89% | +8.9 pts (+0.0 to +17.8) | +8.9 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 98% | 98% | +0.0 pts (-6.7 to +6.7) | +0.0 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 82% | 69% | +13.3 pts (-2.4 to +33.3) | +13.3 pts | - | TIE (interval holds 0) |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 44% | 13% | +31.1 pts (+17.9 to +44.4) | +31.1 pts | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 716 | 840 | -124 (-289 to +19) | -124 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 472 | 628 | -156 (-272 to -40) | -156 | - | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 2,464 | 2,582 | -118 (-230 to +20) | -118 | - | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,584 | 1,992 | -407 (-550 to -261) | -407 | - | PASS |
| T5 | acc@6 at least base low's | shellagent | 96% | 24% | +71.1 pts (+53.3 to +88.9) | +71.1 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlagent | 96% | 67% | +28.9 pts (+8.9 to +46.7) | +28.9 pts | - | PASS |
| T5 | acc@6 at least base low's | shellhard | 80% | 13% | +66.7 pts (+37.8 to +87.5) | +66.7 pts | - | PASS |
| T5 | acc@6 at least base low's | sqlhard | 22% | 0% | +22.2 pts (+10.3 to +33.3) | +22.2 pts | - | PASS |
| T5 | acc@8 at least base low's | shellagent | 96% | 58% | +37.8 pts (+28.9 to +44.4) | +37.8 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlagent | 96% | 93% | +2.2 pts (-4.4 to +8.9) | +2.2 pts | - | PASS (within noise) |
| T5 | acc@8 at least base low's | shellhard | 82% | 49% | +33.3 pts (+8.3 to +57.8) | +33.3 pts | - | PASS |
| T5 | acc@8 at least base low's | sqlhard | 60% | 13% | +46.7 pts (+33.3 to +60.0) | +46.7 pts | - | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 4% | 0% | +4.4 pts (+0.0 to +8.9) | +4.4 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 4% | 2% | +2.2 pts (+0.0 to +6.7) | +2.2 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 16% | 22% | -6.7 pts (-22.2 to +6.7) | -6.7 pts | - | PASS (within noise) |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 9% | 0% | +8.9 pts (+0.0 to +17.8) | +8.9 pts | - | FAIL (within noise) |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

General check: no finished results yet (the `general` job).

Tool probes: no finished results yet (the `tools` job).
