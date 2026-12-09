# Final evaluation: adapter rft-r2

Held-out seeds 2-9; 17,280 episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn with. acc@B: right within B model turns.


## Both scales

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 720 | 0% | 1% | 9% | 43% | 68% | 92% |  | 659 / 8 / 53 | 12.6 | 1,757 | 0% | 1.1% | 26/61 | 0 |
| shellagent | base low | 720 | 13% | 42% | 74% | 93% | 97% | 97% |  | 701 / 18 / 1 | 6.2 | 624 | 0% | 0.6% | 1/19 | 0 |
| shellagent | base default + batch | 720 | 3% | 19% | 34% | 60% | 78% | 94% |  | 675 / 5 / 40 | 12.5 | 1,822 | 9% | 1.0% | 16/45 | 0 |
| shellagent | base low + batch | 720 | 39% | 76% | 89% | 97% | 98% | 98% |  | 709 / 11 / 0 | 6.5 | 716 | 16% | 0.6% | 0/11 | 0 |
| shellagent | trained default | 720 | 55% | 86% | 93% | 97% | 98% | 98% |  | 707 / 13 / 0 | 5.5 | 616 | 15% | 0.2% | 0/13 | 0 |
| shellagent | trained low | 720 | 62% | 89% | 94% | 97% | 97% | 97% |  | 698 / 22 / 0 | 4.6 | 497 | 11% | 0.2% | 0/22 | 0 |
| sqlagent | base default | 720 | 0% | 0% | 3% | 27% | 61% | 94% |  | 675 / 5 / 40 | 13.9 | 2,383 | 0% | 0.1% | 42/45 | 0 |
| sqlagent | base low | 720 | 20% | 68% | 89% | 95% | 96% | 96% |  | 690 / 30 / 0 | 4.8 | 593 | 0% | 0.4% | 8/30 | 0 |
| sqlagent | base default + batch | 720 | 0% | 1% | 6% | 38% | 75% | 95% |  | 685 / 7 / 28 | 13.9 | 2,375 | 5% | 0.1% | 31/35 | 0 |
| sqlagent | base low + batch | 720 | 23% | 69% | 89% | 97% | 97% | 97% |  | 701 / 19 / 0 | 5.3 | 653 | 6% | 0.1% | 7/19 | 0 |
| sqlagent | trained default | 720 | 54% | 87% | 96% | 98% | 98% | 98% |  | 704 / 16 / 0 | 3.8 | 470 | 3% | 0.0% | 3/16 | 0 |
| sqlagent | trained low | 720 | 69% | 92% | 95% | 96% | 96% | 96% |  | 694 / 26 / 0 | 3.2 | 374 | 2% | 0.1% | 4/26 | 0 |
| shellhard | base default | 720 | 0% | 0% | 0% | 3% | 7% | 19% | 38% | 276 / 7 / 437 | 22.4 | 8,270 | 0% | 3.8% | 144/444 | 0 |
| shellhard | base low | 720 | 1% | 7% | 21% | 42% | 47% | 55% | 65% | 466 / 149 / 105 | 12.4 | 3,321 | 0% | 5.1% | 35/254 | 0 |
| shellhard | base default + batch | 720 | 0% | 1% | 2% | 5% | 10% | 25% | 42% | 302 / 6 / 412 | 24.2 | 8,862 | 4% | 3.8% | 127/418 | 0 |
| shellhard | base low + batch | 720 | 8% | 29% | 38% | 47% | 52% | 62% | 70% | 501 / 127 / 92 | 13.9 | 3,866 | 11% | 4.9% | 47/219 | 0 |
| shellhard | trained default | 720 | 11% | 36% | 44% | 51% | 55% | 63% | 69% | 499 / 110 / 111 | 12.4 | 3,856 | 12% | 4.5% | 57/221 | 0 |
| shellhard | trained low | 720 | 11% | 35% | 41% | 47% | 50% | 57% | 61% | 439 / 233 / 48 | 10.8 | 2,897 | 8% | 5.5% | 31/281 | 0 |
| sqlhard | base default | 720 | 0% | 0% | 0% | 0% | 0% | 26% | 69% | 494 / 1 / 225 | 24.7 | 7,420 | 0% | 0.2% | 215/226 | 0 |
| sqlhard | base low | 720 | 0% | 0% | 20% | 82% | 93% | 95% | 95% | 682 / 38 / 0 | 9.1 | 1,602 | 0% | 0.4% | 1/38 | 0 |
| sqlhard | base default + batch | 720 | 0% | 0% | 0% | 0% | 4% | 36% | 71% | 510 / 1 / 209 | 25.3 | 7,667 | 4% | 0.1% | 205/210 | 0 |
| sqlhard | base low + batch | 720 | 0% | 7% | 35% | 85% | 96% | 96% | 96% | 694 / 26 / 0 | 9.8 | 1,765 | 7% | 0.1% | 2/26 | 0 |
| sqlhard | trained default | 720 | 1% | 13% | 55% | 91% | 96% | 97% | 97% | 697 / 23 / 0 | 8.6 | 1,542 | 7% | 0.2% | 1/23 | 0 |
| sqlhard | trained low | 720 | 2% | 22% | 59% | 88% | 89% | 89% | 89% | 643 / 77 / 0 | 7.7 | 1,195 | 5% | 0.5% | 0/77 | 0 |

## Scale 1

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 360 | 0% | 1% | 14% | 58% | 78% | 94% |  | 339 / 3 / 18 | 11.5 | 1,614 | 0% | 1.1% | 12/21 | 0 |
| shellagent | base low | 360 | 18% | 46% | 77% | 94% | 98% | 98% |  | 353 / 7 / 0 | 6.0 | 583 | 0% | 0.4% | 1/7 | 0 |
| shellagent | base default + batch | 360 | 3% | 27% | 43% | 68% | 83% | 94% |  | 339 / 3 / 18 | 11.3 | 1,684 | 10% | 1.1% | 8/21 | 0 |
| shellagent | base low + batch | 360 | 51% | 83% | 93% | 98% | 99% | 99% |  | 358 / 2 / 0 | 6.1 | 678 | 18% | 0.4% | 0/2 | 0 |
| shellagent | trained default | 360 | 64% | 92% | 96% | 99% | 99% | 99% |  | 357 / 3 / 0 | 5.3 | 593 | 17% | 0.1% | 0/3 | 0 |
| shellagent | trained low | 360 | 71% | 92% | 96% | 98% | 98% | 98% |  | 352 / 8 / 0 | 4.3 | 482 | 13% | 0.1% | 0/8 | 0 |
| sqlagent | base default | 360 | 0% | 0% | 4% | 29% | 65% | 95% |  | 343 / 5 / 12 | 13.5 | 2,330 | 0% | 0.1% | 15/17 | 0 |
| sqlagent | base low | 360 | 19% | 68% | 89% | 96% | 97% | 97% |  | 349 / 11 / 0 | 4.9 | 603 | 0% | 0.5% | 6/11 | 0 |
| sqlagent | base default + batch | 360 | 0% | 2% | 8% | 42% | 80% | 97% |  | 349 / 5 / 6 | 13.5 | 2,322 | 5% | 0.1% | 11/11 | 0 |
| sqlagent | base low + batch | 360 | 19% | 65% | 88% | 96% | 97% | 97% |  | 349 / 11 / 0 | 5.6 | 682 | 5% | 0.0% | 5/11 | 0 |
| sqlagent | trained default | 360 | 50% | 86% | 95% | 97% | 98% | 98% |  | 352 / 8 / 0 | 4.0 | 485 | 3% | 0.1% | 3/8 | 0 |
| sqlagent | trained low | 360 | 66% | 92% | 95% | 97% | 97% | 97% |  | 349 / 11 / 0 | 3.3 | 385 | 2% | 0.1% | 3/11 | 0 |
| shellhard | base default | 360 | 0% | 0% | 1% | 6% | 14% | 34% | 65% | 235 / 4 / 121 | 21.7 | 8,320 | 0% | 4.4% | 41/125 | 0 |
| shellhard | base low | 360 | 1% | 14% | 40% | 76% | 82% | 84% | 84% | 302 / 58 / 0 | 7.9 | 2,061 | 0% | 1.7% | 1/58 | 0 |
| shellhard | base default + batch | 360 | 0% | 1% | 4% | 9% | 18% | 46% | 70% | 253 / 4 / 103 | 23.3 | 8,788 | 6% | 4.7% | 22/107 | 0 |
| shellhard | base low + batch | 360 | 15% | 55% | 72% | 85% | 88% | 90% | 90% | 324 / 35 / 1 | 9.0 | 2,480 | 20% | 1.9% | 0/36 | 0 |
| shellhard | trained default | 360 | 21% | 68% | 80% | 88% | 89% | 90% | 90% | 324 / 33 / 3 | 7.7 | 2,349 | 20% | 0.9% | 5/36 | 0 |
| shellhard | trained low | 360 | 21% | 66% | 75% | 79% | 81% | 81% | 81% | 291 / 69 / 0 | 6.7 | 1,754 | 15% | 1.1% | 5/69 | 0 |
| sqlhard | base default | 360 | 0% | 0% | 0% | 0% | 0% | 22% | 66% | 239 / 1 / 120 | 25.2 | 7,163 | 0% | 0.2% | 112/121 | 0 |
| sqlhard | base low | 360 | 0% | 0% | 17% | 79% | 96% | 98% | 98% | 351 / 9 / 0 | 9.6 | 1,646 | 0% | 0.4% | 0/9 | 0 |
| sqlhard | base default + batch | 360 | 0% | 0% | 0% | 0% | 3% | 36% | 71% | 255 / 1 / 104 | 25.4 | 7,410 | 3% | 0.1% | 102/105 | 0 |
| sqlhard | base low + batch | 360 | 0% | 4% | 28% | 81% | 97% | 98% | 98% | 353 / 7 / 0 | 10.4 | 1,834 | 7% | 0.1% | 2/7 | 0 |
| sqlhard | trained default | 360 | 0% | 9% | 46% | 89% | 98% | 98% | 98% | 353 / 7 / 0 | 9.0 | 1,589 | 6% | 0.2% | 1/7 | 0 |
| sqlhard | trained low | 360 | 1% | 16% | 53% | 91% | 93% | 93% | 93% | 335 / 25 / 0 | 8.1 | 1,243 | 5% | 0.4% | 0/25 | 0 |

## Scale 4

| family | setting | n | acc@4 | acc@6 | acc@8 | acc@12 | acc@16 | acc@24 | acc@32 | right / wrong / ran out | calls when right | output tokens / task | 2+ call turns | refused calls | answer seen in failures | api errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shellagent | base default | 360 | 0% | 1% | 4% | 28% | 57% | 89% |  | 320 / 5 / 35 | 13.9 | 1,899 | 0% | 1.0% | 14/40 | 0 |
| shellagent | base low | 360 | 8% | 38% | 70% | 92% | 96% | 97% |  | 348 / 11 / 1 | 6.5 | 664 | 0% | 0.8% | 0/12 | 0 |
| shellagent | base default + batch | 360 | 2% | 12% | 25% | 52% | 73% | 93% |  | 336 / 2 / 22 | 13.7 | 1,960 | 9% | 0.9% | 8/24 | 0 |
| shellagent | base low + batch | 360 | 27% | 69% | 84% | 95% | 98% | 98% |  | 351 / 9 / 0 | 6.9 | 754 | 14% | 0.7% | 0/9 | 0 |
| shellagent | trained default | 360 | 46% | 80% | 91% | 95% | 97% | 97% |  | 350 / 10 / 0 | 5.7 | 640 | 13% | 0.3% | 0/10 | 0 |
| shellagent | trained low | 360 | 52% | 85% | 92% | 96% | 96% | 96% |  | 346 / 14 / 0 | 4.8 | 512 | 9% | 0.2% | 0/14 | 0 |
| sqlagent | base default | 360 | 0% | 0% | 2% | 25% | 57% | 92% |  | 332 / 0 / 28 | 14.3 | 2,437 | 0% | 0.1% | 27/28 | 0 |
| sqlagent | base low | 360 | 21% | 69% | 88% | 95% | 95% | 95% |  | 341 / 19 / 0 | 4.7 | 582 | 0% | 0.4% | 2/19 | 0 |
| sqlagent | base default + batch | 360 | 0% | 0% | 5% | 35% | 69% | 93% |  | 336 / 2 / 22 | 14.3 | 2,429 | 5% | 0.1% | 20/24 | 0 |
| sqlagent | base low + batch | 360 | 28% | 73% | 91% | 98% | 98% | 98% |  | 352 / 8 / 0 | 5.1 | 624 | 6% | 0.2% | 2/8 | 0 |
| sqlagent | trained default | 360 | 58% | 88% | 96% | 98% | 98% | 98% |  | 352 / 8 / 0 | 3.7 | 455 | 3% | 0.0% | 0/8 | 0 |
| sqlagent | trained low | 360 | 71% | 92% | 96% | 96% | 96% | 96% |  | 345 / 15 / 0 | 3.1 | 363 | 2% | 0.1% | 1/15 | 0 |
| shellhard | base default | 360 | 0% | 0% | 0% | 0% | 0% | 3% | 11% | 41 / 3 / 316 | 26.5 | 8,220 | 0% | 3.2% | 103/319 | 0 |
| shellhard | base low | 360 | 0% | 1% | 2% | 8% | 12% | 26% | 46% | 164 / 91 / 105 | 20.6 | 4,581 | 0% | 6.2% | 34/196 | 0 |
| shellhard | base default + batch | 360 | 0% | 1% | 1% | 1% | 2% | 5% | 14% | 49 / 2 / 309 | 28.6 | 8,935 | 3% | 3.1% | 105/311 | 0 |
| shellhard | base low + batch | 360 | 0% | 2% | 4% | 9% | 17% | 34% | 49% | 177 / 92 / 91 | 22.8 | 5,253 | 9% | 5.9% | 47/183 | 0 |
| shellhard | trained default | 360 | 1% | 5% | 8% | 15% | 21% | 36% | 49% | 175 / 77 / 108 | 20.9 | 5,363 | 10% | 5.6% | 52/185 | 0 |
| shellhard | trained low | 360 | 2% | 4% | 7% | 14% | 20% | 34% | 41% | 148 / 164 / 48 | 18.9 | 4,040 | 6% | 6.8% | 26/212 | 0 |
| sqlhard | base default | 360 | 0% | 0% | 0% | 0% | 0% | 31% | 71% | 255 / 0 / 105 | 24.1 | 7,677 | 0% | 0.2% | 103/105 | 0 |
| sqlhard | base low | 360 | 0% | 1% | 24% | 86% | 91% | 92% | 92% | 331 / 29 / 0 | 8.5 | 1,557 | 0% | 0.4% | 1/29 | 0 |
| sqlhard | base default + batch | 360 | 0% | 0% | 0% | 1% | 5% | 36% | 71% | 255 / 0 / 105 | 25.1 | 7,924 | 4% | 0.2% | 103/105 | 0 |
| sqlhard | base low + batch | 360 | 0% | 10% | 42% | 90% | 94% | 95% | 95% | 341 / 19 / 0 | 9.2 | 1,695 | 8% | 0.2% | 0/19 | 0 |
| sqlhard | trained default | 360 | 1% | 17% | 64% | 93% | 95% | 96% | 96% | 344 / 16 / 0 | 8.2 | 1,494 | 7% | 0.2% | 0/16 | 0 |
| sqlhard | trained low | 360 | 2% | 27% | 66% | 85% | 86% | 86% | 86% | 308 / 52 / 0 | 7.3 | 1,147 | 6% | 0.5% | 0/52 | 0 |

## Pre-registered checks (both scales pooled)

Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval over worlds. "Within noise" means the interval crosses the claim's threshold.

### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least 3 of 4 families)

- **T1**, acc@24 at least base default's: passes in 4 of 4 families.
- **T1**, output tokens per task at most half of base default's: passes in 4 of 4 families.
- **T1**, calls when right at most half of base default's: passes in 3 of 4 families; fails in shellhard.
- **T2**, acc@8 at least base low's: passes in 4 of 4 families.
- **Plan B**, acc@6 at least base low's + 10 points: passes in 4 of 4 families.
- **Plan B**, output tokens per task no higher than base low's: passes in 3 of 4 families; fails in shellhard.
- **Plan B**, trained low beats base low at acc@4: passes in 4 of 4 families.
- **Plan B**, trained low beats base low at acc@6: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base default: passes in 4 of 4 families.
- **Plan B**, acc@24 within 3 points of base low: passes in 4 of 4 families.
- **T4**, acc@8 at least base low + batch prompt's: passes in 4 of 4 families.
- **T4**, output tokens per task no higher than base low + batch prompt's: passes in 4 of 4 families.
- **T5**, acc@6 at least base low's: passes in 4 of 4 families.
- **T5**, acc@8 at least base low's: passes in 4 of 4 families.
- **T5**, wrong-answer rate at most base low's + 5 points: passes in 2 of 4 families; fails in shellhard, sqlhard.
- **T5 overall** (a family passes when all 3 T5 checks pass; the claim needs 3 of 4 families): passes in 2 of 4 families (shellagent, sqlagent): **DOES NOT HOLD**.

### Per family

| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |
|---|---|---|---|---|---|---|---|---|
| T1 | acc@24 at least base default's | shellagent | 98% | 92% | +6.7 pts (+3.9 to +9.6) | +5.0 pts | +8.3 pts | PASS |
| T1 | acc@24 at least base default's | sqlagent | 98% | 94% | +4.0 pts (+1.7 to +6.5) | +2.5 pts | +5.6 pts | PASS |
| T1 | acc@24 at least base default's | shellhard | 63% | 19% | +44.0 pts (+38.9 to +48.9) | +55.6 pts | +32.5 pts | PASS |
| T1 | acc@24 at least base default's | sqlhard | 97% | 26% | +70.4 pts (+66.3 to +74.4) | +76.4 pts | +64.4 pts | PASS |
| T1 | output tokens per task at most half of base default's | shellagent | 616 | 1,757 | 0.35x (0.34-0.37) | 0.37x | 0.34x | PASS |
| T1 | output tokens per task at most half of base default's | sqlagent | 470 | 2,383 | 0.20x (0.19-0.21) | 0.21x | 0.19x | PASS |
| T1 | output tokens per task at most half of base default's | shellhard | 3,856 | 8,270 | 0.47x (0.43-0.51) | 0.28x | 0.65x | PASS (within noise) |
| T1 | output tokens per task at most half of base default's | sqlhard | 1,542 | 7,420 | 0.21x (0.20-0.21) | 0.22x | 0.19x | PASS |
| T1 | calls when right at most half of base default's | shellagent | 5.5 | 12.6 | 0.43x (0.42-0.45) | 0.46x | 0.41x | PASS |
| T1 | calls when right at most half of base default's | sqlagent | 3.8 | 13.9 | 0.28x (0.26-0.29) | 0.29x | 0.26x | PASS |
| T1 | calls when right at most half of base default's | shellhard | 12.4 | 22.4 | 0.55x (0.50-0.61) | 0.36x | 0.79x | FAIL |
| T1 | calls when right at most half of base default's | sqlhard | 8.6 | 24.7 | 0.35x (0.34-0.36) | 0.36x | 0.34x | PASS |
| T2 | acc@8 at least base low's | shellagent | 93% | 74% | +19.7 pts (+15.8 to +23.7) | +18.9 pts | +20.6 pts | PASS |
| T2 | acc@8 at least base low's | sqlagent | 96% | 89% | +7.1 pts (+4.6 to +9.4) | +5.6 pts | +8.6 pts | PASS |
| T2 | acc@8 at least base low's | shellhard | 44% | 21% | +22.8 pts (+17.9 to +27.8) | +40.0 pts | +5.6 pts | PASS |
| T2 | acc@8 at least base low's | sqlhard | 55% | 20% | +34.6 pts (+29.9 to +39.0) | +29.2 pts | +40.0 pts | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellagent | 86% | 42% | +44.0 pts (+38.9 to +49.2) | +46.1 pts | +41.9 pts | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlagent | 87% | 68% | +18.3 pts (+14.3 to +22.6) | +17.2 pts | +19.4 pts | PASS |
| Plan B | acc@6 at least base low's + 10 points | shellhard | 36% | 7% | +28.9 pts (+23.5 to +34.0) | +53.3 pts | +4.4 pts | PASS |
| Plan B | acc@6 at least base low's + 10 points | sqlhard | 13% | 0% | +12.6 pts (+10.0 to +15.3) | +8.9 pts | +16.4 pts | PASS (within noise) |
| Plan B | output tokens per task no higher than base low's | shellagent | 616 | 624 | -7 (-34 to +18) | +9 | -24 | PASS (within noise) |
| Plan B | output tokens per task no higher than base low's | sqlagent | 470 | 593 | -123 (-139 to -107) | -119 | -127 | PASS |
| Plan B | output tokens per task no higher than base low's | shellhard | 3,856 | 3,321 | +535 (+415 to +664) | +288 | +782 | FAIL |
| Plan B | output tokens per task no higher than base low's | sqlhard | 1,542 | 1,602 | -60 (-92 to -30) | -57 | -63 | PASS |
| Plan B | trained low beats base low at acc@4 | shellagent | 62% | 13% | +48.5 pts (+43.6 to +53.6) | +52.8 pts | +44.2 pts | PASS |
| Plan B | trained low beats base low at acc@4 | sqlagent | 69% | 20% | +48.8 pts (+45.3 to +52.5) | +47.5 pts | +50.0 pts | PASS |
| Plan B | trained low beats base low at acc@4 | shellhard | 11% | 1% | +10.8 pts (+7.5 to +14.4) | +19.7 pts | +1.9 pts | PASS |
| Plan B | trained low beats base low at acc@4 | sqlhard | 2% | 0% | +1.7 pts (+0.8 to +2.7) | +0.8 pts | +2.5 pts | PASS |
| Plan B | trained low beats base low at acc@6 | shellagent | 89% | 42% | +46.9 pts (+42.1 to +51.9) | +46.9 pts | +46.9 pts | PASS |
| Plan B | trained low beats base low at acc@6 | sqlagent | 92% | 68% | +23.9 pts (+20.1 to +27.6) | +23.9 pts | +23.9 pts | PASS |
| Plan B | trained low beats base low at acc@6 | shellhard | 35% | 7% | +27.2 pts (+21.4 to +32.5) | +51.4 pts | +3.1 pts | PASS |
| Plan B | trained low beats base low at acc@6 | sqlhard | 22% | 0% | +21.4 pts (+17.9 to +24.7) | +16.1 pts | +26.7 pts | PASS |
| Plan B | acc@24 within 3 points of base default | shellagent | 98% | 92% | +6.7 pts (+3.9 to +9.6) | +5.0 pts | +8.3 pts | PASS |
| Plan B | acc@24 within 3 points of base default | sqlagent | 98% | 94% | +4.0 pts (+1.7 to +6.5) | +2.5 pts | +5.6 pts | PASS |
| Plan B | acc@24 within 3 points of base default | shellhard | 63% | 19% | +44.0 pts (+38.9 to +48.9) | +55.6 pts | +32.5 pts | PASS |
| Plan B | acc@24 within 3 points of base default | sqlhard | 97% | 26% | +70.4 pts (+66.3 to +74.4) | +76.4 pts | +64.4 pts | PASS |
| Plan B | acc@24 within 3 points of base low | shellagent | 98% | 97% | +0.8 pts (-0.3 to +2.1) | +1.1 pts | +0.6 pts | PASS |
| Plan B | acc@24 within 3 points of base low | sqlagent | 98% | 96% | +1.9 pts (+0.1 to +3.6) | +0.8 pts | +3.1 pts | PASS |
| Plan B | acc@24 within 3 points of base low | shellhard | 63% | 55% | +7.9 pts (+4.2 to +11.8) | +6.1 pts | +9.7 pts | PASS |
| Plan B | acc@24 within 3 points of base low | sqlhard | 97% | 95% | +2.1 pts (+0.1 to +4.0) | +0.6 pts | +3.6 pts | PASS |
| T4 | acc@8 at least base low + batch prompt's | shellagent | 93% | 89% | +4.7 pts (+1.9 to +7.5) | +3.1 pts | +6.4 pts | PASS |
| T4 | acc@8 at least base low + batch prompt's | sqlagent | 96% | 89% | +6.2 pts (+3.7 to +8.8) | +7.5 pts | +5.0 pts | PASS |
| T4 | acc@8 at least base low + batch prompt's | shellhard | 44% | 38% | +6.1 pts (+3.1 to +9.3) | +8.3 pts | +3.9 pts | PASS |
| T4 | acc@8 at least base low + batch prompt's | sqlhard | 55% | 35% | +20.0 pts (+15.1 to +24.5) | +18.6 pts | +21.4 pts | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellagent | 616 | 716 | -100 (-126 to -74) | -86 | -114 | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlagent | 470 | 653 | -183 (-205 to -162) | -198 | -168 | PASS |
| T4 | output tokens per task no higher than base low + batch prompt's | shellhard | 3,856 | 3,866 | -10 (-118 to +101) | -131 | +110 | PASS (within noise) |
| T4 | output tokens per task no higher than base low + batch prompt's | sqlhard | 1,542 | 1,765 | -223 (-258 to -188) | -245 | -201 | PASS |
| T5 | acc@6 at least base low's | shellagent | 89% | 42% | +46.9 pts (+42.1 to +51.9) | +46.9 pts | +46.9 pts | PASS |
| T5 | acc@6 at least base low's | sqlagent | 92% | 68% | +23.9 pts (+20.1 to +27.6) | +23.9 pts | +23.9 pts | PASS |
| T5 | acc@6 at least base low's | shellhard | 35% | 7% | +27.2 pts (+21.4 to +32.5) | +51.4 pts | +3.1 pts | PASS |
| T5 | acc@6 at least base low's | sqlhard | 22% | 0% | +21.4 pts (+17.9 to +24.7) | +16.1 pts | +26.7 pts | PASS |
| T5 | acc@8 at least base low's | shellagent | 94% | 74% | +20.3 pts (+16.5 to +23.9) | +18.9 pts | +21.7 pts | PASS |
| T5 | acc@8 at least base low's | sqlagent | 95% | 89% | +6.7 pts (+4.0 to +9.3) | +5.3 pts | +8.1 pts | PASS |
| T5 | acc@8 at least base low's | shellhard | 41% | 21% | +19.7 pts (+14.7 to +24.4) | +35.0 pts | +4.4 pts | PASS |
| T5 | acc@8 at least base low's | sqlhard | 59% | 20% | +38.9 pts (+34.4 to +43.4) | +35.8 pts | +41.9 pts | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellagent | 3% | 2% | +0.6 pts (-0.6 to +1.8) | +0.3 pts | +0.8 pts | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | sqlagent | 4% | 4% | -0.6 pts (-2.6 to +1.7) | +0.0 pts | -1.1 pts | PASS |
| T5 | wrong-answer rate at most base low's + 5 points | shellhard | 32% | 21% | +11.7 pts (+7.4 to +16.1) | +3.1 pts | +20.3 pts | FAIL |
| T5 | wrong-answer rate at most base low's + 5 points | sqlhard | 11% | 5% | +5.4 pts (+2.6 to +8.3) | +4.4 pts | +6.4 pts | FAIL (within noise) |

## T3: general skills (trained default vs base default; no drop of more than 3 points)

| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |
|---|---|---|---|---|---|---|---|---|
| glimmer | ifeval | 250 | 94.0% | 94.8% | 1,574 | 1 | 0 | - |
| auditor | ifeval | 250 | 90.4% | 92.0% | 1,364 | 0 | 0 | -3.6 pts (±3.7) |
| glimmer | math | 250 | 97.6% | - | 1,276 | 0 | 0 | - |
| auditor | math | 250 | 98.0% | - | 1,230 | 2 | 0 | +0.4 pts (±2.1) |

- ifeval: -3.6 pts (95% ±3.7): FAIL (within noise)
- math: +0.4 pts (95% ±2.1): PASS

- precise (tool probe): trained 98.8% vs base 100.0%: PASS
- toolargs (tool probe): trained 100.0% vs base 100.0%: PASS
