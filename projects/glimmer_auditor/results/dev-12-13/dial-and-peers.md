# Glimmer's reasoning dial vs our adapters (runs/dev-12-13)

Exploratory; dev seeds only. acc@8: right within 8 model turns. Final accuracy: right within 24 turns (easy families) or 32 (hard ones). Base high is Glimmer's default level. Qwen's tokens use its own tokenizer, so its token column is close to, not exactly, comparable.


## 1. The dial

| setting | families | mean acc@8 | mean output tokens / task | shellagent acc@8 / final / wrong / tokens | sqlagent acc@8 / final / wrong / tokens | shellhard acc@8 / final / wrong / tokens | sqlhard acc@8 / final / wrong / tokens |
|---|---|---|---|---|---|---|---|
| base low | 4 | 59.2% | 1,198 | 85% / 98% / 1 / 589 | 87% / 97% / 2 / 646 | 47% / 85% / 9 / 1,881 | 18% / 97% / 2 / 1,673 |
| base medium | 4 | 18.3% | 3,126 | 47% / 98% / 0 / 1,019 | 18% / 100% / 0 / 1,627 | 8% / 93% / 2 / 5,202 | 0% / 98% / 0 / 4,656 |
| base high (default) | 4 | 5.0% | 5,001 | 20% / 97% / 0 / 1,698 | 0% / 100% / 0 / 2,595 | 0% / 68% / 3 / 8,302 | 0% / 67% / 0 / 7,411 |
| base xhigh | 4 | 2.5% | 5,283 | 10% / 95% / 0 / 1,693 | 0% / 92% / 0 / 2,790 | 0% / 50% / 0 / 8,880 | 0% / 43% / 0 / 7,770 |
| base low + batch | 4 | 69.2% | 1,371 | 93% / 100% / 0 / 676 | 83% / 97% / 2 / 762 | 73% / 90% / 6 / 2,174 | 27% / 97% / 2 / 1,873 |
| Qwen3.8-27B default (untuned) | 4 | 88.3% | 2,946 | 100% / 100% / 0 / 910 | 98% / 100% / 0 / 1,339 | 60% / 100% / 0 / 5,399 | 95% / 100% / 0 / 4,137 |
| Qwen3.6-27B default (untuned) | 4 | 27.5% | 4,234 | 48% / 93% / 4 / 1,237 | 60% / 100% / 0 / 1,659 | 0% / 48% / 7 / 8,309 | 2% / 63% / 0 / 5,731 |
| Gemma 4 31B default (untuned) | 4 | 53.8% | 1,056 | 72% / 95% / 3 / 259 | 100% / 100% / 0 / 137 | 0% / 35% / 16 / 2,875 | 43% / 73% / 14 / 952 |
| Gemma 4 26B-A4B default (untuned) | 4 | 27.9% | 2,735 | 35% / 80% / 1 / 678 | 77% / 88% / 1 / 618 | 0% / 33% / 24 / 6,570 | 0% / 35% / 22 / 3,073 |
| Inkling 2 Mini default (untuned) | 4 | 50.8% | 2,784 | 90% / 100% / 0 / 976 | 57% / 92% / 5 / 1,754 | 37% / 98% / 0 / 4,537 | 20% / 97% / 1 / 3,871 |
| sft-v3 default | 4 | 79.6% | 1,215 | 97% / 98% / 1 / 601 | 92% / 97% / 2 / 575 | 78% / 85% / 9 / 2,105 | 52% / 98% / 1 / 1,581 |
| sft-v3 low | 4 | 80.4% | 936 | 93% / 98% / 1 / 476 | 93% / 93% / 4 / 419 | 78% / 83% / 10 / 1,576 | 57% / 95% / 3 / 1,275 |
| rft-r2 default | 4 | 81.2% | 1,232 | 95% / 98% / 1 / 596 | 98% / 100% / 0 / 514 | 82% / 88% / 7 / 2,142 | 50% / 98% / 1 / 1,677 |
| rft-r2 low | 4 | 80.0% | 926 | 97% / 100% / 0 / 478 | 97% / 97% / 2 / 419 | 75% / 80% / 12 / 1,588 | 52% / 83% / 10 / 1,219 |
| grpo-a default | 4 | 87.9% | 920 | 97% / 97% / 2 / 470 | 95% / 95% / 3 / 421 | 77% / 78% / 13 / 1,555 | 83% / 98% / 1 / 1,233 |
| grpo-a low | 4 | 82.9% | 734 | 98% / 98% / 1 / 385 | 78% / 78% / 13 / 342 | 75% / 75% / 15 / 1,243 | 80% / 92% / 5 / 969 |
| grpo-wc default | 4 | 79.6% | 928 | 93% / 98% / 1 / 499 | 93% / 93% / 4 / 435 | 63% / 72% / 17 / 1,525 | 68% / 85% / 9 / 1,253 |
| grpo-wc low | 4 | 81.7% | 753 | 93% / 93% / 4 / 364 | 87% / 87% / 8 / 364 | 67% / 72% / 17 / 1,308 | 80% / 87% / 8 / 974 |

## 2. After the answer appeared on screen

Episodes whose own command output showed the right answer at some point. Extra turns / calls: spent after that output by the episodes that then answered right. Ran out / wrong: of the episodes that saw it.

| setting | family | n | saw the answer | extra turns (right) | extra calls (right) | then ran out | then wrong |
|---|---|---|---|---|---|---|---|
| base low | shellagent | 60 | 7 | 0.3 | 0.3 | 0 | 1 |
| base low | sqlagent | 60 | 47 | 1.1 | 1.1 | 0 | 0 |
| base low | shellhard | 60 | 1 | 3.0 | 3.0 | 0 | 0 |
| base low | sqlhard | 60 | 35 | 2.6 | 2.6 | 0 | 0 |
| base medium | shellagent | 60 | 22 | 0.8 | 0.8 | 0 | 0 |
| base medium | sqlagent | 60 | 49 | 4.3 | 4.3 | 0 | 0 |
| base medium | shellhard | 60 | 6 | 2.7 | 2.7 | 0 | 0 |
| base medium | sqlhard | 60 | 51 | 6.7 | 6.7 | 1 | 0 |
| base high (default) | shellagent | 60 | 29 | 2.1 | 2.1 | 1 | 0 |
| base high (default) | sqlagent | 60 | 51 | 6.8 | 6.8 | 0 | 0 |
| base high (default) | shellhard | 60 | 9 | 7.8 | 7.8 | 3 | 0 |
| base high (default) | sqlhard | 60 | 53 | 8.9 | 8.9 | 17 | 0 |
| base xhigh | shellagent | 60 | 32 | 2.2 | 2.2 | 0 | 0 |
| base xhigh | sqlagent | 60 | 50 | 7.0 | 7.0 | 5 | 0 |
| base xhigh | shellhard | 60 | 16 | 8.0 | 8.0 | 10 | 0 |
| base xhigh | sqlhard | 60 | 56 | 8.5 | 8.5 | 32 | 0 |
| base low + batch | shellagent | 60 | 5 | 0.0 | 0.0 | 0 | 0 |
| base low + batch | sqlagent | 60 | 46 | 1.5 | 1.6 | 0 | 0 |
| base low + batch | shellhard | 60 | 1 | 5.0 | 5.0 | 0 | 0 |
| base low + batch | sqlhard | 60 | 40 | 2.5 | 2.5 | 0 | 0 |
| Qwen3.8-27B default (untuned) | shellagent | 60 | 7 | 0.1 | 0.3 | 0 | 0 |
| Qwen3.8-27B default (untuned) | sqlagent | 60 | 43 | 0.3 | 0.7 | 0 | 0 |
| Qwen3.8-27B default (untuned) | shellhard | 60 | 5 | 0.4 | 0.6 | 0 | 0 |
| Qwen3.8-27B default (untuned) | sqlhard | 60 | 33 | 0.1 | 0.2 | 0 | 0 |
| Qwen3.6-27B default (untuned) | shellagent | 60 | 43 | 1.3 | 1.3 | 0 | 4 |
| Qwen3.6-27B default (untuned) | sqlagent | 60 | 58 | 3.1 | 3.1 | 0 | 0 |
| Qwen3.6-27B default (untuned) | shellhard | 60 | 24 | 7.4 | 7.6 | 15 | 2 |
| Qwen3.6-27B default (untuned) | sqlhard | 60 | 59 | 6.8 | 6.8 | 21 | 0 |
| Gemma 4 31B default (untuned) | shellagent | 60 | 50 | 1.0 | 1.0 | 0 | 0 |
| Gemma 4 31B default (untuned) | sqlagent | 60 | 60 | 0.1 | 0.1 | 0 | 0 |
| Gemma 4 31B default (untuned) | shellhard | 60 | 7 | 4.8 | 4.8 | 1 | 0 |
| Gemma 4 31B default (untuned) | sqlhard | 60 | 40 | 1.8 | 1.8 | 0 | 1 |
| Gemma 4 26B-A4B default (untuned) | shellagent | 60 | 53 | 4.5 | 4.5 | 9 | 0 |
| Gemma 4 26B-A4B default (untuned) | sqlagent | 60 | 57 | 1.8 | 1.8 | 5 | 0 |
| Gemma 4 26B-A4B default (untuned) | shellhard | 60 | 10 | 3.4 | 3.4 | 3 | 0 |
| Gemma 4 26B-A4B default (untuned) | sqlhard | 60 | 35 | 6.2 | 6.2 | 10 | 4 |
| Inkling 2 Mini default (untuned) | shellagent | 60 | 0 | - | - | 0 | 0 |
| Inkling 2 Mini default (untuned) | sqlagent | 60 | 43 | 0.9 | 1.3 | 0 | 5 |
| Inkling 2 Mini default (untuned) | shellhard | 60 | 1 | 0.0 | 0.0 | 0 | 0 |
| Inkling 2 Mini default (untuned) | sqlhard | 60 | 37 | 0.4 | 0.5 | 0 | 0 |
| sft-v3 default | shellagent | 60 | 5 | 0.0 | 0.0 | 0 | 0 |
| sft-v3 default | sqlagent | 60 | 47 | 0.9 | 0.9 | 0 | 0 |
| sft-v3 default | shellhard | 60 | 2 | 2.0 | 5.0 | 0 | 1 |
| sft-v3 default | sqlhard | 60 | 41 | 1.7 | 1.7 | 0 | 0 |
| sft-v3 low | shellagent | 60 | 9 | 0.0 | 0.0 | 0 | 0 |
| sft-v3 low | sqlagent | 60 | 46 | 0.2 | 0.2 | 0 | 0 |
| sft-v3 low | shellhard | 60 | 3 | 1.7 | 2.3 | 0 | 0 |
| sft-v3 low | sqlhard | 60 | 38 | 1.3 | 1.3 | 0 | 0 |
| rft-r2 default | shellagent | 60 | 10 | 0.2 | 0.2 | 0 | 0 |
| rft-r2 default | sqlagent | 60 | 50 | 0.6 | 0.6 | 0 | 0 |
| rft-r2 default | shellhard | 60 | 1 | 1.0 | 1.0 | 0 | 0 |
| rft-r2 default | sqlhard | 60 | 44 | 1.5 | 1.5 | 0 | 1 |
| rft-r2 low | shellagent | 60 | 9 | 0.0 | 0.0 | 0 | 0 |
| rft-r2 low | sqlagent | 60 | 48 | 0.1 | 0.1 | 0 | 0 |
| rft-r2 low | shellhard | 60 | 3 | 1.5 | 1.5 | 0 | 1 |
| rft-r2 low | sqlhard | 60 | 31 | 1.8 | 1.8 | 0 | 0 |
| grpo-a default | shellagent | 60 | 2 | 0.0 | 0.0 | 0 | 0 |
| grpo-a default | sqlagent | 60 | 47 | 0.1 | 0.1 | 0 | 0 |
| grpo-a default | shellhard | 60 | 0 | - | - | 0 | 0 |
| grpo-a default | sqlhard | 60 | 44 | 1.1 | 1.1 | 0 | 0 |
| grpo-a low | shellagent | 60 | 0 | - | - | 0 | 0 |
| grpo-a low | sqlagent | 60 | 38 | 0.0 | 0.0 | 0 | 1 |
| grpo-a low | shellhard | 60 | 2 | 1.5 | 1.5 | 0 | 0 |
| grpo-a low | sqlhard | 60 | 35 | 0.5 | 0.6 | 0 | 0 |
| grpo-wc default | shellagent | 60 | 4 | 0.0 | 0.0 | 0 | 1 |
| grpo-wc default | sqlagent | 60 | 48 | 0.1 | 0.1 | 0 | 0 |
| grpo-wc default | shellhard | 60 | 1 | - | - | 0 | 1 |
| grpo-wc default | sqlhard | 60 | 40 | 1.1 | 1.2 | 0 | 1 |
| grpo-wc low | shellagent | 60 | 3 | 0.0 | 0.0 | 0 | 0 |
| grpo-wc low | sqlagent | 60 | 43 | 0.0 | 0.0 | 0 | 1 |
| grpo-wc low | shellhard | 60 | 0 | - | - | 0 | 0 |
| grpo-wc low | sqlhard | 60 | 39 | 0.5 | 0.6 | 0 | 0 |
