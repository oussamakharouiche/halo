#!/usr/bin/env python3
"""Offline GRPO on multi-turn agent episodes: train only the model's own tokens, never the tool outputs.

    python train/grpo_tool_mask.py <halo dir>        # patches <halo dir>/halo in place (the Modal image build does this)
    python train/grpo_tool_mask.py <halo dir> --check  # says whether the patch is there, changes nothing

Halo's offline GRPO renders `prompt + completion` with the chat template and trains every completion token
(`completion_attention_mask` is all ones). An agent episode's completion holds the tool outputs the model read between
its turns, so as shipped GRPO would push the policy toward or away from text the sandbox wrote. Halo's online and
environment GRPO already keep a separate loss mask for this, named `tool_mask` (1 = the model's token, trained; 0 = tool
or environment token, attended but not trained). This patch gives offline GRPO the same column:

  group_rows.py  each completion gets a `tool_mask`: the tokens Halo's own SFT span rule trains on the same row
                 (every model segment, reasoning, calls and answers, with its <|eom|>/<|eot|> closer, as the
                 checkout's segment rule does), and 0 elsewhere. GRPO thus trains exactly what SFT trains.
  collator       pads `tool_mask` beside `completion_attention_mask`, which stays the attention mask.
  trainer        the loss, its token counts and the sign metrics use completion_attention_mask * tool_mask.
  CP collator    refuses rows with a `tool_mask` (context parallelism is not patched; we train on one GPU).
  trainer init   GLIMMER_INIT_ADAPTER=<adapter dir> loads an earlier LoRA (same rank, alpha, targets) into the new
                 one before training, so GRPO continues the SFT policy that sampled its data (unset: no change).
  offline.py     the chat-template map is given its output types (prompt: text, completions: list of texts). Agent
                 episodes load as List(List(Json)) because their messages' keys differ, and datasets >= 4.7 writes
                 a value returned for a column under that column's input type: each rendered completion was stored
                 as its characters, digits read back as ints, and the tokenizer raised TextEncodeInput. Halo fixed
                 this upstream (3b3d829f, "Stop a map from writing a rendered prompt as characters"), after the
                 commit this checkout is at. Every other column keeps its own type; the rendered text is unchanged.

The edits are exact-text replacements. Each anchor must occur exactly once, or nothing is written and the build
stops with the file and anchor named: a Halo that changed under us is found at build time, not in a loss curve.
Patching twice is a no-op. `python train/modal_grpo.py maskcheck` then checks the result on real rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

MARK = "# glimmer tool_mask patch (projects/glimmer_auditor/train/grpo_tool_mask.py)"

HELPER = f'''

{MARK}
_GLIMMER_SPANS: dict = {{}}


def glimmer_tool_mask(prompt_ids, completion_ids, tokenizer, eos_token_ids) -> list[int]:
    """1 on the completion tokens Halo's SFT span rule trains on ``prompt + completion`` (the model's segments and
    their closers), 0 on everything else (tool outputs, role markers)."""
    import os

    from halo.data import completion_spans as cs
    from halo.data.turn_markers import tokenize_response_template

    key = (id(tokenizer), tuple(sorted(eos_token_ids)))
    if key not in _GLIMMER_SPANS:
        marker = tokenize_response_template(os.environ.get("GLIMMER_ASSISTANT_MARKER", "<|start|>assistant"), tokenizer)
        _GLIMMER_SPANS[key] = (marker, cs.resolve_span_bounds(tokenizer, marker, frozenset(eos_token_ids)))
    marker, bounds = _GLIMMER_SPANS[key]
    ids = list(prompt_ids) + list(completion_ids)
    starts, ends = cs.resolve_completion_spans(ids, marker, frozenset(eos_token_ids), train_on_last_assistant_only=False,
                                               span_bounds=bounds, **cs.PADDED_SPAN_POLICY)
    n0 = len(prompt_ids)
    mask = [0] * len(completion_ids)
    for a, b in zip(starts, ends):
        if b == -1:      # a segment with no closer (cut at max_completion_length) is not trained, as in SFT
            continue
        for i in range(max(a, n0), b + 1):
            mask[i - n0] = 1
    return mask
'''

INIT_HELPER = f'''

{MARK}
def glimmer_init_adapter(model) -> None:
    """GLIMMER_INIT_ADAPTER=<dir>: start the LoRA from an earlier adapter (same rank, alpha and targets) instead of
    from zero, so GRPO refines the SFT policy that sampled its data. Every tensor must match, or the run stops."""
    import os

    path = os.environ.get("GLIMMER_INIT_ADAPTER")
    if not path:
        return
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(os.path.join(path, "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, state)
    unexpected = list(getattr(result, "unexpected_keys", None) or [])
    missing = [k for k in (getattr(result, "missing_keys", None) or []) if "lora_" in k]
    if unexpected or missing or not state:
        raise RuntimeError(f"GLIMMER_INIT_ADAPTER={{path}}: {{len(state)}} tensors, {{len(unexpected)}} unexpected "
                           f"(e.g. {{unexpected[:2]}}), {{len(missing)}} LoRA tensors missing (e.g. {{missing[:2]}}): the "
                           f"adapter's rank, alpha or targets differ from this run's")
    print(f"GLIMMER_INIT_ADAPTER: started the LoRA from {{path}} ({{len(state)}} tensors, all matched)", flush=True)
'''

RENDER_TYPES_HELPER = MARK + '''
def glimmer_rendered_features(ds):
    """The chat-template map's output types: prompt as text, completions as a list of texts, every other column as it
    loaded. Given to the map so datasets never writes a rendered text under the Json type the messages loaded with
    (it would store the text as its characters)."""
    import datasets

    list_feature = getattr(datasets, "List", None) or datasets.Sequence
    rendered = ("prompt", "completions")
    splits = list(ds.values())
    kept = [{name: f for name, f in split.features.items() if name not in rendered} for split in splits]
    if any(k != kept[0] for k in kept[1:]):
        raise ValueError(f"the splits {list(ds)} load with different column types, and the render map types them "
                         f"as one: {kept}")
    missing = [name for name in rendered if name not in splits[0].features]
    if missing:
        raise ValueError(f"offline GRPO rows need columns {rendered}; this dataset has no {missing}")
    return datasets.Features({**splits[0].features, "prompt": datasets.Value("string"),
                              "completions": list_feature(datasets.Value("string"))})
'''

EDITS = {
    "halo/trainers/grpo/offline/group_rows.py": [
        ('        name: [] for name in ("prompt_input_ids", "completion_input_ids", "group_id", "group_size", '
         '"advantage")',
         '        name: [] for name in ("prompt_input_ids", "completion_input_ids", "group_id", "group_size", '
         '"advantage",\n                              "tool_mask")  ' + MARK),
        ('            columns["completion_input_ids"].append(completion_ids)\n',
         '            columns["completion_input_ids"].append(completion_ids)\n'
         '            columns["tool_mask"].append(glimmer_tool_mask(prompt_ids, completion_ids, tokenizer, '
         'eos_token_ids))  ' + MARK + '\n'),
    ],
    "halo/data/collators/offline_grpo.py": [
        ('        output = {\n            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, '
         'padding_side="left"),\n',
         '        ' + MARK + '\n'
         '        tool_masks = None\n'
         '        if "tool_mask" in features[0]:\n'
         '            tool_masks = []\n'
         '            for example, attn in zip(features, completion_attention_mask, strict=True):\n'
         '                loss = torch.tensor(example["tool_mask"] or [0], dtype=torch.long)\n'
         '                if loss.shape != attn.shape:\n'
         '                    raise ValueError(f"tool_mask holds {loss.numel()} values for a completion of '
         '{attn.numel()} tokens")\n'
         '                tool_masks.append(loss * attn)\n'
         '        output = {\n            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, '
         'padding_side="left"),\n'),
        ('            **_group_tensors(features),\n        }\n        if has_ref_logps:\n',
         '            **_group_tensors(features),\n        }\n'
         '        if tool_masks is not None:  ' + MARK + '\n'
         '            output["tool_mask"] = pad(tool_masks, padding_value=0)\n'
         '        if has_ref_logps:\n'),
        ('        has_reference = _has_reference_rows(features)\n\n        rows: list[list[int]] = []\n',
         '        has_reference = _has_reference_rows(features)\n'
         '        if "tool_mask" in features[0]:  ' + MARK + '\n'
         '            raise ValueError("rows carry a tool_mask, which the context-parallel collator does not apply: '
         'train without CP")\n\n'
         '        rows: list[list[int]] = []\n'),
    ],
    "halo/trainers/grpo/offline/trainer.py": [
        ('        completion_mask = inputs["completion_attention_mask"]\n',
         '        completion_mask = inputs["completion_attention_mask"]\n'
         '        if "tool_mask" in inputs:  ' + MARK + '\n'
         '            completion_mask = completion_mask * inputs["tool_mask"]\n'),
        ('        return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)\n',
         '        if "tool_mask" in batch:  ' + MARK + '\n'
         '            return (batch["completion_attention_mask"] * batch["tool_mask"]).sum(dim=1, dtype=torch.float32)\n'
         '        return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)\n'),
        ('        self.model.add_model_tags(self._tag_names)\n',
         '        self.model.add_model_tags(self._tag_names)\n'
         '        glimmer_init_adapter(self.model)  ' + MARK + '\n'),
    ],
}
EDITS["scripts/training/grpo/offline.py"] = [
    ('        desc="Applying chat templates",\n',
     '        desc="Applying chat templates",\n'
     '        features=glimmer_rendered_features(ds),  ' + MARK + '\n'),
    ('\n\ndef main():\n',
     '\n\n' + RENDER_TYPES_HELPER + '\n\ndef main():\n'),
]
APPEND = {"halo/trainers/grpo/offline/group_rows.py": HELPER, "halo/trainers/grpo/offline/trainer.py": INIT_HELPER}


def patched(halo_dir: Path) -> dict[str, bool]:
    return {rel: MARK in (halo_dir / rel).read_text(encoding="utf-8") for rel in EDITS}


def apply(halo_dir: Path) -> list[str]:
    """Patch every file, or none: all anchors are checked before anything is written."""
    halo_dir = Path(halo_dir)
    state = patched(halo_dir)
    if all(state.values()):
        return []
    if any(state.values()):
        raise SystemExit(f"partly patched already: {state}. Restore Halo's files and patch again.")
    new = {}
    for rel, edits in EDITS.items():
        text = (halo_dir / rel).read_text(encoding="utf-8")
        for old, repl in edits:
            n = text.count(old)
            if n != 1:
                raise SystemExit(f"tool_mask patch: {rel} holds this anchor {n} times (needs exactly 1), so this Halo "
                                 f"differs from the one the patch was written for. Nothing was changed.\n"
                                 f"anchor: {old!r}")
            text = text.replace(old, repl)
        if rel in APPEND:
            text = text.rstrip("\n") + "\n" + APPEND[rel]
        new[rel] = text
    for rel, text in new.items():
        (halo_dir / rel).write_text(text, encoding="utf-8")
    return sorted(new)


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    halo_dir = Path(argv[0])
    if "--check" in argv:
        state = patched(halo_dir)
        print(f"tool_mask patch: {'present' if all(state.values()) else 'absent' if not any(state.values()) else state}")
        return 0 if all(state.values()) else 1
    done = apply(halo_dir)
    print(f"tool_mask patch: {'patched ' + ', '.join(done) if done else 'already present'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
