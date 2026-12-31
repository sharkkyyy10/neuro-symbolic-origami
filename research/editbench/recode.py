"""The comparison method: CAD-Recode v1.5 (Rukhovich et al., ICCV 2025), point cloud -> CadQuery code.

Follows the authors' demo: 256 farthest points from 8,192 surface samples of the part, centred on
its box and scaled so the longest side spans [-1, 1]; greedy decoding, at most 768 new tokens. The
code it returns lives in a [-100, 100] frame; ``FRAME`` maps that back onto ours.

Runs in the CadQuery environment (Python 3.12) with torch and transformers 4.47.1.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, PreTrainedModel, Qwen2ForCausalLM, Qwen2Model
from transformers.modeling_outputs import CausalLMOutputWithPast

FRAME = 0.5 / 100.0  # CAD-Recode units -> our normalised frame (longest half side 0.5)
TO_RECODE = 2.0  # our frame -> theirs before the /100: longest side spans [-1, 1]


class FourierPointEncoder(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.register_buffer("frequencies", 2.0 ** torch.arange(8, dtype=torch.float32), persistent=False)
        self.projection = nn.Linear(51, hidden_size)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x = (points.unsqueeze(-1) * self.frequencies).view(*points.shape[:-1], -1)
        return self.projection(torch.cat((points, x.sin(), x.cos()), dim=-1))


class CADRecode(Qwen2ForCausalLM):
    def __init__(self, config) -> None:
        PreTrainedModel.__init__(self, config)
        self.model = Qwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        torch.set_default_dtype(torch.float32)
        self.point_encoder = FourierPointEncoder(config.hidden_size)
        torch.set_default_dtype(torch.bfloat16)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        point_cloud=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
    ) -> CausalLMOutputWithPast:
        if past_key_values is None or past_key_values.get_seq_length() == 0:
            inputs_embeds = self.model.embed_tokens(input_ids)
            point_embeds = self.point_encoder(point_cloud).to(inputs_embeds.dtype)
            inputs_embeds[attention_mask == -1] = point_embeds.reshape(-1, point_embeds.shape[2])
            attention_mask[attention_mask == -1] = 1
            input_ids = None
            position_ids = None
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
        )
        return CausalLMOutputWithPast(
            logits=self.lm_head(out[0]).float(), past_key_values=out.past_key_values
        )

    def prepare_inputs_for_generation(self, *args, **kwargs):
        inputs = super().prepare_inputs_for_generation(*args, **kwargs)
        inputs["point_cloud"] = kwargs["point_cloud"]
        return inputs


def farthest_points(pts: np.ndarray, k: int, g: np.random.Generator) -> np.ndarray:
    chosen = [int(g.integers(len(pts)))]
    d = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[chosen]


def load() -> tuple[CADRecode, AutoTokenizer]:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B", pad_token="<|im_end|>", padding_side="left")
    model = CADRecode.from_pretrained("filapro/cad-recode-v1.5", torch_dtype="auto").eval()
    return model, tok


def generate(model: CADRecode, tok: AutoTokenizer, surface: np.ndarray, seed: int) -> str:
    g = np.random.default_rng(seed)
    pre = surface[g.choice(len(surface), size=8192, replace=False)] * TO_RECODE
    pc = farthest_points(pre, 256, g).astype(np.float32)
    ids = [tok.pad_token_id] * len(pc) + [tok("<|im_start|>")["input_ids"][0]]
    mask = [-1] * len(pc) + [1]
    with torch.no_grad():
        out = model.generate(
            input_ids=torch.tensor(ids).unsqueeze(0),
            attention_mask=torch.tensor(mask).unsqueeze(0),
            point_cloud=torch.tensor(pc).unsqueeze(0),
            max_new_tokens=768,
            pad_token_id=tok.pad_token_id,
            do_sample=False,
        )
    text = tok.batch_decode(out)[0]
    begin = text.find("<|im_start|>") + len("<|im_start|>")
    end = text.find("<|endoftext|>")
    return text[begin : end if end >= 0 else None]


ALLOWED = re.compile(r"^(import cadquery as cq|[\sA-Za-z0-9_.,()\[\]=+\-*/'\"]*)$")


def safe(code: str) -> bool:
    """The model's code is run only if it is plain CadQuery: no other imports, dunders or builtins."""
    banned = ("__", "open", "exec", "eval", "os.", "sys.", "subprocess", "lambda", "getattr", "globals")
    return all(ALLOWED.match(line) for line in code.splitlines()) and not any(b in code for b in banned)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = Path(a.data)
    ids = a.ids or [
        i for lv in json.loads((data / "selection.json").read_text())["levels"].values() for i in lv["kept"]
    ]
    model, tok = load()
    for pid in ids:
        out = data / f"{pid}.recode.py"
        if out.exists():
            continue
        z = np.load(data / f"{pid}.npz")
        t = time.time()
        code = generate(model, tok, z["surface"], seed=int.from_bytes(pid.encode()[:4], "little"))
        out.write_text(code)
        print(
            f"{pid} {time.time() - t:.0f}s {len(code)} chars safe={safe(code)}", file=sys.stderr, flush=True
        )


if __name__ == "__main__":
    main()
