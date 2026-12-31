"""CAD-Recode v1.5 (Rukhovich et al., ICCV 2025), point cloud -> CadQuery code.

Follows the authors' demo: 256 farthest points from 8,192 surface samples of the part, centred on
its box and scaled so the longest side spans [-1, 1]; greedy decoding, at most 768 new tokens. The
code it returns lives in a [-100, 100] frame. Run through ``generate.py``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, PreTrainedModel, Qwen2ForCausalLM, Qwen2Model
from transformers.modeling_outputs import CausalLMOutputWithPast

REVISION = "765e8cc315a1a77bd8c69ccd0b403bad20ce35e8"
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
            logits=self.lm_head(out[0][:, -1:]).float(), past_key_values=out.past_key_values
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
    model = CADRecode.from_pretrained("filapro/cad-recode-v1.5", revision=REVISION, torch_dtype="auto").eval()
    return model, tok


def cloud(surface: np.ndarray, seed: int) -> np.ndarray:
    """256 farthest points of 8,192 surface samples, longest side spanning [-1, 1]."""
    g = np.random.default_rng(seed)
    pre = surface[g.choice(len(surface), size=8192, replace=False)] * TO_RECODE
    return farthest_points(pre, 256, g).astype(np.float32)


def generate(model: CADRecode, tok: AutoTokenizer, clouds: list[np.ndarray]) -> list[str]:
    ids = [tok.pad_token_id] * 256 + [tok("<|im_start|>")["input_ids"][0]]
    mask = [-1] * 256 + [1]
    n, dev = len(clouds), model.device
    with torch.no_grad():
        out = model.generate(
            input_ids=torch.tensor([ids] * n, device=dev),
            attention_mask=torch.tensor([mask] * n, device=dev),
            point_cloud=torch.tensor(np.stack(clouds), device=dev),
            max_new_tokens=768,
            pad_token_id=tok.pad_token_id,
            do_sample=False,
        )
    return tok.batch_decode(out[:, len(ids) :], skip_special_tokens=True)
