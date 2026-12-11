"""Full-model reference for a short prompt, one decoder layer at a time (the model does not fit in RAM or VRAM).

Runs transformers' own Qwen4 modules in FP32 on the GPU, layer by layer over the whole prompt, and writes:
  tokens.i32, h_layer{L}.f32 ([T, S*D] after layer L), logits.f32 ([T, vocab]), manifest.json

    python model_ref.py C:/models/Qwen4-35B-A3B-NVFP4 OUT_DIR [--prompt "..."]
"""
import argparse
import json
import math
import os
import time

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from layer_ref import dequant_nvfp4

LP = "model.language_model."


class LazyNgramEmbedding(nn.Module):
    """Stands in for the 160M-row ngram nn.Embedding: reads only the looked-up rows from the FP8 shards."""

    def __init__(self, model_dir, idx, prefix, parts, scale):
        super().__init__()
        self.model_dir, self.idx, self.prefix, self.scale = model_dir, idx, prefix, scale
        with safe_open(os.path.join(model_dir, idx[f"{prefix}.shard_0.weight"]), "pt") as f:
            self.rows = f.get_slice(f"{prefix}.shard_0.weight").get_shape()[0]
        self.parts = parts
        self.weight = torch.empty(0, device="cuda")  # forward() reads .weight.device

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        out = torch.empty(len(flat), 128)
        for i, r in enumerate(flat):
            shard, row = divmod(r, self.rows)
            assert shard < self.parts
            name = f"{self.prefix}.shard_{shard}.weight"
            with safe_open(os.path.join(self.model_dir, self.idx[name]), "pt") as f:
                out[i] = f.get_slice(name)[row:row + 1].float()[0] * self.scale
        return out.view(*ids.shape, 128).to(ids.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--prompt", default="Hà Nội là thủ đô của Việt Nam. Tokyo is the capital of Japan, and the capital "
                                        "of France is")
    ap.add_argument("--start", type=int, default=0, help="resume: read h_layer{start-1}.f32 instead of recomputing")
    a = ap.parse_args()
    dev = "cuda"
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = AutoConfig.from_pretrained(a.model_dir).text_config
    cfg._attn_implementation = "eager"
    idx = json.load(open(os.path.join(a.model_dir, "model.safetensors.index.json")))["weight_map"]
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model_dir, "tokenizer-compat"))
    tokens = tok(a.prompt)["input_ids"]
    T = len(tokens)
    torch.tensor(tokens, dtype=torch.int32).numpy().tofile(os.path.join(a.out_dir, "tokens.i32"))

    def load(name):
        with safe_open(os.path.join(a.model_dir, idx[name]), "pt", device=dev) as f:
            return f.get_tensor(name)

    ids = torch.tensor([tokens], device=dev)
    emb = load(LP + "embed_tokens.weight")[ids].float()  # [1, T, D]
    pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, 1, -1)
    pe = M.Qwen4MoeTextRotaryEmbedding(cfg).to(dev)(emb, pos)
    attn_mask = create_compression_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
    conv_mask = create_recurrent_attention_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
    h = emb.repeat(1, 1, cfg.hc_count)
    if a.start:
        h = torch.from_numpy(__import__("numpy").fromfile(os.path.join(a.out_dir, f"h_layer{a.start - 1}.f32"), dtype="float32")).view(h.shape).to(dev)
    manifest = {"tokens": tokens, "prompt": a.prompt, "layers": cfg.num_hidden_layers, "vocab": cfg.vocab_size}

    for li in range(a.start, cfg.num_hidden_layers):
        t0 = time.time()
        with torch.device("meta"):
            layer = M.Qwen4MoeTextDecoderLayer(cfg, li)
        prefix = f"{LP}layers.{li}."
        if layer.ple is not None:
            pe_mod = layer.ple.ple_embedding
            ng = prefix + "ple.ple_embedding.ngram_embedding"
            pe_mod.ngram_embedding = LazyNgramEmbedding(a.model_dir, idx, ng, cfg.split_ngram_parts,
                                                        load(ng + ".weight_scale").float().item())
        layer = layer.to_empty(device=dev)
        sd = {n[len(prefix):]: load(n) for n in idx
              if n.startswith(prefix) and ".mlp.experts." not in n and ".ngram_embedding." not in n}
        sd = {k: (v if v.dtype == torch.int64 else v.float()) for k, v in sd.items()}
        E = cfg.num_experts
        gate_up, down = [], []
        for e in range(E):
            p = f"{prefix}mlp.experts.{e}."
            dq = {pr: dequant_nvfp4(load(p + pr + ".weight"), load(p + pr + ".weight_scale"),
                                    load(p + pr + ".weight_scale_2")) for pr in ("gate_proj", "up_proj", "down_proj")}
            gate_up.append(torch.cat((dq["gate_proj"], dq["up_proj"])))
            down.append(dq["down_proj"])
        sd["mlp.experts.gate_up_proj"] = torch.stack(gate_up)
        sd["mlp.experts.down_proj"] = torch.stack(down)
        del gate_up, down
        missing, unexpected = layer.load_state_dict(sd, strict=False)
        missing = [m for m in missing if "ngram_embedding" not in m]
        assert not missing and not unexpected, (missing, unexpected)
        if layer.ple is not None:  # checkpoint buffers must agree with the module's own prime / multiplier math
            pe_mod = layer.ple.ple_embedding
            assert pe_mod.ngram_heads_vocab_sizes.tolist() == pe_mod.head_vocab_sizes
            assert pe_mod.ngram_heads_offsets.tolist() == pe_mod.head_offsets
        layer.eval()
        with torch.no_grad():
            h = layer(h, position_embeddings=pe, attention_mask=attn_mask, conv_mask=conv_mask, cache=None,
                      ple_input_ids=ids)
        h.detach().float().cpu().numpy().tofile(os.path.join(a.out_dir, f"h_layer{li}.f32"))
        del layer, sd
        torch.cuda.empty_cache()
        print(f"layer {li:2d} ({cfg.layer_types[li]}{', PLE' if li + 1 in cfg.ple_layer_ids else ''}): "
              f"|h| = {h.norm().item():.1f}, {time.time() - t0:.1f} s", flush=True)

    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer = mixer.to_empty(device=dev)
    mp = LP + "hyper_connection_mixer."
    mixer.load_state_dict({n[len(mp):]: load(n).float() for n in idx if n.startswith(mp)}, strict=True)
    with torch.no_grad():
        x = mixer(h)[0]  # [T, D]
        w = load("lm_head.weight")
        logits = torch.cat([x @ w[i:i + 32768].float().T for i in range(0, w.shape[0], 32768)], dim=-1)
    logits.cpu().numpy().tofile(os.path.join(a.out_dir, "logits.f32"))
    top = logits[-1].topk(5)
    manifest["last_top5"] = [[tok.decode([i]), round(v, 3)] for v, i in zip(top.values.tolist(), top.indices.tolist())]
    json.dump(manifest, open(os.path.join(a.out_dir, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{T} tokens; next-token top-5 after the prompt: {manifest['last_top5']}".encode("ascii", "backslashreplace").decode())


if __name__ == "__main__":
    main()
