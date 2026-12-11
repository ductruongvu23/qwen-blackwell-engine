"""Reference for one decoder layer: runs transformers' own Qwen4MoeTextDecoderLayer in FP32 on the GPU with this
layer's checkpoint weights (NVFP4 experts dequantized), for the first token of a prompt, and dumps the vectors the
engine's kernels are checked against.

    python layer_ref.py C:/models/Qwen4-35B-A3B-NVFP4 OUT_DIR [--layer 0] [--tokens 9707,374,...]

The layer runs on the whole token sequence (no cache, zero initial state), so the engine's token-by-token decode
with conv / recurrent state must reproduce h_out_seq. Per-step arrays (x_attn, qkv, expertK_*) are for the first token.
Writes OUT_DIR/<name>.f32 / .i32 (raw little-endian) and OUT_DIR/manifest.json. Only layers without PLE (all but 1).
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer, Qwen4MoeTextRotaryEmbedding

# Two E2M1 codes per byte, even element in the low nibble (transformers core_model_loading, NVFP4 dequant).
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequant_nvfp4(w_u8, scale_fp8, scale2):
    lut = torch.tensor(E2M1, device=w_u8.device)
    codes = w_u8.long()
    vals = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).flatten(-2)  # [out, in]
    out, cols = vals.shape
    vals = vals.view(out, cols // 16, 16) * scale_fp8.float()[..., None]
    return (vals.view(out, cols) * scale2.float()).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--tokens", default="9707,11,1879,0,358,1079,264,1273", help="comma-separated token ids")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"

    cfg = AutoConfig.from_pretrained(a.model_dir).text_config
    cfg._attn_implementation = "eager"
    if a.layer + 1 in cfg.ple_layer_ids:
        raise SystemExit("PLE layer: not supported by this reference yet")
    idx = json.load(open(os.path.join(a.model_dir, "model.safetensors.index.json")))["weight_map"]
    prefix = f"model.language_model.layers.{a.layer}."

    def load(name):
        with safe_open(os.path.join(a.model_dir, idx[name]), "pt", device=dev) as f:
            return f.get_tensor(name)

    layer = Qwen4MoeTextDecoderLayer(cfg, a.layer).to(dev).float().eval()
    sd = {}
    for name in idx:
        if not name.startswith(prefix) or ".mlp.experts." in name:
            continue
        sd[name[len(prefix):]] = load(name).float()
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    experts = {}
    for e in range(E):
        p = f"{prefix}mlp.experts.{e}."
        experts[e] = {
            proj: dequant_nvfp4(load(p + proj + ".weight"), load(p + proj + ".weight_scale"),
                                load(p + proj + ".weight_scale_2"))
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
    sd["mlp.experts.gate_up_proj"] = torch.stack([torch.cat((experts[e]["gate_proj"], experts[e]["up_proj"])) for e in range(E)])
    sd["mlp.experts.down_proj"] = torch.stack([experts[e]["down_proj"] for e in range(E)])
    layer.load_state_dict(sd, strict=True)

    # Layer input for the first token: embedding repeated over the hyper-connection streams.
    tokens = [int(t) for t in a.tokens.split(",")]
    emb = load("model.language_model.embed_tokens.weight")[tokens].float()  # [T, D]
    h_in = emb.repeat(1, cfg.hc_count).unsqueeze(0)  # [1, T, S*D]

    captured = {}
    mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
    hooks = [
        mixer.register_forward_hook(lambda m, i, o: captured.update(x_attn=i[0], y_attn=o[0] if isinstance(o, tuple) else o)),
        layer.mlp.register_forward_hook(lambda m, i, o: captured.update(x_mlp=i[0], y_mlp=o)),
        layer.mlp.gate.register_forward_hook(lambda m, i, o: captured.update(topk_w=o[1], topk_idx=o[2])),
    ]
    if hasattr(layer, "linear_attn"):
        hooks.append(layer.linear_attn.in_proj_qkv.register_forward_hook(lambda m, i, o: captured.update(qkv=o)))
    kw = {"position_embeddings": None}
    if not hasattr(layer, "linear_attn"):  # positions 0..T-1, same on all 3 mRoPE axes for text
        pos = torch.arange(len(tokens), device=dev).view(1, 1, -1).expand(3, 1, -1)
        kw["position_embeddings"] = Qwen4MoeTextRotaryEmbedding(cfg).to(dev)(h_in, pos)
        kw["attention_mask"] = create_compression_mask(config=cfg, inputs_embeds=emb[None], attention_mask=None,
                                                       cache=None)
    with torch.no_grad():
        h_out = layer(h_in, cache=None, **kw)
    for h in hooks:
        h.remove()

    # Explicit MoE from the dequantized experts; must equal the layer's own MoE output.
    first = lambda t: t.reshape(len(tokens), -1)[0]
    x = first(captured["x_mlp"])
    out = {"h_in": first(h_in), "h_out": first(h_out), "x_attn": first(captured["x_attn"]),
           "y_attn": first(captured["y_attn"]), "x_mlp": x, "y_mlp": first(captured["y_mlp"]),
           "topk_w": first(captured["topk_w"]), "topk_idx": first(captured["topk_idx"]).int(),
           "h_in_seq": h_in, "h_out_seq": h_out, "topk_idx_seq": captured["topk_idx"].int()}
    if "qkv" in captured:
        out["qkv"] = first(captured["qkv"])
    err = 0.0
    xs, idxs, ws = (captured[k].reshape(len(tokens), -1) for k in ("x_mlp", "topk_idx", "topk_w"))
    for t in range(len(tokens)):
        moe = torch.zeros_like(xs[t])
        for k, (e, w) in enumerate(zip(idxs[t].tolist(), ws[t].tolist())):
            g = experts[e]["gate_proj"] @ xs[t]
            u = experts[e]["up_proj"] @ xs[t]
            d = experts[e]["down_proj"] @ (F.silu(g) * u)
            if t == 0:
                out[f"expert{k}_gate"], out[f"expert{k}_up"], out[f"expert{k}_down"] = g, u, d
            moe += w * d
        shared = layer.mlp.shared_expert(xs[t]) * torch.sigmoid(layer.mlp.shared_expert_gate(xs[t]))
        y = captured["y_mlp"].reshape(len(tokens), -1)[t]
        err = max(err, ((moe + shared - y).norm() / y.norm()).item())
    assert err < 1e-5, f"explicit MoE disagrees with the layer: rel {err}"

    os.makedirs(a.out_dir, exist_ok=True)
    manifest = {"layer": a.layer, "tokens": tokens, "arrays": {}}
    for name, t in out.items():
        t = t.detach().contiguous().view(-1).cpu()
        ext = "i32" if t.dtype == torch.int32 else "f32"
        t = t if ext == "i32" else t.float()
        t.numpy().tofile(os.path.join(a.out_dir, f"{name}.{ext}"))
        manifest["arrays"][name] = {"file": f"{name}.{ext}", "count": t.numel()}
    json.dump(manifest, open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=2)
    print(f"layer {a.layer} ({cfg.layer_types[a.layer]}), {len(tokens)} tokens: first-token top-8 experts "
          f"{out['topk_idx'].tolist()}, explicit-MoE rel err {err:.2e}, "
          f"|h_out|/|h_in| = {(h_out.norm() / h_in.norm()).item():.3f}; wrote {len(out)} arrays to {a.out_dir}")


if __name__ == "__main__":
    main()
