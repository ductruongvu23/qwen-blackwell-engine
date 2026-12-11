"""Which wiring of the checkpoint's `mtp.*` weights predicts token t+2? transformers ignores these weights, so there is
no reference implementation: try the wirings the tensor shapes allow and score each by how often its argmax equals the
main model's argmax for the next position (the draft a speculative decoder would have accepted).

    python mtp_probe.py C:/models/Qwen4-35B-A3B-NVFP4 C:/models/qbe_ref/model

Needs model_ref.py's output (tokens.i32, h_layer39.f32, logits.f32). Writes mtp_logits.f32 for the best wiring.
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

LP = "model.language_model."


def main():
    model_dir, ref = sys.argv[1], sys.argv[2]
    dev = "cuda"
    cfg = AutoConfig.from_pretrained(model_dir).text_config
    cfg._attn_implementation = "eager"
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]

    def load(name):
        with safe_open(os.path.join(model_dir, idx[name]), "pt", device=dev) as f:
            return f.get_tensor(name)

    tokens = np.fromfile(os.path.join(ref, "tokens.i32"), dtype=np.int32).tolist()
    T, D, S = len(tokens), cfg.hidden_size, cfg.hc_count
    h = torch.from_numpy(np.fromfile(os.path.join(ref, f"h_layer{cfg.num_hidden_layers - 1}.f32"), dtype=np.float32))
    h = h.view(T, S * D).to(dev)
    ref_logits = np.fromfile(os.path.join(ref, "logits.f32"), dtype=np.float32).reshape(T, -1)
    main_next = ref_logits.argmax(-1)  # main model's prediction after each position

    attn_li = next(i for i, t in enumerate(cfg.layer_types)
                   if t != "linear_attention" and (i + 1) not in cfg.ple_layer_ids)
    with torch.device("meta"):
        layer = M.Qwen4MoeTextDecoderLayer(cfg, attn_li)
    layer = layer.to_empty(device=dev)
    p = "mtp.layers.0."
    sd = {n[len(p):]: load(n).float() for n in idx if n.startswith(p)}
    missing, unexpected = layer.load_state_dict(sd, strict=False)
    print("mtp layer as layer", attn_li, cfg.layer_types[attn_li], "missing", missing, "unexpected", unexpected)
    layer.eval()

    def mixer(prefix):
        with torch.device("meta"):
            m = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        m = m.to_empty(device=dev)
        m.load_state_dict({n[len(prefix):]: load(n).float() for n in idx if n.startswith(prefix)}, strict=True)
        return m

    mtp_mix, main_mix = mixer("mtp.hyper_connection_mixer."), mixer(LP + "hyper_connection_mixer.")

    def norm(w, x, group=None):
        if group:
            x = x.reshape(*x.shape[:-1], -1, group)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
        if group:
            x = x.flatten(-2)
        return x * (1 + w.float())

    emb_w = load(LP + "embed_tokens.weight")
    lm = load("lm_head.weight")
    w_ne, w_nh = load("mtp.pre_fc_norm_embedding.weight"), load("mtp.pre_fc_norm_hidden.weight")
    fc_e, fc_h = load("mtp.fc_embedding.weight").float(), load("mtp.fc_hidden.weight").float()

    n = T - 1  # position t uses h_t and token t+1; scored where t+1 has a main-model prediction
    e = emb_w[torch.tensor(tokens[1:], device=dev)].float()  # [n, D]: token t+1
    hh = h[:n]

    def run(x, pos_offset):  # x [n, S*D] -> logits [n, V] via the MTP decoder layer
        pos = (torch.arange(n, device=dev) + pos_offset).view(1, 1, -1).expand(3, 1, -1)
        xe = x[None]
        pe = M.Qwen4MoeTextRotaryEmbedding(cfg).to(dev)(xe, pos)
        mask = create_compression_mask(config=cfg, inputs_embeds=xe[..., :D], attention_mask=None, cache=None)
        with torch.no_grad():
            return layer(xe, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None)[0]

    def head(y):
        return torch.cat([y @ lm[i:i + 32768].float().T for i in range(0, lm.shape[0], 32768)], dim=-1)

    cands = {}
    with torch.no_grad():
        ne = norm(w_ne, e)
        nh = norm(w_nh, hh, D)  # grouped like the hyper-connection norms
        per_stream = (nh.view(n, S, D) @ fc_h.T + (ne @ fc_e.T)[:, None, :]).reshape(n, S * D)
        for pos_off in (0, 1):
            y = run(per_stream, pos_off)
            cands[f"per-stream fc_hidden, mtp mixer, pos+{pos_off}"] = head(mtp_mix(y))
            cands[f"per-stream fc_hidden, main mixer, pos+{pos_off}"] = head(main_mix(y))
        full_experts = layer.mlp.experts.forward
        layer.mlp.experts.forward = lambda x, *a, **k: torch.zeros_like(x)  # cost probe: shared expert only
        cands["per-stream, NO routed experts (shared only)"] = head(mtp_mix(run(per_stream, 0)))
        layer.mlp.experts.forward = full_experts
        mixed = (ne @ fc_e.T + mtp_mix(nh) @ fc_h.T).repeat(1, S)
        y = run(mixed, 0)
        cands["mtp mixer on input, repeat, main mixer out"] = head(main_mix(y))
        cands["mtp mixer on input, repeat, mtp mixer out"] = head(mtp_mix(y))

    best, best_score = None, -1
    for name, lg in cands.items():
        am = lg.argmax(-1).cpu().numpy()
        # position t predicts token t+2; the main model's own prediction for it is main_next[t+1]
        agree = int((am[: n - 1] == main_next[1:n]).sum())
        truth = int((am[: n - 2] == np.array(tokens[2:n])).sum())
        print(f"{name:52s} agrees with main model {agree}/{n - 1}, equals prompt token {truth}/{n - 2}")
        if agree > best_score:
            best, best_score = name, agree
    cands[best].float().cpu().numpy().tofile(os.path.join(ref, "mtp_logits.f32"))
    print("best:", best)


if __name__ == "__main__":
    main()
