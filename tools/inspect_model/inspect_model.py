"""Inspect a Qwen4-35B-A3B safetensors checkpoint: tensor inventory, sizes and a VRAM budget.

Reads only the safetensors headers (no weights). Stdlib only.

    python -I inspect_model.py C:/models/Qwen4-35B-A3B-NVFP4 [--vram-mib 7290] [--reserve-mib 1024] [--json out.json]
"""
import argparse
import collections
import json
import math
import os
import re
import struct
import sys

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
               "I32": 4, "I64": 8, "BOOL": 1, "U16": 2, "I16": 2}

# First match wins. Order matters: specific before generic.
CATEGORIES = [
    ("visual", r"^model\.visual\."),
    ("mtp", r"^mtp\."),
    ("ple_table", r"\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$"),
    ("routed_experts", r"\.mlp\.experts\.\d+\."),
    ("embed_tokens", r"\.embed_tokens\."),
    ("lm_head", r"^lm_head\."),
    ("full_attn", r"\.self_attn\."),
    ("gdn", r"\.linear_attn\."),
    ("shared_expert", r"\.shared_expert"),
    ("router", r"\.mlp\.gate\.weight$"),
    ("hyper_conn", r"hyper_connection"),
    ("ple_other", r"\.ple\."),
]
# Needed on the GPU for every decoded token (text-only, no MTP). Embedding rows are gathered, so they can stay in RAM.
GPU_RESIDENT = ["full_attn", "gdn", "shared_expert", "router", "hyper_conn", "ple_other", "lm_head", "other"]
EXPERT_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")
GIB = 1 << 30
MIB = 1 << 20


def categorize(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other"


def read_headers(model_dir):
    """Returns {name: (file, dtype, shape, start, end)} with absolute file offsets."""
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    if not files:
        sys.exit(f"no .safetensors files in {model_dir}")
    tensors = {}
    for f in files:
        with open(os.path.join(model_dir, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            if n > 512 * MIB:
                sys.exit(f"{f}: header length {n} looks corrupt")
            header = json.loads(fh.read(n))
        base = 8 + n
        for name, t in header.items():
            if name == "__metadata__":
                continue
            s, e = t["data_offsets"]
            numel = math.prod(t["shape"])
            if t["dtype"] in DTYPE_BYTES and numel * DTYPE_BYTES[t["dtype"]] != e - s:
                sys.exit(f"{name}: shape/dtype does not match byte range")
            if name in tensors:
                sys.exit(f"{name}: duplicated across shards")
            tensors[name] = (f, t["dtype"], t["shape"], base + s, base + e)
    return tensors


def q6_bytes(dtype, shape, nbytes):
    """Size if a large BF16 matrix were stored as a 6.25 bpw block format (Extensa-style Q6); else unchanged."""
    if dtype == "BF16" and len(shape) == 2 and math.prod(shape) >= (1 << 20):
        return math.ceil(math.prod(shape) * 6.25 / 8)
    return nbytes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--vram-mib", type=int, default=7290, help="free VRAM measured with NVML (default: P1 measurement)")
    ap.add_argument("--reserve-mib", type=int, default=1024,
                    help="VRAM kept for KV/state, workspace, drafter and headroom (estimate)")
    ap.add_argument("--json", help="write the manifest here")
    a = ap.parse_args()

    tensors = read_headers(a.model_dir)
    idx_path = os.path.join(a.model_dir, "model.safetensors.index.json")
    total = sum(e - s for (_, _, _, s, e) in tensors.values())
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))
        if idx.get("metadata", {}).get("total_size") not in (None, total):
            sys.exit(f"byte total {total} != index total_size {idx['metadata']['total_size']}")
        if set(idx["weight_map"]) != set(tensors):
            sys.exit("index weight_map and shard headers list different tensors")

    cats = collections.defaultdict(lambda: {"tensors": 0, "bytes": 0, "q6_bytes": 0, "dtypes": collections.Counter()})
    experts = collections.defaultdict(list)
    for name, (f, dt, shape, s, e) in tensors.items():
        c = cats[categorize(name)]
        c["tensors"] += 1
        c["bytes"] += e - s
        c["q6_bytes"] += q6_bytes(dt, shape, e - s)
        c["dtypes"][dt] += e - s
        m = EXPERT_RE.search(name)
        if m and name.startswith("model.language_model."):
            experts[(int(m.group(1)), int(m.group(2)))].append((f, s, e, name[m.end():], dt, shape))

    print(f"{len(tensors)} tensors, {total / GIB:.2f} GiB (matches index)\n")
    print(f"{'category':16} {'tensors':>8} {'GiB':>8} {'GiB if Q6':>10}  dtypes")
    for cat in sorted(cats, key=lambda k: -cats[k]["bytes"]):
        c = cats[cat]
        dts = ", ".join(f"{d} {b / GIB:.2f}" for d, b in c["dtypes"].most_common())
        print(f"{cat:16} {c['tensors']:8} {c['bytes'] / GIB:8.2f} {c['q6_bytes'] / GIB:10.2f}  {dts}")

    # Routed experts: count, uniform size, and how scattered each expert is in its file.
    sizes = {k: sum(e - s for _, s, e, *_ in v) for k, v in experts.items()}
    layers = sorted({l for l, _ in experts})
    per_layer = collections.Counter(l for l, _ in experts)
    uniq = set(sizes.values())
    if len(uniq) != 1:
        sys.exit(f"routed experts have different sizes: {sorted(uniq)[:5]}")
    ebytes = uniq.pop()
    cross_file = sum(len({f for f, *_ in v}) > 1 for v in experts.values())
    spans = sorted(max(e for _, _, e, *_ in v) - min(s for _, s, *_ in v) for v in experts.values())
    sample = experts[(layers[0], 0)]
    print(f"\nrouted experts: {len(experts)} = {len(layers)} layers x {sorted(set(per_layer.values()))} per layer")
    print(f"  bytes per expert: {ebytes} ({ebytes / MIB:.4f} MiB), {len(sample)} tensors each:")
    for _, s, e, sub, dt, shape in sorted(sample, key=lambda x: x[3]):
        print(f"    {sub:32} {dt:8} {str(shape):14} {e - s:>9} B")
    print(f"  file span per expert: min {spans[0] / MIB:.1f} MiB, median {spans[len(spans) // 2] / MIB:.1f} MiB, "
          f"max {spans[-1] / MIB:.1f} MiB; experts split across shards: {cross_file}")
    print("  -> not contiguous on disk: SSD streaming needs a repacked per-expert file" if spans[0] > ebytes * 2
          else "  -> roughly contiguous on disk")
    print(f"  per decoded token: 8 x {len(layers)} = {8 * len(layers)} experts = {8 * len(layers) * ebytes / MIB:.0f} MiB")

    # VRAM budget (estimate): everything the GPU reads every token, BF16 vs Q6, then what is left for expert slots.
    res_bf16 = sum(cats[c]["bytes"] for c in GPU_RESIDENT if c in cats)
    res_q6 = sum(cats[c]["q6_bytes"] for c in GPU_RESIDENT if c in cats)
    print(f"\nVRAM budget (estimate): free {a.vram_mib} MiB, reserve {a.reserve_mib} MiB for KV/state/workspace")
    for label, res in (("dense as stored (BF16)", res_bf16), ("dense as Q6 (6.25 bpw)", res_q6)):
        left = a.vram_mib * MIB - a.reserve_mib * MIB - res
        slots = max(0, left // ebytes)
        print(f"  {label:24} dense {res / GIB:5.2f} GiB -> {slots:5} expert slots "
              f"({100 * slots / len(experts):.1f}% of {len(experts)})")
    ram_side = sum(cats[c]["bytes"] for c in ("embed_tokens",) if c in cats)
    print(f"  kept in RAM: embed_tokens {ram_side / GIB:.2f} GiB; on NVMe: ple_table "
          f"{cats['ple_table']['bytes'] / GIB:.2f} GiB; not loaded: visual {cats['visual']['bytes'] / GIB:.2f} GiB, "
          f"mtp {cats['mtp']['bytes'] / GIB:.2f} GiB (until speculative decoding)")

    if a.json:
        manifest = {
            "model_dir": a.model_dir, "tensors": len(tensors), "total_bytes": total,
            "categories": {k: {"tensors": v["tensors"], "bytes": v["bytes"], "q6_bytes": v["q6_bytes"],
                               "dtypes": dict(v["dtypes"])} for k, v in cats.items()},
            "routed_experts": {"count": len(experts), "layers": len(layers), "bytes_each": ebytes,
                               "tensors_each": len(sample), "split_across_shards": cross_file,
                               "span_bytes_min_median_max": [spans[0], spans[len(spans) // 2], spans[-1]]},
            "vram_budget": {"vram_mib": a.vram_mib, "reserve_mib": a.reserve_mib, "dense_bf16_bytes": res_bf16,
                            "dense_q6_bytes": res_q6},
        }
        with open(a.json, "w") as fh:
            json.dump(manifest, fh, indent=2)
        print(f"\nmanifest written to {a.json}")


if __name__ == "__main__":
    main()
