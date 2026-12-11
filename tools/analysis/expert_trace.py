"""Offline study of expert routing traces written by qbe_run with QBE_TRACE=file.

    python expert_trace.py trace1.bin [trace2.bin ...] [--slots 2517] [--ram 3600]

Per trace: how many experts consecutive tokens share per layer (what batching two tokens could save), then cache
simulations over all traces concatenated (one session): the engine's decayed LFU, LRU and Belady's optimal policy
(evicts the expert needed furthest in the future: no eviction rule can beat it), for the VRAM tier alone and for VRAM +
RAM as one pool (misses there are SSD reads). Caches start empty; the engine preloads a usage profile, so its real
hit rates are higher, but the policies are compared on equal terms. Routing is recorded before --skip-w drops.
"""
import argparse
import heapq
import math

import numpy as np

E, K, LAYERS = 256, 8, 40
DECAY = 0.99594  # engine: per layer step, 0.85 per token


def load(path):
    a = np.fromfile(path, dtype=np.int32).reshape(-1, 2 + 2 * K)
    pos, layer, ids = a[:, 0], a[:, 1], a[:, 2:2 + K]
    keep = layer < LAYERS  # main model only
    return pos[keep], layer[keep], ids[keep]


def overlap(pos, layer, ids):
    by = {}
    for p, l, r in zip(pos, layer, ids):
        by[(int(p), int(l))] = set(r.tolist())
    shared = [len(by[(p, l)] & by[(p + 1, l)]) for (p, l) in by if (p + 1, l) in by]
    return np.bincount(shared, minlength=K + 1) / len(shared), float(np.mean(shared))


def requests(traces):
    """Request groups in engine order: one group per (token, layer), keys layer * E + expert."""
    out = []
    for pos, layer, ids in traces:
        order = np.lexsort((layer, pos))
        out += [(int(layer[i]) * E + ids[i]).tolist() for i in order]
    return out


def simulate(groups, cap, policy, warm):
    resident, misses, counted = set(), 0, 0
    if policy == "belady":
        flat = [k for g in groups for k in g]
        nxt, last = [0] * len(flat), {}
        for i in range(len(flat) - 1, -1, -1):
            nxt[i] = last.get(flat[i], math.inf)
            last[flat[i]] = i
        heap, next_use, i = [], {}, 0  # max-heap on next use, lazy
    elif policy == "lfu":
        score, heap = {}, []
    else:
        stamp, heap = {}, []
    for gi, g in enumerate(groups):
        mine = set(g)
        for k in g:
            if gi >= warm:
                counted += 1
            hit = k in resident
            if not hit:
                if gi >= warm:
                    misses += 1
                if len(resident) >= cap:  # evict one not requested by this group
                    held = []
                    while True:
                        if policy == "belady":
                            nu, v = heapq.heappop(heap)
                            ok = v in resident and next_use[v] == -nu
                        elif policy == "lfu":
                            s, v = heapq.heappop(heap)
                            ok = v in resident and score[v] == s
                        else:
                            s, v = heapq.heappop(heap)
                            ok = v in resident and stamp[v] == s
                        if not ok:
                            continue
                        if v in mine:
                            held.append((nu if policy == "belady" else s, v))
                            continue
                        resident.discard(v)
                        break
                    for h in held:
                        heapq.heappush(heap, h)
                resident.add(k)
            if policy == "belady":
                next_use[k] = nxt[i]
                heapq.heappush(heap, (-nxt[i], k))
                i += 1
            elif policy == "lfu":  # log of sum DECAY^-t over uses: order equals the decayed counts' order
                t = -gi * math.log(DECAY)
                score[k] = np.logaddexp(score.get(k, -math.inf), t)
                heapq.heappush(heap, (score[k], k))
            else:
                stamp[k] = gi
                heapq.heappush(heap, (gi, k))
    return misses / max(counted, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--slots", type=int, default=2517, help="VRAM expert slots")
    ap.add_argument("--ram", type=int, default=3600, help="RAM tier entries")
    a = ap.parse_args()
    traces = [load(t) for t in a.traces]
    for path, tr in zip(a.traces, traces):
        dist, mean = overlap(*tr)
        print(f"{path}: {len(set(tr[0].tolist()))} tokens; experts shared by consecutive tokens per layer: mean "
              f"{mean:.2f}/8, distribution " + " ".join(f"{s}:{p:.0%}" for s, p in enumerate(dist) if p >= 0.005))
    groups = requests(traces)
    warm = 100 * LAYERS
    print(f"session: {len(groups) // LAYERS} tokens, misses counted after the first 100 tokens")
    for label, cap in (("VRAM", a.slots), ("VRAM+RAM", a.slots + a.ram), ("2x VRAM (experts at half size)", 2 * a.slots),
                       ("2x VRAM+RAM", 2 * (a.slots + a.ram))):
        row = {p: simulate(groups, cap, p, warm) for p in ("lfu", "lru", "belady")}
        print(f"  {label:32s} cap {cap:5d}: miss rate  LFU(engine) {row['lfu']:.1%}  LRU {row['lru']:.1%}  "
              f"Belady(optimal) {row['belady']:.1%}  -> misses/token LFU {row['lfu'] * 8 * LAYERS:.1f}, "
              f"Belady {row['belady'] * 8 * LAYERS:.1f}")


if __name__ == "__main__":
    main()
