# Qwen Blackwell Engine

A from-scratch C++20 / CUDA inference engine that runs **Qwen4-35B-A3B (NVFP4)** on a laptop with an **8 GB GPU and
16 GB of RAM**: a 43.7 GB checkpoint on a machine that cannot hold it in memory. It does this by keeping the dense
weights in VRAM and streaming the 10,240 routed experts through a three-tier cache (VRAM → pinned RAM → NVMe SSD).

No PyTorch at runtime, no third-party inference library: one CUDA executable (`qbe_run`) plus a small Python chat front
end that only does tokenization.

## Results (measured on the machine below)

| Workload | Speed |
|---|---|
| Chat, temperature 0.7, 300 tokens, coding prompt | 25–29 tok/s |
| Chat, temperature 0.7, 300 tokens, Vietnamese prose | ~41 tok/s |
| Greedy decode, 600 tokens, exact mode | 36.7 tok/s |
| Prompt processing (batched prefill, 691 tokens) | 34.6 tok/s |

Correctness: with BF16 dense weights the engine matches a Hugging Face `transformers` reference run of the same
checkpoint over all 40 layers (mean KL divergence 1e-11, top-1 22/22 tokens). The default int8 dense weights give a mean
KL divergence of 0.028 against that reference (0.040 with the default expert skipping, see below).

Speeds vary by roughly ±10–30% between runs (Windows file cache state, which experts a text routes to).

## Test machine

| Part | Spec |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8 GB GDDR7 (8151 MiB), 20 SMs, Blackwell `sm_120`, driver 621.47 |
| GPU link | PCIe Gen5 x8, measured 21.8 GB/s host-to-device from pinned memory (85 µs per 1.69 MiB expert) |
| VRAM bandwidth | 360 GB/s measured (read kernel) |
| CPU | Intel Core i7-13620H (6 P-cores + 4 E-cores, 16 threads, AVX2, no AVX-512) |
| RAM | 16 GB DDR5-5200, **single channel** (one slot empty), ~32 GB/s measured |
| SSD | Gigabyte AG450E 512 GB NVMe; random 1.69 MiB reads: 3.06 GB/s at QD1, 4.8 GB/s at QD16 |
| OS | Windows 11 IoT Enterprise LTSC 2024 (WDDM driver model) |
| Toolchain | CUDA 13.5, Visual Studio 2026 (MSVC), CMake 4.4, Ninja, Python 3.14 + `transformers` 5.27 |

## How memory is divided

The model: 40 layers (30 Gated DeltaNet + 10 full attention), 4 hyper-connection streams of width 2048, MoE with 256
experts per layer, top-8 routing plus a shared expert, a 248,320-token vocabulary. Each routed expert is 1.69 MiB in
NVFP4 (gate, up, down: 3 × 512 KiB of 4-bit weights + 3 × 64 KiB of FP8 scales). All 10,240 experts take 17.3 GB.

### VRAM (8 GB)

| Use | Size |
|---|---|
| Windows desktop and other apps | ~0.7 GB with browsers closed (~2.2 GB with them open) |
| Dense weights in int8 (per-row absmax scale), incl. the 248k × 2048 `lm_head`; routers stay BF16 | 2.39 GiB arena |
| Reserve left free for the CUDA context and buffers | 400 MiB |
| **Expert slots: everything left** | ~2,500 experts ≈ 4.2 GB ≈ **25% of all experts** |

The VRAM slots are filled at startup from a usage profile (`<model_dir>.qbe_profile`, router pick counts saved after
every chat turn), so the most used experts are resident from the first token. In chat, ~85–94% of expert lookups hit VRAM.

### RAM (16 GB)

| Use | Size |
|---|---|
| Pinned expert tier (`cudaMallocHost`, directly DMA-able) | min(6 GiB, available RAM − 4 GiB) ≈ 3,200–3,600 experts |
| Windows file cache | whatever is free; holds recently read parts of the checkpoint, so many "SSD" reads come from RAM |
| Left for Windows and other programs | at least 4 GiB |

Windows only lets a process pin part of physical RAM (7.5 GiB failed on this 16 GB machine); the engine shrinks the tier
until the allocation succeeds. VRAM + pinned RAM together hold about 55–60% of all experts.

### SSD

Experts in neither tier are read from the safetensors shards on demand. Each read is split into 16 parallel requests of
~105 KiB, which keeps the NVMe queue busy (24% less waiting than one request per expert).

## Design

- **Two CUDA graphs per layer.** The first runs attention or DeltaNet up to the router and copies the top-8 expert ids to
  the host. The host makes those experts resident, then the second graph runs the experts. On Windows (WDDM) a kernel
  launch costs ~10 µs, so graphs save ~14 ms per token.
- **Expert cache** (`src/model/expert_cache.*`): VRAM slots and pinned RAM entries, both evicted by a decayed LFU score
  (×0.85 per token). Misses read from SSD straight into a RAM entry, then DMA into a VRAM slot.
- **Expert skipping** (`--skip-w`, default 0.1): an expert that would need an SSD read and has router weight below 0.1 is
  dropped for that token. Measured: ~35% faster chat, KL divergence vs reference 0.028 → 0.040, same top-1. Because it
  depends on what is cached at that moment, the same seed can give different text. `--skip-w 0` is exact and repeatable.
  It relies on a warm cache: with no usage profile (a first run, or `--profile none`) far more experts are on the SSD
  and get dropped (KL divergence 0.17 instead of 0.04 on the 22-token check).
- **MoE kernels**: NVFP4 decoded with the Blackwell hardware convert `cvt.rn.f16x2.e2m1x2` (built for `sm_120f`); each warp
  keeps its slice of the input in registers and reuses it over 4 rows. 2.3× faster than a row-per-warp kernel.
- **Dense GEMV**: int8 weights, one warp per row, 16-byte loads; runs at ~250–300 GB/s, close to the 360 GB/s VRAM limit.
- **Batched prefill**: the prompt goes layer by layer; each layer's experts are loaded once for the union of what all
  prompt tokens route to (up to 256 tokens per batch).
- Background prefetch (running the next layers' routers early to guess experts) is implemented but **off by default**:
  once SSD reads were parallel, on-demand reads beat ~57%-accurate guesses that compete for the SSD. `QBE_AHEAD=2`
  turns it back on.

- **Speculative decoding with the checkpoint's own MTP layer** (`--mtp 1`, off by default). The checkpoint ships one
  multi-token-prediction layer (`mtp.*`, BF16) that `transformers` ignores, so there is no reference wiring;
  `tools/reference/mtp_probe.py` tried the wirings the tensor shapes allow and found one whose guesses agree with the
  main model 13/20 times (the others: 2–3/20). Its 256 experts are quantized once to NVFP4 into
  `<model_dir>.qbe_mtp` (~450 MB) and stream through the same expert cache. Each round verifies
  [sampled token, MTP guess] in one batched pass (dense weights read once for both, recurrent state rolled back on a
  miss); the output is identical to decoding without MTP (checked token for token). Rounds are only taken while recent
  guesses are mostly right (≥ 55%).

  Measured (alternating runs): greedy decoding **+14%** (31.7 → 36.1 tok/s), chat at temperature 0.7 no gain for code
  (guesses ~85% right) and **−11%** for prose (~35% right). Verifying two tokens still loads both tokens' experts,
  which is most of a token's cost on this machine, so a round costs ~1.5 plain steps. Use it for greedy or very
  predictable output.

Per decoded token in chat, roughly: 14 ms GPU kernels, 2 ms last layer + `lm_head`, 4 ms PCIe expert copies, 10–12 ms
waiting for the SSD.

## Limits

- Context is capped at 2,048 tokens (full attention equals the model's sparse-attention (QSA) indexer only up to that length; the
  indexer is not implemented yet).
- Text only; no vision.
- Windows only (Win32 file I/O, MSVC OpenMP flag). Tuned for one GPU family (`sm_120`).
- Int8 dense quality was measured on 22 tokens only.

## Build

Needs an NVIDIA Blackwell GPU (`sm_120`), CUDA Toolkit ≥ 13 (for `sm_120f`), Visual Studio with the C++ workload,
CMake ≥ 3.24 and Ninja. From a "x64 Native Tools" prompt (or after running `vcvars64.bat`):

```powershell
cmake -S . -B C:\build\qbe -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build C:\build\qbe
mkdir bin; copy C:\build\qbe\qbe_run.exe bin\
```

Use a short build path: MSVC fails with error C1041 when the build directory path is very long.

## Run

You need the Qwen4-35B-A3B NVFP4 checkpoint (modelopt format, safetensors shards; not included) in a folder with a
Hugging Face–loadable tokenizer in `<model_dir>\tokenizer-compat\`. The chat front end needs
`pip install transformers`.

```powershell
$env:QBE_MODEL = "C:\models\Qwen4-35B-A3B-NVFP4"   # default path if unset
.\chat.ps1                                  # interactive chat; the engine keeps the conversation state
.\chat.ps1 --prompt "Explain NVFP4 in one paragraph." --max-new 300
.\chat.ps1 --think                          # let the model reason first
.\chat.ps1 -- --skip-w 0 --ram-cache-mib 4096   # arguments after -- go to the engine
```

Engine options (`qbe_run <model_dir> ...`): `--dense i8|q6|bf16`, `--ctx N` (≤ 2048), `--reserve-mib N`,
`--ram-cache-mib N`, `--profile path|none`, `--skip-w W`, `--mtp 0|1`, `--stop ids`, `--bench N` (greedy benchmark),
`--check ref_dir` (compare against reference logits). Environment: `QBE_AHEAD`, `QBE_PK` (prefetch),
`QBE_READ_PARTS` (SSD request split), `QBE_PLAIN` (plain steps after MTP guesses go bad), `QBE_NO_GRAPHS`,
`QBE_OLD_MOE`, `QBE_KEEP_BF16`.

Tips: close browsers and GPU-heavy apps before running (more free VRAM = more expert slots). Free RAM helps too.

## Repository layout

| Path | Contents |
|---|---|
| `src/core` | safetensors index and reads |
| `src/cuda` | kernels: int8 / Q6 / BF16 GEMV, NVFP4, MoE, attention, Gated DeltaNet, router |
| `src/model` | decoder layer, expert cache |
| `tools/run` | `qbe_run` engine server (line protocol on stdin/stdout) and `chat.py` |
| `tools/reference` | per-layer, full-model and MTP reference scripts (PyTorch) used for the correctness checks |
| `tests/integration` | GEMV, layer and model parity checks; SSD read benchmark |
| `benchmarks/micro` | PCIe, RAM and SSD microbenchmarks |
| `docs` | architecture notes and the optimization log (Vietnamese) with every measurement |

## License

MIT, see [LICENSE](LICENSE). The model weights are not part of this repository and have their own license.
