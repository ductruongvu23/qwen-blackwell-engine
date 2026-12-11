# Qwen4-35B-A3B — spec forward pass (decode, batch 1, text-only)

Nguồn: `transformers` 5.27.0, `models/qwen4_moe/modeling_qwen4_moe.py` (đọc ngày 2026-12-10), cùng với `config.json` của checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103`. Số dòng trích dẫn là số dòng trong file đó. Khi mã nguồn và tài liệu này lệch nhau, **mã nguồn là chuẩn**.

Ký hiệu: D = 2048 (hidden), S = 4 (`hc_count`, số residual stream), eps = 1e-6.

## 0. Hai loại RMSNorm (dễ nhầm)

- `RMSNorm` (dòng 76): `y = x * rsqrt(mean(x²) + eps) * (1 + w)`, tính trong FP32. **Trọng số dùng dạng 1+w.** Dùng cho: `q_norm`, `k_norm`, `hc_norm`, `norm_key/query/conv` của PLE, `q/k_layernorm` của indexer. Biến thể `group_size = D` chuẩn hóa riêng từng stream 2048 phần tử.
- `RMSNormGated` (dòng 104): `y = (x * rsqrt(mean(x²) + eps)) * w * act(gate)`, **trọng số dùng w trực tiếp**. Dùng cho output của GDN, với `act = sigmoid` vì `output_gate_type = "sigmoid"`.

## 1. Khung tổng thể (dòng 1603–1683, 1540–1575)

```
e = embed_tokens[token]                        # BF16 [D]
H = [e, e, e, e]                               # residual 4 stream, [S, D]
for l in 0..39:
    if l == 1: H += PLE(H, token history)      # ple_layer_ids=[2] tính theo layer_idx+1 → layer 1
    x, Hin, inj = HC_attn[l](H)                # trộn 4 stream thành 1 vector [D] + 4 trọng số inject
    y = GDN[l](x) nếu l % 4 != 3, ngược lại Attention[l](x)
    H = Hin + inj[s] * y   (với mỗi stream s)
    x, Hin, inj = HC_mlp[l](H)
    y = MoE[l](x)
    H = Hin + inj[s] * y
x = HC_final(H)                                # hyper_connection_mixer, không có inject
logits = lm_head @ x                           # không có final norm riêng; không tie embedding
```

## 2. Hyper-connection `GatedResidual` (dòng 1494–1522)

```
Hn  = RMSNorm_grouped(H) (1+w)                 # [S*D] = 8192
m   = sigmoid(W_up @ silu((W_down @ Hn) / S))  # W_down: [256, 8192], W_up: [8192, 256]
x   = mean_s( m[s] ⊙ Hn[s] )                   # [D]
inj = 2 * sigmoid((W_inject @ Hn) / S)          # [S]; W_inject: [4, 8192]
trả về (x, H chưa chuẩn hóa, inj)
```

## 3. Gated DeltaNet — 30 layer `linear_attention` (dòng 461–648, decode ở 385–449)

- Kích thước: `key_dim` = 16 × 128 = 2048, `value_dim` = 32 × 128 = 4096, `conv_dim` = 8192.
- Trình tự cho một token:
  1. `qkv = W_qkv @ x` → [8192].
  2. Depthwise causal conv: kernel 4, cần **state gồm 3 input trước đó**, sau đó áp `silu`.
  3. Tách thành q [2048] | k [2048] | v [4096]. Chia head: q, k có 16 head × 128; v có 32 head × 128. **Value head i dùng q/k head i // 2** (`repeat_interleave`).
  4. q, k: chuẩn hóa L2 (eps 1e-6), sau đó `q *= 1/sqrt(128)`.
  5. `beta = sigmoid(W_b @ x)` [32]; `g = -exp(A_log) * softplus(W_a @ x + dt_bias)` [32], tính FP32.
  6. State FP32 `St[32][128k][128v]`, với mỗi head:
     ```
     St *= exp(g)
     kv  = Stᵀ k          # [128v]
     δ   = (v - kv) * beta
     St += k ⊗ δ
     o   = Stᵀ q          # [128v]
     ```
  7. `z = W_z @ x` [32 × 128]; `o = RMSNormGated(o theo từng head 128, w) * sigmoid(z)`.
  8. `out = W_out @ o` → [D].
- State mỗi layer: 32 × 128 × 128 × 4 B = 2 MiB (tổng 30 layer: 60 MiB), cộng conv state 3 × 8192.

## 4. Attention — 10 layer `full_attention` (dòng 1402–1491)

- `q_proj` → [16 head × 512]. Mỗi head tách đôi: **q = 256 phần tử đầu, gate = 256 phần tử sau** (`view(..., -1, 512).chunk(2)`). Gate được flatten thành [4096].
- `q = q_norm(q)` (1+w, theo từng head 256); `k = k_norm(k_proj @ x)` [2 head × 256]; `v = v_proj @ x` [2 × 256].
- **RoPE từng phần**: chỉ áp lên 64 chiều đầu mỗi head (`partial_rotary_factor` 0,25), theo kiểu `rotate_half`, cos/sin = `cat(f, f)`.
  - `inv_freq = θ^(-(0, 2, …, 62)/64)`, θ = 1e7.
  - mRoPE: với text, 3 thành phần vị trí bằng nhau, nên tương đương RoPE thường.
- GQA: 16 head q dùng chung 2 head kv (8 : 1). Hệ số scale 1/16.
- `out = softmax(q·Kᵀ/16) V` chỉ trên **các token được indexer chọn**; sau đó `out *= sigmoid(gate)`; `o_proj`: [4096 → D].
- KV cache: 10 layer × 2 head × 256 × (K + V) → 20 KiB/token ở BF16. 32K context tốn 640 MiB (320 MiB nếu dùng INT8).

### 4a. QSA indexer (dòng 1105–1362)

- `index_qk_proj @ x` → q [4 head × 128], k [1 × 128].
- q: `q_layernorm` (1+w), rồi RoPE trên 64 chiều đầu.
- k: gom **4 token liên tiếp** thành một nhóm; lấy **trung bình k thô** của nhóm → `k_layernorm` → RoPE với cos/sin của **token đầu nhóm**.
- `score(nhóm) = Σ_head relu(q_h · k_nhóm) / sqrt(128)`. Chỉ các nhóm đã đủ 4 token mới được xét. Chọn top `2048/4 = 512` nhóm, rồi cộng thêm các token của nhóm chưa đủ (tail, tối đa 3 token, gồm cả token hiện tại).
- **Hệ quả cho P2:** khi context ≤ 2048 token, mọi nhóm đều được chọn, nên attention tương đương **attention đầy đủ**. P2 có thể bắt đầu bằng attention dense và vẫn khớp chính xác reference cho đến 2048 token. Indexer chỉ cần thiết để vượt qua mốc đó.

## 5. MoE (dòng 651–747)

```
p     = softmax_fp32(W_router @ x)            # [256]
top8  = topk(p, 8); w = top8 / sum(top8)      # norm_topk_prob = True
y     = Σ w_i * down_i( silu(gate_i x) * up_i x )        # intermediate 512
y    += sigmoid(W_sg @ x) * shared_down( silu(shared_gate x) * shared_up x )   # shared intermediate 512
```

- Expert NVFP4 (modelopt): `W = fp4_e2m1(nibble) * weight_scale[FP8, nhóm 16 phần tử theo hàng] * weight_scale_2[FP32]`.
- Weight được lưu dạng U8 [out, in/2], tức 2 phần tử mỗi byte. **Chưa xác minh thứ tự nibble** (quy ước modelopt thường để phần tử chẵn ở nibble thấp). Phải kiểm bằng test parity trước khi viết kernel.
- `input_scale` là scale cho activation FP4, chỉ cần khi chạy W4A4 (ở prefill). Decode có thể chạy W4A16; khi đó cần đo KLD so với reference.

## 6. PLE n-gram (chỉ ở layer 1, dòng 750–991)

- Lịch sử token: 2 token trước (`ngram_size` 3). Ban đầu là `[eos, eos]` với eos = 248044. Nếu token trước là eos thì ngữ cảnh mới bắt đầu, và các vị trí lịch sử được thay bằng eos.
- Với n = 2 và n = 3:
  - `mixed = t0*m0 XOR t1*m1 (XOR t2*m2)` — nhân int64 có tràn (wrap); `m` là `layer_multipliers` (có trong checkpoint).
  - 8 head mỗi loại n-gram (tổng 16): `id_h = (mixed mod p_h) + offset_h`. Phép `mod` cho kết quả **không âm** (`torch.remainder`). `p_h` và `offset_h` lấy từ `ngram_heads_vocab_sizes` / `ngram_heads_offsets` trong checkpoint.
- `emb = concat_h( table[id_h] )` → 16 × 128 = 2048. Bảng FP8 (19 GiB, 128 shard × 1.250.028 hàng) nhân với `weight_scale`. Mỗi token chỉ cần **16 lần đọc 128 byte** từ NVMe.
- Phần tính tiếp:
  ```
  K  = RMSNorm_grouped(key_proj @ emb)          # [S, D], key_proj: [8192, 2048]
  V  = value_proj @ emb                         # [D]
  Q  = RMSNorm_grouped(H)                       # norm_query
  gs = (K_s · Q_s) / sqrt(D);  gs = sign(gs) * sqrt(max(|gs|, 1e-6))
  G  = sigmoid(gs) * V                          # [S, D]
  out = G + silu( causal_conv_dilated( RMSNorm_grouped(G) ) )   # depthwise, kernel 4, dilation 3
  H += out
  ```
  Conv cần state gồm **9 input đã chuẩn hóa trước đó** (8192 kênh).

## 7. Việc cần cho P2 (thứ tự đề xuất)

1. Kernel GEMV Q6 (dense) + GEMV NVFP4 (expert), test riêng so với PyTorch.
2. Một layer GDN + MoE + HC chạy trên GPU, so với `Qwen4MoeTextDecoderLayer` của transformers chạy cùng trọng số.
3. Reference: không load cả model vào transformers (43 GiB > RAM). Thay vào đó, **dựng từng `DecoderLayer` của transformers riêng lẻ, nạp trọng số của đúng layer đó** (tự dequant NVFP4 sang tensor `gate_up_proj` / `down_proj`), chạy trên GPU từng layer một, và lưu hidden state ra để so sánh.
4. Attention dense (đúng chính xác đến 2048 token), sau đó mới làm indexer.
5. PLE + đọc bảng n-gram từ NVMe.
