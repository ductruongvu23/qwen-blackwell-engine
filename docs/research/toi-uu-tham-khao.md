# Tối ưu tham khảo cho engine riêng — RTX 5050 Laptop / 16 GB RAM

Ngày: 2026-12-10. Nguồn: README các repo trong `Qwen_Blackwell_Engine_Plan.md` (đọc qua GitHub API cùng ngày).
**Chỉ lấy ý tưởng, tự viết code.** Các repo đều Apache-2.0/MIT; nếu sau này port nguyên đoạn code nào thì ghi vào `NOTICE`.
Mọi số liệu của repo là **tác giả tự công bố**, chưa kiểm chứng độc lập.

## 1. Phần cứng đo thật (máy đích)

| Hạng mục | Giá trị đo | Ghi chú |
|---|---|---|
| GPU | RTX 5050 Laptop, SM 12.0, 8151 MiB, TGP max 85 W | Driver 621.47 |
| VRAM trống lúc đo | **6231 MiB** | ~1,7 GB bị desktop chiếm: dwm, Wallpaper Engine, Steam, Epic, NVIDIA Overlay, Edge, Claude |
| PCIe | **Gen5 x8** (~31,5 GB/s lý thuyết) | Cần đo H2D thực tế |
| CPU | i7-13620H, 6P+4E, 16 thread | Không có AVX-512; có AVX2, AVX-VNNI (dò CPUID) |
| RAM | **1 × 16 GB DDR5-5200, single-channel** (~41,6 GB/s lý thuyết) | **Mainboard có 2 khe, 1 khe trống** |
| SSD | Gigabyte AG450E 512 GB NVMe; C: trống 157 GB | Cần đo random read 1–2 MiB |
| OS | Windows 11 IoT Enterprise LTSC | WDDM, không có io_uring |
| Toolchain | CMake, Ninja, Python 3.14 có; **thiếu CUDA Toolkit (nvcc) và MSVC (cl)** | Cần CUDA ≥ 12.8 cho sm_120 |

### Số đo P1 (2026-12-10, sau khi tắt app desktop, cắm sạc)

Code: `benchmarks/micro/` (`pcie_bench.cu`, `host_bench.cpp`). Build: chạy `vcvars64.bat` (VS 2026), sau đó `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release`. Mỗi bài đo chạy một lần, chưa lấy median 5 lần như protocol mục 9.

| Phép đo | Kết quả |
|---|---|
| VRAM trống (NVML) | 7290 MiB (trước khi tắt app: 6231) |
| GPU | 20 SM, L2 32 MiB, bus 128-bit |
| VRAM read kernel / D2D copy | **360 GB/s** / 315 GB/s |
| H2D `cudaMallocHost` 256 MiB | **21,8 GB/s** (vượt trần Gen4 x8 → xác nhận đang chạy Gen5 x8) |
| H2D theo chunk expert 1,69 MiB | 20,8 GB/s = **85 µs/expert** |
| D2H pinned | 18,9 GB/s |
| H2D `cudaHostRegister` (malloc + register) | **10,1 GB/s**, chỉ bằng một nửa `cudaMallocHost` |
| H2D pageable | 7,6 GB/s |
| RAM read, 1 / 4 / 6 P-core | 17,9 / 30,8 / **31,9 GB/s**; thêm E-core hay SMT không tăng (max 33,6) |
| SSD random read 1,69 MiB, QD1 / QD4 / QD16 | 3,06 / 4,43 / **4,80 GB/s** (0,58 ms/req ở QD1) |
| SSD random read 64 KiB, QD1 / QD16 | 6.000 / 32.000 IOPS |
| SSD ghi tuần tự | 0,73 GB/s (không ảnh hưởng inference) |

Kết luận rút ra từ số đo:
- **Trên Windows, dùng `cudaMallocHost` cho pool expert, không dùng `cudaHostRegister`.** Cách của Extensa trên Linux chậm gấp đôi ở máy này. Có thể do buffer malloc không căn trang; cần thử lại với `VirtualAlloc` trước khi chốt.
- **RAM 1 kênh bão hòa ở khoảng 32 GB/s chỉ với 4–6 P-core.** CPU miss tier chỉ nên dùng P-core. DMA PCIe cũng đọc từ cùng DRAM đó, nên chạy song song CPU + PCIe (B5) **không cộng thêm băng thông**: tổng lưu lượng miss bị chặn quanh 32 GB/s. Chỉ nên tách tải để giảm latency, không phải để tăng throughput.
- PCIe 85 µs/expert: 100 miss/token tương đương 8,5 ms nếu toàn bộ đi qua PCIe.
- SSD đọc tốt hơn ước tính: 4,8 GB/s ở QD16. Tầng SSD dùng được với điều kiện chỉ phục vụ phần nhỏ của miss và luôn có prefetch với queue depth sâu.
- VRAM 360 GB/s: đọc 224 expert hit (khoảng 400 MB) mất khoảng 1,1 ms. GPU không phải cổ chai.

## 2a. Config đã xác minh (`RadixArk/Qwen4-35B-A3B-NVFP4` @ `b5e5f103`, Apache-2.0)

Tải về `C:\models\Qwen4-35B-A3B-NVFP4`, 43,7 GiB, 11 shard safetensors.

- 40 layer, lặp chu kỳ **3 × `linear_attention` (Gated DeltaNet) + 1 × `full_attention`** → 30 GDN + 10 full attention.
- MoE: 256 expert, top-8, `moe_intermediate_size` 512, `hidden_size` 2048, có 1 shared expert (512) kèm gate.
  - Một expert = 3 × 2048 × 512 tham số, NVFP4 (4 bit + scale FP8 theo nhóm 16) ≈ 1,77 MB → **khớp con số 1,69 MiB** dùng trong benchmark.
- Full attention: 16 head, 2 KV head, `head_dim` 256, partial RoPE 0,25 (mrope), có output gate sigmoid. Kèm sparse indexer: budget 2048 token, 4 head, dim 128, nén 4× — chính là "QSA" trong Extensa.
- GDN: 16 key head, 32 value head, dim 128, conv kernel 4, state FP32.
- Hyper-connections: `hc_count` 4, low-rank 256.
- **PLE n-gram embedding** ở layer 1, n-gram bậc 3, vocab cơ sở 10M, lưu FP8. Đây là phần kế hoạch gốc gọi là "Engram 20B". Lưu ý: `ple_layer_ids` ghi `[2]` nhưng tensor nằm ở `layers.1` (có thể khác cách đánh số 0/1), cần kiểm tra khi viết loader.
- MTP: 1 layer full attention, giữ BF16.
- Có kèm vision tower 27 layer. Engine text-only có thể bỏ qua.
- Vocab 248.320; `max_position_embeddings` 1M.
- Lượng tử hóa (modelopt 0.48): **chỉ routed expert là NVFP4** (W4A4, group 16), PLE là FP8. Mọi thứ còn lại giữ BF16: attention, GDN, shared expert, router, HC, embed, `lm_head`, MTP.
### Kết quả `tools/inspect_model` (đọc header, đã kiểm tra khớp index)

Manifest đầy đủ: `docs/benchmark/model_manifest.json`. Toàn checkpoint: 124.267 tensor, 43,64 GiB.

| Nhóm | GiB lưu | GiB nếu Q6 | Ở đâu khi decode |
|---|---|---|---|
| PLE n-gram table (FP8) | 19,07 | — | NVMe |
| Routed expert (NVFP4) | 16,88 | — | VRAM cache / RAM / NVMe |
| GDN (BF16) | 1,88 | 0,74 | VRAM |
| MTP (BF16) | 1,60 | 1,54 | chưa load (đến P6) |
| embed_tokens | 0,95 | 0,37 | RAM (chỉ gather theo hàng) |
| lm_head | 0,95 | 0,37 | VRAM |
| vision | 0,83 | — | không load |
| hyper-connections | 0,64 | 0,25 | VRAM |
| full attention | 0,53 | 0,21 | VRAM |
| shared expert + router + PLE phụ | 0,31 | 0,15 | VRAM |

- **Expert = 1.769.496 byte (1,6875 MiB), gồm 12 tensor**: với mỗi gate/up/down có weight FP4 đóng gói U8, scale FP8 theo nhóm 16, `weight_scale_2` F32 và `input_scale` F32. Mỗi token đọc 320 expert = **540 MiB**.
- **Expert không nằm liền khối trong file**: phần weight và scale của cùng một expert cách nhau 1,2–4,8 GiB, và có 2 expert bị chia qua 2 shard. → Engine cần một bước **repack offline thành file expert liền khối, căn 4 KiB** cho tầng SSD, để mỗi lần miss chỉ cần đúng 1 lần đọc (khớp kiểu đọc 1,69 MiB đã benchmark).
- **VRAM** (7290 MiB trống, giữ lại 1 GiB cho KV/state/workspace — con số giữ lại là ước tính):
  - Giữ dense ở BF16 (4,32 GiB): chỉ còn **1.094 slot (10,7%)**.
  - Lượng tử hóa dense sang Q6 (1,72 GiB): **2.670 slot (26,1%)**.
  - → Lượng tử hóa dense khi load (kỹ thuật C2) là **bắt buộc**.
- **RAM 16 GB**: expert ngoài VRAM là 7.570 × 1,6875 MiB = 12,5 GiB, cộng embed 0,95 GiB → cần khoảng 13,4 GiB. Thực tế chỉ có khoảng 10–11 GiB, nên **khoảng 2,5–3,5 GiB expert lạnh nhất (~1.500–2.100 expert) phải nằm trên NVMe**. Với 32 GB thì toàn bộ vừa trong RAM.

## 2. Số học của model (lấy từ README Extensa, cần đối chiếu config chính thức)

- 40 layer, 256 routed expert/layer = 10.240 expert, top-8, có shared expert; 30 layer Gated DeltaNet + layer attention sparse (QSA).
- Expert NVFP4 tổng 16,9 GiB → **~1,69 MiB/expert**.
- Embedding/PLE n-gram table 19,1 GiB, đọc thưa theo token, để trên NVMe.
- Mỗi token decode cần 40 × 8 = **320 expert ≈ 540 MiB** trọng số expert.

### Ngân sách ước tính cho máy này (chưa đo — dùng để chọn thứ tự việc)

| Tầng | Hiện tại (16 GB, 1 kênh) | Nếu nâng 2×16 GB dual-channel |
|---|---|---|
| VRAM cho expert | **2.670 slot** (đã tắt app desktop, dense Q6; xem mục 2a) | như bên trái |
| RAM cho expert | ~10–11 GiB → **~2,5–3,5 GiB expert lạnh nằm trên NVMe** (mục 2a) | Đủ chứa toàn bộ 16,9 GiB như máy test của Extensa |
| Băng thông miss (CPU + PCIe dùng chung DRAM) | **~32 GB/s đo được** | ~60 GB/s (ước tính) |
| Cổ chai decode | **SSD random read cho expert lạnh** | GPU + PCIe, giống cấu hình Extensa |

Hệ quả: **nâng RAM lên 32 GB dual-channel là tối ưu có lợi nhất cho từng đồng bỏ ra** — vừa bỏ tầng SSD khỏi đường decode, vừa gấp đôi băng thông CPU. Engine vẫn phải chạy được với 16 GB, nhưng KPI nên tính riêng cho hai cấu hình.

## 3. Kỹ thuật tham khảo, xếp theo mức ưu tiên cho máy này

### A. Bộ nhớ và Windows (làm trước, rẻ, lợi lớn)

| # | Kỹ thuật | Nguồn | Lý do cho máy này |
|---|---|---|---|
| A1 | **Arena VRAM liền khối** thay cho hàng trăm `cudaMalloc` | qwen4-fromzero | WDDM làm tròn trang (2,1 MiB → 4 MiB); tác giả lấy lại +554 MiB = hàng trăm slot expert |
| A2 | **Không dùng cuBLAS ở decode**; viết GEMV/WMMA riêng | qwen4-fromzero | `cublasCreate()` tốn ~150–250 MiB VRAM. Prefill có thể dùng cuBLASLt rồi giải phóng workspace |
| A3 | **Đọc VRAM trống qua NVML**, không tin `cudaMemGetInfo` | qwen4-fromzero | Trên WDDM, số này tính sai; tràn sang Shared GPU Memory sẽ sụp tốc độ |
| A4 | Headroom VRAM cố định (Extensa `--vram-headroom 64`, Strata 256 MiB) | Extensa, fromzero | Tránh tràn khi desktop đổi nhu cầu VRAM |
| A5 | **Pinned host memory theo slab** (`cudaHostRegister`), pin một phần, không pin toàn bộ RAM | Extensa, fromzero | Zero-copy DMA cho miss; fromzero đo +20% prefill. Với 16 GB phải giới hạn chặt |
| A6 | Đọc file bằng `ReadFile` + `FILE_FLAG_NO_BUFFERING`/overlapped (IOCP), **không mmap** cho expert/PLE | fromzero (Windows), Extensa (IOCP) | mmap làm phình working set và page cache; fromzero giảm Engram lookup 12 ms → 0,0016 ms/token |
| A7 | Đường dẫn Unicode trên Windows (`CreateFileW`) | fromzero | Lỗi thật đã gặp với thư mục có dấu |
| A8 | Idle sleep: `cudaDeviceReset` + nhả RAM expert khi rảnh | Extensa | Máy 16 GB còn dùng cho việc khác |

### B. Expert cache (lõi của hiệu năng)

| # | Kỹ thuật | Nguồn | Ghi chú |
|---|---|---|---|
| B1 | Bảng `expert_to_slot` nằm trên GPU, router + kế hoạch MoE chạy trên GPU, **không sync host** | Extensa | Nền tảng để dùng CUDA Graph và PDL |
| B2 | Eviction **LRFU** (kết hợp tần suất + gần đây) bằng binary min-heap O(log N) | Extensa | So với LRU/LFU làm baseline như kế hoạch mục 6 |
| B3 | **Profile tần suất expert dựng sẵn** (warm-cache file), trộn nhiều domain | Extensa `.warm-cache.bin`, fromzero SPRO | fromzero: profile chỉ tiếng Bồ → hit rate Python rớt còn 40,6%; trộn 50/50 với code → 62,6% (+44% tok/s). **Profile phải gồm code + tiếng Việt + tiếng Anh** |
| B4 | Warm-start theo prompt: ưu tiên expert prompt vừa dùng | Extensa | +11% khi cache lạnh |
| B5 | Miss chạy **song song CPU + PCIe** (chia tỉ lệ `pcie_frac`), expert hay miss thì promote lên VRAM | fromzero/Strata, Extensa | Strata nhanh gấp 2 lần fromzero chủ yếu nhờ điểm này. Với RAM 1 kênh, PCIe Gen5 x8 có khi nhanh hơn CPU: **đo rồi mới chọn tỉ lệ** |
| B6 | CPU miss tier: AVX-VNNI / AVX2, gộp quantize x + Gate/Up/SiLU + Down trong 1 barrier; chỉ chạy trên P-core (dò topology) | Extensa | 13620H: thử 6 P-core trước |
| B7 | **Tầng SSD cho expert lạnh** + prefetch bất đồng bộ | Swap-MoE | Chỉ cần ở cấu hình 16 GB. Swap-MoE đo được 7,28 tok/s với Qwen3.5-35B-A3B Q4_K_M trên máy 16 GB (chỉ CPU) — đó là mức sàn |
| B8 | **Không dùng Expert Fixation** (đóng băng routing) | Swap-MoE tự cảnh báo | Làm giảm chất lượng, trái nguyên tắc "không đổi top-k" của kế hoạch |
| B9 | *Thử nghiệm:* expert lạnh trong RAM giữ ở precision thấp hơn để vừa 16 GB | (ý tưởng riêng) | Chỉ bật nếu KLD vẫn qua cổng; tắt mặc định |

### C. Kernel decode

| # | Kỹ thuật | Nguồn |
|---|---|---|
| C1 | NVFP4 grouped GEMV trên Tensor Core sm_120 (`cvt.rn.f16x2.e2m1x2`); đây là bước Phase 3 của Extensa (53–63 tok/s không speculative) | Extensa |
| C2 | Tensor dense/`lm_head` ở định dạng 6-bit sector-aligned (Q6 block) thay vì BF16/FP8, để nhường VRAM cho expert (+246 slot) | Extensa |
| C3 | argmax / top-k / sampling ngay trên GPU, chỉ copy vài byte về host | Extensa |
| C4 | CUDA Graph nhiều layer gộp, Programmatic Dependent Launch | Extensa, fromzero (+9,2%) |
| C5 | KV/state: INT8 hoặc INT4 KV phân trang 1K token, cấp phát theo nhu cầu; trang cũ xả ra pinned RAM | Extensa, fromzero MFlashKV |

### D. Speculative decoding (sau khi C xong)

| # | Kỹ thuật | Nguồn | Ghi chú |
|---|---|---|---|
| D1 | DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) | Extensa, fromzero | Phần lớn mức 133–166 tok/s đến từ đây |
| D2 | **Ngưỡng tự tin draft cao (~0,5)** trên MoE bị offload | fromzero | Hạ xuống 0,15 làm **chậm 14–28%**: mỗi draft bị từ chối kéo 8 expert mới vào → càng nhiều miss. Với máy 16 GB còn nặng hơn |
| D3 | Suffix automaton / n-gram drafting cho sửa code nguyên văn | Extensa | Rẻ, hợp coding agent |
| D4 | Grammar JSON Schema ép token cho tool calling | Extensa | |
| D5 | Verify state DeltaNet dạng immutable + replay, chỉ commit phần được chấp nhận | Extensa ReplaySSM | Giải bài toán rollback state ở mục 7 kế hoạch |

### E. Prefill và context

- Prefill batch lớn, grouped NVFP4 MoE trên Tensor Core, sắp xếp wave để che PCIe (Extensa).
- Prefix cache radix + lưu xuống NVMe (Extensa): rất hợp coding agent vì system prompt lặp lại.

## 4. Đề xuất sửa kế hoạch gốc

1. **Bỏ bước "chọn engine nền"**: tự viết theo kế hoạch P2 trở đi, các repo chỉ dùng làm tài liệu và đối chứng (Extensa là đối chứng chính, llama.cpp là baseline).
2. **Q4 mặc định = NVFP4** (checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4`, safetensors) thay vì IQ4_XS GGUF — đúng phần cứng sm_120 và có kernel tham khảo. Q2 vẫn giữ làm phương án dự phòng.
3. **KPI tách hai cấu hình**: 16 GB single-channel và 32 GB dual-channel.
4. **P1 đã đo** phần microbenchmark (xem mục 1). Còn thiếu: baseline llama.cpp, median 5 lần, nhiệt độ và điện năng.
5. **Thứ tự triển khai**: A → B1–B6 → C1–C3 → B7 → C4–C5 → D → E.
6. Kế hoạch gốc ước dung lượng 35B core + 20B Engram; Extensa cho thấy phần "Engram" thực chất là bảng PLE n-gram 19,1 GiB, đọc thưa. Cần đối chiếu với config trên HF ở P0.

## 4b. Tiến độ P2

- `src/core/safetensors.*`: loader header và đọc tensor (đường dẫn UTF-8), có kiểm tra offset, dtype và shape.
- `src/memory/device_arena.h`: arena VRAM gồm một lần `cudaMalloc` duy nhất (kỹ thuật A1).
- `src/cuda/q6.*`: lượng tử hóa BF16 sang Q6 trên GPU (block 32, scale FP16, 6,5 bpw) và kernel đo sai số; hàm `q6_get` dùng chung cho các kernel GEMV sau này.
- `tests/integration/q6_check.cu`, chạy trên checkpoint thật:
  - 425 ma trận dense: 4,26 GiB BF16 → **1,73 GiB Q6**, mất 9,5 s.
  - Sai số tương đối (rel RMSE) tổng thể **2,7%**. Tệ nhất là `k_proj`/`v_proj` của full attention, khoảng 3,7%. Nếu KLD ở mức model không qua cổng, đây là ứng viên giữ ở Q8.
  - Đọc từ đĩa chỉ đạt 0,48 GB/s (ifstream + memcpy pageable + đồng bộ theo từng tensor). Chỉ ảnh hưởng thời gian khởi động; tối ưu sau theo A6.

- Spec forward pass: `docs/architecture/qwen4_forward.md`.
- Reference: `tools/reference/layer_ref.py` chạy `DecoderLayer` của transformers ở FP32 cho đúng 1 layer, rồi dump vector ra `C:\models\qbe_ref\layer0`. Đã tự kiểm tra: MoE tính tay khớp với MoE của layer (sai số 1,2e-7).
- `tests/integration/gemv_check.cu`:
  - **Q6 GEMV** khớp phép dequant trên CPU (9e-8). Sai số do lượng tử hóa trên output `in_proj_qkv` là 1,2%. Tốc độ **104 µs = 131 GB/s** (36% đỉnh VRAM). Bản đầu tiên chỉ 43 GB/s vì đọc `x` không liền mạch.
  - **NVFP4 GEMV** khớp reference ~2–4e-7 trên cả 8 expert → **xác nhận thứ tự nibble** (phần tử chẵn ở nibble thấp) và công thức scale.
  - Một expert (3 lần launch) mất **65 µs**. Gọi lần lượt 320 expert sẽ tốn 21 ms/token → bắt buộc phải có **kernel gộp cả 8 expert của một layer trong một launch** (B1/C1).

- **Layer GDN hoàn chỉnh trên GPU** (`src/model/gdn_layer.*`, `src/cuda/ops.*`, test `tests/integration/layer_check.cu`). Decode từng token, so với reference 8 token (kiểm cả conv state lẫn recurrence):
  - Chế độ BF16 (đường chuẩn): sai số `h_out` ≤ 4,7e-7, router chọn đúng 64/64 expert → **khớp reference**.
  - Chế độ Q6: sai số `h_out` 1,5–4,6% mỗi layer, lệch 1/64 expert. Riêng `x_attn` đã lệch 1,1%, chỉ do Q6 của ma trận hyper-connection. **Cần đo KLD toàn model** trước khi chốt Q6 cho mọi ma trận; phương án dự phòng là giữ ma trận HC ở BF16 (+~380 MiB cho 40 layer).
  - Tốc độ: **~1,1 ms/layer** ở cả hai chế độ → 30 layer GDN ≈ 33 ms/token, chưa tính attention/lm_head. Chưa profile; ứng viên: ~20 lần launch kernel/layer, router top-k chạy tuần tự, kernel GDN chỉ dùng 32 block.

- **Layer attention dense** (cùng `DecoderLayer` trong `src/model/decoder_layer.*`): norm q/k, RoPE 64 chiều, KV cache FP32, softmax, gate sigmoid. Reference cho layer 3 có mask và vị trí như model thật.
  - BF16: sai số `h_out` ≤ 5,1e-7 trên 8 token, router đúng 64/64. Như vậy attention dense **khớp** đường indexer của reference ở context ngắn.
  - Q6: lệch tới 11%, router sai 4/64 (layer 0: 4,6%, 1/64). Đã thử giữ ma trận hyper-connection ở BF16: không cải thiện đáng kể, vì chính các ma trận chiếu Q6 đã lệch 2–4%. Input của test là embedding thô, nên con số này **không** đo được chất lượng thật. Cần **KLD toàn model** để quyết Q6 hay Q8 (Q8 sai số thấp hơn ~4 lần, tốn thêm ~0,5 GiB VRAM cho phần dense).
  - Chưa làm: QSA indexer (bắt buộc khi context > 2048), KV cache BF16/INT8.

## 5. Việc cần người dùng làm hoặc quyết định

- ~~Cài CUDA Toolkit và MSVC~~ — đã có: CUDA 13.5, MSVC 19.52 (VS 2026 Community), CMake 4.4.4, Ninja.
- Tải trọng số NVFP4 (~36 GB) — C: còn 157 GB.
- Cân nhắc **thêm 1 thanh 16 GB DDR5-5200** vào khe trống.
- Khi đo benchmark: tắt Wallpaper Engine, Steam, Epic, NVIDIA Overlay, hoặc đặt chúng sang GPU tiết kiệm điện (Windows Graphics settings), để lấy lại ~1,2 GB VRAM.

## 6. Tham khảo từ Basalt (jesdga95/basalt, MIT, đọc ngày 2026-12-11)

Chỉ đọc tài liệu và header trên GitHub, không tải hay chạy gì. Các con số dưới đây là **do Basalt tự công bố**, mình chưa kiểm chứng.
Basalt yêu cầu khoảng 14 GB VRAM và 23 GB RAM cho cấu hình trong hướng dẫn; máy này chỉ có 8 GB VRAM và 16 GB RAM, nên không chạy nguyên cấu hình đó được.

| Chủ đề | Basalt làm gì | Áp dụng cho engine này |
|---|---|---|
| Dense (attention, GDN, shared expert) | int8 theo hàng, 1 scale FP32/hàng; đắt hơn Q8_0 chỉ +0,0035 KLD | Thay Q6 (lệch 2–4%/ma trận) bằng int8-row: ~2,1 GiB thay vì 1,7 GiB, chất lượng đã được đo |
| Hyper-connection | FP8 E4M3 theo hàng, 1 scale BF16/hàng (~+0,002 KLD) | Dùng cho HC down/up |
| Router, GDN a/b, indexer, PLE key/value | giữ BF16 | Giống engine (router đã BF16) |
| Bảng n-gram PLE (19 GiB FP8) | IQ4_NL (~10 GiB), đọc từ SSD theo dòng (`--ple-io direct`) | Repack offline sang 4-bit, đọc trực tiếp từ NVMe |
| Expert NVFP4 khi decode | W4A16 trên GPU; W4A4 làm KLD tăng 0,072 → 0,107 | Xác nhận lựa chọn W4A16 hiện tại |
| Expert khi thiếu VRAM | 3 tầng: VRAM → RAM (page-locked) → file; miss của mỗi layer chia **nửa cho CPU tính** (AVX2, activation q8_1), nửa copy qua PCIe | Thử khi làm expert cache; lưu ý P1 đo CPU và PCIe dùng chung ~32 GB/s DRAM (1 kênh) |
| Chọn expert giữ trong VRAM | profile học trước (`data/profiles/qwen4exp-40x256.prof`, học trên 5060 Ti) + đổi chỗ thích ứng theo số lần được route, hệ số suy giảm 0,85 | Dùng ý tưởng; file profile là MIT, có thể dùng làm điểm khởi đầu (ghi nguồn) |
| KV cache | int8 gần như miễn phí (+0,0016 KLD); nvfp4 +0,006 | Chuyển KV FP32 hiện tại → int8 |
| Drafter | MTP hoặc DFlash 2; greedy cho kết quả bitwise như không draft | Để sau P5; checkpoint của ta có sẵn MTP |
| VRAM reserve | sàn 256 MiB trên Windows để driver WDDM không paging | Thêm vào kế hoạch bộ nhớ |

Chất lượng gói NVFP4 của họ so với BF16: KLD trung bình 0,072, top-1 93,7% (bộ test riêng của họ). Đây là mốc để so khi engine đo KLD.

## 7. Engine chạy đầu-cuối (2026-12-11)

Chạy: `.\chat.ps1` (chat), `.\chat.ps1 --prompt "..."` (một câu). Engine: `bin\qbe_run.exe` (`tools/run/qbe_run.cu`),
front end `tools/run/chat.py` (tokenizer + chat template).

**Độ đúng (đã đo):**
- `model_check` / `qbe_run --check`: dense BF16 khớp reference FP32 của transformers trên cả 40 layer, mean KLD 1e-11, top-1 22/22;
  cả đường chạy thật (CUDA graph, cache expert, prefill theo lô) cũng khớp như vậy.
- Dense I8 theo hàng (mặc định): mean KLD 0,028 so với reference (Q6: 0,039). 22 token nên số còn nhiễu; giữ từng nhóm ma
  trận ở BF16 (`QBE_KEEP_BF16`) không chỉ ra nhóm nào gây lỗi chính.

**Thiết kế:**
- Dense I8 (2,39 GiB kèm lm_head) nằm hết trong VRAM; mỗi nửa layer là một CUDA graph (WDDM tốn ~10 µs mỗi launch).
- Expert 3 tầng: VRAM (~2.500 slot = 25%), RAM pinned (mặc định min(4 GiB, RAM trống − 4 GiB) ≈ 2.400 expert), SSD.
  Thay thế theo LFU giảm 0,85/token. Prefetch: router của 2 layer sau chạy trên input MLP của layer hiện tại (đúng ~55%),
  luồng nền đọc vào tầng RAM.
- Profile tần suất expert lưu ở `C:\models\Qwen4-35B-A3B-NVFP4.qbe_profile`, nạp sẵn VRAM + RAM khi khởi động (~2 s).
- Prefill theo lô: mỗi layer nạp expert một lần cho hợp các expert của cả lô (≤256 token).

**Tốc độ (đã đo, màn hình + trình duyệt chiếm sẵn ~2,2 GB VRAM):**

| Trường hợp | Decode | Ghi chú |
|---|---|---|
| Chat thật, temp 0,7, 300 token | 15–25 tok/s | code chậm nhất (cache VRAM trúng 82%), văn tiếng Việt nhanh nhất |
| Greedy 1.000 token | 33,7 tok/s | cache trúng 95,5% |
| Prefill 691 token | 34,6 tok/s | trước khi theo lô: ~11 tok/s |

Mỗi token decode: ~20 ms GPU (GEMV I8 ~250 GB/s, gần đỉnh băng thông) + phần còn lại là chờ SSD cho expert trượt cả hai
tầng. SSD (AG450E): 0,8 ms/expert khi đọc 1 luồng, 4,7 GB/s khi 8 luồng (`ssd_bench`). Prefetch nhiều hơn làm chậm đi:
đọc đoán sai chiếm băng thông của đọc thật.

**Việc tiếp theo có lợi nhất:**
1. GEMM I8 theo lô cho prefill (hiện mỗi token prefill vẫn đọc lại toàn bộ dense).
2. CPU tính một phần expert đang ở RAM (như Basalt) thay vì chép qua PCIe.
3. Lượng tử dense theo nhóm (int8 block 64–128) để giảm KLD; đo trên nhiều token hơn 22.
4. QSA indexer để vượt 2.048 token ngữ cảnh (hiện engine giới hạn ở 2.048).

## 8. Tối ưu tốc độ đợt 2 (2026-12-11)

Đo bằng nsys rồi sửa theo thứ tự cái tốn nhất. Đã kiểm tra lại: BF16 vẫn khớp tham chiếu (KLD 9,9e-12, top-1 22/22, có và
không CUDA graph, prefill theo lô 3,9e-12), `gemv_check` PASS.

| Thay đổi | Kết quả đo |
|---|---|
| Kernel MoE mới: giải mã FP4 bằng lệnh phần cứng `cvt.rn.f16x2.e2m1x2` (build `sm_120f`), mỗi warp giữ phần x của mình trong thanh ghi và dùng lại cho 4 hàng | gate_up 101 → 45 µs/layer, down 53 → 20 µs/layer; MoE 6,1 → 2,8 ms/token |
| Đọc mỗi expert từ SSD thành 16 yêu cầu song song (~105 KiB) thay vì 1 | thời gian chờ SSD giảm ~24% (so 1/8/16/32 phần; 16 tốt nhất). Env `QBE_READ_PARTS` |
| Giữ file checkpoint mở giữa các lần đọc embedding/PLE (trước mở lại 17 lần mỗi token) | embed + PLE 2,7–4,2 → ~1,3 ms/token |
| `--skip-w 0.1` (mặc định): expert phải đọc từ SSD mà trọng số router < 0,1 thì bỏ cho token đó | chat nhanh hơn ~35%; KLD so với tham chiếu 0,028 → 0,038–0,040, top-1 không giảm (22 token). `--skip-w 0` = chính xác |

**Tốc độ sau đợt 2 (trình duyệt đã đóng, VRAM trống ~7,4 GB):**

| Trường hợp | Trước | Sau |
|---|---|---|
| Chat, prompt viết code, 300 token | ~15 tok/s | 21,4 tok/s |
| Chat, truyện tiếng Việt, 300 token | ~25 tok/s | 37,3 tok/s |
| Greedy 600 token (`--bench`, `--skip-w 0`) | 33,7 tok/s (1.000 token) | 36,7 tok/s |

**Đã thử và bỏ:**
- Chép trước expert đoán được từ RAM lên VRAM trên stream riêng: tổng miss VRAM giảm nhưng đẩy expert tốt ra khỏi VRAM,
  số lần đọc SSD tăng (7,7k → 8,6k / 300 token), không nhanh hơn.
- Tầng RAM 6 GiB thay vì 4 GiB: không nhanh hơn rõ (cache file của Windows đã giữ phần này).

**Lưu ý:** với `--skip-w` > 0, việc bỏ expert phụ thuộc expert nào kịp nằm trong RAM, nên cùng seed vẫn có thể ra văn bản
khác nhau giữa các lần chạy. Cần lặp lại y hệt thì dùng `--skip-w 0`.

**Mỗi token còn lại (chat, mặc định):** ~14 ms kernel GPU (GEMV I8 ~8 ms ở gần đỉnh băng thông, phần còn lại nhiều kernel
nhỏ), ~2 ms layer cuối + lm_head, ~4 ms chép expert qua PCIe, ~10–12 ms chờ SSD. Bước tiếp theo đáng làm: gộp các kernel
nhỏ (router + 2 router dự đoán, norm, hyper-connection) và GEMM I8 theo lô cho prefill.

### 8b. Thêm RAM, tắt prefetch (2026-12-11, RAM trống ~10,3 GB)

Đo ở `--skip-w 0` (văn bản giống hệt giữa các lần), 2 × 300 token, mỗi cấu hình 2 lần:

| Prefetch (`QBE_AHEAD`) | Tầng RAM | Thời gian sinh 600 token | Đọc SSD |
|---|---|---|---|
| 2 (mặc định cũ) | 4 GiB | 32,1–32,6 s | 14,6k |
| 2 | 6 GiB | 32,1–33,4 s | 11,4k |
| 1 | 6 GiB | 32,2–32,5 s | 11,8k |
| 0 | 4 GiB | 30,2–33,1 s | 26,4k |
| **0 (mặc định mới)** | **6 GiB** | **29,0–29,5 s** | 16,7k |

- Chỉ thêm RAM thì không nhanh hơn: RAM trống vốn đã được Windows dùng làm cache file, khóa thêm cho engine thì cache đó
  nhỏ lại, các lần đọc còn lại chậm hơn.
- Từ khi đọc SSD chia 16 phần song song, đọc khi cần nhanh hơn prefetch đoán đúng ~57% (prefetch chiếm hàng đợi SSD).
  Bỏ prefetch thì RAM thêm mới có ích.
- Mặc định mới: tầng RAM min(6 GiB, RAM trống − 4 GiB); Windows chỉ cho khóa khoảng 6,5–7 GiB trên máy 16 GiB (7,5 GiB
  lỗi), nên engine tự giảm kích thước khi khóa không được. `QBE_AHEAD=2` bật lại prefetch.
- Chat sau thay đổi (2 lần mỗi prompt): code 25,1–29,3 tok/s (trước 21,4), truyện tiếng Việt 40,8–41,1 tok/s (trước
  37,3). Không còn prefetch nên nhiều expert phải đọc SSD hơn, `--skip-w` bỏ nhiều hơn: KLD 22 token 0,040 (trước 0,038).

## 9. Giải mã suy đoán bằng lớp MTP của checkpoint (2026-12-11)

- Checkpoint có 1 lớp MTP (`mtp.*`, BF16, nằm trong danh sách không lượng tử). transformers bỏ qua các tensor này
  (`_keys_to_ignore_on_load_unexpected`), nên không có bản tham chiếu. `tools/reference/mtp_probe.py` thử các cách nối
  mà hình dạng tensor cho phép, chấm theo số lần đoán trùng dự đoán của model chính trên 20 vị trí:
  - norm embedding + `fc_embedding`, norm 4 stream (theo nhóm 2048) + `fc_hidden` từng stream, cộng lại → layer
    attention có hyper-connection → `mtp.hyper_connection_mixer` → `lm_head` chung: **13/20**.
  - Các cách nối khác: 2–3/20. Bỏ expert (chỉ shared expert): 6/20, nên phải giữ expert.
- Engine: 256 expert MTP lượng tử một lần sang NVFP4 (`<model_dir>.qbe_mtp`, ~450 MB) và coi như "layer 40" của cache
  expert. Khớp bản Python: KLD 0,0025, top-1 20/21; trùng model chính 14/21.
- Lượt kiểm tra 2 token: `layer_pre_n` / `layer_moe_n` / `linear_n` (GEMV N cột, đọc trọng số một lần, cùng thứ tự
  cộng nên kết quả trùng từng bit), lưu trạng thái DeltaNet/PLE sau token đầu để lùi lại khi đoán sai. KV của lớp MTP
  chỉ phụ thuộc đầu vào nên khi chỉ cần giữ KV thì chạy nửa đầu layer, không đồng bộ, không expert.
- Kiểm tra: greedy có và không MTP ra **giống hệt từng token** (300/300), có và không CUDA graph cũng giống hệt;
  BF16 `--check` không đổi (KLD 9,9e-12).

| Đo xen kẽ ABBA | Tắt MTP | Bật MTP | Đoán đúng |
|---|---|---|---|
| Greedy 400 token (`--bench`) | 28,3 / 31,0 / 32,5 / 34,3 tok/s | 33,3 / 36,0 / 36,2 / 36,5 tok/s | cao |
| Chat code, temp 0,7, 300 token | 27,4 / 29,6 / 30,6 / 31,5 | 28,7 / 29,5 / 30,2 / 31,2 | ~85% |
| Chat truyện tiếng Việt, temp 0,7 | 41,1 / 42,2 / 42,4 / 42,5 | 33,8 / 38,3 / 38,5 / 39,4 | ~35% |

**Vì sao lợi ít:** một lượt 2 token vẫn phải nạp expert, MoE và attention của cả hai token; chỉ phần dense (~8 ms) và
`lm_head` được dùng chung, nên một lượt tốn ~1,5 bước thường. Trên máy này đọc expert chiếm phần lớn thời gian mỗi
token, nên hòa vốn ở ~55–60% đoán đúng. Có thêm chế độ tự thích ứng (đoán đúng gần đây < 55% thì chạy bước thường 64
token rồi thử lại) nhưng văn xuôi vẫn chậm hơn ~11% (ít slot VRAM hơn ~95 expert, giữ KV MTP, các lượt thử).
**Quyết định:** giữ tính năng, **mặc định tắt** (`--mtp 1` để bật), nên dùng khi greedy hoặc đầu ra rất dễ đoán.

Ghi chú khác: `--skip-w` cần cache ấm. Không có profile (lần chạy đầu / `--profile none`) thì KLD 22 token là 0,17
thay vì ~0,04.

## 10. Đo trước khi tối ưu tiếp: trùng expert, mô phỏng cache, expert bit thấp (2026-12-11)

Công cụ: `QBE_TRACE=file` (ghi routing), `tools/analysis/expert_trace.py` (trùng lặp + mô phỏng LFU/LRU/Belady),
`QBE_FAKEQ` / `QBE_FAKEQ_HOT` (giả lập expert bit thấp, chỉ đo chất lượng), `QBE_CHECK_WRITE=1` với `--check`
(lấy chính engine làm tham chiếu; `C:\models\qbe_eval`: 406 token tiếng Việt + Python + tiếng Anh).

- Hai token liền nhau dùng chung expert/layer: truyện 4,7/8, danh sách 4,0/8, code 2,9/8. Engine đã nạp hợp expert
  một lần, nên lượt kiểm tra MTP với code vẫn nạp ~13 expert/layer: gom thêm không cứu được.
- Mô phỏng cache (1.732 token, cache rỗng): miss VRAM LFU 8,7%, LRU 8,8%, Belady 4,3%; gấp đôi dung lượng 2,7%.
  Thuật toán thay expert gần hết dư địa; chỉ dung lượng hiệu dụng mới tạo khác biệt lớn.
- Chất lượng (so với NVFP4 `--skip-w 0`, perplexity 4,034):

| Cấu hình | KLD | Top-1 | Perplexity |
|---|---|---|---|
| `--skip-w 0.1` mặc định (profile ấm) | 0,033 | 375/406 | 4,096 |
| Q3 {0,1.5,3,6} toàn bộ expert | 0,123 | 349/406 | 3,958 |
| Q3, giữ 25% expert hay dùng ở NVFP4 | 0,045 | 372/406 | 4,035 |
| Q3, giữ 50% | 0,031 | 380/406 | 4,013 |
| Q2 {±1,±3} toàn bộ | 0,749 | 292/406 | 6,249 |
| Q2, giữ 25% | 0,137 | 351/406 | 4,299 |
| Q2, giữ 50% | 0,072 | 366/406 | 3,980 |

Kết luận: Q2 toàn bộ không dùng được. Q3 cho nửa expert ít dùng lệch ngang `--skip-w 0.1`, nhưng chỉ làm nhỏ phần đó
~22% (3,5 so với 4,5 bit). Chưa có định dạng thật nên chưa đo tốc độ.
