# Strata-CustomPatches

Custom patches for [Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors, MIT), focused on running **`NemoChonk-Nano-95B-A7B-Gyro-M-Fast`** with the **`ncx-gyro`** engine on CUDA.

The repository contains:

- [`patches/strata-v0.2.40-ncx-gyro.patch`](patches/strata-v0.2.40-ncx-gyro.patch) — single patch to apply on top of Strata **v0.2.40**. It contains engine changes only (`engine/src/...`), **without** the `tools/ncx-gyro` wrapper.
- [`scripts/convert_tlwu_dflash2_q4_0.py`](scripts/convert_tlwu_dflash2_q4_0.py) — converts the `tlwu` DFlash2 (BF16 safetensors) to GGUF **Q4_0** (pure NumPy, no PyTorch).
- [`examples/run-config.json`](examples/run-config.json) and [`examples/run-config-uncensored.json`](examples/run-config-uncensored.json) — manual run configs for the Strata HTTP server.
- This README with credits, patch/build instructions, manual usage, DFlash2 conversion, and usage of the OpenUncensored `abliteration_edit.safetensors`.

License: MIT (see [`LICENSE`](LICENSE)), preserving the original Strata copyright. Third-party models and files keep their own licenses (see [Credits and licenses](#credits-and-licenses)).

---

## Strata base version

Use **Strata v0.2.40**:

| | |
|---|---|
| Tag | `v0.2.40` |
| Commit | `715c2c3b1d19d4b87b1a930e20a3286d25765d11` |
| Upstream repository | <https://github.com/Niko1221/Strata> |

The patch was verified against a clean `v0.2.40` tree (`git apply --check` and build of the `ncx-gyro` target). Other versions may require context adjustments.

## What the patch includes

31 files under `engine/` (20 modified + 11 new), all concentrated in `engine/src/nemochonk/` plus the helper `engine/src/kernels/cuda/tq_lut_i8.cuh`:

- **Gyro-M-Fast (`TQ2_T`) support and optimizations:**
  - `nc_gyro.hpp`, `nc_gyro_experts.cuh`, `ncx_gyro.hpp`, `ncx_gyro_experts.cuh`: read the Gyro-M-Fast GGUF Hadamard metadata and apply the signed Walsh–Hadamard rotation to expert activations.
  - `nc_cpu_expert_gyro.cpp`, `nc_cpu_expert_gyro_avx2.cpp`: `TQ2_T` experts on CPU (with runtime AVX2 dispatch).
  - GPU `TQ2_T` `rg8` path (dp4a / INT8 Tensor Core) and cold-expert staging prefill over PCIe, enabled by `STRATA_GYRO_NCX_TQ2_RG8`.
  - K-quant trunk/attention/dense/shared linears (`Q4_K`, `Q8_0`) use the same `nc_kquant_linear` path as the legacy engine.
  - After a fresh prompt prefill, the hot expert pool is rebalanced once to the experts routed by that prompt (pipelined H2D/repack; log line `prefill pool warm: ...`), so decode starts with prompt-hot experts instead of the cold startup/`.eprof` seed. `NCX_PREFILL_WARM=0` disables it; `NCX_PREFILL_WARM_MIN_ROWS` (default `512`) and `NCX_PREFILL_WARM_MIN_NEW` (default `256`) gate it; `NCX_NSCRATCH` overrides the decode scratch-slot reserve (default `16` for Gyro).
  - Integration in `nc_engine.cu`, `nc_kernels.cu`, `nc_kernels.cuh`, `nc_kquant_kernels.cu`, `nc_cpu_mxfp4.cpp/.hpp`, `nc_cpu_mxfp4_avx2.cpp`, `ncx/ncx_main.cu`, `ncx/ncx_pack.*`, `ncx/ncx_gyro*.hpp/.cuh`, and `engine/src/kernels/cuda/tq_lut_i8.cuh`.
  - The Gyro-M-Fast GGUF is used in its original format; no requantization is needed.
- **DFlash2 Q4_0 (`--dflash2`):**
  - `nc_dflash2.cuh`, `nc_dflash2.cu` (legacy `nc_*` engine) and `ncx/ncx_dflash2.inc` (`ncx-gyro` engine): Q4_0 drafter for `tlwu` and `TensorFold` checkpoints, with its own Q8_0 KV ring, `--dflash2`, `--dflash2-depth`, and `--draft-conf`.
  - The Q4_0 weight tiling kernel in `nc_dflash2.cu` was ported from oberdfr's PR #10662 (see credits).
- **Writer-edit / directional ablation (`--writer-edit`):**
  - `ncx/ncx_writer_edit.inc` + support in `nc_engine.cu/.hpp`, `nc_main.cpp`, `ncx_main.cu`.
  - Reads OpenUncensored's `abliteration_edit.safetensors` (`B.<block>` and `s.<block>` tensors) and applies `W' = W - s B Bᵀ W` on the residual wide-write path, in FP32, without changing weights on disk.
- **Vision (Pixtral `mmproj`) in `ncx-gyro`:**
  - `ncx/ncx_mmproj.inc` + changes in `nc_mmproj.hpp` and `ncx/ncx_serve.inc`: uses the BF16/TC `NcMmprojEncoder` with temporary borrowing from the elastic expert pool; supports `--mmproj` and `image=<path>` in the `--serve` protocol.
  - `include_image_breaks=false` fix in the `ncx-gyro` path: `ncx` replaces only the embeddings of `[IMG]` placeholders (`gh*gw` grid), keeping `[IMG_BREAK]`/`[IMG_END]` with the model embedding; the legacy `nc_*` engine keeps the old layout (with breaks).
  - Content-hash image cache for encoded images (`STRATA_NC_IMG_CACHE_MB`, default `512` MiB) + prefix-checkpoint reuse (`NcxImgSig`/`img_skip`), so multiple images and follow-up turns do not re-encode the same images. Log: `[ncx-gyro] image cache: N hit(s), M miss(es), prefix_skip=K`.
- **Adjustments and cleanup:**
  - Removal of legacy `nc_*` DMTP5 and of the lookup + DFlash2 combination in `ncx-gyro`.
  - Removal of the experimental host-mapped KV (`--kv-host-mapped`, `--kv-vram-mirror`, legacy `--kv-resident` aliases, and the `nc_kvr_stage*` kernels); the only sparse DSA K/V path is the elastic VMM `KvArena` (`--kv bf16|q8_0|q4_0`).
  - Legacy preset compatibility in `ncx-gyro`: `--overlap 0|1` (sets `shortcut_moe_overlap`), `--promote N` (CPU-miss promotion threshold), and `--cuda-graph 0|1` (captures GDP mixer+shared decode segments in POOL mode); the `tools/ncx-gyro` wrapper forwards these flags.
  - New tests in `nc_unit_test.cpp` (TQ2_T/rg8, writer-edit, etc.).
  - CMake: `STRATA_GYRO_NCX=ON` and `STRATA_GYRO_NCX_TQ2_RG8=ON` options (default when `STRATA_GYRO_NCX=ON`), target `ncx-gyro`.

**Not included in the patch:** the `tools/ncx-gyro` wrapper (`strata-ncx-gyro`), Strata presets, install scripts, models/weights, and any changes under `terminal/` or `app/`. Manual usage is explained below.

## Requirements

### To build

- Linux x86_64 (tested on CachyOS; the `ncx-gyro` path is CUDA).
- NVIDIA GPU with CUDA support (tested on **RTX 3060 12 GiB, `sm_86`**; set `CMAKE_CUDA_ARCHITECTURES` for your GPU, e.g. `75`, `80`, `86`, `89`, `120`).
- **CUDA Toolkit** with `nvcc`, `cudart`, and `cuBLAS` (versions supported by Strata's CMake: CUDA 11.8 / 12.x / 13.x; tested with CUDA 13.5 and GCC 16).
- **CMake ≥ 3.24** and **Ninja** (or Make).
- C++20 compiler (GCC or Clang) and a C compiler (the bundled `zstd` is C).
- Compatible NVIDIA driver.

No third-party libraries need to be downloaded: `zstd`, `stb_image`, etc. are already in Strata's `engine/third_party`.

### To convert DFlash2 to Q4_0

- Python 3.8+ with **NumPy** (no PyTorch): `python3 -m pip install numpy`.

### To use the Strata HTTP/OpenAI/Anthropic server

- Python 3 with Strata Terminal dependencies (`terminal/setup.py`: `numpy`, `jinja2`, `regex`, `pyyaml`, `tqdm`, `requests`, `pillow`, `psutil`; the server uses `jinja2`, `yaml`, `regex`, `psutil`, `requests`, `numpy`, `PIL`). It can be Strata's bundled Python (`.../components/control/.../python/bin/python3.x`) or your own `venv`.
- `PYTHONPATH` pointing to `terminal/` and `terminal/tools/` of the Strata checkout.

### Hardware / models (tested)

- **CPU:** Intel **Xeon E5-2696 v3 @ 2.30 GHz** (18 cores / 36 threads); the benchmarks use `--cpu-experts 35`. This setup is the focus of the tuning and benchmark numbers in section 5.3.
- **RAM:** 64 GiB DDR3-1600 (the Gyro-M-Fast GGUF is ~26 GB and the engine keeps the `TQ2_T` experts in RAM; 64 GB was the tested environment).
- **VRAM:** 12 GiB (**NVIDIA GeForce RTX 3060 12 GiB**, `sm_86`, PCIe 3.0 x16). With `--ctx 262144 --kv q8_0 --vram-reserve-gb 0.15`, the plan is stable.
- **Disk space:** Gyro-M-Fast model (~26 GB) + BF16 `mmproj` (~3.2–3.4 GB) + DFlash2 Q4_0 (~315 MB; the raw `model.safetensors` is ~1.1 GB) + tokenizer (~15 MB).

## 1. Applying the patch

```sh
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout v0.2.40

# check before applying
git apply --check /path/to/Strata-CustomPatches/patches/strata-v0.2.40-ncx-gyro.patch

# apply
git apply /path/to/Strata-CustomPatches/patches/strata-v0.2.40-ncx-gyro.patch
```

To undo before committing:

```sh
git apply -R /path/to/Strata-CustomPatches/patches/strata-v0.2.40-ncx-gyro.patch
```

(If you prefer, create a branch first: `git switch -c custom/gyro-ncx`.)

## 2. Building

From the root of the Strata checkout (with the patch already applied):

```sh
cmake -G Ninja -S engine/src/nemochonk -B build-ncx-gyro \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GYRO_NCX=ON \
  -DSTRATA_GYRO_NCX_TQ2_RG8=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build-ncx-gyro --target ncx-gyro nc_unit_test -j "$(nproc)"
```

- `STRATA_GYRO_NCX=ON` enables the **`ncx-gyro`** target (CUDA only; it is not built in the HIP path).
- `STRATA_GYRO_NCX_TQ2_RG8=ON` (already the default when `STRATA_GYRO_NCX=ON`) enables the `TQ2_T rg8` INT8 Tensor Core kernel + cold-expert staging in prefill. On RTX 3060 this is what makes prefill ~3x faster; keep it enabled.
- `CMAKE_CUDA_ARCHITECTURES=86` is for RTX 3060. Change it to your GPU's SM if needed (e.g. `89` for RTX 40, `120` for RTX 50).
- The binary is at **`build-ncx-gyro/ncx-gyro`**.
- Incremental build after changes: `cmake --build build-ncx-gyro --target ncx-gyro -j 4`.

Optional test validation:

```sh
./build-ncx-gyro/nc_unit_test
```

Expected output at the end: `ALL UNIT TESTS: PASS` (on a single-GPU machine a `[SKIP]` for the two-GPU test appears, which is normal).

If the CUDA runtime is not in the loader's default path, export this before running:

```sh
export LD_LIBRARY_PATH=/opt/cuda/lib64:/opt/cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

## 3. Required files and models

| File | Source | Notes |
|---|---|---|
| `NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf` | [agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF](https://huggingface.co/agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF) | ~26 GB; Gyro-M-Fast quantization with `TQ2_T` experts |
| `tokenizer/` (`vocab.json`, `merges.txt`, `tokenizer.json`, `token_type.json`, `chat_template.jinja`) | model pack / Tekken tokenizer used by Strata | used by the server (`"tokenizer"` in the run config) |
| `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` | NemoChonk Pixtral BF16 `mmproj` | ~3.2–3.4 GB; used with `--mmproj` |
| `NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf` | generated by this repo's script from [tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) | ~315 MB, 81 tensors, SHA-256 `fd3142221ebba41fe98f27846f9b810021865b0f4022b111922b9d9f14d8bca3` |
| `abliteration_edit.safetensors` (optional) | [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) | ~1.0 MB; used with `--writer-edit` |

Example of downloading DFlash2 and the OpenUncensored edit with the Hugging Face CLI:

```sh
mkdir -p ~/models/nemochonk-dflash2-tlwu ~/models/nemochonk-nano-95b
hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 \
  config.json model.safetensors --local-dir ~/models/nemochonk-dflash2-tlwu
hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  abliteration_edit.safetensors --local-dir ~/models/nemochonk-nano-95b
```

(If your older CLI is `huggingface-cli`, the arguments are the same.)

## 4. Converting the `tlwu` DFlash2 to Q4_0

`tlwu/NemoChonk-Nano-95B-A7B-DFlash2` is distributed in BF16 (`model.safetensors` of ~1.12 GB + `config.json`). The `ncx-gyro` engine reads the drafter as **GGUF Q4_0** in the TensorFold schema (the same reference example/schema used by NemoChonk DFlash2 GGUFs).

The [`scripts/convert_tlwu_dflash2_q4_0.py`](scripts/convert_tlwu_dflash2_q4_0.py) script performs the conversion in **pure NumPy** (no PyTorch required), following the `tlwu` model card/config example and the TensorFold GGUF schema:

```sh
# 1) download config.json and model.safetensors (commands in the previous section)

# 2) convert
python3 scripts/convert_tlwu_dflash2_q4_0.py \
  --src ~/models/nemochonk-dflash2-tlwu/model.safetensors \
  --config ~/models/nemochonk-dflash2-tlwu/config.json \
  --out ~/models/nemochonk-dflash2-tlwu/NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf
```

Expected output:

```text
Wrote /.../NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf (315.47 MB, 81 tensors) in 6.4s
```

To delete the raw `model.safetensors` after conversion, add `--delete-source`.

What the script validates and does:

- Checks `config.json`: `hidden_size=3072`, `intermediate_size=6144`, 5 layers, 16 Q / 2 KV heads, `head_dim=128`, `block_size=16`, `tap_mode=readout`, `target_layer_ids=[5,21,39,57,72]`, `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=32`, `arch=A`.
- Maps the 81 safetensors tensors to TensorFold schema GGUF names (`layers.N.*` → `blk.N.*`, `candidate_selector.*` → `selector_*`, etc.).
- Keeps norms (`attn_norm`, `ffn_norm`, `attn_q_norm`, `attn_k_norm`, `enc.output_norm`, `output_norm`) and both `*_conv_base` tensors in **F32**.
- Quantizes matrices and the two selector codebooks (`selector_predecessor.weight`, `selector_successor.weight`) to **Q4_0** (same formula as ggml/llama.cpp `quantize_row_q4_0_ref`).
- Writes a GGUF v3 header with `dflash.*` metadata: `target_layers=[4,13,23,33,40]` (1-indexed mapping to Gyro-M-Fast blocks `3,12,22,32` + final readout 40), `target_feature_tap=layer_input`, `tap_mode=readout`, `sliding_window=2048`, `mask_token_id=999`.
- Atomic write (`*.tmp` → rename); the result is 315,468,960 bytes and **SHA-256 `fd3142221ebba41fe98f27846f9b810021865b0f4022b111922b9d9f14d8bca3`** (identical to the file used in tests/presets).

To verify afterwards:

```sh
sha256sum ~/models/nemochonk-dflash2-tlwu/NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf
```

## 5. Manual usage

The patch **does not include** the `strata-ncx-gyro` wrapper. The `ncx-gyro` engine has no built-in tokenizer or chat template: for the OpenAI/Anthropic API, images, and chat templates, use Strata's own `terminal/serve/server.py` with a run config pointing to the compiled binary.

### 5.1 Starting the HTTP server manually

1. Create the state directory and a link named **`strata-nemochonk`** to the binary. The link name matters: `serve.server` checks `is_nemochonk_exe(exe)` (base name starting with `strata-nemochonk`) to enable the NemoChonk path:

```sh
cd /path/to/Strata
STATE="$HOME/.local/state/strata-custom"
mkdir -p "$STATE/engine"
ln -sfn "$PWD/build-ncx-gyro/ncx-gyro" "$STATE/engine/strata-nemochonk"
```

2. Copy one of the examples and edit paths/`api_key`:

```sh
cp /path/to/Strata-CustomPatches/examples/run-config.json "$STATE/run-config.json"
cp /path/to/Strata-CustomPatches/examples/run-config-uncensored.json "$STATE/run-config-uncensored.json"
chmod 600 "$STATE"/run-config*.json
# edit exe, cwd, tokenizer, args (model/mmproj/dflash2/writer-edit), log, and api_key
```

Important run config fields:

- `exe`: path to the `.../engine/strata-nemochonk` link.
- `arch`: `"nemochonk"`.
- `tokenizer`: directory with `vocab.json`/`merges.txt` (e.g. `.../gyro/tokenizer`).
- `model_name`: `nemochonk-nano-95b-a7b`.
- `args`: `--model`, `--ctx`, `--kv`, `--tmax`, `--cpu-experts`, `--dflash2`, `--dflash2-depth`, `--draft-conf`, `--vram-reserve-gb`, `--mmproj`, and optionally `--writer-edit`.
- `host`: `0.0.0.0` for LAN; `port`: `8080`.
- `api_key`: key required on `/v1/*` when set (`serve.server` rejects missing/wrong key with `401`).
- `sampling`: `{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}`; `reasoning_effort`: `"max"`.
- `drafting`: `"off"` (DFlash2 is passed directly in `args` via `--dflash2`).
- `parallel`: `1`.

3. Start the server with a Python that has Strata's dependencies:

```sh
cd /path/to/Strata/terminal
PYTHONPATH="$PWD:$PWD/tools" \
  /path/to/python-with-dependencies \
  -m serve.server \
  --engine strata \
  --config "$HOME/.local/state/strata-custom/run-config.json" \
  --host 0.0.0.0 --port 8080
```

Use `run-config-uncensored.json` to start with `--writer-edit /.../abliteration_edit.safetensors`. The engine log is written to the config's `log` path (for example `$STATE/engine.log`); startup shows `ready:`, `INFO engine=ncx-serve-0 ... images=1 ...`, and `[ncx-gyro] mmproj loaded` / `writer-edit loaded` according to the flags.

Quick API test (from another machine on the LAN, replacing the IP):

```sh
KEY="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["api_key"])' "$HOME/.local/state/strata-custom/run-config.json")"

# without key -> 401
curl -s -o /dev/null -w '%{http_code}\n' http://<LOCAL IP>:8080/v1/models

# with key -> 200
curl -s -H "Authorization: Bearer $KEY" http://<LOCAL IP>:8080/v1/models

# chat
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano-95b-a7b","messages":[{"role":"user","content":"Hi"}],"max_tokens":64,"temperature":0}' \
  http://<LOCAL IP>:8080/v1/chat/completions
```

### 5.2 Recommended flags (RTX 3060 12 GiB + 64 GiB DDR3)

These are the options used and tested in the presets (already translated for `ncx-gyro`):

```text
--model /path/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf
--ctx 262144
--kv q8_0
--tmax 1024
--cpu-experts 35
--overlap 1
--promote 2
--cuda-graph 1
--dflash2 /path/NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf
--dflash2-depth 4
--draft-conf 0.30
--vram-reserve-gb 0.15
--mmproj /path/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
```

Optional, for the uncensored variant:

```text
--writer-edit /path/abliteration_edit.safetensors
```

Why each one:

| Flag | Suggested value | Reason |
|---|---|---|
| `--ctx` | `262144` | 256K context; KV can grow/shrink in the elastic pool |
| `--kv` | `q8_0` | Q8_0 sparse KV + Q8_0 DSA indexer cache (8-bit) |
| `--tmax` | `1024` | prefill chunk; was `--chunk` in the legacy `nc_*` engine |
| `--cpu-experts` | `35` | CPU threads for experts outside VRAM; was `--cpu-threads` in legacy; tune to your CPU |
| `--overlap` | `1` | shortcut-MoE decode overlap (`acfg.shortcut_overlap`) from the legacy preset |
| `--promote` | `2` | CPU-miss promotion threshold (`async_promo` / `cpu_admit`) from the legacy preset |
| `--cuda-graph` | `1` | captures per-layer GDP mixer+shared decode segments (T <= 6, POOL mode) as CUDA graphs |
| `--dflash2` / `--dflash2-depth` / `--draft-conf` | Q4_0 file / `4` / `0.30` | `tlwu` DFlash2 Q4_0, depth 4, confidence cutoff 0.30 |
| `--vram-reserve-gb` | `0.15` | leaves ~150 MiB of VRAM free for driver/desktop; tested stable on 12 GiB |
| `--mmproj` | BF16 file | enables images in `ncx-gyro`; the encoder temporarily borrows VRAM from the elastic pool and returns it afterwards |
| `--writer-edit` | OpenUncensored file | online directional ablation (see section 6) |

Useful environment variables:

- `STRATA_NC_IMG_CACHE_MB` (default `512`; `0` disables): LRU RAM cache of already-encoded images, keyed by content hash.
- `NCX_PREFILL_WARM` (default `1`; `0` disables): one-time post-prefill hot-pool rebalance for fresh long prompts (`NCX_PREFILL_WARM_MIN_ROWS`, default `512` prefill rows; `NCX_PREFILL_WARM_MIN_NEW`, default `256` requested output tokens).

**Translating legacy `nc_*`/preset flags to `ncx-gyro`:**

| Legacy flag | In `ncx-gyro` |
|---|---|
| `--chunk N` | `--tmax N` |
| `--cpu-threads N` | `--cpu-experts N` |
| `--dflash2`, `--dflash2-depth`, `--draft-conf` | keep as-is |
| `--writer-edit`, `--mmproj`, `--vram-reserve-gb` | keep as-is |
| `--overlap N`, `--promote N`, `--cuda-graph N` | keep as-is (supported by `ncx-gyro` and forwarded by the wrapper) |
| `--elastic`, `--kv-resident`, `--kv-host-mapped`, `--kv-vram-mirror`, `--lookup`, `--lookup-max-t` | do not pass (not needed / removed; elastic KV is always used in `ncx-gyro`) |

### 5.3 Official benchmark (`strata_bench.py`)

**Hardware focus:** all speeds below were measured on the project's target setup — **NVIDIA GeForce RTX 3060 12 GiB** (`sm_86`, PCIe 3.0 x16, 170 W power limit) + **Intel Xeon E5-2696 v3 @ 2.30 GHz** (18 cores / 36 threads, `--cpu-experts 35`) + **64 GiB DDR3**, Linux CachyOS 7.3.9, NVIDIA driver 620.85.02, CUDA 13.5. Because the 95B-A7B model keeps experts in host RAM and streams cold experts over PCIe, both the 12 GiB GPU and the 18-core Xeon matter; other GPUs/CPUs will give different numbers.

Measured with the official **`terminal/tools/strata_bench.py --long`** against the `serve.server` HTTP API, with the recommended flags from section 5.2 (elastic KV only, `--ctx 262144 --kv q8_0 --tmax 1024 --cpu-experts 35 --overlap 1 --promote 2 --cuda-graph 1 --dflash2 ... --dflash2-depth 4 --draft-conf 0.30 --vram-reserve-gb 0.15 --mmproj ...`). Three runs per test; medians with ranges:

| Test | Prompt tokens | Generated | Prompt tok/s (median, range) | Decode tok/s (median, range) | TTFT s (median, range) |
|---|---:|---:|---|---|---|
| short chat | 33 (30–39) | 100 | not measured | 75.4 (64.3–82.7) | 0.41 (0.40–0.45) |
| 4K prompt, fresh | 4086 | 24 cap | 1044.2 (1028.3–1046.5) | not measured | 3.94 (3.94–4.07) |
| 16K prompt, fresh | 16226 | 24 cap | 1072.1 (1069.3–1074.4) | not measured | 15.24 (15.21–15.36) |
| 32K prompt, fresh | 32389 | 24 cap | 1054.3 (1042.3–1058.6) | not measured | 30.91 (30.80–31.21) |
| agent session, follow-up turns | 15068 (15055–15083) at last turn | up to 64 | see report | 69.3 (63.1–81.8) | 4.16 (2.50–6.65) |

- Agent conversation cache: **70.4% hit** over follow-up turns; 257 earlier-turn tokens re-read per session (244–270); first turn (nothing cached) TTFT 1.25 s (1.22–1.28); last turn 15068 prompt tokens.
- The official report labels the model `nemochonk-nano-95b-a7b-Q8_0`; the model file is `NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf` (GGUF `TQ2_T` experts) and the suite total time was 256 s.
- Reproduce on your setup: run the server per section 5.1 and then `python tools/strata_bench.py --url http://127.0.0.1:8080 --api-key "$KEY" --long`, or let it start the server from a run config with `--config run-config.json`.

### 5.4 Direct CLI (diagnostics)

The binary has diagnostic subcommands that do not need the server:

```sh
./build-ncx-gyro/ncx-gyro --version
./build-ncx-gyro/ncx-gyro --info /path/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf --kv

# raw generation from token ids (no tokenizer/chat template; advanced use)
./build-ncx-gyro/ncx-gyro run \
  --model /path/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf \
  --ctx 262144 --kv q8_0 --tmax 1024 --cpu-experts 35 \
  --dflash2 /path/NemoChonk-Nano-95B-A7B-DFlash2-tlwu-Q4_0.gguf \
  --dflash2-depth 4 --draft-conf 0.30 \
  --vram-reserve-gb 0.15 \
  --ids 1,3,1000,4 --gen 16
```

The binary's `--serve` mode speaks the line protocol (`GEN ...`, `T <id>`, `DONE ...`) over stdin/stdout and is what `serve.server` uses; for normal use (text, images, API key, LAN), prefer the server from section 5.1.

## 6. OpenUncensored safetensors edit (`--writer-edit`)

OpenUncensored publishes the NemoChonk edit at:

- Model/repo: <https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored>
- File: **`abliteration_edit.safetensors`** (1,036,800 bytes; SHA-256 of the file used in tests: `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b`; always download from the official repo)

The file is a safetensors with, for each edited block, an orthonormal basis `B.<block>` of shape `[3072, rank]` and strength `s.<block>` (`[1]` or `[rank]`). The current `abliteration_edit.safetensors` has `rank=3`, blocks `8..35` (28/40), `strength=1.15`, and applies `W' = W - s B Bᵀ W` to the residual dense writers (according to the OpenUncensored model card: 72 tensors, MXFP4 experts and the rest untouched).

The patched engine reads that file **directly** with `--writer-edit` (no need to convert to another format):

- `nc_load_writer_edit_safetensors` validates shapes, safetensors footer, finite values, and orthogonality `BᵀB ≈ I`; maximum `rank` is 8.
- `NcxWriterEdit` (`ncx_writer_edit.inc`) uploads `B` and `s` to the GPU and applies the ablation on the `nc_wide_write_we` path in FP32, without changing the GGUF on disk.
- The legacy `nc_*` variant also accepts `--writer-edit`.

Usage:

1. Download the file (section 3):

```sh
hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  abliteration_edit.safetensors --local-dir ~/models/nemochonk-nano-95b
```

2. In the uncensored run config (`examples/run-config-uncensored.json`) or directly in the CLI/args, add:

```text
--writer-edit /home/YOU/models/nemochonk-nano-95b/abliteration_edit.safetensors
```

3. On startup, the log should show something like:

```text
[ncx-gyro] writer-edit loaded: rank=3, active=28/40 blocks [8..35], strength=[1.150..1.150]
```

This OpenUncensored `edit` is the NemoChonk one and is already in the `B.<block>`/`s.<block>` format expected by Strata. OpenUncensored's Qwen4 `edit.safetensors` has a different format (per tensor, different model) and is not consumed by this NemoChonk engine. Respect the base model license (Mistral 5 Ecosystem Open-Weight License) and OpenUncensored's credits.

## Credits and licenses

- **[Strata](https://github.com/Niko1221/Strata)** — Niko1221 and contributors. Upstream engine, CLI, and server (MIT). `LICENSE` preserved in this repo.
- **[PR #10138](https://github.com/Niko1221/Strata/pull/10138)** — RubenTorney: native NemoChonk-Nano-95B engine (`engine/src/nemochonk/`, `--serve`, TUI/serve integration).
- **[PR #10662](https://github.com/Niko1221/Strata/pull/10662)** — **oberdfr**: `[Engine] ncx: add Turing sm_75 DFlash-2 Q4_0 drafter (--dflash2)`; the Q4_0 weight tiling kernel in `nc_dflash2.cu` was ported from that PR (`// ported from Strata PR #10662`).
- **tjm8874 (Jesús Gulfo)** — DFlash 2 port (MIT); original notice in Strata's `notices/DFLASH2-TJM8874-MIT.txt`.
- **[tlwu](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2)** — `NemoChonk-Nano-95B-A7B-DFlash2` draft model (BF16 safetensors + `config.json`), converted by this repo's script.
- **TensorFold** — DFlash2 reference GGUF schema used as the example for the conversion.
- **[agentionai](https://huggingface.co/agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF)** — `NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf` quantization.
- **[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** — NemoChonk-Nano-95B-A7B base model.
- **[OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)** — `abliteration_edit.safetensors` and the directional ablation method (rank-3, blocks 8–35, `s=1.15`) used with `--writer-edit`.
- **[nazeshinjite](https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF)** — idea of the Q4_0 selector tables (credit in Strata's `docs/DETAILS.md`).
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** — reference Q4_0 format/quantization implemented in the converter.
- Third-party engine notices: `engine/src/nemochonk/NOTICE.md` and `notices/` in the Strata checkout.

Third-party models and files are not redistributed here and keep their own licenses (Mistral 5 Ecosystem Open-Weight License for NemoChonk and the OpenUncensored edit; `tlwu` DFlash2 license; MIT for Strata and applicable third-party code).

## Notes and limitations

- Tested and tuned on **Linux x86_64 + NVIDIA GeForce RTX 3060 12 GiB (`sm_86`) + Intel Xeon E5-2696 v3 @ 2.30 GHz (18C/36T) + 64 GiB DDR3**, CUDA 13.5, with the Release build; not tested on HIP/AMD, macOS, Windows, or multiple GPUs.
- The `ncx-gyro` path is built only in CUDA builds (`STRATA_GYRO_NCX=ON AND NOT NEMOCHONK_HIP`).
- Images in `ncx-gyro` use the engine's `mmproj` encoder with temporary borrowing from the elastic pool; on a 12 GiB GPU, avoid other processes consuming VRAM during large encodes.
- The image cache is in RAM per process (`STRATA_NC_IMG_CACHE_MB`); restarting the engine empties the cache.
- Elastic KV (VMM `KvArena`) is the only sparse DSA K/V path; the experimental host-mapped KV (`--kv-host-mapped`, `--kv-vram-mirror`, legacy `--kv-resident` aliases) was removed.
- The engine and server were not changed to include this author's wrapper/presets; the commands above are intentionally manual.
