# Reproduce DeepSeek-V4.1-Flash on eight H200 GPUs

This branch contains the SGLang source for Sections 1–6 of our 1P1D study. One worker handles Prefill on GPUs 0–3 and another handles Decode on GPUs 4–7. Both run on the same host and use Mooncake for KV transfer. The commands below reproduce the **Section 6B** configuration. To run **6A**, change only the Decode worker’s `SGLANG_OPT_DEEPGEMM_MEGA_GATE` from `1` to `0`. Restart both workers and the router between runs.

## Select a revision

The two columns identify the same source trees. We removed internal email addresses from commit metadata, so use the public hashes for checkout. The branch tip adds this guide and the benchmark entry point to the final experiment.

| Section | Experiment | Public checkout |
| --- | --- | --- |
| 1 · Baseline | `fba287ba36` | [`fba287ba36`](https://github.com/JIANGBOFENG/sglang/commit/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6) |
| 2 · Tail CUDA graphs | `b6c13d767c` | [`1266091adb`](https://github.com/JIANGBOFENG/sglang/commit/1266091adbcd7ac0e042f44ce19d577f4c33a9e4) |
| 3 · FP8 Decode Indexer | `77d752c6c3` | [`4a2515a1bf`](https://github.com/JIANGBOFENG/sglang/commit/4a2515a1bfa8e4bb54f77dfb16a3fdbabf174aae) |
| 4 · MegaMoE | `2b40a66282` | [`11a5dc8b5c`](https://github.com/JIANGBOFENG/sglang/commit/11a5dc8b5cb3ca5d7bdab354fbfbe8463f511957) |
| 5 · MegaMHC integration | `a800ad6cde` | [`aea209c433`](https://github.com/JIANGBOFENG/sglang/commit/aea209c4337575c48587393091f268b86a00197c) |
| 5 · Measured MegaMHC, gate off | `dbe57d15f7` | [`f715fa169a`](https://github.com/JIANGBOFENG/sglang/commit/f715fa169a8f4bae45a3a406ef978ce0dc4b6a2d) |
| 6A / 6B · DSpark and MegaGate | `71062a96b6` | [`632ee70201`](https://github.com/JIANGBOFENG/sglang/commit/632ee70201435752cd83f5a81eea2e7db3fd13e6) |

Clone the reproduction branch with its full history as shown below. To run an earlier stage, replace `632ee70201` in the checkout command with the corresponding public hash above. Keep this guide open in your browser. The measured revisions predate both the guide and the benchmark script. The [latency command](#measure-serving-latency) extracts the script from a fixed commit while leaving your serving checkout unchanged.

Apply the worker flags for the selected section of the blog. Section 5 uses DeepGEMM `1d310dcb9f` with MegaGate disabled. Section 6 uses `857cb9921b` and changes the DSpark draft path, so use 6A as the control for 6B. The two-host KV prefetch experiment and the separate [EPLB benchmark](https://github.com/sgl-project/sglang/pull/50710) are outside this series.

## Install the Section 6 environment

Use a fresh Linux environment with CUDA 13, Python 3.12, a C++20 compiler and the elfutils development headers. The experiment used PyTorch `2.14.1+cu130`, FlashInfer `0.7.6.post1`, `sglang-kernel==0.4.11` and `humming-kernels==0.1.18`. Install SGLang first, then replace its default DeepGEMM package with the source build from [DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205). Use the same wheel on both workers.

```bash
git clone --branch codex/dsv41-flash-h200-1p1d-repro https://github.com/JIANGBOFENG/sglang.git sglang-h200
cd sglang-h200
git checkout 632ee70201
python -m pip install -e ./python
python -m pip install build sglang-router==0.3.2 mooncake-transfer-engine-cuda13==0.3.13.post1 sgl-eval==0.1.3
```

Sections 2–4 used the same archived DeepGEMM wheel. The following build commands apply to Sections 5 and 6 only. For Section 5, replace `857cb9921b9a0f6ebad0f4567713399e1323bc32` with `1d310dcb9f993b0427cac630949191b6330f5a41`.

```bash
git clone --branch codex/dsv41-h200-sm90-repro https://github.com/JIANGBOFENG/DeepGEMM.git ../DeepGEMM-h200
cd ../DeepGEMM-h200
git checkout 857cb9921b9a0f6ebad0f4567713399e1323bc32
bash build_sgl_deep_gemm.sh
python -m pip install --force-reinstall --no-deps dist/sgl_deep_gemm-*.whl
cd ../sglang-h200
```

The SM90 MegaMoE base is [`cc0f53ee`](https://github.com/sgl-project/DeepGEMM/commit/cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681). The Section 6 wheel is specific to the paired experiment. Reinstalling SGLang can replace it with the default wheel.

## Launch the workers and router

Run each block in a separate terminal from the SGLang repository root in the same environment. Set `MODEL` to the DeepSeek-V4.1-Flash-1017 checkpoint directory. Supply the same private `SGLANG_ADMIN_API_KEY` to the workers and benchmark client through their environments. Replace `bond0` with your host's interface name. Start with a clean set of SGLang optimization flags.

### Prefill

```bash
GLOO_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=0,1,2,3 \
MC_TE_METRIC=1 MC_TE_METRIC_INTERVAL_SECONDS=1 MC_SLICE_SIZE=262144 \
MC_INTRA_NVLINK=true MC_INTRANODE_NVLINK=true \
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 \
SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3"}' \
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120 \
SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1 \
SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL=1 SGLANG_OPT_DEEPGEMM_MEGA_GATE=0 \
sglang serve --model-path "$MODEL" --trust-remote-code --language-model-only \
  --tp 4 --ep 4 --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --moe-runner-backend deep_gemm --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --swa-full-tokens-ratio 0.05 --watchdog-timeout 1200 \
  --detokenizer-worker-num 8 --tokenizer-worker-num 8 --engram-config '{"placement":"cpu"}' \
  --random-seed 42 --max-total-tokens 13147136 --speculative-num-draft-tokens 6 \
  --enable-prefill-cp --cp-strategy interleave --enable-decoder-swa-bounded-replay \
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
  --cuda-graph-backend-prefill breakable --enable-decoder-tail-cuda-graph \
  --cuda-graph-max-bs-prefill 16384 --cuda-graph-prefill-max-context 1024000 \
  --max-running-requests 256 --mem-fraction-static 0.85 --disaggregation-bootstrap-port 8761 \
  --host 127.0.0.1 --dist-init-addr 127.0.0.1:5557 --port 30011
```

### Decode

```bash
GLOO_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=4,5,6,7 \
MC_TE_METRIC=1 MC_TE_METRIC_INTERVAL_SECONDS=1 MC_SLICE_SIZE=262144 \
MC_INTRA_NVLINK=true MC_INTRANODE_NVLINK=true \
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 \
SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3"}' \
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120 \
SGLANG_OPT_DSV41_SM90_FP8_INDEX_DECODE=1 SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1 \
SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE=1 SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 \
sglang serve --model-path "$MODEL" --trust-remote-code --language-model-only \
  --tp 4 --ep 4 --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
  --moe-runner-backend deep_gemm --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --swa-full-tokens-ratio 0.05 --watchdog-timeout 1200 \
  --detokenizer-worker-num 8 --tokenizer-worker-num 8 --engram-config '{"placement":"cpu"}' \
  --random-seed 42 --max-total-tokens 9927680 --speculative-num-draft-tokens 6 \
  --attn-dp-size 4 --enable-dp-lm-head --cuda-graph-max-bs-decode 256 \
  --max-running-requests 384 --mem-fraction-static 0.8 \
  --host 127.0.0.1 --dist-init-addr 127.0.0.1:5757 --port 30012
```

### Router

Once both workers are ready, start the router.

```bash
python -m sglang_router.launch_router --pd-disaggregation \
  --prefill-policy round_robin --decode-policy round_robin \
  --prefill http://127.0.0.1:30011 8761 --decode http://127.0.0.1:30012 \
  --host 127.0.0.1 --port 8009 --disable-circuit-breaker
```

## Measure serving latency

Run this block from the SGLang repository root with the Python environment for the selected revision. Set `RUN_DIR` to a fresh output directory for each run. The same command works for every public checkout in Sections 1–6. It copies the [benchmark script](https://github.com/JIANGBOFENG/sglang/blob/abe03ca40c227d0c972d819b9fd82be562113e86/benchmark/dsv41_h200_1p1d/benchmark_runner.py) into `RUN_DIR` from Git history and uses the installed SGLang package for the benchmark.

This example targets 65,536 input tokens with a 61,440-token shared prefix, 512 output tokens and concurrency 24. Run only on dedicated workers. The script flushes both workers directly before and after the ten warm-up requests, evicting other cached requests.

```bash
mkdir -p "${RUN_DIR:?Set RUN_DIR to a fresh output directory}" &&
git show abe03ca40c227d0c972d819b9fd82be562113e86:benchmark/dsv41_h200_1p1d/benchmark_runner.py > "$RUN_DIR/benchmark_runner.py" &&
python "$RUN_DIR/benchmark_runner.py" \
  --backend sglang --host 127.0.0.1 --port 8009 --model "$MODEL" \
  --dataset-name generated-shared-prefix --gsp-num-groups 1 \
  --num-prompts 512 --gsp-prompts-per-group 512 \
  --gsp-system-prompt-len 61440 --gsp-question-len 4096 --gsp-output-len 512 \
  --max-concurrency 24 --seed 61506 --warmup-requests 10 --flush-cache \
  --output-details --output-file "$RUN_DIR/metrics.jsonl" --disable-tqdm
```

Check that `VERIFIED_INITIAL_FLUSH` and `VERIFIED_WORKER_FLUSH` each report HTTP 200 for ports 30011 and 30012 (four successful responses per run).

For each case, set both prompt counts to the requests per run and set the benchmark seed to `42 + shared prefix length + concurrency`. For Section 6, use three pairs in order 6A → 6B, 6B → 6A, 6A → 6B. Compare mean request latency at the same workload with the same server seed and KV capacities.

| Shared prefix | Request suffix | Requests per run | Concurrency |
| ---: | ---: | ---: | --- |
| 32,768 | 32,768 | 256 | 4, 8 |
| 46,080 | 19,456 | 512 | 8, 16 |
| 61,440 | 4,096 | 512 | 8, 16, 24, 32 |

## Check GSM8K accuracy

Set `GSM8K_PATH` to the 1,319-question test set. Run this separately from the latency benchmark.

```bash
sgl-eval run gsm8k --base-url http://127.0.0.1:8009/v1 \
  --num-threads 64 --max-tokens 4096 --from-dataset "$GSM8K_PATH" \
  --out-dir "$RUN_DIR/gsm8k"
```

## 7. HiCache Linker with split PD transfers

This is a separate, opt-in two-host configuration. Place Prefill and Decode
on different hosts with four compute GPUs each. Use a separate 1 TiB
Mooncake store. On each engine host, dedicate one RDMA device to the store
and pass the other GPU-local devices to `--disaggregation-ib-device`.
Use your own device names, master address and local IPs.

Start from the optimized 1017 launch options. Keep Mooncake transport and
early Decode allocation on both ends. Enable
`--enable-unified-cache-external-linker` on both, and supply
`--unified-cache-external-linker-config` as a JSON object. Retain your
Mooncake connection settings and set `load_mode` to `"prefetch"` and
`prefetch_async_lookup` to `true`. Use the Mooncake backend.

* Prefill uses `--optimistic-prefill-attempts 1`. An eligible completed
  prompt can wait for the receiver's prefix and addresses in the transport
  queue. On arrival, the sender skips the cached pages before CP filtering.
* Decode uses `--disaggregation-decode-enable-radix-cache`, TP 4 with
  `--attn-dp-size 4`, GPU receive, and the following additional Linker keys
  on Decode only: `"decode_prefetch": true, "decode_pool_share": 50`.
  The share is a percentage of missing, reusable FULL pages, rounded down.
  Set it to 0 for direct transfer or 100 to query all eligible pages.
  Leave the radix and Linker settings unchanged when comparing shares.

Decode checks completed lookups before launch and completed cache reads
before allocation. It can publish a stable destination as soon as its
allocation event is ready. An accepted Pool read owns the first part of
the fresh allocation. Prefill sends the suffix and SWA state in parallel.
Decode waits for both writers. A rejected read falls back to direct transfer
before publication. A failed read after publication fails the request.

The split path requires local attention decisions (attention TP, CP and PP
all equal to one on Decode), static device pages, and a paged SWA tail.
It is disabled by default. Related upstream work includes
[#47919](https://github.com/sgl-project/sglang/pull/47919),
[#57007](https://github.com/sgl-project/sglang/pull/57007) and
[#58039](https://github.com/sgl-project/sglang/pull/58039).
The scheduler checkpoints, early address publication and split transfer
are additional changes in this reproduction.
