# vLLM Load Test Summary

- Output dir: `runs\20250908-114519`
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- API URL: `http://127.0.0.1:8000/v1`
- Iterations/prompt: 10
- Max concurrent: 32
- Max tokens: 128
- Wall time: 4.385 s
- Requests: 80/80 ok (0 failed)
- Completion tokens total: 5047
- Throughput: 18.242 req/s, 1150.854 tok/s
**TTFT (s):** mean=0.3218, p50=0.1458, p95=0.6486
**TPOT (ms):** mean=16.2258, p50=16.5728, p95=19.7543
**Total latency (s):** mean=1.7694, p50=1.8973, p95=2.7553

## Per-bin (by prompt length tokens)
| prompt_len_bin   |   n |   prompt_tokens_mean |   ttft_s_mean |   tpot_ms_mean |   latency_s_mean |   completion_tokens_sum |   throughput_tokens_per_s |
|:-----------------|----:|---------------------:|--------------:|---------------:|-----------------:|------------------------:|--------------------------:|
| (0,8]            |  20 |                  6   |      0.373237 |        15.7541 |         2.13806  |                    2160 |                   492.539 |
| (8,16]           |  40 |                 13   |      0.399766 |        17.4236 |         1.79528  |                    2295 |                   523.323 |
| (16,32]          |  20 |                 17.5 |      0.114557 |        13.6284 |         0.913574 |                     592 |                   134.992 |
| (32,64]          |   0 |                nan   |    nan        |       nan      |       nan        |                       0 |                     0     |
| (64,128]         |   0 |                nan   |    nan        |       nan      |       nan        |                       0 |                     0     |
| (128,256]        |   0 |                nan   |    nan        |       nan      |       nan        |                       0 |                     0     |
| (256,512]        |   0 |                nan   |    nan        |       nan      |       nan        |                       0 |                     0     |
| 512+             |   0 |                nan   |    nan        |       nan      |       nan        |                       0 |                     0     |

## Plots

- `ttft_vs_prompt_len.png`
- `tpot_vs_prompt_len.png`
- `latency_vs_prompt_len.png`
- `throughput_by_prompt_len_bin.png`