# vLLM Load Test Summary

- Output dir: `runs\20250908-112736`
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- API URL: `http://127.0.0.1:8000/v1`
- Iterations/prompt: 10
- Max concurrent: 32
- Max tokens: 128
- Wall time: 4.021 s
- Requests: 80/80 ok (0 failed)
- Completion tokens total: 6016
- Throughput: 19.897 req/s, 1496.244 tok/s
- GPU peak memory (NVML): 6097.52 MB

**TTFT (s):** mean=0.1811, p50=0.1926, p95=0.2627
**TPOT (ms):** mean=15.0567, p50=14.8061, p95=15.8594
**Total latency (s):** mean=1.5266, p50=1.6717, p95=2.1430

## Per-bin (by prompt length tokens)
| prompt_len_bin   |   n |   prompt_tokens_mean |   ttft_s_mean |   tpot_ms_mean |   latency_s_mean |   completion_tokens_sum |   throughput_tokens_per_s |
|:-----------------|----:|---------------------:|--------------:|---------------:|-----------------:|------------------------:|--------------------------:|
| (0,8]            |  20 |                  6   |      0.179602 |        15.2827 |         1.72781  |                    2027 |                   504.137 |
| (8,16]           |  40 |                 13   |      0.199128 |        15.5663 |         1.63215  |                    3125 |                   777.221 |
| (16,32]          |  20 |                 17.5 |      0.146568 |        13.511  |         0.980759 |                     864 |                   214.886 |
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