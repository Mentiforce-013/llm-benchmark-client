# vLLM Load Test Summary

- Output dir: `runs\20250908-121657`
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- API URL: `http://127.0.0.1:8000/v1`
- Dataset: `wikitext103` split=`test`
- Prompt length filter: [1, 1024] tokens
- Sampled prompts file: `runs\20250908-121657\sampled_prompts.txt`
- Iterations/prompt: 3
- Max concurrent: 16
- Max tokens: 256
- Wall time: 96.914 s
- Requests: 600/600 ok (0 failed)
- Completion tokens total: 124662
- Throughput: 6.191 req/s, 1286.316 tok/s
**TTFT (s):** mean=0.0979, p50=0.0816, p95=0.1843
**TPOT (ms):** mean=11.7909, p50=11.7311, p95=13.1037
**Total latency (s):** mean=2.6191, p50=2.9734, p95=3.3863

## Per-bin (by prompt length tokens)
| prompt_len_bin   |   n |   prompt_tokens_mean |   ttft_s_mean |   tpot_ms_mean |   latency_s_mean |   completion_tokens_sum |   throughput_tokens_per_s |
|:-----------------|----:|---------------------:|--------------:|---------------:|-----------------:|------------------------:|--------------------------:|
| (0,8]            | 153 |              6.31373 |     0.0878079 |        11.5881 |          2.51458 |                   31847 |                  328.611  |
| (8,16]           |  54 |             10.7222  |     0.100392  |        11.6173 |          2.45464 |                   10781 |                  111.243  |
| (16,32]          |  12 |             25.5     |     0.0710481 |        11.0283 |          2.5383  |                    2681 |                   27.6637 |
| (32,64]          |  24 |             51.375   |     0.0878028 |        11.5186 |          2.67291 |                    5411 |                   55.833  |
| (64,128]         | 102 |             96.3529  |     0.085063  |        11.7094 |          2.7217  |                   21487 |                  221.712  |
| (128,256]        | 186 |            191.355   |     0.107495  |        11.9844 |          2.64543 |                   37829 |                  390.336  |
| (256,512]        |  69 |            312.043   |     0.11947   |        12.221  |          2.76415 |                   14626 |                  150.917  |
| 512+             |   0 |            nan       |   nan         |       nan      |        nan       |                       0 |                    0      |

## Plots

- `ttft_vs_prompt_len.png`
- `tpot_vs_prompt_len.png`
- `latency_vs_prompt_len.png`
- `throughput_by_prompt_len_bin.png`