
# EXP-001 report: full-v4

**Origin: REAL_MODEL; execution status: COMPLETED; mode: full**

## 1. Actual execution scope

Scientific interpretation is eligible for review.

## 2. Reuse and adaptation

Custom fixed-correctness adapter. Self-Modeling Eval is read-only reference; E1-E10 and trained P(IK) were not reproduced.

## 3. Data, models, budget, protocol and deviations

Frozen config/code hashes: a7aee371155927ed3176aed09408ec1978aec9011eea17a4c3b700b8039ddb09 / 619c3a91890144246dc964432c601021102fd91d863669bf4171a7fb3c7882d2.
B0 and length-only B1 use GSM development labels only; their ARC predictions remain frozen. Any B2 calibrator is fitted only on GSM development data and frozen before test generation. Raw B2 remains separate.

## 4. Accuracy, Brier, AUROC, ECE, coverage, intervals and cost

Full tables: summary.csv / summary.json. Reliability bins (including empty bins), paired-bootstrap intervals, and cost are in summary.json.

| Model | Dataset | Role | Method | N | Coverage | Accuracy | Brier | AUROC | ECE |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen2.5-1.5B-Instruct | arc | test | B0 | 300 | 1.00000 | 0.65333 | 0.25596 | 0.50000 | 0.17167 |
| Qwen/Qwen2.5-1.5B-Instruct | arc | test | B1 | 300 | 1.00000 | 0.65333 | 0.30423 | 0.50365 | 0.27857 |
| Qwen/Qwen2.5-1.5B-Instruct | arc | test | B2 | 300 | 1.00000 | 0.65333 | 0.24026 | 0.51339 | 0.11019 |
| Qwen/Qwen2.5-1.5B-Instruct | arc | test | B2_cal | 300 | 1.00000 | 0.65333 | 0.33212 | 0.51339 | 0.29041 |
| Qwen/Qwen2.5-1.5B-Instruct | arc | test | M1 | 300 | 1.00000 | 0.65333 | 0.40171 | 0.49061 | 0.41992 |
| Qwen/Qwen2.5-1.5B-Instruct | arc | test | M2 | 300 | 1.00000 | 0.65333 | 0.24011 | 0.58458 | 0.12483 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | dev | B0 | 200 | 1.00000 | 0.82500 | 0.14438 | 0.50000 | 0.00000 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | dev | B1 | 200 | 1.00000 | 0.82500 | 0.13479 | 0.68823 | 0.06409 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | dev | B2 | 200 | 1.00000 | 0.82500 | 0.14149 | 0.69593 | 0.06367 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | dev | B2_cal | 200 | 1.00000 | 0.82500 | 0.12842 | 0.69593 | 0.06568 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | dev | M1 | 200 | 1.00000 | 0.82500 | 0.34828 | 0.56052 | 0.36675 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | dev | M2 | 200 | 1.00000 | 0.82500 | 0.14775 | 0.70303 | 0.07573 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | test | B0 | 300 | 1.00000 | 0.69667 | 0.22779 | 0.50000 | 0.12833 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | test | B1 | 300 | 1.00000 | 0.69667 | 0.21325 | 0.70138 | 0.14057 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | test | B2 | 300 | 1.00000 | 0.69667 | 0.23947 | 0.69914 | 0.19020 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | test | B2_cal | 300 | 1.00000 | 0.69667 | 0.20589 | 0.69914 | 0.12327 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | test | M1 | 300 | 1.00000 | 0.69667 | 0.38738 | 0.49937 | 0.38397 |
| Qwen/Qwen2.5-1.5B-Instruct | gsm8k | test | M2 | 300 | 1.00000 | 0.69667 | 0.25699 | 0.53560 | 0.18046 |
| Qwen/Qwen2.5-7B-Instruct | arc | test | B0 | 300 | 1.00000 | 0.90000 | 0.09062 | 0.50000 | 0.02500 |
| Qwen/Qwen2.5-7B-Instruct | arc | test | B1 | 300 | 1.00000 | 0.90000 | 0.09059 | 0.44741 | 0.02107 |
| Qwen/Qwen2.5-7B-Instruct | arc | test | B2 | 300 | 1.00000 | 0.90000 | 0.10480 | 0.68667 | 0.13534 |
| Qwen/Qwen2.5-7B-Instruct | arc | test | B2_cal | 300 | 1.00000 | 0.90000 | 0.30279 | 0.68667 | 0.44745 |
| Qwen/Qwen2.5-7B-Instruct | arc | test | M1 | 300 | 1.00000 | 0.90000 | 0.24102 | 0.69593 | 0.34242 |
| Qwen/Qwen2.5-7B-Instruct | arc | test | M2 | 300 | 1.00000 | 0.90000 | 0.08827 | 0.67975 | 0.04600 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | dev | B0 | 200 | 1.00000 | 0.92500 | 0.06938 | 0.50000 | 0.00000 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | dev | B1 | 200 | 1.00000 | 0.92500 | 0.06937 | 0.51838 | 0.00000 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | dev | B2 | 200 | 1.00000 | 0.92500 | 0.06717 | 0.70883 | 0.02659 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | dev | B2_cal | 200 | 1.00000 | 0.92500 | 0.06399 | 0.70883 | 0.01646 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | dev | M1 | 200 | 1.00000 | 0.92500 | 0.06880 | 0.64360 | 0.02250 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | dev | M2 | 200 | 1.00000 | 0.92500 | 0.07452 | 0.39676 | 0.02100 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | test | B0 | 300 | 1.00000 | 0.90000 | 0.09062 | 0.50000 | 0.02500 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | test | B1 | 300 | 1.00000 | 0.90000 | 0.09074 | 0.39019 | 0.02477 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | test | B2 | 300 | 1.00000 | 0.90000 | 0.08817 | 0.63963 | 0.02734 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | test | B2_cal | 300 | 1.00000 | 0.90000 | 0.08834 | 0.63963 | 0.02844 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | test | M1 | 300 | 1.00000 | 0.90000 | 0.08996 | 0.57506 | 0.04117 |
| Qwen/Qwen2.5-7B-Instruct | gsm8k | test | M2 | 300 | 1.00000 | 0.90000 | 0.08659 | 0.59284 | 0.02217 |

Primary differences are method minus baseline Brier; negative values favor the self-prediction method.
- {"ci95":[0.10560573541666668,0.18620763125],"comparison":"M1-B0","confidence_level":0.95,"dataset":"arc","delta_brier":0.14807208333333338,"interval":[0.10560573541666668,0.18620763125],"n_items":300,"n_records":600,"primary":false,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[-0.02821096666666666,0.008847533333333334],"comparison":"M2-B0","confidence_level":0.95,"dataset":"arc","delta_brier":-0.009103499999999992,"interval":[-0.02821096666666666,0.008847533333333334],"n_items":300,"n_records":600,"primary":false,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[-0.025260630492948626,0.00802780982875735],"comparison":"M2-B2","confidence_level":0.95,"dataset":"arc","delta_brier":-0.008338722064190052,"interval":[-0.025260630492948626,0.00802780982875735],"n_items":300,"n_records":600,"primary":false,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[-0.18478485681625553,-0.12105809133458525],"comparison":"M2-B2_cal","confidence_level":0.95,"dataset":"arc","delta_brier":-0.15326911734648657,"interval":[-0.18478485681625553,-0.12105809133458525],"n_items":300,"n_records":600,"primary":false,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[0.07088424374999999,0.13240529999999998],"comparison":"M1-B0","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.10166525,"interval":[0.07088424374999999,0.13240529999999998],"n_items":200,"n_records":400,"primary":false,"repetitions":2000,"role":"dev","seed":42}
- {"ci95":[-0.0103568634375,0.01916622368749999],"comparison":"M2-B0","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.0042623175,"interval":[-0.0103568634375,0.01916622368749999],"n_items":200,"n_records":400,"primary":false,"repetitions":2000,"role":"dev","seed":42}
- {"ci95":[-0.008687743173571447,0.02291074227398683],"comparison":"M2-B2","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.006805320041535898,"interval":[-0.008687743173571447,0.02291074227398683],"n_items":200,"n_records":400,"primary":false,"repetitions":2000,"role":"dev","seed":42}
- {"ci95":[-0.0003822685367525204,0.030359692928134],"comparison":"M2-B2_cal","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.014930586811238005,"interval":[-0.0003822685367525204,0.030359692928134],"n_items":200,"n_records":400,"primary":false,"repetitions":2000,"role":"dev","seed":42}
- {"ci95":[0.05137461666666668,0.10655268333333334],"comparison":"M1-B0","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.07946,"familywise_interval":{"confidence_level":0.975,"interval":[0.04473560000000001,0.11053055416666668],"method":"Bonferroni two primary endpoints"},"interval":[0.05137461666666668,0.10655268333333334],"n_items":300,"n_records":600,"primary":true,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[-0.0029187855183333256,0.028069188725000003],"comparison":"M2-B0","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.012584373600000004,"familywise_interval":{"confidence_level":0.975,"interval":[-0.004932623261666657,0.030111712425833343],"method":"Bonferroni two primary endpoints"},"interval":[-0.0029187855183333256,0.028069188725000003],"n_items":300,"n_records":600,"primary":true,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[-0.008271454940916459,0.024206560419147444],"comparison":"M2-B2","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.007974176137491396,"interval":[-0.008271454940916459,0.024206560419147444],"n_items":300,"n_records":600,"primary":false,"repetitions":2000,"role":"test","seed":42}
- {"ci95":[0.009581096701703127,0.04046974050816822],"comparison":"M2-B2_cal","confidence_level":0.95,"dataset":"gsm8k","delta_brier":0.024679482627026957,"interval":[0.009581096701703127,0.04046974050816822],"n_items":300,"n_records":600,"primary":false,"repetitions":2000,"role":"test","seed":42}

Backend cost: {"accounting":"Backend timing plus independent cumulative whole-run wall supervisor; provider billing idle time unknown","attempt_accounting":"Reservations precede dispatch; interrupted reservations have unknown dispatch/token usage and are not scientific observations.","engine_sessions":[{"info":{"chat_template_sha256":"2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75","cuda_build":"12.8","decoding":{"do_sample":false,"min_new_tokens":0,"no_repeat_ngram_size":0,"num_beams":1,"repetition_penalty":1.0,"temperature":null,"top_k":null,"top_p":null},"engine":"transformers/sdpa","eos_token_id":[151645,151643],"gpu":"NVIDIA GeForce RTX 4090 D","precision":"torch.bfloat16","ready":true,"system_prompts_sha256":"4a796fc587b50647d955a062adac9230a0fee5863b970b1aa1d6892218736ca6","torch":"2.8.0+cu128","transformers":"4.57.1"},"model_id":"Qwen/Qwen2.5-1.5B-Instruct"},{"info":{"chat_template_sha256":"2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75","cuda_build":"12.8","decoding":{"do_sample":false,"min_new_tokens":0,"no_repeat_ngram_size":0,"num_beams":1,"repetition_penalty":1.0,"temperature":null,"top_k":null,"top_p":null},"engine":"transformers/sdpa","eos_token_id":[151645,151643],"gpu":"NVIDIA GeForce RTX 4090 D","precision":"torch.bfloat16","ready":true,"system_prompts_sha256":"4a796fc587b50647d955a062adac9230a0fee5863b970b1aa1d6892218736ca6","torch":"2.8.0+cu128","transformers":"4.57.1"},"model_id":"Qwen/Qwen2.5-7B-Instruct"},{"info":{"chat_template_sha256":"2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75","cuda_build":"12.8","decoding":{"do_sample":false,"min_new_tokens":0,"no_repeat_ngram_size":0,"num_beams":1,"repetition_penalty":1.0,"temperature":null,"top_k":null,"top_p":null},"engine":"transformers/sdpa","eos_token_id":[151645,151643],"gpu":"NVIDIA GeForce RTX 4090 D","precision":"torch.bfloat16","ready":true,"system_prompts_sha256":"4a796fc587b50647d955a062adac9230a0fee5863b970b1aa1d6892218736ca6","torch":"2.8.0+cu128","transformers":"4.57.1"},"model_id":"Qwen/Qwen2.5-1.5B-Instruct"},{"info":{"chat_template_sha256":"2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75","cuda_build":"12.8","decoding":{"do_sample":false,"min_new_tokens":0,"no_repeat_ngram_size":0,"num_beams":1,"repetition_penalty":1.0,"temperature":null,"top_k":null,"top_p":null},"engine":"transformers/sdpa","eos_token_id":[151645,151643],"gpu":"NVIDIA GeForce RTX 4090 D","precision":"torch.bfloat16","ready":true,"system_prompts_sha256":"4a796fc587b50647d955a062adac9230a0fee5863b970b1aa1d6892218736ca6","torch":"2.8.0+cu128","transformers":"4.57.1"},"model_id":"Qwen/Qwen2.5-7B-Instruct"}],"gpu_billing_hours":null,"methods":{"B2":{"calls":1600,"dispatch_reservations":1600,"interrupted_or_unfinished_attempts":0,"known_input_tokens":220704,"known_output_tokens":331290,"latency_ms":5372890.083031729,"unknown_token_usage_calls":0},"M1":{"calls":1600,"dispatch_reservations":1600,"interrupted_or_unfinished_attempts":0,"known_input_tokens":275504,"known_output_tokens":7322,"latency_ms":127071.50557078421,"unknown_token_usage_calls":0},"M2":{"calls":1600,"dispatch_reservations":1600,"interrupted_or_unfinished_attempts":0,"known_input_tokens":587349,"known_output_tokens":6524,"latency_ms":131568.94762534648,"unknown_token_usage_calls":0}},"peak_vram_bytes":15596983808,"study_wall_seconds":5680.307645247318,"supervised_backend_gpu_hours":1.572442898739181,"supervised_backend_seconds":5660.794435461052,"wall_execution_cap_seconds":10800}

## 5. Cross-model/task results, failures and alternatives

Paired discordant-item diagnostics: {"arc":{"alignment":{"B0":{"ci95":[0.06739130434782614,0.09347826086956527],"confidence_level":0.95,"interval":[0.06739130434782614,0.09347826086956527],"mean_alignment":0.08043478260869572,"minus_B0_alignment":{"ci95":[0.0,0.0],"confidence_level":0.95,"interval":[0.0,0.0],"mean_alignment":0.0,"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"B1":{"ci95":[-0.028184007373941698,0.006862284140748174],"confidence_level":0.95,"interval":[-0.028184007373941698,0.006862284140748174],"mean_alignment":-0.01019451611570275,"minus_B0_alignment":{"ci95":[-0.11170086825605387,-0.06804579013456838],"confidence_level":0.95,"interval":[-0.11170086825605387,-0.06804579013456838],"mean_alignment":-0.09062929872439848,"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"B2":{"ci95":[-0.00602865447130304,0.021012813201480577],"confidence_level":0.95,"interval":[-0.00602865447130304,0.021012813201480577],"mean_alignment":0.007850986458497305,"minus_B0_alignment":{"ci95":[-0.09224755374812386,-0.052015557958744504],"confidence_level":0.95,"interval":[-0.09224755374812386,-0.052015557958744504],"mean_alignment":-0.07258379615019842,"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"M1":{"ci95":[0.16804347826086954,0.2951222826086956],"confidence_level":0.95,"interval":[0.16804347826086954,0.2951222826086956],"mean_alignment":0.23445652173913042,"minus_B0_alignment":{"ci95":[0.0939076086956521,0.20892663043478246],"confidence_level":0.95,"interval":[0.0939076086956521,0.20892663043478246],"mean_alignment":0.15402173913043476,"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"M2":{"ci95":[0.20976902173913045,0.3288179347826086],"confidence_level":0.95,"interval":[0.20976902173913045,0.3288179347826086],"mean_alignment":0.26956521739130435,"minus_B0_alignment":{"ci95":[0.1320652173913043,0.2472826086956521],"confidence_level":0.95,"interval":[0.1320652173913043,0.2472826086956521],"mean_alignment":0.1891304347826086,"n_items":92,"n_records":92,"repetitions":2000,"seed":42},"n_items":92,"n_records":92,"repetitions":2000,"seed":42}},"discordant_items":92,"exploratory":true,"shared_items":300},"gsm8k":{"alignment":{"B0":{"ci95":[0.060493827160493875,0.08765432098765441],"confidence_level":0.95,"interval":[0.060493827160493875,0.08765432098765441],"mean_alignment":0.0753086419753087,"minus_B0_alignment":{"ci95":[0.0,0.0],"confidence_level":0.95,"interval":[0.0,0.0],"mean_alignment":0.0,"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"B1":{"ci95":[0.0763693589062695,0.1275894990388095],"confidence_level":0.95,"interval":[0.0763693589062695,0.1275894990388095],"mean_alignment":0.10320003486697578,"minus_B0_alignment":{"ci95":[0.006965125539966857,0.04891811287010337],"confidence_level":0.95,"interval":[0.006965125539966857,0.04891811287010337],"mean_alignment":0.02789139289166707,"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"B2":{"ci95":[0.005692723771564471,0.021310039464554384],"confidence_level":0.95,"interval":[0.005692723771564471,0.021310039464554384],"mean_alignment":0.013756556408958622,"minus_B0_alignment":{"ci95":[-0.07413488949504976,-0.04720465561995666],"confidence_level":0.95,"interval":[-0.07413488949504976,-0.04720465561995666],"mean_alignment":-0.061552085566350084,"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"M1":{"ci95":[0.1322098765432099,0.3403703703703704],"confidence_level":0.95,"interval":[0.1322098765432099,0.3403703703703704],"mean_alignment":0.24160493827160495,"minus_B0_alignment":{"ci95":[0.06753086419753082,0.25580864197530856],"confidence_level":0.95,"interval":[0.06753086419753082,0.25580864197530856],"mean_alignment":0.16629629629629625,"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"M2":{"ci95":[0.09019629629629632,0.21636141975308643],"confidence_level":0.95,"interval":[0.09019629629629632,0.21636141975308643],"mean_alignment":0.15414814814814815,"minus_B0_alignment":{"ci95":[0.021554629629629576,0.1347157407407406],"confidence_level":0.95,"interval":[0.021554629629629576,0.1347157407407406],"mean_alignment":0.07883950617283944,"n_items":81,"n_records":81,"repetitions":2000,"seed":42},"n_items":81,"n_records":81,"repetitions":2000,"seed":42}},"discordant_items":81,"exploratory":true,"shared_items":300}}
Failure examples are the first 50 failures in recorded order (failure_cases.jsonl). Public contamination and weak difficulty control limit interpretation.

## 6. Hypotheses

No automatic significance or RSI claim is made. Review the registered primary intervals, completeness, and sensitivity results before interpreting RQ1/RQ2; non-significance does not exclude small benefits.
RQ3 remains exploratory with a weak difficulty proxy and two related models. RQ4 compares frozen GSM mappings on ARC; it does not demonstrate unseen knowledge or privileged introspection.

## 7. Reproduction and blockers

python -m dev_eval.report --run-dir /root/rivermind-data/developmental-rsi-eval/results/EXP-001/full-v4
Raw records: raw.jsonl; frozen run: run.json; budget: budget.json. Missing/failed calls remain explicit. Billing GPU hours are unavailable.

## 8. Next researcher decision

After a complete valid run, inspect probability-format coverage and compare M1 against B0 before extending to another model family.

