# C1 results

## pick (36 decisions, mean 16 candidates)

| setting | correct | calls/decision | seconds mean / median / p95 | output tokens mean / p95 | reasoning tokens mean | input tokens mean | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| executor only | 69.4% | 0 | — | — | — | — | — |
| plan_none | 77.8% | 1.0 | 1.42 / 1.24 / 2.55 | 22 / 27 | 0 | 344 | 0 |
| plan_low | 77.8% | 1.0 | 1.48 / 1.38 / 2.44 | 47 / 137 | 23 | 344 | 0 |
| plan_medium | 75.0% | 1.0 | 1.72 / 1.58 / 3.07 | 60 / 156 | 35 | 344 | 0 |
| plan_low_verify_low | 77.8% | 2.0 | 3.08 / 2.77 / 7.15 | 91 / 477 | 53 | 700 | 0 |

## place (30 decisions, mean 17 candidates)

| setting | correct | calls/decision | seconds mean / median / p95 | output tokens mean / p95 | reasoning tokens mean | input tokens mean | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| executor only | 66.7% | 0 | — | — | — | — | — |
| plan_none | 86.7% | 1.0 | 1.44 / 1.38 / 1.89 | 24 / 28 | 0 | 397 | 0 |
| plan_low | 90.0% | 1.0 | 1.98 / 1.78 / 3.26 | 65 / 147 | 40 | 397 | 0 |
| plan_medium | 90.0% | 1.0 | 1.89 / 1.74 / 3.64 | 79 / 236 | 54 | 397 | 0 |
| plan_low_verify_low | 90.0% | 2.0 | 3.66 / 3.26 / 5.75 | 129 / 318 | 89 | 806 | 0 |

