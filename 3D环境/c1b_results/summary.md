# C1b summary

## Instance grounding: pick (36 decisions; 2 with several same-type candidates; mean 16 candidates)

| setting | type correct | instance correct | instance correct when ambiguous | seconds mean / p95 | tokens | reasoning tokens | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| executor | 69.4% | 69.4% | 100.0% | — | 0 | 0 | — |
| none | 75.0% | 69.4% | 0.0% | 1.4 / 2.3 | 836 | 0 | 0 |
| low | 77.8% | 75.0% | 50.0% | 1.8 / 3.8 | 866 | 31 | 0 |
| high | 75.0% | 72.2% | 50.0% | 2.1 / 4.2 | 887 | 51 | 0 |
| xhigh | 75.0% | 69.4% | 0.0% | 2.2 / 6.4 | 935 | 99 | 0 |

## Instance grounding: place (35 decisions; 18 with several same-type candidates; mean 17 candidates)

| setting | type correct | instance correct | instance correct when ambiguous | seconds mean / p95 | tokens | reasoning tokens | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| executor | 65.7% | 40.0% | 38.9% | — | 0 | 0 | — |
| none | 82.9% | 60.0% | 44.4% | 1.4 / 1.9 | 937 | 0 | 0 |
| low | 88.6% | 60.0% | 33.3% | 2.5 / 5.2 | 1048 | 110 | 0 |
| high | 88.6% | 54.3% | 22.2% | 3.2 / 5.7 | 1091 | 154 | 0 |
| xhigh | 88.6% | 57.1% | 27.8% | 3.1 / 6.8 | 1117 | 179 | 0 |

## Executor v2 physics (ground-truth instances)

- picked: 35/36
- placed: 35/35
- goal met: 35/35

## Multi-step planning (16 tasks)

Plan correct = right target, right processing, right final receptacle (symbolic). Executed = the plan, run in AI2-THOR from a fresh reset, achieves the goal.

| setting | plan correct | executed | clean plan / exec | cool plan / exec | seconds mean / p95 | tokens | reasoning tokens | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| executor | 43.8% | 43.8% | 25.0% / 25.0% | 62.5% / 62.5% | — | — | — | — |
| none | 56.2% | 50.0% | 37.5% / 25.0% | 75.0% / 75.0% | 1.7 / 3.0 | 383 | 0 | 0 |
| low | 75.0% | 68.8% | 75.0% / 62.5% | 75.0% / 75.0% | 3.2 / 6.1 | 551 | 159 | 0 |
| high | 75.0% | 68.8% | 62.5% / 50.0% | 87.5% / 87.5% | 4.0 / 7.0 | 619 | 231 | 0 |
| xhigh | 75.0% | 68.8% | 62.5% / 50.0% | 87.5% / 87.5% | 5.4 / 19.2 | 786 | 394 | 0 |

