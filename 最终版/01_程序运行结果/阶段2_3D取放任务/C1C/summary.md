# C1c summary

## Spatial references (60 questions; mean 6.5 same-type candidates; Counter({'place': 44, 'pick': 16}))

| setting | correct | closest | farthest | highest / lowest | seconds mean / p95 | tokens | reasoning tokens | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| executor | 13.3% | 16.0% | 11.1% | 12.5% | — | 0 | 0 | — |
| none | 86.7% | 84.0% | 85.2% | 100.0% | 1.6 / 2.8 | 1650 | 0 | 0 |
| low | 100.0% | 100.0% | 100.0% | 100.0% | 2.2 / 3.3 | 1742 | 94 | 0 |
| high | 100.0% | 100.0% | 100.0% | 100.0% | 2.5 / 4.1 | 1759 | 110 | 0 |

## Implicit requirements (24 tasks)

| setting | plan correct | executed | cue in executor keywords plan / exec (n=15) | cue not in keywords plan / exec (n=9) | heat plan / exec (n=8) | cool plan / exec (n=8) | clean plan / exec (n=8) | seconds mean / p95 | tokens | reasoning tokens | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| executor | 62.5% | 66.7% | 100.0% / 100.0% | 0.0% / 11.1% | 75.0% / 75.0% | 37.5% / 50.0% | 75.0% / 75.0% | — | — | — | — |
| none | 95.8% | 87.5% | 100.0% / 86.7% | 88.9% / 88.9% | 100.0% / 75.0% | 87.5% / 87.5% | 100.0% / 100.0% | 1.7 / 2.3 | 426 | 0 | 0 |
| low | 91.7% | 79.2% | 100.0% / 80.0% | 77.8% / 77.8% | 100.0% / 62.5% | 75.0% / 75.0% | 100.0% / 100.0% | 2.9 / 3.8 | 556 | 131 | 0 |
| high | 95.8% | 91.7% | 100.0% / 93.3% | 88.9% / 88.9% | 100.0% / 87.5% | 87.5% / 87.5% | 100.0% / 100.0% | 3.8 / 7.3 | 648 | 225 | 0 |

## Composite ALFRED tasks (30 tasks)

| setting | plan correct | executed | look_at_obj_in_light plan / exec (n=8) | pick_and_place_with_movable_recep plan / exec (n=8) | pick_heat_then_place_in_recep plan / exec (n=8) | pick_two_obj_and_place plan / exec (n=6) | seconds mean / p95 | tokens | reasoning tokens | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| executor | 23.3% | 16.7% | 25.0% / 12.5% | 0.0% / 0.0% | 62.5% / 50.0% | 0.0% / 0.0% | — | — | — | — |
| none | 46.7% | 23.3% | 62.5% / 25.0% | 37.5% / 37.5% | 75.0% / 25.0% | 0.0% / 0.0% | 1.5 / 2.2 | 370 | 0 | 0 |
| low | 56.7% | 36.7% | 62.5% / 25.0% | 37.5% / 25.0% | 87.5% / 62.5% | 33.3% / 33.3% | 2.6 / 4.3 | 490 | 116 | 0 |
| high | 60.0% | 40.0% | 62.5% / 25.0% | 37.5% / 25.0% | 87.5% / 62.5% | 50.0% / 50.0% | 3.1 / 5.4 | 544 | 169 | 0 |

Skipped in implicit: 1 tasks (Counter({'pick_clean_then_place_in_recep': 1})); most often missing types: [('Cart', 1)]

Skipped in composite: 47 tasks (Counter({'pick_two_obj_and_place': 47})); most often missing types: [('Dresser', 1), ('Glassbottle', 1)]

