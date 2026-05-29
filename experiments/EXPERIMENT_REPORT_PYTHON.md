# Bitplane-ANN Original Python Experiments Report

Original report date: 2026-05-11\n\nPublic artifact note: this report documents the original Python reference experiment sequence. It predates the later Rust-backed acceleration and the official SAQ artifact run reported in `paper/main.pdf`.

Этот документ фиксирует текущую экспериментальную историю проекта: от базовой проверки Progressive Bit-Plane Search на GloVe до проверки Voronoi-local Hadamard, early-exit criteria и CAQ-style related-work baseline на BGE/E5.

## Общий вывод

Глобальный Hadamard + Lloyd-Max подтвердился как сильная и воспроизводимая схема: на GloVe, BGE и E5 первые биты дают полезный ранговый сигнал, биты хорошо сбалансированы, а deterministic pruning сохраняет высокий Recall@10 при резком сокращении числа кандидатов.

PCA как вращение стабильно проигрывает random/Hadamard на анизотропных embedding-моделях. Faiss OPQ/PQ не опроверг результат: на E5 OPQ дает высокий Spearman по реконструированной дистанции, но существенно хуже по Recall@10 против Hadamard bit-plane retention.

Voronoi-local Hadamard в прямой реализации пока не validated. Локальный Bit-1 Spearman растет умеренно, но не достигает критерия +0.10, а nearest-centroid routing создает сильную boundary problem. Следующая итерация должна быть не просто "больше k-means", а adaptive multi-probe / cell-level B&B.

Exp 7 добавил прямой related-work sanity check против portable CAQ/SAQ-style PCA scalar baseline. Это не официальный SAQ artifact и не DP-CAQ: при равном `dim*8` storage budget allocation насыщается в `8` бит на каждое измерение. Поэтому вывод честно ограничен: Hadamard сильно выигрывает у PCA/uniform-scalar competitor baseline, но официальный SAQ остается отдельной AVX512/Linux проверкой.

Exp 8 формализовал отдельную search-oriented objective: не reconstruction MSE, а resolution capacity / occupancy. Первый прогон подтверждает, что PCA failure виден как density collapse: на BGE/E5 PCA имеет заметно более crowded 8-bit marginal cells и резко худший Recall@8. Hadamard не является буквальным победителем каждой occupancy-метрики против none/random, но стабильно избегает PCA-collapse и сохраняет почти идеальный Recall@8.

---

## Эксперимент 0: GloVe, ранговая корреляция prefix/MSB distance

**Цель:** проверить, коррелирует ли расстояние по старшим битам TurboQuant-кодов с истинным cosine rank.

**Данные и конфигурация:**

- Dataset: `olanokhin/glove-6b-200d-vectors`
- Corpus: `25,000`
- Queries: `500`
- Dim: `200`
- Hadamard encoded dim: `256`
- Top-k: `10`

**Полученные данные:**

| Bits | Spearman mean | Spearman std |
|---:|---:|---:|
| 1 | 0.7214 | 0.0324 |
| 2 | 0.8413 | 0.0213 |
| 3 | 0.8825 | 0.0168 |
| 4 | 0.8952 | 0.0155 |
| 5 | 0.8986 | 0.0151 |
| 6 | 0.8994 | 0.0150 |
| 7 | 0.8996 | 0.0150 |
| 8 | 0.8997 | 0.0150 |

**Выводы:**

Даже 1 бит дает сильный ранговый сигнал (`rho=0.7214`). После 3-4 бит корреляция почти насыщается (`rho≈0.89`), то есть ранние bit-plane префиксы уже несут большую часть полезной информации для ранжирования.

Артефакты: `experiments/results/experiment0_spearman.csv`, `experiments/results/experiment0_summary.json`.

---

## Эксперимент 1: GloVe, баланс битов после Hadamard + Lloyd-Max

**Цель:** проверить, не деградируют ли старшие биты в перекошенные признаки, где почти все значения равны 0 или 1.

**Полученные данные:**

| Bit position | P(bit=1) | Balanced |
|---:|---:|:---|
| 1 | 0.4996 | true |
| 2 | 0.5001 | true |
| 3 | 0.5016 | true |
| 4 | 0.4988 | true |
| 5 | 0.5006 | true |
| 6 | 0.4984 | true |
| 7 | 0.4998 | true |
| 8 | 0.5000 | true |

**Выводы:**

Hadamard rotation + Lloyd-Max дает почти идеально сбалансированные битовые плоскости. Это важно, потому что каждый следующий бит реально делит пространство, а не добавляет почти пустой признак.

Артефакт: `experiments/results/experiment0_bit_balance.csv`.

---

## Эксперимент 2: GloVe, deterministic beam pruning

**Цель:** проверить, сколько кандидатов можно отсечь после каждого bit-plane без потери истинного Top-10.

**Полученные данные:**

| Bits | Avg survivors | Corpus coverage | True Top-10 retention |
|---:|---:|---:|---:|
| 1 | 12,500 | 50.000% | 100.0% |
| 2 | 6,250 | 25.000% | 100.0% |
| 3 | 3,125 | 12.500% | 100.0% |
| 4 | 1,562 | 6.248% | 100.0% |
| 5 | 781 | 3.124% | 100.0% |
| 6 | 390 | 1.560% | 100.0% |
| 7 | 195 | 0.780% | 100.0% |
| 8 | 97 | 0.388% | 100.0% |

**Выводы:**

Ключевой headline результата: `100%` Top-10 retention при `0.388%` покрытия корпуса на 8 битах. Это подтвердило базовую гипотезу Progressive Bit-Plane Search: можно агрессивно сужать beam, не теряя истинных соседей на данном масштабе.

Артефакты: `experiments/results/experiment0_pruning.csv`, `experiments/results/experiment0_results.png`.

---

## Эксперимент 3: BGE-small rotation stress test

**Цель:** проверить, сохраняется ли эффект на современной анизотропной embedding-модели и сравнить вращения: none, random, PCA, Hadamard.

**Данные и конфигурация:**

- Model: `BAAI/bge-small-en-v1.5`
- Source text: `wikimedia/wikipedia/20231101.en`
- Corpus: `25,000`
- Queries: `500`
- Dim: `384`
- Hadamard encoded dim: `512`

**Полученные данные:**

| Rotation | Enc dim | Bit-1 rho | Bit-4 rho | Bit-8 rho | Bit-1 balance | TopK@8 retained | Exit median |
|:---|---:|---:|---:|---:|---:|---:|---:|
| none | 384 | 0.6922 | 0.9116 | 0.9147 | 0.5000 | 99.75% | 5.0 |
| random | 384 | 0.7181 | 0.9312 | 0.9361 | 0.5020 | 100.00% | 5.0 |
| PCA | 384 | 0.4138 | 0.5910 | 0.5970 | 0.5011 | 80.85% | 6.0 |
| Hadamard | 512 | 0.7607 | 0.9469 | 0.9507 | 0.5015 | 99.95% | 6.0 |

**Ключевые дельты:**

| Delta | Value |
|:---|---:|
| Hadamard - PCA, Bit-1 rho | +0.3469 |
| Hadamard - Random, Bit-1 rho | +0.0426 |
| Hadamard - None, Bit-1 rho | +0.0685 |

**Выводы:**

BGE подтвердил, что PCA плохо подходит для progressive bit-plane funnel: низкая ранняя корреляция и заметная потеря TopK retention. Hadamard оказался лучшим по Bit-1 rho и почти идеальным по TopK@8 retention.

Артефакты: `experiments/results/phase2a_bge_results.json`, `experiments/results/phase2a_bge_summary.csv`, `experiments/results/phase2a_bge_results.png`.

---

## Эксперимент 4: E5 воспроизводимость + Faiss OPQ/PQ baseline

**Цель:** закрыть два вопроса ревьюера:

1. Проверить воспроизводимость на другой embedding family.
2. Проверить, не "возвращает ли OPQ PCA в игру".

**Данные и конфигурация:**

- Model: `intfloat/e5-small-v2`
- Source text: `wikimedia/wikipedia/20231101.en`
- Corpus: `25,000`
- Queries: `500`
- Dim: `384`
- Hadamard encoded dim: `512`
- OPQ/PQ: `M=48`, `8 bits/subquantizer`, `48 bytes/vector`

**Полученные данные:**

| Method | Kind | Enc dim | Bit-1 rho | Bit-4 rho | Bit-8 / OPQ rho | TopK@8 / Recall | Exit median |
|:---|:---|---:|---:|---:|---:|---:|---:|
| none | rotation | 384 | 0.5713 | 0.9135 | 0.9238 | 99.00% | 6.0 |
| random | rotation | 384 | 0.6041 | 0.9116 | 0.9209 | 98.90% | 7.0 |
| PCA | rotation | 384 | 0.3740 | 0.5572 | 0.5625 | 64.35% | 6.0 |
| Hadamard | rotation | 512 | 0.6294 | 0.9306 | 0.9389 | 99.60% | 6.0 |
| Faiss OPQ/PQ | baseline | 384 | n/a | n/a | 0.9135 | 51.60% | n/a |

**Ключевые дельты:**

| Delta | Value |
|:---|---:|
| Hadamard - PCA, Bit-1 rho | +0.2554 |
| Hadamard - Random, Bit-1 rho | +0.0253 |
| OPQ/PQ Recall - Hadamard Bit-8 retention | -48.00 pp |

**Выводы:**

E5 подтвердил качественный результат BGE: PCA снова резко слабее random/Hadamard. OPQ/PQ не опроверг гипотезу: несмотря на высокий Spearman по reconstructed distance, Recall@10 у OPQ/PQ составил только `51.60%`, сильно ниже `99.60%` у Hadamard bit-plane retention.

Артефакты: `experiments/results/phase2b_e5_opq_results.json`, `experiments/results/phase2b_e5_opq_summary.csv`, `experiments/results/phase2b_e5_opq_results.png`.

---

## Эксперимент 5: Voronoi-local Hadamard, первая реализация

**Цель:** проверить идею ревьюера: локальная Voronoi-нормализация через residuals должна сделать данные внутри ячейки более изотропными, поднять Bit-1 rho и позволить раньше отсекать кандидатов.

**Метод:**

- Faiss k-means по корпусу.
- Для каждого вектора внутри ячейки кодируется residual: `x - centroid`.
- Для каждой ячейки обучается отдельный Hadamard sign pattern и отдельный 8-bit Lloyd-Max codebook.
- Query ищет ближайшие `M` centroids и запускает локальный bit-plane pruning внутри выбранных ячеек.

### 5.1 Fixed Voronoi v1: k=100

**Полученные данные:**

| Config | Global Bit-1 rho | Local Bit-1 rho | Local Bit-4 rho | Coarse recall | Recall@8 | Candidates@Bit3 probe | Candidates@Bit3 N | Exit median |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| k100 M4 shift2 | 0.6294 | 0.6699 | 0.8930 | 59.50% | 55.00% | 3.67% | 0.17% | 5.0 |
| k100 M16 shift2 | 0.6294 | 0.6622 | 0.8839 | 87.80% | 82.05% | 3.88% | 0.66% | 5.0 |
| k100 M32 shift2 | 0.6294 | 0.6485 | 0.8752 | 95.80% | 89.75% | 3.97% | 1.32% | 5.0 |
| k100 M32 shift0 | 0.6294 | 0.6485 | 0.8752 | 95.80% | 92.65% | 12.66% | 4.22% | 5.0 |
| k100 M64 shift0 | 0.6294 | 0.6358 | 0.8659 | 99.50% | 96.35% | 12.66% | 8.25% | 5.0 |
| k50 M32 shift0 | 0.6294 | 0.6322 | 0.8702 | 99.55% | 94.55% | 12.58% | 8.49% | 5.0 |

**Выводы:**

Voronoi-local дает агрессивное сокращение кандидатов, но простая nearest-centroid схема теряет recall на границах ячеек. Когда `M` увеличивается и coarse recall становится высоким, локальный bit-plane код все равно не возвращает Recall@8 к уровню глобального Hadamard.

### 5.2 Grid ревьюера: k={128,256,512}, M={1,4}

**Цель:** проверить, существует ли масштаб Voronoi-ячеек, где локальный Bit-1 rho становится на `0.10+` выше глобального.

**Полученные данные:**

| k | M | Global Bit-1 rho | Local Bit-1 rho | Delta | Local Bit-4 rho | Coarse recall | Recall@8 | Candidates@Bit3 probe | Candidates@Bit3 N | Exit median |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 0.6294 | 0.6912 | +0.0618 | 0.9001 | 27.55% | 24.35% | 4.63% | 0.04% | 5.0 |
| 128 | 4 | 0.6294 | 0.6755 | +0.0461 | 0.8923 | 57.50% | 52.70% | 4.60% | 0.16% | 5.0 |
| 256 | 1 | 0.6294 | 0.6740 | +0.0446 | 0.8950 | 20.25% | 17.40% | 9.45% | 0.04% | 4.0 |
| 256 | 4 | 0.6294 | 0.6798 | +0.0504 | 0.8915 | 47.55% | 42.90% | 9.31% | 0.16% | 5.0 |
| 512 | 1 | 0.6294 | 0.6699 | +0.0406 | 0.8869 | 20.10% | 17.00% | 22.35% | 0.04% | 4.0 |
| 512 | 4 | 0.6294 | 0.6685 | +0.0391 | 0.8861 | 39.80% | 35.10% | 19.95% | 0.16% | 5.0 |

**Выводы:**

Критерий ревьюера не достигнут: лучший прирост Bit-1 rho составил `+0.0618`, а не `+0.10`. Увеличение `k` делает ячейки мельче, но не повышает rho до ожидаемых `0.75-0.80`; при этом boundary recall становится хуже. Увеличение `M` лечит границы, но размывает локальность.

Текущая прямолинейная версия Voronoi-local Hadamard не validated. Нужна следующая архитектурная итерация: adaptive multi-probe и cell-level bound/scoring, где ячейки отсекаются по coarse + prefix evidence, а не сканируются фиксированным `M`.

Артефакты: `experiments/results/experiment5_voronoi_tq_results.json`, `experiments/results/experiment5_grid/summary.csv`, `experiments/results/experiment5_grid/*/experiment5_voronoi_tq_results.json`.

---

## Эксперимент 6: Query-adaptive early exit distribution

**Цель:** проверить, на какой глубине bit-plane для каждой query стабилизируется Top-K, и существует ли bimodal-распределение вида "простые запросы выходят на 2-3 битах, сложные доходят до 7-8".

**Данные и конфигурация:**

- GloVe Hadamard
- BGE Hadamard и PCA
- E5 Hadamard и PCA
- Corpus: `25,000`
- Queries: `500`
- Top-k: `10`

**Определения exit:**

- `stability`: практическое определение из черновика; exit, когда Top-K совпал с предыдущим bit depth.
- `final_stable`: более строгое определение; первый bit, начиная с которого Top-K совпадает с final 8-bit Top-K до конца.
- `true_topk`: oracle-метрика; первый bit, где beam еще содержит весь true Top-K.

### 6.1 Stability-based exit

| Dataset | Rotation | Mean bits | Median | P90 | P99 | Savings | Bimodal |
|:---|:---|---:|---:|---:|---:|---:|:---|
| GloVe | Hadamard | 5.19 | 5.0 | 7.0 | 8.0 | 35.1% | false |
| BGE | Hadamard | 5.88 | 6.0 | 8.0 | 8.0 | 26.5% | false |
| E5 | Hadamard | 6.46 | 6.5 | 8.0 | 8.0 | 19.2% | false |
| BGE | PCA | 6.38 | 6.0 | 8.0 | 8.0 | 20.3% | false |
| E5 | PCA | 6.48 | 7.0 | 8.0 | 8.0 | 18.9% | false |

### 6.2 Final-stable exit

| Dataset | Rotation | Mean bits | Median | P90 | P99 | Savings | Bimodal |
|:---|:---|---:|---:|---:|---:|---:|:---|
| GloVe | Hadamard | 4.91 | 5.0 | 7.0 | 8.0 | 38.6% | false |
| BGE | Hadamard | 5.66 | 6.0 | 8.0 | 8.0 | 29.2% | false |
| E5 | Hadamard | 6.22 | 6.0 | 8.0 | 8.0 | 22.3% | false |
| BGE | PCA | 6.12 | 6.0 | 8.0 | 8.0 | 23.6% | false |
| E5 | PCA | 6.20 | 6.0 | 8.0 | 8.0 | 22.5% | false |

### 6.3 True-topk oracle exit

| Dataset | Rotation | Mean bits | Median | P90 | P99 | Savings | Bimodal |
|:---|:---|---:|---:|---:|---:|---:|:---|
| GloVe | Hadamard | 1.00 | 1.0 | 1.0 | 1.0 | 87.5% | false |
| BGE | Hadamard | 1.00 | 1.0 | 1.0 | 1.0 | 87.5% | false |
| E5 | Hadamard | 1.07 | 1.0 | 1.0 | 1.1 | 86.6% | false |
| BGE | PCA | 1.35 | 1.0 | 1.0 | 8.0 | 83.1% | false |
| E5 | PCA | 1.92 | 1.0 | 8.0 | 8.0 | 76.0% | true |

**Выводы:**

Главная гипотеза о bimodal practical early-exit distribution не подтвердилась. Для `stability` и `final_stable` все конфигурации имеют плавное распределение с центром примерно на 5-7 битах, без сильного split на "легкие 2-3 bit" и "сложные 7-8 bit" запросы.

При этом practical compute savings все равно есть: `19-35%` для чернового stability definition и `22-39%` для строгого final-stable definition. GloVe стабилизируется раньше BGE/E5; E5 hardest.

`true_topk` показывает другое: oracle beam почти всегда сохраняет true Top-K уже после первого bit-plane, особенно на Hadamard. Это не practical stopping criterion, но важный сигнал: раннее pruning в среднем не теряет истинных соседей; проблема в том, как без oracle понять, что можно остановиться.

Артефакты: `experiments/results/experiment6_early_exit/exp6_early_exit_summary.csv`, `experiments/results/experiment6_early_exit/exp6_early_exit_stability_comparison.png`, `experiments/results/experiment6_early_exit/exp6_early_exit_final_stable_comparison.png`, `experiments/results/experiment6_early_exit/exp6_early_exit_true_topk_comparison.png`.

---

## Эксперимент 6B: Soft overlap early exit

**Цель:** проверить, не было ли exact set stability слишком строгим stopping rule. Вместо полного совпадения Top-K множеств проверяется мягкое перекрытие:

- `prev_overlap@tau`: exit на bit `b`, если `TopK_b` пересекается с `TopK_(b-1)` хотя бы на `tau`.
- `final_overlap@tau`: диагностический/oracle-like вариант, если `TopK_b` пересекается с финальным `TopK_8` хотя бы на `tau`.

**Данные и конфигурация:**

- Те же пять конфигураций, что в Experiment 6.
- Thresholds: `tau=0.8`, `tau=0.9`, `tau=1.0`.
- Corpus: `25,000`
- Queries: `500`
- Top-k: `10`

### 6B.1 Practical prev-overlap stopping

| Dataset | Rotation | Tau | Mean bits | Median | P90 | Savings | Avg overlap | Bimodal |
|:---|:---|---:|---:|---:|---:|---:|---:|:---|
| GloVe | Hadamard | 0.8 | 3.01 | 3.0 | 4.0 | 62.4% | 0.853 | false |
| BGE | Hadamard | 0.8 | 3.56 | 4.0 | 4.0 | 55.5% | 0.849 | false |
| E5 | Hadamard | 0.8 | 4.30 | 4.0 | 5.0 | 46.2% | 0.851 | false |
| BGE | PCA | 0.8 | 4.16 | 4.0 | 5.0 | 48.0% | 0.851 | false |
| E5 | PCA | 0.8 | 4.30 | 4.0 | 5.0 | 46.2% | 0.848 | false |
| GloVe | Hadamard | 0.9 | 3.70 | 4.0 | 5.0 | 53.8% | 0.924 | false |
| BGE | Hadamard | 0.9 | 4.34 | 4.0 | 6.0 | 45.8% | 0.922 | false |
| E5 | Hadamard | 0.9 | 5.08 | 5.0 | 6.0 | 36.5% | 0.925 | false |
| BGE | PCA | 0.9 | 4.91 | 5.0 | 6.0 | 38.6% | 0.922 | false |
| E5 | PCA | 0.9 | 5.09 | 5.0 | 6.0 | 36.4% | 0.924 | false |

### 6B.2 Diagnostic final-overlap stopping

| Dataset | Rotation | Tau | Mean bits | Median | P90 | Savings | Avg overlap | Bimodal |
|:---|:---|---:|---:|---:|---:|---:|---:|:---|
| GloVe | Hadamard | 0.8 | 2.12 | 2.0 | 3.0 | 73.5% | 0.853 | false |
| BGE | Hadamard | 0.8 | 2.75 | 3.0 | 4.0 | 65.6% | 0.849 | false |
| E5 | Hadamard | 0.8 | 3.52 | 4.0 | 4.0 | 56.0% | 0.843 | false |
| BGE | PCA | 0.8 | 3.34 | 3.0 | 4.0 | 58.2% | 0.841 | false |
| E5 | PCA | 0.8 | 3.50 | 3.5 | 4.0 | 56.2% | 0.841 | false |
| GloVe | Hadamard | 0.9 | 2.84 | 3.0 | 4.0 | 64.5% | 0.922 | false |
| BGE | Hadamard | 0.9 | 3.52 | 3.0 | 5.0 | 56.0% | 0.922 | false |
| E5 | Hadamard | 0.9 | 4.36 | 4.0 | 5.0 | 45.5% | 0.921 | false |
| BGE | PCA | 0.9 | 4.20 | 4.0 | 5.0 | 47.5% | 0.919 | false |
| E5 | PCA | 0.9 | 4.34 | 4.0 | 5.0 | 45.7% | 0.922 | false |

**Выводы:**

Мягкий stopping rule существенно повышает compute savings: practical `prev_overlap@0.9` дает `36-54%` экономии, а `prev_overlap@0.8` дает `46-62%`. Но bimodal distribution все равно не появляется. Распределение становится раньше и плотнее, но остается одномодальным.

Диагностический `final_overlap` показывает еще более ранний потенциальный exit, но это oracle-like метрика, потому что использует финальный `TopK_8`. Она полезна для анализа, но не является deployable stopping rule.

Главный нарратив после Exp 6B: "killer bimodal figure" не подтвердился даже при мягком overlap stopping. Зато сохраняется более глубокий вывод: геометрия содержит правильных соседей очень рано, а открытая проблема - научиться надежно оценивать confidence/stopping без oracle.

Артефакты: `experiments/results/experiment6_soft_exit/exp6b_soft_exit_summary.csv`, `experiments/results/experiment6_soft_exit/exp6b_prev_overlap_tau0p9_comparison.png`, `experiments/results/experiment6_soft_exit/exp6b_final_overlap_tau0p9_comparison.png`.

---

## Эксперимент 7: SAQ/CAQ related-work baseline

**Цель:** проверить, не объясняется ли эффект Hadamard TQ уже известной SAQ/CAQ-style PCA scalar quantization идеей, и получить прямой competitor baseline для BGE/E5.

**Важное ограничение методологии:**

- Official SAQ artifact was not run in this Python-only phase: status `not_run_avx512_required`. A later official SAQ C++ artifact run is documented in `paper/main.pdf` and `experiments/results/official_saq/`.
- Использован portable `CAQ_reimpl_equal8`: PCA rotation + scalar quantization + progressive prefix distance.
- При равном бюджете `dim*8` allocation неизбежно насыщается: `min=8`, `max=8`, `mean=8.00`, `sum=3072`.
- Поэтому это честный PCA/uniform-scalar competitor baseline, а не official SAQ и не полноценный DP-CAQ under compression.

**Данные и конфигурация:**

- BGE cache: `experiments/results/phase2a_bge_vectors.npy`
- E5 cache: `experiments/results/phase2b_e5_vectors.npy`
- Corpus: `25,000`
- Queries: `500`
- Dim: `384`
- Top-k: `10`

### 7.1 BGE: Hadamard TQ vs CAQ_reimpl_equal8

| Bits | Hadamard rho | CAQ rho | Delta rho | Hadamard TopK | CAQ TopK |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.7607 | 0.3218 | +0.4389 | 100.00% | 99.25% |
| 2 | 0.8945 | 0.3982 | +0.4962 | 100.00% | 97.95% |
| 3 | 0.9352 | 0.4423 | +0.4929 | 100.00% | 96.85% |
| 4 | 0.9469 | 0.4602 | +0.4868 | 100.00% | 94.20% |
| 5 | 0.9499 | 0.4651 | +0.4849 | 100.00% | 90.00% |
| 6 | 0.9506 | 0.4663 | +0.4842 | 100.00% | 82.85% |
| 7 | 0.9507 | 0.4667 | +0.4840 | 100.00% | 73.80% |
| 8 | 0.9507 | 0.4668 | +0.4840 | 99.95% | 63.20% |

### 7.2 E5: Hadamard TQ vs CAQ_reimpl_equal8

| Bits | Hadamard rho | CAQ rho | Delta rho | Hadamard TopK | CAQ TopK |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6294 | 0.3134 | +0.3160 | 99.95% | 98.80% |
| 2 | 0.8313 | 0.3809 | +0.4504 | 99.95% | 96.50% |
| 3 | 0.9067 | 0.4217 | +0.4851 | 99.95% | 93.80% |
| 4 | 0.9306 | 0.4413 | +0.4894 | 99.95% | 89.95% |
| 5 | 0.9370 | 0.4464 | +0.4906 | 99.95% | 82.00% |
| 6 | 0.9385 | 0.4478 | +0.4907 | 99.95% | 71.95% |
| 7 | 0.9388 | 0.4482 | +0.4907 | 99.85% | 60.20% |
| 8 | 0.9389 | 0.4483 | +0.4906 | 99.60% | 49.15% |

**Выводы:**

Hadamard TQ имеет крупный отрыв по ранговой корреляции против `CAQ_reimpl_equal8`: Bit-1 delta составляет `+0.4389` на BGE и `+0.3160` на E5, средний Bit-1 delta `+0.3775`. Это поддерживает интерпретацию, что главный вклад дает не просто PCA scalar coding, а именно rotation-to-isotropy / Hadamard-style mixing перед progressive MSB distance.

Но результат нельзя формулировать как "Hadamard победил официальный SAQ": official artifact не запускался, а equal-storage CAQ-style baseline вырождается в uniform 8-bit scalar allocation. Корректная формулировка: Hadamard TQ strongly beats a portable PCA/uniform-scalar CAQ-style baseline under equal `dim*8` storage.

Артефакты: `experiments/experiment7_saq_comparison.py`, `experiments/results/experiment7_saq_comparison/exp7_saq_comparison_summary.csv`, `experiments/results/experiment7_saq_comparison/exp7_saq_comparison_bge.json`, `experiments/results/experiment7_saq_comparison/exp7_saq_comparison_e5.json`, `experiments/results/experiment7_saq_comparison/exp7_saq_comparison.png`.

---

## Эксперимент 8: Information density / resolution capacity

**Цель:** отделить objective для поиска от objective для reconstruction. SAQ/CAQ-style методы минимизируют `E[||x - decode(encode(x))||²]`; для progressive search более прямой критерий - сколько векторов конкурирует внутри quantization cells и как эта crowding/occupancy связана с recall.

**Новые метрики:**

- `marginal_bit8_conditional_mean`: средняя заполненность non-empty 8-bit scalar bins по измерениям.
- `marginal_bit8_max_occupancy`: средний максимум occupancy по измерениям.
- `marginal_bit8_gini`: неравномерность 1D occupancy.
- `joint_bit1_conditional_mean`: заполненность non-empty joint sketch cells на 12 sampled dimensions при 1 prefix bit.
- `final_recall_mean`: Recall@10 после progressive pruning до 8 bits на `200` sampled queries.

**Методологическая оговорка:** полная high-dimensional cell occupancy не перечислима практически, поэтому Exp 8 использует две tractable диагностики: marginal 1D occupancy и joint sketch occupancy. Это уже useful geometric criterion, но следующий вариант должен стабилизировать выбор sketch dimensions и добавить confidence intervals.

**Данные и конфигурация:**

- GloVe cache: `experiments/results/experiment6_glove_vectors.npy`
- BGE cache: `experiments/results/phase2a_bge_vectors.npy`
- E5 cache: `experiments/results/phase2b_e5_vectors.npy`
- Corpus: `25,000`
- Queries: `500`
- Prune queries: `200`
- Rotations: none, random, PCA, Hadamard

### 8.1 Headline density table

| Dataset | Rotation | Marginal cond | Marginal max | Marginal Gini | Joint bit1 cond | Joint bit1 max | Recall@8 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| GloVe | none | 98.39 | 188.0 | 0.1175 | 6.19 | 33 | 99.95% |
| GloVe | random | 97.67 | 181.5 | 0.1345 | 6.45 | 137 | 99.95% |
| GloVe | PCA | 113.65 | 289.0 | 0.3435 | 8.29 | 40 | 97.80% |
| GloVe | Hadamard | 97.68 | 180.9 | 0.1386 | 6.32 | 71 | 100.00% |
| BGE | none | 140.83 | 407.6 | 0.2523 | 7.12 | 81 | 99.85% |
| BGE | random | 100.35 | 311.0 | 0.3567 | 18.45 | 528 | 100.00% |
| BGE | PCA | 190.11 | 575.9 | 0.4676 | 30.83 | 1896 | 79.45% |
| BGE | Hadamard | 100.18 | 304.8 | 0.3588 | 11.90 | 463 | 99.80% |
| E5 | none | 130.30 | 504.6 | 0.5604 | 33.20 | 2006 | 98.90% |
| E5 | random | 129.18 | 527.7 | 0.5452 | 105.04 | 3276 | 99.20% |
| E5 | PCA | 382.02 | 886.2 | 0.4658 | 42.66 | 1557 | 66.10% |
| E5 | Hadamard | 123.95 | 473.5 | 0.5536 | 38.76 | 1625 | 99.55% |

**Выводы:**

Самый сильный подтвержденный вывод: PCA failure теперь виден не только как низкий Spearman/Recall, но и как resolution failure. На BGE PCA имеет `marginal_cond=190.11` против `100.18` у Hadamard и Recall@8 `79.45%` против `99.80%`. На E5 PCA имеет `marginal_cond=382.02` против `123.95` у Hadamard и Recall@8 `66.10%` против `99.55%`.

Это поддерживает narrative "reconstruction objective is not enough for progressive ANN": search нуждается в resolution capacity criterion. Однако claim нужно формулировать аккуратно: Hadamard не всегда минимизирует каждую raw occupancy metric против none/random, особенно в joint sketch view. Более точная формулировка: Hadamard/rotation-to-isotropy prevents PCA-style occupancy collapse while preserving near-perfect progressive pruning recall.

Артефакты: `experiments/experiment8_density.py`, `experiments/results/experiment8_density/exp8_density_summary.csv`, `experiments/results/experiment8_density/exp8_glove_density.json`, `experiments/results/experiment8_density/exp8_bge_density.json`, `experiments/results/experiment8_density/exp8_e5_density.json`, `experiments/results/experiment8_density/exp8_glove_density.png`, `experiments/results/experiment8_density/exp8_bge_density.png`, `experiments/results/experiment8_density/exp8_e5_density.png`.

---

## Эксперимент 8B: Recall vs occupancy diagnostic stress test

**Цель:** построить диагностическую кривую `conditional occupancy -> Recall@10` и найти формальное колено/inflection point. В отличие от Exp 8, здесь occupancy pressure создается через corpus-size sweep: `N={500,1000,2000,3000,5000,8000,12000,16000,20000,25000}`.

**Важная методологическая поправка:** proportional beam (`N/256` survivors at 8 bits) не является degradation curve, потому что compute budget растет вместе с `N`. Fixed top-100 тоже оказался diagnostic stress test, а не чистый bit-depth criterion: абсолютный budget меняет долю корпуса при разных `N`, что создает valley artifact. Поэтому Exp 8B больше не является главным доказательством; главный cleaner experiment теперь Exp 8C.

**Конфигурация:**

- Datasets: BGE, E5
- Rotations: Hadamard, PCA
- Queries: `200`
- Candidate budget: `100`
- Rotation/codebook: fit once on max corpus `25,000`, затем применяются prefix-subsets по `N`
- Knee heuristic: maximum normalized distance from first-to-last curve chord

### 8B.1 Knee summary

| Dataset | Rotation | Knee cond | Knee recall | Knee N | Final cond @25k | Final Recall@100 |
|:---|:---|---:|---:|---:|---:|---:|
| BGE | Hadamard | 20.6 | 1.000 | 5,000 | 99.6 | 99.95% |
| BGE | PCA | 74.9 | 0.736 | 12,000 | 152.1 | 82.25% |
| E5 | Hadamard | 61.9 | 0.997 | 12,000 | 123.0 | 99.80% |
| E5 | PCA | 294.4 | 0.547 | 12,000 | 606.9 | 65.95% |

### 8B.2 Full sweep highlights

| Dataset | Rotation | N=500 Recall@100 | N=5k Recall@100 | N=12k Recall@100 | N=25k Recall@100 |
|:---|:---|---:|---:|---:|---:|
| BGE | Hadamard | 100.00% | 99.95% | 100.00% | 99.95% |
| BGE | PCA | 83.95% | 75.10% | 73.60% | 82.25% |
| E5 | Hadamard | 100.00% | 99.90% | 99.70% | 99.80% |
| E5 | PCA | 76.75% | 61.05% | 54.75% | 65.95% |

**Выводы:**

Классическая “монотонная деградация” не получилась буквально: PCA curves имеют valley/inflection и частично восстанавливаются на самых больших `N`. Но главный resolution result стал сильнее и чище: Hadamard остается почти плоским около `100%` Recall@100 на всей occupancy sweep, тогда как PCA уходит в глубокую low-recall область. На E5 разрыв в valley достигает примерно `99.70% - 54.75% = 44.95 pp`, а на full `25k` остается `99.80% - 65.95% = 33.85 pp`.

Правильная paper-safe формулировка: fixed-budget recall vs occupancy exposes a PCA resolution-saturation valley, while Hadamard remains stable across a 30x corpus-size sweep. Колено следует интерпретировать не как универсальный monotonic threshold, а как empirical inflection/valley point для выбранного budget, dataset и quantizer.

Артефакты: `experiments/experiment8b_knee.py`, `experiments/results/experiment8_density/exp8b_knee_summary.csv`, `experiments/results/experiment8_density/exp8b_bge_knee.json`, `experiments/results/experiment8_density/exp8b_e5_knee.json`, `experiments/results/experiment8_density/exp8b_recall_vs_occupancy_knee.png`.

---

## Эксперимент 8C: Fixed-sketch voxel saturation

**Цель:** проверить cleaner resolution objective без изменения `N`: фиксируем corpus `25,000`, фиксируем quantizer per rotation, затем меняем только `prefix_bits=1..8`. Это напрямую меняет размер coarse voxel и показывает, насколько true Top-10 co-locates with query inside the same voxel.

**Voxel definition:**

- Voxel = exact joint prefix cell over fixed sketch dimensions.
- `sketch_dims` выбираются один раз per dataset через `seed=0`.
- Hadamard и PCA используют одинаковые `sketch_dims`.
- Default `sketch_dims=12` оказался слишком sparse для exact high-bit voxels: после 2-3 bits `zero_occupancy_pct` уходит к `100%`.
- Primary stable run использует fallback `sketch_dims=2`, fixed dims `[244, 325]`, чтобы получить meaningful sweep через все `1..8` bits.

**Метрики:**

- `mean_occupancy`: средняя заполненность query voxel.
- `zero_occupancy_pct`: доля queries, чей exact voxel пуст.
- `neighbor_recall_in_voxel`: доля true Top-10, попавшая в query voxel.
- `voxel_precision_nonzero`: `true_neighbors_in_voxel / voxel_occupancy` только для non-empty voxels.
- `stable`: `zero_occupancy_pct <= 50%`.

### 8C.1 BGE stable 2D sketch

| Bits | Had occ | Had recall-in-voxel | Had precision | PCA occ | PCA recall-in-voxel | PCA precision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12,357.80 | 64.20% | 0.0006 | 8,190.29 | 41.58% | 0.0005 |
| 2 | 4,223.27 | 28.22% | 0.0009 | 2,125.46 | 13.24% | 0.0006 |
| 3 | 1,199.70 | 9.62% | 0.0009 | 537.10 | 3.96% | 0.0007 |
| 4 | 309.28 | 2.94% | 0.0011 | 136.27 | 1.02% | 0.0007 |
| 5 | 79.04 | 0.92% | 0.0022 | 35.55 | 0.30% | 0.0007 |
| 6 | 20.88 | 0.32% | 0.0057 | 9.18 | 0.10% | 0.0012 |
| 7 | 5.29 | 0.08% | 0.0014 | 2.31 | 0.02% | 0.0005 |
| 8 | 1.28 | 0.02% | 0.0017 | 0.59 | 0.00% | 0.0000 |

### 8C.2 E5 stable 2D sketch

| Bits | Had occ | Had recall-in-voxel | Had precision | PCA occ | PCA recall-in-voxel | PCA precision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23,022.72 | 92.50% | 0.0005 | 6,341.68 | 34.48% | 0.0005 |
| 2 | 12,778.00 | 58.34% | 0.0007 | 1,704.39 | 11.30% | 0.0007 |
| 3 | 4,344.35 | 22.02% | 0.0008 | 450.18 | 3.06% | 0.0008 |
| 4 | 1,241.14 | 7.22% | 0.0007 | 118.09 | 0.92% | 0.0011 |
| 5 | 349.14 | 2.00% | 0.0005 | 30.26 | 0.24% | 0.0008 |
| 6 | 92.52 | 0.70% | 0.0006 | 7.47 | 0.06% | 0.0009 |
| 7 | 23.45 | 0.22% | 0.0011 | 1.97 | 0.02% | 0.0003 |
| 8 | 5.91 | 0.04% | 0.0004 | 0.49 | 0.00% | 0.0000 |

**Выводы:**

Exp 8C подтверждает cleaner version of resolution story, но с важной точностью: strongest metric is not raw precision, а **true-neighbor co-location / recall inside the query voxel**. Precision is tiny and noisy because even 2D coarse voxels contain many unrelated vectors at low bits and become sparse at high bits.

Hadamard consistently co-locates more true neighbors with the query than PCA at the same prefix depth. На E5 при `bits=2` Hadamard сохраняет `58.34%` true Top-10 inside query voxel против `11.30%` у PCA; на BGE `28.22%` против `13.24%`. Это поддерживает paper claim: rotation-to-isotropy creates coarse cells that are more search-aligned, while PCA voxels lose true neighbors much earlier.

Ограничение: exact joint voxels with `sketch_dims=12` are too sparse for 25k; stable 8-bit sweep needs lower-dimensional sketch (`2D`) or a radius/neighborhood voxel definition. Следующая reviewer-grade версия должна добавить multiple sketch seeds and maybe radius-1 voxel neighborhoods.

Артефакты: `experiments/experiment8c_voxel_saturation.py`, `experiments/results/experiment8_density/exp8c_voxel_saturation_summary.csv`, `experiments/results/experiment8_density/exp8c_bge_voxel_saturation.json`, `experiments/results/experiment8_density/exp8c_e5_voxel_saturation.json`, `experiments/results/experiment8_density/exp8c_voxel_saturation.png`.

---

## Текущее состояние гипотез

| Hypothesis | Status | Evidence |
|:---|:---|:---|
| Global Hadamard + Lloyd-Max дает полезные ранние bit-plane префиксы | validated | GloVe Bit-1 rho `0.7214`, BGE Hadamard Bit-1 rho `0.7607`, E5 Hadamard Bit-1 rho `0.6294` |
| Bit-plane pruning может резко сокращать кандидатов | validated | GloVe: `100%` Top-10 retention при `0.388%` corpus coverage на 8 битах |
| PCA проигрывает random/Hadamard на анизотропных embeddings | validated | BGE PCA TopK@8 `80.85%`, E5 PCA TopK@8 `64.35%` |
| OPQ/PQ опровергает Hadamard result | not supported | E5 OPQ/PQ Recall@10 `51.60%` против Hadamard `99.60%` |
| Простая Voronoi-local Hadamard схема дает +0.10 Bit-1 rho | not validated | Лучший delta в grid: `+0.0618` |
| Fixed-M Voronoi probing решает boundary problem | not validated | При `M=4` coarse recall остается `39.80-57.50%` для `k=128..512` |
| Practical query exit distribution является bimodal | not validated | Exp 6: `stability` и `final_stable` bimodal=false для всех GloVe/BGE/E5 configs |
| Soft overlap stopping восстанавливает bimodal figure | not validated | Exp 6B: `prev_overlap@0.8/0.9` и `final_overlap@0.8/0.9` bimodal=false для всех configs |
| Oracle beam сохраняет true Top-K очень рано | supported | Exp 6 true-topk mean bits: GloVe `1.00`, BGE Hadamard `1.00`, E5 Hadamard `1.07` |
| Hadamard эффект объясняется PCA scalar CAQ-style baseline | not supported | Exp 7 `CAQ_reimpl_equal8`: Bit-1 delta Hadamard-CAQ `+0.4389` BGE, `+0.3160` E5 |
| Hadamard TQ beats the official SAQ artifact | not tested in this Python phase | Official SAQ status in this phase: `not_run_avx512_required`; Exp 7 baseline is portable PCA/uniform-scalar reimplementation only. Official artifact results were added later. |
| Reconstruction MSE является достаточной objective для progressive search | not supported | Exp 8: PCA shows density collapse and low Recall@8 despite being a standard reconstruction-oriented axis choice |
| Conditional occupancy can be used as a geometric criterion for bit-depth/config selection | supported, needs refinement | Exp 8/8B/8C produce measurable occupancy/recall/co-location curves; next version needs multiple sketch seeds and radius-neighborhood voxels |
| Hadamard uniquely minimizes every occupancy metric | not supported | Exp 8: Hadamard prevents PCA-collapse and preserves recall, but none/random can match or beat individual raw occupancy metrics |
| Recall vs occupancy degradation is monotonic | not supported | Exp 8B PCA curves show valley/inflection and partial recovery, not strict monotonic decay |
| Hadamard is stable under fixed-budget occupancy pressure | validated | Exp 8B: Hadamard Recall@100 remains `99.8-100.0%` on BGE/E5 from `N=500` to `25k` |
| Hadamard voxels co-locate true neighbors better than PCA voxels | supported | Exp 8C 2D fixed sketch: E5 bits=2 recall-in-voxel `58.34%` vs PCA `11.30%`; BGE bits=2 `28.22%` vs `13.24%` |
| 12D exact sketch voxels are usable through 8 bits at N=25k | not supported | Exp 8C smoke: `sketch_dims=12` reaches `zero_occupancy_pct=100%` after 2-3 bits |

## Следующая итерация

Следующий эксперимент должен усилить Exp 8 до reviewer-grade resolution objective, проверить official SAQ/DP-CAQ на подходящей AVX512/Linux машине, либо перейти к adaptive Voronoi search:

1. Exp 8D: сделать voxel criterion устойчивым - multiple sketch seeds, bootstrap confidence intervals, radius-1 voxel neighborhoods, и сравнение с reconstruction MSE.
2. Official related-work path: запустить настоящий SAQ artifact и/или DP-CAQ under lower compression budgets, чтобы закрыть reviewer-grade comparison.
3. Voronoi path: считать coarse score для центроидов и локальный prefix score совместно.
4. Прерывать плохие ячейки по cell-level bound, а не фиксировать `M`.
5. Сравнить adaptive multi-probe против fixed `M=1/4/16/32`.
6. Отдельно измерять:
   - coarse recall ceiling,
   - conditional recall внутри выбранных ячеек,
   - cell rejection rate на 1-3 битах,
   - global Recall@10 после финального rerank.

Иными словами: Voronoi-local v1 дал полезный отрицательный результат. Он показал, что проблема не в том, что `k` плохо подобран, а в том, что boundary-aware routing должен быть частью метода, а не внешним параметром.
