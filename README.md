# Ridge CCA для statsmodels

Требования: [proposal](proposal/proposal_submitted.pdf) и
[комментарий преподавателя](proposal/feedback.md). Статус и оставшиеся работы:
[рабочий план](notes/project_plan_ru.md). Формулы и нормировки:
[методическая записка](notes/method_note_stage1_ru.md).

Изменён **сам CanCorr** в `statsmodels-checkout`, исходная ревизия
`295b96e65000793aeaf9a95fd7e97e73bace6557`. `.venv` использует editable install.
Переносимые изменения — [statsmodels.patch](statsmodels.patch), условия
распространения statsmodels — [LICENSES/statsmodels.txt](LICENSES/statsmodels.txt).
R и сторонние пакеты служат references/baselines и не добавляют runtime-зависимостей
расширению statsmodels.

```python
from statsmodels.multivariate.api import CanCorr, select_cancorr_penalty

selection = select_cancorr_penalty(
    y_train, x_train,
    [(a, b) for a in (0.01, 0.1, 1) for b in (0.01, 0.1, 1)],
    cv=5, standardize=True, rng=123,
)
x_scores, y_scores = selection.model.transform(x_test, y_test)
```

Пара штрафов означает `(alpha_x, alpha_y)`. Абсолютный штраф для каждой view:
`lambda = alpha * trace(S) / n_features`, где S оценивается после train preprocessing.
Means/scales и масштабы штрафов обучаются внутри каждого train fold.
`penalized_roots` — значения штрафной задачи, `cancorr` — Pearson correlations
train scores. При ridge они различаются. Нулевые штрафы с обычными defaults
сохраняют прежний расчёт CanCorr.

## Дизайн экспериментов, обновление 2026-12-16

Сравниваются исходный CanCorr, наш ridge с K-fold, sklearn CCA и PLSCanonical,
CCA-Zoo RidgeCCA, R CCA::rcc/cc и PMA::CCA. PMA решает отдельную sparse CCA
задачу. Numerical reference для ridge — настоящий R CCA::rcc на одинаково
обработанных данных и при одинаковых штрафах.

Ridge-реализации получают одинаковые folds и 25 пар alpha из
`{.001,.01,.1,1,10}`. R независимо выбирает пару с exact grid scorer, повторно
использующим fold SVD, и проверяет его против package fit. PMA подбирает
свои 25 пар L1 bounds из `{.25,.4,.6,.8,1}`. Критерий всех подборов — средняя
знаковая validation-корреляция **первой компоненты** по пяти внутренним folds.
После выбора модель обучается заново на всём соответствующем train.
CanCorr с фиксированными `(1,1)` служит контролем пользы подбора.

Все численные настройки, кроме размеров из proposal, — явно зафиксированные
решения эксперимента в [proposal.json](benchmarks/proposal.json).

### Синтетика

Размеры proposal: `(n,p,q)=(500,20,20), (50,100,100), (200,500,200)`.
Для каждого размера: нет связей, одна истинная корреляция .8, две (.8,.5),
по пять независимых повторений. Используется Gaussian latent-factor model:
пять направлений на блок, добавочная дисперсия каждого фактора 9, независимый
шум дисперсии 1. Корреляции латентных координат равны `rho*10/9`, поэтому
канонические корреляции наблюдаемых блоков точно равны заданным rho. В нулевом
сценарии сохраняется та же маргинальная факторная структура, факторы блоков
независимы. Генератор находится в `benchmarks/synthetic.py`, случайные числа
создаёт NumPy. Специального генератора CCA с заданными rho в закреплённом
checkout statsmodels не найдено.

Обучение использует полное n. Качество проекций вычисляется точно через известные
`Sigma_xx`, `Sigma_yy`, `Sigma_xy`, отдельно от train. Истинная ковариация не
доступна подбору штрафов. Principal angles показывают восстановление истинного
сигнального подпространства.

### Реальные данные

- **Nutrimouse**: 40 объектов, 120 gene features и 21 lipid feature.
  Внешняя 5-fold оценка, внутри каждого train новый 5-fold подбор.
- **TCGA breast, mRNA/miRNA**: 200 и 184 признака, опубликованные **150 train / 70 test**.
  Nested 5-fold проводится только на 150 train. Итоговая модель подбирает штрафы
  и обучается на этих 150 объектах, затем один раз оценивается на 70 исходных
  test-объектах. Метки подтипов не используются. Исходная нормализация и
  фильтрация авторами остаются ограничением набора.

UCI Multiple Features исключён из актуальных сравнений. Две его views описывают
одни изображения, а почти единичные корреляции слабо различают методы. Старые
реальные результаты сохранены локально в `reports/archive/implementation_2026-11-05/`.
Данные не выбирались по результатам новых test-корреляций.
[Источники и ограничения](data/README.md).

## Результаты факторной синтетики

Одна истинная корреляция .8. В таблице — точная популяционная корреляция
найденной первой пары, mean ± sample std по пяти независимым наборам.

| n, p, q | CanCorr ridge с подбором | sklearn CCA | CanCorr ridge (1,1) |
|---|---|---|---|
| 500, 20, 20 | .7871 ± .0025 | .7817 ± .0027 | .7864 ± .0037 |
| 50, 100, 100 | .6307 ± .0899 | .1064 ± .0993 | .6395 ± .0789 |
| 200, 500, 200 | .7365 ± .0101 | .0187 ± .0184 | .7201 ± .0112 |

При двух истинных связях (.8,.5) и (50,100,100) наш ridge даёт
(.6195 ± .1130, .3156 ± .1497), при (200,500,200) —
(.7197 ± .0493, .4132 ± .0602).

Рост восстановления при factor обусловлен структурой распределения данных.
В этом сценарии ridge превосходит sklearn CCA при p>n. Подбор штрафов не всегда
лучше контроля (1,1), в частности при n=50. У всех методов сохраняется разброс
между повторениями. Полные таблицы включают остальные baselines, все сценарии,
выбранные пары и Correctness.

## Результаты на реальных данных

Первая test-корреляция, mean ± sample std по пяти внешним folds:

| Данные | CanCorr ridge с подбором | sklearn CCA | CanCorr ridge (1,1) |
|---|---|---|---|
| Nutrimouse | .9468 ± .0416 | .6314 ± .2416 | .9074 ± .0262 |
| TCGA, только train=150 для nested CV | .9138 ± .0667 | .2402 ± .1325 | .9141 ± .0753 |

На опубликованном TCGA test=70 итоговые корреляции трёх пар нашего ridge:
**.9503, .6811, .8812**. У sklearn CCA: .2476, −.1055, .1653.
Это одна отдельная test-выборка, поэтому эти числа не имеют std по folds.
Выбраны штрафы **(1,1)**, результат совпал с фиксированным контролем.
Внешнее преимущество подбора над (1,1) на TCGA не установлено.
Связь остаётся сильной, но качество обычной CCA и регуляризованных методов
существенно различается. Окончательный split не менялся по результатам оценки.

Correctness относительно R пройден в **57/57** случаях. Максимальная relative
error roots — 3.8e-13, Pearson correlations — 1.2e-13. Независимый подбор R
выбрал ту же пару в 57/57 случаях. Нулевые штрафы точно воспроизвели исходный
CanCorr во всех 15 применимых случаях. Это подтверждает численную реализацию,
но не заменяет проверку значимости связей.

## Результаты и файлы

После `benchmarks.run_experiments` файлы появляются в `reports/implementation/`:

- `benchmark_tables.md` — полные таблицы методов и Correctness.
- `synthetic_summary.csv`, `synthetic_runs.csv` — mean/std и отдельные запуски,
  с обязательным полем `structure`.
- `real_summary.csv` — mean/std внешних folds, `real_runs.csv` — все fits.
- `real_holdout.csv` — отдельные test-корреляции TCGA на 70 объектах.
  Это одна test-выборка, std для неё не придумывается.
- `penalty_grid.csv` — все кандидаты, оценки внутренних folds, mean/std и выбор.
- `penalty_choices.csv` — выбранные пары, mean/std validation, разрыв до
  следующего кандидата и отметка границы сетки.
- `penalty_selection_summary.csv` — парные разности CV − fixed, раздельно
  по синтетической структуре, внешним folds и опубликованному test.
- `correctness.csv` — сверка с R, `runtime.csv` — время отдельно от чисел.
- `proposal_results.json` — подробные результаты, seeds, индексы, версии и hashes.

Простые PNG: `synthetic_correlations.png` и `penalty_frequencies_synthetic.png`
показывают факторную синтетику.
`real_correlations.png` и `penalty_cv_real.png` показывают внешние folds реальных
наборов. Красная рамка на CV grid отмечает выбранную пару.

**Mean ± std** — среднее и выборочное стандартное отклонение (ddof=1) по пяти
независимым синтетическим наборам или внешним folds. Это не standard error,
не доверительный интервал и не p-value. Обучающие части внешних folds пересекаются.
В CSV mean/std находятся в отдельных числовых столбцах, пропуски остаются пустыми.

`component` — номер пары `u_j=X a_j`, `v_j=Y b_j`. Порядок и знаки задаёт train,
они не исправляются по test, поэтому внешние корреляции могут быть отрицательными
и не обязаны убывать. Один набор штрафов выбирается по первой паре для всей модели.
`validation_component=1` явно отмечает этот критерий в подробных CSV.
`train_correlation`, `test_correlation` и `population_correlation` различаются
по данным оценки. `max_angle_x_mean_deg`/`std_deg` и аналогичные Y-столбцы
показывают восстановление истинного сигнального подпространства: 0° — совпадение,
около 90° — слабое восстановление. Углы относительно R относятся к Correctness.

## Correctness и границы выводов

На тех же матрицах и штрафах проверяются relative error roots и Pearson
correlations относительно R (<1e-6), полные и ведущие подпространства размерностей
1, 2, 3. Дополнительные нулевые корни R учитываются отдельно. При нулевых штрафах
проверяется точное совпадение с исходным CanCorr.

Совпадение с R проверяет вычисления, качество на population/test — оценивание.
Максимум validation score подтверждает выполнение критерия выбора штрафов,
а сравнение с `(1,1)` проверяет его пользу относительно одного контроля.
Глобальная оптимальность штрафов не утверждается. Выбор на границе означает,
что значения за пределами сетки не исследованы.

Permutation tests исключены из текущей работы по запросу владельца. Они остаются
невыполненным требованием исходного proposal, включая обоснование для второй и
последующих корреляций. Классическая F-аппроксимация при ridge не применяется.

В Git хранятся код, tests, patch, конфигурация, зависимости, proposal и заметки.
Результаты `reports/`, сырые данные `data/raw/`, checkout, кэши и окружения
игнорируются. Прежняя презентация с UCI отражает предыдущий benchmark.

## Воспроизведение

В установленном окружении (из корня проекта):

```bash
MPLCONFIGDIR=/tmp/hdda-matplotlib OPENBLAS_NUM_THREADS=1 .venv/bin/python -m benchmarks.run_experiments
MPLCONFIGDIR=/tmp/hdda-matplotlib OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/ruff check benchmarks research tests
```

`--resume` продолжает совместимый checkpoint. `--verify-correctness-only`
перепроверяет сохранённые выбранные модели против R, включая ведущие подпространства,
без повторного подбора штрафов. Результаты записываются после каждого случая.
Полный test suite statsmodels и полный сайт документации пока не проверены.

Для экспорта из уже сохранённого JSON без повторения экспериментов:

```bash
MPLCONFIGDIR=/tmp/hdda-matplotlib .venv/bin/python -m benchmarks.export_results
```

Генератор и folds используют явные seeds и локальные NumPy RNG. Для PMA
задаётся R seed; RNGkind установлен явно. Скрипт ограничивает численные
библиотеки одним потоком. Это воспроизводимость в закреплённом окружении;
побитовое совпадение между разными BLAS/версиями библиотек не предполагается.
Для текущих 45 синтетических и 12 реальных fits повторные численные сверки
нашего CanCorr дали точное совпадение, включая penalty grids. Для трёх
синтетических случаев (по одному на размер) и итогового TCGA fit дополнительно
повторены все девять методов и Correctness: совпадение точное. При удалении
ненужного сценария проверено побитовое совпадение всех 45 оставшихся входов.
Факторные и реальные результаты сохранены без переоценивания параметров. Время в `runtime.csv` измеряется
заново и между экспериментами меняется.

Для нового окружения нужны Python 3.13, R и компиляторы C/C++/Fortran:

```bash
git clone https://github.com/statsmodels/statsmodels.git statsmodels-checkout
git -C statsmodels-checkout checkout -b codex/ridge-cancorr 295b96e65000793aeaf9a95fd7e97e73bace6557
git -C statsmodels-checkout apply ../statsmodels.patch
uv --cache-dir /tmp/hdda-uv-cache venv --python 3.13 .venv
uv --cache-dir /tmp/hdda-uv-cache pip sync --python .venv/bin/python requirements.lock
CCACHE_DIR=/tmp/hdda-ccache uv --cache-dir /tmp/hdda-uv-cache pip install --python .venv/bin/python --no-build-isolation --no-deps -e ./statsmodels-checkout --config-settings=compile-args=-j2
Rscript -e 'dir.create(".r-library", showWarnings=FALSE); install.packages(c("CCA", "PMA", "jsonlite"), lib=normalizePath(".r-library"), repos="https://cloud.r-project.org")'
.venv/bin/python -m research.fetch_stage1
MPLCONFIGDIR=/tmp/hdda-matplotlib OPENBLAS_NUM_THREADS=1 .venv/bin/python -m research.run_stage1
```

Использованные версии R/CCA/PMA и Python-пакетов записаны в результатах;
Python-зависимости закреплены в `requirements.lock`. R-сверка численных fixtures
и Nutrimouse отдельно воспроизводится через `research.run_stage1`.
