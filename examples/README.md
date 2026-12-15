# Примеры результатов

Примеры сгенерированы командой `python src/make_figures.py` из финальных
предсказаний MLP (`outputs/predictions/`, в Git не входят) и метрик.

## Синтетика (val)

- `val_S0007_f07_overlay.png` — кадр 7: оригинал, контур GT (зелёный),
  контур предсказания (оранжевый). Dice ≈ 0.918.
- `val_S0007_f07_error.png` — карта ошибок: TP зелёный, FP красный,
  FN синий.
- `val_S0007_f07_prob.png` — вероятность филамента (inferno).

## Синтетика (test)

- `test_S0039_f12_overlay.png` — кадр 12: оригинал + GT + предсказание.
  Dice ≈ 0.917.
- `test_S0039_f12_error.png` — карта ошибок.
- `test_S0039_f12_prob.png` — вероятность.

## Реальные данные

- `real_motility_assay_sequence_01_f15_overlay.png` — кадр 15 реальной
  последовательности; GT отсутствует, показан только контур предсказания
  (оранжевый). Это качественная иллюстрация, а не измерение точности.
- `real_motility_assay_sequence_01_f15_prob.png` — вероятность MLP.
- `real_ml_vs_classical_f15.png` — сравнение MLP и classical baseline на
  одном реальном кадре: MLP консервативнее (1.96 % foreground, ~57 компонент
  на кадр), classical — 3.42 % и ~107 компонент.

## Как смотреть интерактивно

```bash
python src/app.py --port 5000
```

Откройте <http://127.0.0.1:5000>, выберите split/последовательность/кадр и
режимы «Оригинал», «GT», «Предсказание», «Наложение», «Ошибки»,
«Вероятность». Подробнее — `docs/ui.md`.

## Полные результаты

- `outputs/metrics/per_sequence.csv` — метрики по последовательностям;
- `outputs/metrics/summary.md` — сводка MLP;
- `outputs/metrics_baseline/summary.md` — сводка классического baseline;
- `docs/experiments/results/` — компактные копии таблиц метрик и `tune_val.json`;
- `docs/experiments/figures/` — графики Dice по ячейкам/режимам и худшие
  кадры.
