# Воспроизведение решения (Track A — сегментация филаментов)

Для проверки сохранённых таблиц без скачивания изображений выполните
`python src/audit_results.py` из корня проекта. Скрипт сверяет 540 кадров
с 18 записями и выводит результаты из раздела 5.4 отчёта. Для загрузки
весов используйте scikit-learn 1.10.0, в которой они сохранены.

Дополнительные расчёты используют сохранённые результаты и выполняются без обучения.

- Раздел 5.5 — `python src/validation_effects.py` сравнивает варианты на val.
- Раздел 5.6 — `python src/temporal_errors.py` выводит длины серий и номера кадров с нуля.

- Раздел 5.7 — `python -m src.area_probe` проверяет фильтр на четырёх искусственных масках.
- Раздел 5.8 — `python -m src.adjacency` считает соседние пары и точное ожидание при случайном порядке.

## 1. Требования к окружению

- ОС: Windows 10/11 или Linux.
- Python 3.13 (проверено на 3.13.12; подойдёт 3.11+).
- CPU: 4+ ядер желательно; GPU не требуется.
- RAM: 8 ГБ минимум, 16 ГБ рекомендуется.
- Диск: ~2 ГБ на распакованные синтетические данные + ~0.5 ГБ на выходы.
- Ожидаемое время полного прогона на ноутбуке (i7-13620H, 16 ГБ):
  загрузка данных ~10–20 мин (зависит от сети), обучение MLP ~3–6 мин
  (с кешем сэмплов — ~1 мин), предсказания val/test/real ~5–10 мин,
  классический baseline ~2–5 мин.

## 2. Установка зависимостей

Из корня репозитория:

```bash
python -m pip install -r requirements.txt
```

## 3. Получение данных

```bash
python src/download_data.py --workers 8
```

Скрипт скачивает с Zenodo синтетический набор (72 архива + вспомогательные
файлы) и реальную последовательность, проверяет SHA-256/размеры, распаковывает
последовательности в `data/extracted/Sxxxx/` и проверяет файлы по `CONTENTS.csv`.
Данные в Git и итоговый архив не включаются. Повторный запуск с
`--skip-existing` только проверяет уже скачанное.

Если Zenodo отвечает 403 «unusual traffic», включите прямое соединение/VPN
с другой точкой выхода; это инфраструктурная, а не кодовая проблема.

## 4. Разбиение данных

```bash
python src/make_split.py
```

Создаёт `configs/split.json` (seed 20261215): 54 train / 9 val / 9 test,
по 6/1/1 в каждой ячейке «плотность × SNR», без пересечения последовательностей.
Файл уже включён в репозиторий; пересоздание не обязательно.

## 5. Обучение модели

Основная модель — MLP на 20 многошкальных признаках (быстрый инференс,
воспроизводимый CPU-пайплайн):

```bash
python src/train.py \
  --config configs/segmentation_mlp.json \
  --split configs/split.json \
  --out weights/pixel_classifier.joblib \
  --cache outputs/cache/train_pixels_10f.npz \
  --workers 8
```

- Обучение только на 54 train-последовательностях.
- 10 кадров на последовательность, до 120 положительных и 240 отрицательных
  пикселей на кадр; половина отрицательных — «трудные» в кольце 4 px вокруг
  эталона.
- `--cache` сохраняет/переиспользует сэмплы (файл в `outputs/`, не в Git).
- Результат: `weights/pixel_classifier.joblib` (бандл: модель, конфиг признаков,
  параметры и постобработка) и `outputs/metrics/train_summary.json`.

Альтернативная модель HGB (медленнее на инференсе) обучается так:

```bash
python src/train.py --config configs/segmentation.json \
  --split configs/split.json --out weights/pixel_classifier_hgb.joblib \
  --workers 8
```

## 6. Предсказания и подбор порога (val)

```bash
# 1) вероятности на val
python src/predict.py --split val --save-prob --workers 4

# 2) порог и морфологическая постобработка только по val
python src/tune.py --weights weights/pixel_classifier.joblib --config configs/segmentation_mlp.json

# 3) финальные маски на val (с обновлённой постобработкой)
python src/predict.py --split val --save-prob --workers 4

# 4) тест и реальные данные
python src/predict.py --split test --save-prob --workers 4
python src/predict.py --real --save-prob
```

Выходные файлы:

```text
outputs/predictions/val/<seq>_pred.tif    # uint8, 30×512×512, 0/1
outputs/predictions/val/<seq>_prob.tif    # uint8, 0..255 (если --save-prob)
outputs/predictions/test/<seq>_pred.tif
outputs/predictions/real/motility_assay_sequence_01_pred.tif
```

Для контрольного тестирования 21–22 декабря используйте только маски:

```bash
python src/predict.py --input <каталог_с_контрольными_данными> --output <каталог_результатов>
```

`--input` принимает каталог с подпапками последовательностей (`stack.tif`),
ZIP-архивы `Sxxxx.zip` или отдельный TIFF-стек. Алгоритм и веса при этом не
меняются.

## 7. Оценка качества

```bash
python src/evaluate.py --splits val test --per-frame
```

Результаты:

- `outputs/metrics/per_sequence.csv` — Dice/IoU/Precision/Recall по каждой
  последовательности;
- `outputs/metrics/per_frame.csv` — по кадрам;
- `outputs/metrics/summary.json` и `summary.md` — сводка по сплитам, ячейкам
  плотность×SNR, режимам камеры и скорости.

## 8. Классический baseline

```bash
python src/run_baseline.py --workers 12 --frames-per-seq 5
python src/evaluate.py --splits val test \
  --pred-dir outputs/predictions_baseline \
  --out-dir outputs/metrics_baseline --per-frame
```

Baseline настраивается только на val-подвыборке (5 кадров × 9
последовательностей), затем фиксируется. Конфигурация сохраняется в
`configs/classical_best.json`.

## 9. Визуальный интерфейс

```bash
python src/app.py --port 5000
```

Откройте <http://127.0.0.1:5000>. Интерфейс «Filament Inspector» показывает:

- выбор сплита (`val`/`test`/`train`/`real`) и последовательности;
- кадр 0–29, режимы «Оригинал», «GT», «Предсказание», «Наложение»,
  «Ошибки» (TP/FP/FN), «Вероятность»;
- контраст/гамму, горячие клавиши ←/→, ссылку на текущий кадр;
- метрики выбранной последовательности и сводные таблицы по ячейкам/режимам.

Интерфейс только читает готовые TIFF и `per_sequence.csv`; он ничего не
обучает и не меняет предсказания.

## 10. Примеры и рисунки

```bash
python src/make_figures.py
```

Создаёт `examples/*.png` (оверлеи GT/предсказание, карты ошибок, реальные
данные) и `docs/experiments/figures/*.png` (Dice по ячейкам/режимам, худшие
кадры).

## 11. Тесты

```bash
python -m pytest tests -q
```

Проверяются метрики, классический алгоритм, признаки, пиксельный классификатор,
сохранение/загрузка весов и визуализация.

## 12. Ключевые параметры и детерминизм

- Сплит: seed `20261215`, `configs/split.json`.
- Обучение: seed `42`, `configs/segmentation_mlp.json` (10 кадров/последовательность).
- Порог/постобработка: выбираются `src/tune.py` только на val и записываются
  в бандл весов и `configs/segmentation.json`.
- Кеш сэмплов: `outputs/cache/train_pixels_10f.npz` (опционально; при его
  отсутствии сэмплы создаются заново).
- GPU не используется; результат не зависит от CUDA.

## 13. Ограничения

- На реальных данных нет эталонной разметки: количественные метрики не
  вычисляются, только качественный анализ.
- Контрольные данные нельзя использовать для подбора параметров; запускайте
  зафиксированную версию кода и весов.
- Модель обучена на синтетике; возможен доменный сдвиг на реальных данных.
- `mask.tif` не содержит меток экземпляров и включает только аннотированные
  филаменты; короткие/несвязные фрагменты и точечный «мусор» могут давать
  ложные срабатывания при оценке.
