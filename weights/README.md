# Веса моделей

## Финальная модель (используется по умолчанию)

`pixel_classifier.joblib` — бандл MLP-сегментатора:

- модель: `StandardScaler + MLPClassifier(hidden_layer_sizes=(64, 32))`;
- 20 многошкальных признаков (`src/features.py`);
- обучение: 54 train-последовательности, 10 кадров на последовательность,
  194 400 пикселей (33.3 % положительных), seed 42;
- постобработка, выбранная на val: порог 0.65, удаление объектов < 50 px,
  closing 0, без заполнения дыр;
- размер: 45 610 байт;
- SHA-256: `30c0f4861c1998a646a5cd98b24437eac5bc3cbb18276ba3f8ac02e208f4d4c5`.

Загружается через `src.ml_model.load_bundle`; используется командами
`src/predict.py`, `src/tune.py`, `src/evaluate.py` и UI.

## Альтернативная модель (не используется в финальных предсказаниях)

`pixel_classifier_hgb.joblib` — HistGradientBoostingClassifier на тех же
признаках (220 деревьев). Проверялся как более «сильная» модель, но инференс
на 512×512 оказался слишком медленным (≈159 с на последовательность на CPU),
поэтому финальным выбран MLP. Оставлен для воспроизведения сравнения.

- размер: 377 323 байта;
- SHA-256: `718c879af9c45e790611b9ef80172696b225af1c4dcce4b1893c95732021cde1`.

## Воспроизведение

```bash
# финальная MLP
python src/train.py --config configs/segmentation_mlp.json \
  --split configs/split.json --out weights/pixel_classifier.joblib \
  --cache outputs/cache/train_pixels_10f.npz --workers 8

# альтернативная HGB
python src/train.py --config configs/segmentation.json \
  --split configs/split.json --out weights/pixel_classifier_hgb.joblib --workers 8
```

Кеш `outputs/cache/train_pixels_10f.npz` в Git не входит; при его отсутствии
сэмплы создаются заново. Модели небольшие, поэтому лежат в репозитории; при
необходимости их можно вынести во внешнее хранилище и указать SHA-256 в
`submission.json`.
