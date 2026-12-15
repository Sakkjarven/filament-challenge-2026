# Данные

Исходные наборы данных **не хранятся в Git** (см. `.gitignore`). Здесь описано,
откуда их взять, как проверить целостность и как разложить по каталогам.

## Рекомендуемая структура

```text
data/
├── README.md                  # этот файл
├── raw/                       # исходные архивы и файлы (не коммитить)
│   ├── synthetic/
│   │   ├── index.csv
│   │   ├── dataset.yaml
│   │   ├── dataset.json
│   │   ├── SHA256SUMS.txt
│   │   ├── CONTENTS.csv
│   │   └── S0001.zip ... S0072.zip
│   └── real/
│       ├── motility_assay_sequence_01.tif
│       └── motility_assay_sequence_01.gmv
├── extracted/                 # распакованные последовательности (не коммитить)
│   └── S0001/S0001/stack.tif, tracks.csv, keypoints.csv, mask.tif, ...
└── processed/                 # промежуточные данные и разбиения (не коммитить)
```

## 1. Синтетический набор `filament-synth 0.1`

- Страница записи: <https://zenodo.org/records/24190760>
- DOI: [10.5281/zenodo.24190760](https://doi.org/10.5281/zenodo.24190760)
- API записи: <https://zenodo.org/api/records/24190760>
- Базовый URL файлов: `https://zenodo.org/api/records/24190760/files/<имя>/content`
- Лицензия: CC BY 4.0.
- Объём записи: 83 файла, 662 459 191 байт (~631,77 МБ); 72 архива
  `S0001.zip`…`S0072.zip` суммарно ~629,05 МБ (от 7,1 до 10,39 МБ каждый).
- Каждый архив содержит папку `Sxxxx/`: `stack.tif`, `tracks.csv`,
  `keypoints.csv`, `annotation.json`, `mask.tif`, `centerline.tif`.

Пример скачивания вспомогательных файлов и всех архивов (PowerShell):

```powershell
$dir = "data/raw/synthetic"
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$base = "https://zenodo.org/api/records/24190760/files"

foreach ($f in @("index.csv","dataset.yaml","dataset.json","SHA256SUMS.txt","CONTENTS.csv","compare_stats.csv")) {
    Invoke-WebRequest -Uri "$base/$f/content" -OutFile (Join-Path $dir $f) -UseBasicParsing
}

0..71 | ForEach-Object {
    $name = "S{0:D4}.zip" -f ($_ + 1)
    Invoke-WebRequest -Uri "$base/$name/content" -OutFile (Join-Path $dir $name) -UseBasicParsing
}
```

> Скачивание всех 72 архивов занимает ~630 МБ; при нестабильной сети качайте
> частями или используйте менеджер загрузок. Для первых экспериментов можно
> взять несколько последовательностей из разных ячеек сетки.

Проверка контрольных сумм (PowerShell):

```powershell
# Проверка файлов записи по SHA256SUMS.txt (запускать из каталога data/raw/synthetic)
Get-Content SHA256SUMS.txt | ForEach-Object {
    $hash, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.Trim()).Hash.ToLower()
    "{0}  {1}" -f $(if ($actual -eq $hash.ToLower()) { "OK  " } else { "FAIL" }), $file.Trim()
}
```

`CONTENTS.csv` содержит SHA-256 файлов **внутри** архивов (например,
`S0001.zip,S0001/stack.tif,...`) — удобно для проверки после распаковки.
Полное описание формата и ограничений — в `docs/03_data.md` и
`docs/sources/zenodo_24190760/README.md`.

## 2. Реальные данные

- Страница записи: <https://zenodo.org/records/21991618>
- DOI: [10.5281/zenodo.21991618](https://doi.org/10.5281/zenodo.21991618)
- API записи: <https://zenodo.org/api/records/21991618>
- Файлы (по ~15,7 МБ каждый, всего ~30 МБ):
  - `https://zenodo.org/api/records/21991618/files/motility_assay_sequence_01.tif/content`
  - `https://zenodo.org/api/records/21991618/files/motility_assay_sequence_01.gmv/content`
- Лицензия: CC BY 4.0.
- Разметки нет; 30 кадров 512×512, EMCCD, исходный `.gmv` и lossless TIFF.

```powershell
$dir = "data/raw/real"
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$base = "https://zenodo.org/api/records/21991618/files"
foreach ($f in @("motility_assay_sequence_01.tif","motility_assay_sequence_01.gmv")) {
    Invoke-WebRequest -Uri "$base/$f/content" -OutFile (Join-Path $dir $f) -UseBasicParsing
}
```

## 3. Разбиение данных

- Кадры одной последовательности зависимы, поэтому **разбиение только по
  последовательностям**: обучающая, валидационная и тестовая выборки не должны
  содержать кадры одной и той же записи `Sxxxx`.
- Рекомендация: стратифицированное по ячейкам «плотность × SNR» разбиение
  54 / 9 / 9 (по 6 / 1 / 1 последовательности в каждой из 9 ячеек) либо
  4-кратная кросс-валидация (по 2 последовательности из каждой ячейки в фолде).
  Подробнее — в `docs/02_analysis.md` и `docs/03_data.md`.
- Реальные данные в обучение и настройку параметров не включать (или
  использовать только для качественного анализа переносимости).
- Контрольные последовательности, которые выдадут 21 декабря, не использовать
  для подбора параметров.

## 4. Ссылки на первичные материалы

Копии документации наборов и метаданных лежат в `docs/sources/`; там же
указаны авторы, DOI и лицензии, которые нужно привести при использовании данных.
