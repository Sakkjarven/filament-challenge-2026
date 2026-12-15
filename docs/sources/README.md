# Первичные источники документации

Здесь собраны первичные материалы из условия задания и из сети (Zenodo API).
Дата выгрузки метаданных и файлов Zenodo: **15 декабря 2026 г.**

## Синтетический набор — Zenodo record 24190760

- Название: *filament-synth 0.1: synthetic in vitro motility assay sequences
  with ground-truth filament annotation*
- DOI: [10.5281/zenodo.24190760](https://doi.org/10.5281/zenodo.24190760)
- Версия: 0.1; дата публикации: 2026-11-17.
- Авторы: Illya Starodubtsev (Ural Federal University, ORCID 0000-0002-3494-4611),
  Marina Abrosimova (Ural Federal University, ORCID 0009-0005-6042-8695).
- Лицензия: Creative Commons Attribution 4.0 International (CC BY 4.0).
- API: <https://zenodo.org/api/records/24190760>

Файлы в `zenodo_24190760/`:

| Файл | Назначение |
|---|---|
| `README.md` | Оригинальное описание набора на русском и английском языках (полный текст с Zenodo). |
| `dataset.yaml` | План выборки параметров генератора. |
| `dataset.json` | Итоговое описание набора и версия генератора. |
| `index.csv` | Таблица 72 последовательностей: seed, ячейка сетки, режимы, измеренные статистики. |
| `calibration.json` | Результаты калибровки генератора по реальным записям. |
| `compare_stats.csv` | Сравнение распределений реальных и синтетических данных (KS-расстояния). |
| `CONTENTS.csv` | Размеры и SHA-256 файлов внутри архивов `Sxxxx.zip`. |
| `SHA256SUMS.txt` | Контрольные суммы файлов записи. |
| `metadata.json` | Снимок ответа Zenodo API (метаданные записи и список файлов). |

Не копировались (доступны по ссылкам): архивы последовательностей
`S0001.zip`…`S0072.zip` (~629 МБ), `compare_stats.pdf/png`, `examples.png`.

## Реальные данные — Zenodo record 21991618

- Название: *Raw epifluorescence microscopy sequence of labelled actin
  filaments in an in vitro motility assay*
- DOI: [10.5281/zenodo.21991618](https://doi.org/10.5281/zenodo.21991618)
- Дата публикации: 2026-08-25.
- Авторы: Illya Starodubtsev (UrFU), Oksana Gerzen (Institute of Immunology and
  Physiology), Semen Tretyakov (N.N. Krasovskii Institute of Mathematics and
  Mechanics UB RAS), Maria Zhigulina (Institute of Immunology and Physiology),
  Ekaterina Demicheva (N.N. Krasovskii Institute of Mathematics and Mechanics
  UB RAS).
- Лицензия: CC BY 4.0.
- API: <https://zenodo.org/api/records/21991618>
- Файлы: `motility_assay_sequence_01.tif` (15 733 710 байт) и
  `motility_assay_sequence_01.gmv` (15 730 080 байт).

Файлы в `zenodo_21991618/`:

| Файл | Назначение |
|---|---|
| `metadata.json` | Снимок ответа Zenodo API: описание, методы съёмки, авторы, лицензия, список файлов. |

## Шаблон комплекта сдачи

- Источник: приложенный файл `Filament_Challenge_submission_template.zip`
  (страница eLearn «Шаблон сдачи решения»).
- Копия распакованного архива: `submission_template/`.
- Содержимое: `README.md`, `ARTIFACTS.md`, `RUN.md`, `report.md`,
  `INDIVIDUAL_FORM.md`, `submission.json`, `artifact_example.json`,
  `requirements.txt`, а также заглушки `src/`, `configs/`, `examples/`, `weights/`.

## Регламент и eLearn

- Полный текст условия перенесён в `../01_regulation.md`.
- Сведения со скриншота страницы eLearn (сроки, описание шаблона, лимит 45 МБ)
  зафиксированы в `../04_submission.md`.

## Примечание о достоверности

`metadata.json` — снимок API на 15.12.2026; организаторы или авторы данных
могут обновить запись. Первичные документы в этом каталоге имеют приоритет над
пересказом в аналитических заметках. При цитировании данных указывайте DOI,
авторов и лицензию CC BY 4.0.
