# filament-synth 0.1: синтетические последовательности in vitro motility assay с эталонной разметкой

*English version below.*

## Содержание

72 синтетические последовательности флуоресцентной микроскопии скольжения
актиновых филаментов по поверхности с миозином (in vitro motility assay):
30 кадров 512 × 512, 16 бит, всего 2160 кадров. Для каждой
последовательности — эталонная разметка: центральные линии филаментов с
идентификаторами треков, опорные точки, бинарные маски и маски центральных
линий. Набор предназначен для обучения и проверки методов сегментации и
трекинга деформируемых филаментов.

Набор построен по сетке «плотность × отношение сигнал/шум»: 3 уровня
плотности (≈ 20, 40, 60 филаментов на кадр) × 3 уровня измеренного SNR
(6, 12, 20), по 8 последовательностей в ячейке. Остальные параметры каждой
последовательности разыгрываются случайно: условия регистрации (фон, шум,
форма PSF, изгиб филаментов) по пяти режимам, откалиброванным по записям
2017, 2020, 2021, 2023 и 2024 гг.; режим скорости (медленное скольжение
2.5–4.5 px/кадр — 54 последовательности, быстрое 10–15 px/кадр — 18);
доля остановившихся филаментов, ширина PSF, скорость фотообесцвечивания,
число неразмечаемых точечных объектов. Параметры каждой последовательности
и измеренные по ней статистики перечислены в `index.csv`.

## Файлы

| файл | содержимое |
|---|---|
| `S0001.zip` … `S0072.zip` | последовательности (см. ниже) |
| `index.csv` | для каждой последовательности: seed, ячейка сетки, режимы, измеренные статистики |
| `dataset.yaml`, `dataset.json` | описание набора, по которому он сгенерирован |
| `calibration.json` | калибровка генератора по реальным записям |
| `compare_stats.pdf/png/csv`, `examples.png` | сравнение статистик синтетических и реальных данных |
| `CONTENTS.csv`, `SHA256SUMS.txt` | контрольные суммы файлов внутри архивов и файлов записи |

Содержимое архива `Sxxxx.zip` (папка `Sxxxx/`):

| файл | формат |
|---|---|
| `stack.tif` | кадры, массив 30 × 512 × 512, uint16 |
| `tracks.csv` | центральные линии: `track_id, frame, point_index, y, x, width`; координаты в пикселях, (0, 0) — центр левого верхнего пикселя |
| `keypoints.csv` | концы и середина каждой линии: `track_id, frame, end1_y, end1_x, mid_y, mid_x, end2_y, end2_x` |
| `annotation.json` | метаданные; раздел `synthetic` содержит seed и полную конфигурацию генератора |
| `mask.tif` | бинарные маски размеченных филаментов (линия, утолщённая до радиуса 2 px), 30 × 512 × 512, uint8 |
| `centerline.tif` | центральные линии толщиной 1 px, 30 × 512 × 512, uint8 |

Разметка совместима с инструментом FANT (формат `tracks.csv`, версия формата
2) и следует его протоколу: одна линия на филамент в кадре (видимая часть
филамента); объекты короче 10 px не размечаются; `track_id` сохраняется на
всей последовательности и не переиспользуется; пересекающиеся филаменты
размечаются раздельно. Маски COCO и Cell Tracking Challenge строятся из
`tracks.csv` средствами FANT.

## Модель

Движение: филамент скользит вдоль собственного контура (голова движется по
касательной с вращательной диффузией, тело следует по её пути; форма и
траектория — двумерная червеобразная цепь с персистентной длиной Lp);
скорость — логнормальный разброс между филаментами и флуктуации во времени;
доля филаментов остановлена; филаменты входят в поле зрения и выходят из
него, отрываются от поверхности и садятся на неё; пересечения допускаются.

Изображение: свёртка с PSF (гауссиана σ ≈ 2 px; в режиме 2017 г. — с широким
ореолом σ = 10 px), аддитивное наложение филаментов, неоднородность яркости
и мечения, фотообесцвечивание, неоднородный фон, неразмечаемые точечные
объекты; регистрация EMCCD — пуассоновский шум фотоэлектронов, гамма-
умножение, шум считывания, смещение, квантование в uint16.

## Калибровка и проверка

Параметры движения и формы откалиброваны по вручную размеченным
записям 28.06.2017, параметры регистрации — по этим записям и записям
2020–2024 гг. Статистики синтетических и реальных данных вычисляются
одним и тем же кодом. Расстояние Колмогорова–Смирнова между реальными и
синтетическими распределениями при сопоставимых условиях (режим 2017 г.,
медленное скольжение, для амплитуды — ячейка SNR 20): длина центральной
линии 0.052, смещение за кадр 0.036, ширина поперечного профиля 0.083,
амплитуда филамента / шум 0.051 (`compare_stats.csv`).

## Ограничения

- Скорости, длины и изгиб калиброваны по записям одного дня (28.06.2017);
  изгиб формы для режимов 2020–2024 гг. (Lp 25–80 px) задан по виду записей.
- Номинальный параметр `image.snr` в конфигурации — пик длинного прямого
  филамента; уровни сетки заданы в измеряемом SNR (медиана амплитуды
  размеченных филаментов / СКО шума фона).
- Параметр отрыва филаментов от поверхности (1 % за кадр) подобран по
  доле треков, видимых на всей последовательности.
- Размытие при движении за время экспозиции не моделируется.
- Для обычных исходных записей подтверждён масштаб 62 нм/пиксель; масштаб ROI проверяется отдельно. Интервал кадров (≈ 0.3 с) не подтверждён. Величины набора даны в пикселях и кадрах.

## Генератор

Набор сгенерирован генератором filament-synth 0.1.0. Для каждой
последовательности в `annotation.json` сохранены seed и полная
конфигурация генератора, описание набора — в `dataset.yaml`. Эталоном набора служат файлы этой записи.

Модель формы оси филамента основана на исходном коде генератора,
разработанном М. Абросимовой.

## Лицензия

Данные распространяются по лицензии Creative Commons Attribution 4.0
International (CC BY 4.0).



## Словарь данных и пояснения

Во всех CSV разделитель — запятая, десятичный разделитель — точка. Порядок
осей массивов — (frame, y, x). Координаты заданы в пикселях: y растёт вниз,
x — вправо. Номера кадров — 0–29; point_index начинается с 0 для каждой
полилинии. Идентификаторы треков начинаются с 1 и уникальны внутри
последовательности; для всего набора используйте пару (sequence_id, track_id).
Если видимая часть филамента состоит из нескольких несвязанных фрагментов,
размечается только самый длинный. Средняя опорная точка определяется по
половине длины дуги полилинии.

Поле width в tracks.csv — ширина разметки (3 px), а не измеренный физический
диаметр или ширина PSF. Бинарные маски строятся растеризацией линий с радиусом
round(width / 2) = 2 px; маски центральных линий используют радиус 0.
Оба типа масок содержат 0 (фон) и 1 (передний план); пересекающиеся филаменты
сливаются, отдельных меток объектов нет. Идентичность треков сохраняется
в tracks.csv. Неразмеченные точечные объекты и исключённые короткие или
несвязанные фрагменты филаментов могут оставаться видимыми в stack.tif.

### index.csv

Измеренные статистики могут отличаться от параметров конфигурации
в annotation.json. Значения сетки — целевые, а не точные измеренные величины.

| Столбец | Значение и единицы |
|---|---|
| id | Идентификатор последовательности, совпадающий с именем архива и папки. |
| seed | Начальное значение генератора случайных чисел для последовательности. |
| cell_density | Целевая плотность, число филаментов на площадь кадра. |
| cell_snr | Целевое измеренное отношение сигнал/шум (безразмерное). |
| camera_regime | Год исходных записей, используемый как обозначение режима регистрации. |
| speed_regime | Выбранный режим движения: slow или fast. |
| n_tracks | Число различных идентификаторов размеченных треков. |
| n_paths | Общее число размеченных полилиний филаментов по всем кадрам. |
| density_mean | Среднее число размеченных полилиний, учитываемых в статистике, на кадр. |
| length_q50 | Медиана длины дуги размеченной линии (px). |
| step_q50 | Медиана смещения центроидов полилиний после пересэмплирования между соседними кадрами (px/кадр); пары около границы исключаются. |
| track_speed_q50 | Медиана медианных смещений отдельных треков (px/кадр); используются треки хотя бы с пятью допустимыми парами соседних кадров. |
| frac_full_tracks | Доля учитываемых треков, размеченных хотя бы в 29 из 30 кадров. |
| persistence_length | Персистентная длина, оценённая по корреляции касательных (px). |
| bg_level | Оценка медианного уровня фона (цифровые единицы интенсивности). |
| noise | Оценка стандартного отклонения шума фона (цифровые единицы интенсивности). |
| snr | Медианная амплитуда филамента, делённая на оценку шума фона. |
| psf_sigma | Медиана sigma гауссианы, подобранной к поперечным профилям (px). |
| bleach_per_frame | Оценка коэффициента экспоненциального затухания на кадр по медианным амплитудам филаментов. |
| bg_inhomogeneity | Оценка неоднородности фона: (95-й − 5-й процентиль) / медиана сглаженного фона (безразмерная). |
| seconds | Время вычислений для генерации, экспорта и статистик в секундах; зависит от оборудования и не является длительностью записи. |

### Калибровка, происхождение и воспроизводимость

calibration.json — сохранённый результат калибровки. Значение fsynth_version
0.1.0.dev0 обозначает предварительную версию программы, записавшей этот файл.
Описание набора и разметка последовательностей указывают генерацию версией
0.1.0. Это сведения о разных этапах обработки, а не конкурирующие версии
набора. Они не устанавливают тождество реализаций двух версий программы.

Историческое имя поля pixel_size_nm_unverified сохранено. Для обычных
исходных записей впоследствии подтверждён масштаб 62 нм/пиксель; калибровка
ROI требует отдельной проверки. dt_raw_median (297) — медианная разность
исходных временных меток, а не время в секундах. Физическая единица времени
не подтверждена. По этому полю нельзя определять калиброванный интервал
кадров или скорость в физических единицах.

Поля records_file и relpath в calibration.json ссылаются на входные данные
калибровки; records.yaml и исходные микроскопические записи в пакет не входят.
Значения null в статистиках калибровки означают отсутствие оценки, а не ноль.
Счётчики в файле калибровки описывают её входные данные, а не синтетический набор.

Исходный код не включён в депозит. dataset.yaml описывает план выборки
параметров; dataset.json дополнительно содержит версию генератора и итоговые
размеры набора. Значения по умолчанию, на которые опирается план выборки,
определены в генераторе. В annotation.json каждой последовательности
сохранены полная итоговая конфигурация и seed; их следует использовать
для повторной генерации совместимой программой. Эталоном служат файлы
депозита; конфигурация и seed сами по себе не гарантируют побайтного
совпадения результатов в разных программных окружениях.

В compare_stats.csv q10/q50/q90 обозначают процентили; real и synth —
калибровочные и синтетические выборки. match обозначает подвыборку для
сравнения при сопоставимых условиях, описанных выше. Значения KS — расстояния
между распределениями, а не p-значения. n_real и n_synth — числа элементов
статистических выборок, а не независимых записей. Кадры и филаменты одной
последовательности зависимы; обучающую и проверочную выборки следует
разделять по последовательностям.

Лицензия: Creative Commons Attribution 4.0 International (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

---

# filament-synth 0.1: synthetic in vitro motility assay sequences with ground-truth annotation

## Contents

72 synthetic fluorescence microscopy sequences of actin filaments gliding
over a myosin-coated surface (in vitro motility assay): 30 frames,
512 × 512 px, 16 bit, 2160 frames in total. Each sequence comes with
ground truth: filament centrelines with track identifiers, keypoints,
binary masks and centreline masks. The dataset is intended for training and
evaluating segmentation and tracking methods for deformable filaments.

The dataset follows a density × signal-to-noise grid: 3 density levels
(≈ 20, 40, 60 filaments per frame) × 3 levels of measured SNR (6, 12, 20),
8 sequences per cell. All other parameters are drawn at random per
sequence: acquisition regime (background, noise, PSF shape, filament
bending) from five regimes calibrated on recordings from 2017, 2020, 2021,
2023 and 2024; speed regime (slow gliding, 2.5–4.5 px/frame, 54 sequences;
fast, 10–15 px/frame, 18 sequences); fraction of stalled filaments, PSF
width, photobleaching rate, number of unannotated point-like objects. The
parameters and measured statistics of every sequence are listed in
`index.csv`.

## Files

| File | Contents |
|---|---|
| `S0001.zip` … `S0072.zip` | Sequences (see below). |
| `index.csv` | Seed, grid cell, regimes and measured statistics for each sequence. |
| `dataset.yaml`, `dataset.json` | Specification used to generate the dataset. |
| `calibration.json` | Generator calibration against real recordings. |
| `compare_stats.pdf/png/csv`, `examples.png` | Comparison of synthetic and real-data statistics. |
| `CONTENTS.csv`, `SHA256SUMS.txt` | Checksums of files inside archives and files in the record. |

Each `Sxxxx.zip` archive contains a folder `Sxxxx/`:

| File | Format |
|---|---|
| `stack.tif` | Frames, 30 × 512 × 512 array, uint16. |
| `tracks.csv` | Centrelines: `track_id, frame, point_index, y, x, width`; pixel coordinates, (0, 0) is the centre of the top-left pixel. |
| `keypoints.csv` | Ends and midpoint of each line: `track_id, frame, end1_y, end1_x, mid_y, mid_x, end2_y, end2_x`. |
| `annotation.json` | Metadata; the `synthetic` section contains the seed and full generator configuration. |
| `mask.tif` | Binary masks of annotated filaments (lines dilated to radius 2 px), 30 × 512 × 512, uint8. |
| `centerline.tif` | Centrelines of 1 px thickness, 30 × 512 × 512, uint8. |

The annotation is compatible with the FANT annotation tool (`tracks.csv`,
format version 2) and follows its protocol: one polyline per filament per
frame (visible part); objects shorter than 10 px are not annotated;
`track_id` is kept for the whole sequence and never reused; crossing
filaments are annotated separately. COCO and Cell Tracking Challenge masks
can be derived with FANT.

## Model

Motion: each filament glides along its own contour (the head moves
tangentially with rotational diffusion and the body follows its path, so
shape and trajectory are the same 2D worm-like chain with persistence
length Lp); log-normal speed spread between filaments and temporal speed
fluctuations; a fraction of stalled filaments; filaments enter and leave
the field of view, detach from and land on the surface; crossings are
allowed.

Image formation: convolution with the PSF (Gaussian, σ ≈ 2 px;
with a broad halo, σ = 10 px, in the 2017 regime), additive superposition,
brightness and labelling heterogeneity, photobleaching, non-uniform
background, unannotated point-like objects; EMCCD acquisition with Poisson
photoelectron noise, gamma-distributed electron multiplication, read noise,
offset and uint16 quantisation.

## Calibration and validation

Motion and shape parameters were calibrated on manually annotated
recordings of 28 June 2017; acquisition parameters on these and recordings from 2020–2024. Statistics of real and synthetic data are
computed by the same code. Kolmogorov–Smirnov distances between real and
synthetic distributions under comparable conditions (2017 regime, slow
gliding; SNR-20 cell for amplitude): centreline length 0.052, per-frame
displacement 0.036, transverse profile width 0.083, filament amplitude /
noise 0.051 (`compare_stats.csv`).

## Limitations

- Speeds, lengths and bending are calibrated on recordings from a single day
  (28 June 2017); bending for the 2020–2024 regimes (Lp 25–80 px) is set by
  visual inspection.
- The nominal configuration parameter `image.snr` is the peak of a long
  straight filament; grid levels refer to measured SNR (median amplitude of
  annotated filaments / background-noise standard deviation).
- The detachment rate (1 % per frame) is fitted to the fraction of tracks
  visible throughout the sequence.
- Motion blur within the exposure is not modelled.
- A scale of 62 nm/pixel is confirmed for regular source recordings; the ROI
  scale requires separate verification. The frame interval (≈ 0.3 s) is not
  confirmed. Dataset quantities are given in pixels and frames.

## Generator

Generated with filament-synth 0.1.0. The seed and the full generator
configuration of every sequence are stored in its `annotation.json`; the
dataset specification is in `dataset.yaml`. The files of
this record are the reference version of the dataset.

The filament axis model is based on the original generator code by
M. Abrosimova.

## License

The data are distributed under the Creative Commons Attribution 4.0
International licence (CC BY 4.0).



## Data dictionary and interpretation

All CSV files use a comma delimiter and a decimal point. Arrays use the
(frame, y, x) order. Coordinates are in pixels, with y increasing downward
and x to the right. Frame indices are 0–29; point_index starts at 0 within
each polyline. Track IDs start at 1 and are unique within a sequence; use
(sequence_id, track_id) to identify a track across the dataset. If a filament
has several disconnected visible pieces, only the longest is annotated.
Keypoint midpoints are measured along the polyline arc length.

The tracks.csv width field is the annotation width (3 px), not a measured
physical diameter or PSF width. Binary masks are formed by rasterizing the
annotated lines with radius round(width / 2) = 2 px; centreline masks use
radius 0. Both mask types contain 0 (background) and 1 (foreground), and
merge overlapping filaments; they are not instance-label images. Track
identity is retained in tracks.csv. Unannotated point objects and excluded
short or disconnected filament pieces may remain visible in stack.tif.

### index.csv

Measured statistics can differ from the configuration values in
annotation.json. Grid values are targets, not exact observed statistics.

| Column | Meaning and units |
|---|---|
| id | Sequence identifier, matching the archive and folder name. |
| seed | Random seed used to generate the sequence. |
| cell_density | Target density, filaments per frame area. |
| cell_snr | Target measured signal-to-noise ratio (dimensionless). |
| camera_regime | Source-recording year used as an acquisition-regime label. |
| speed_regime | Sampled motion regime: slow or fast. |
| n_tracks | Number of distinct annotated track IDs. |
| n_paths | Total number of annotated filament polylines across frames. |
| density_mean | Mean number of eligible annotated polylines per frame. |
| length_q50 | Median annotated arc length (px). |
| step_q50 | Median displacement of resampled polyline centroids between adjacent frames (px/frame); boundary-adjacent pairs are excluded. |
| track_speed_q50 | Median of per-track median displacements (px/frame), using tracks with at least five eligible adjacent-frame pairs. |
| frac_full_tracks | Fraction of eligible tracks annotated in at least 29 of 30 frames. |
| persistence_length | Persistence length estimated from tangent correlation (px). |
| bg_level | Estimated median background intensity (digital intensity units). |
| noise | Estimated background-noise standard deviation (digital intensity units). |
| snr | Median filament amplitude divided by estimated background noise. |
| psf_sigma | Median fitted transverse Gaussian profile sigma (px). |
| bleach_per_frame | Estimated exponential decay coefficient per frame, fitted to median filament amplitudes. |
| bg_inhomogeneity | Estimated background variation: (95th − 5th percentile) / median of the smoothed background (dimensionless). |
| seconds | Elapsed computation time for generation, export and statistics, in seconds; hardware-dependent and not acquisition duration. |

### Calibration, provenance and reproducibility

calibration.json is a retained calibration output. Its fsynth_version value
0.1.0.dev0 identifies the development version that wrote that file.
The dataset and sequence annotations identify generation with 0.1.0.
These are provenance labels for different processing steps, not competing
versions of the dataset. They do not establish that the two software versions
have identical implementations.

The historical key pixel_size_nm_unverified is retained unchanged. A scale
of 62 nm/pixel has since been confirmed for regular source recordings;
ROI calibration requires separate verification. dt_raw_median (297) is the
median difference of raw source timestamps, not a time in seconds. Its
physical time unit has not been confirmed. Do not infer a calibrated frame
interval or velocity in physical units from this field.

records_file and relpath in calibration.json refer to calibration inputs;
records.yaml and the original microscopy recordings are not included here.
Null calibration statistics indicate unavailable estimates, not zero.
Counts in the calibration file describe its inputs, not the synthetic set.

The source code is not included in this deposit. dataset.yaml describes the
sampling plan, while dataset.json also records the generator version and
set totals. Defaults referenced by the sampling plan belong to the generator.
Each sequence's annotation.json stores its resolved configuration and seed;
these are the appropriate inputs for regeneration with compatible software.
The deposited files are the reference data; configuration and seed alone do
not guarantee byte-identical outputs across software environments.

In compare_stats.csv, q10/q50/q90 denote percentiles; real and synth refer
to calibration and synthetic samples. match denotes the comparison subset
under comparable conditions described above. KS values are distribution
distances, not p-values. n_real and n_synth count statistical samples, not
independent recordings. Frames and filaments from one sequence are dependent;
training and evaluation splits should therefore be made by sequence.

License: Creative Commons Attribution 4.0 International (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/