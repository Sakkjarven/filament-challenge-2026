#!/usr/bin/env python3
"""Воспроизводимое скачивание, распаковка и проверка данных Filament Challenge 2026.

Что делает скрипт (по умолчанию всё сразу):
  1. Скачивает синтетический набор filament-synth 0.1 (Zenodo record 24190760):
     72 архива S0001.zip..S0072.zip и вспомогательные файлы
     (index.csv, dataset.yaml, dataset.json, SHA256SUMS.txt, CONTENTS.csv)
     в data/raw/synthetic/.
  2. Скачивает реальную последовательность (Zenodo record 21991618):
     motility_assay_sequence_01.tif и motility_assay_sequence_01.gmv
     в data/raw/real/.
  3. Распаковывает каждый Sxxxx.zip ПЛОСКО в data/extracted/Sxxxx/
     (stack.tif, tracks.csv, keypoints.csv, annotation.json, mask.tif,
     centerline.tif — без вложенной папки Sxxxx/Sxxxx).
  4. Проверяет целостность:
     - сырых файлов — по размеру и SHA-256 (SHA256SUMS.txt + metadata.json);
     - реальных файлов — по размеру и MD5 (metadata.json записи 21991618);
     - распакованных файлов — по размеру и SHA-256 из CONTENTS.csv
       для всех 72*6 = 432 файлов.

Скачивание: потоковое (requests, stream=True), с retry и докачкой
(Range-запросы к .part-файлу), в пуле потоков (--workers, по умолчанию 6).

Примеры:
  python src/download_data.py                     # скачать всё, распаковать, проверить
  python src/download_data.py --skip-existing     # пропустить уже скачанное/распакованное
  python src/download_data.py --workers 8
  python src/download_data.py --verify-only       # только проверка
  python src/download_data.py --skip-download     # распаковать/проверить уже скачанное
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

import requests

# --------------------------------------------------------------------------- #
# Пути и константы
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_RAW_SYNTHETIC = DATA_RAW / "synthetic"
DATA_RAW_REAL = DATA_RAW / "real"
DATA_EXTRACTED = DATA_DIR / "extracted"

DOCS_SYNTHETIC = REPO_ROOT / "docs" / "sources" / "zenodo_24190760"
DOCS_REAL = REPO_ROOT / "docs" / "sources" / "zenodo_21991618"

SYNTH_RECORD = "24190760"
REAL_RECORD = "21991618"
URL_TEMPLATE = "https://zenodo.org/api/records/{record}/files/{name}/content"

N_SEQUENCES = 72
SEQ_IDS = [f"S{i:04d}" for i in range(1, N_SEQUENCES + 1)]
SYNTH_AUX_FILES = ["index.csv", "dataset.yaml", "dataset.json", "SHA256SUMS.txt", "CONTENTS.csv"]
REAL_FILES = ["motility_assay_sequence_01.tif", "motility_assay_sequence_01.gmv"]
ARCHIVE_MEMBERS = [
    "stack.tif",
    "tracks.csv",
    "keypoints.csv",
    "annotation.json",
    "mask.tif",
    "centerline.tif",
]

CHUNK_SIZE = 1024 * 1024  # 1 MiB
_print_lock = threading.Lock()


class RetryableError(RuntimeError):
    """Временная ошибка загрузки — имеет смысл повторить попытку."""


class FatalDownloadError(RuntimeError):
    """Постоянная ошибка (например, HTTP 403/404) — повторять бессмысленно."""


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Хеши и ожидаемые значения
# --------------------------------------------------------------------------- #
def hash_file(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    return hash_file(path, "sha256")


def md5_file(path: Path) -> str:
    return hash_file(path, "md5")


def load_expected() -> dict:
    """Ожидаемые размеры/хеши из локальных копий метаданных в docs/sources/.

    Возвращает словарь:
      {
        "synthetic": {name: {"size": int, "sha256": str, "md5": str|None}},
        "real": {name: {"size": int, "md5": str}},
      }
    """
    expected: dict[str, dict] = {"synthetic": {}, "real": {}}

    sha_path = DOCS_SYNTHETIC / "SHA256SUMS.txt"
    sha_map: dict[str, str] = {}
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        sha_map[name.strip()] = digest.strip().lower()

    meta_path = DOCS_SYNTHETIC / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for f in meta.get("files", []):
        name = f["key"]
        md5 = None
        if str(f.get("checksum", "")).startswith("md5:"):
            md5 = f["checksum"].split(":", 1)[1].lower()
        expected["synthetic"][name] = {
            "size": int(f["size"]),
            "sha256": sha_map.get(name),
            "md5": md5,
        }

    real_meta_path = DOCS_REAL / "metadata.json"
    if real_meta_path.exists():
        real_meta = json.loads(real_meta_path.read_text(encoding="utf-8"))
        for f in real_meta.get("files", []):
            name = f["key"]
            md5 = None
            if str(f.get("checksum", "")).startswith("md5:"):
                md5 = f["checksum"].split(":", 1)[1].lower()
            expected["real"][name] = {"size": int(f["size"]), "md5": md5}

    return expected


def load_contents() -> dict[str, list[dict]]:
    """CONTENTS.csv -> {archive: [{path, size, sha256}, ...]}.

    Читается из data/raw/synthetic/CONTENTS.csv, иначе из docs/sources.
    """
    import csv

    candidates = [
        DATA_RAW_SYNTHETIC / "CONTENTS.csv",
        DOCS_SYNTHETIC / "CONTENTS.csv",
    ]
    for cand in candidates:
        if cand.exists():
            contents_path = cand
            break
    else:  # pragma: no cover
        raise FileNotFoundError("CONTENTS.csv не найден ни в data/raw/synthetic, ни в docs/sources")

    contents: dict[str, list[dict]] = {}
    with open(contents_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            contents.setdefault(row["archive"], []).append(
                {
                    "path": row["path"],
                    "size": int(row["size_bytes"]),
                    "sha256": row["sha256"].lower(),
                }
            )
    return contents


# --------------------------------------------------------------------------- #
# Скачивание
# --------------------------------------------------------------------------- #
_thread_local = threading.local()


def get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": "filament-challenge-downloader/1.0 (requests)"})
        _thread_local.session = session
    return session


def file_is_valid(path: Path, size: int | None, sha256: str | None = None, md5: str | None = None) -> bool:
    if not path.exists() or not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256:
        return sha256_file(path) == sha256
    if md5:
        return md5_file(path) == md5
    return True


def download_file(
    name: str,
    url: str,
    dest: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    expected_md5: str | None = None,
    *,
    skip_existing: bool = False,
    max_attempts: int = 12,
    timeout: tuple[float, float] = (20.0, 90.0),
) -> dict:
    """Скачивает один файл с докачкой и проверкой. Возвращает статус-словарь."""
    t0 = time.time()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    if skip_existing and file_is_valid(dest, expected_size, expected_sha256, expected_md5):
        return {"name": name, "status": "skipped", "bytes": dest.stat().st_size, "seconds": 0.0}
    if dest.exists():
        dest.unlink()

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            session = get_session()
            pos = part.stat().st_size if part.exists() else 0
            if expected_size is not None and pos > expected_size:
                part.unlink()
                pos = 0
            if expected_size is not None and pos == expected_size and pos > 0:
                # .part уже полного размера — проверим хеш и при успехе финализируем
                if expected_sha256 and sha256_file(part) != expected_sha256:
                    part.unlink()
                    pos = 0
                elif expected_md5 and not expected_sha256 and md5_file(part) != expected_md5:
                    part.unlink()
                    pos = 0
                else:
                    os.replace(part, dest)
                    return {
                        "name": name,
                        "status": "resumed",
                        "bytes": dest.stat().st_size,
                        "seconds": time.time() - t0,
                    }

            headers = {"Range": f"bytes={pos}-"} if pos > 0 else {}
            with session.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416:
                    # Range неудовлетворителен — начинаем заново
                    part.unlink(missing_ok=True)
                    raise RetryableError("HTTP 416 (range not satisfiable)")
                if resp.status_code in (401, 403, 404, 410):
                    snippet = resp.text[:200].replace("\n", " ").strip()
                    raise FatalDownloadError(f"HTTP {resp.status_code} для {name}: {snippet}")
                if resp.status_code not in (200, 206):
                    raise RetryableError(f"HTTP {resp.status_code}")

                if resp.status_code == 206 and pos > 0:
                    mode = "ab"
                else:
                    mode = "wb"
                    pos = 0

                with open(part, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())

            got = part.stat().st_size
            if expected_size is not None and got != expected_size:
                if got > expected_size:
                    part.unlink(missing_ok=True)
                raise RetryableError(f"неполный файл: {got} из {expected_size} байт")

            if expected_sha256:
                actual = sha256_file(part)
                if actual != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise RetryableError(f"SHA-256 не совпал: {actual} != {expected_sha256}")
            elif expected_md5:
                actual = md5_file(part)
                if actual != expected_md5:
                    part.unlink(missing_ok=True)
                    raise RetryableError(f"MD5 не совпал: {actual} != {expected_md5}")

            os.replace(part, dest)
            return {
                "name": name,
                "status": "ok",
                "bytes": dest.stat().st_size,
                "seconds": time.time() - t0,
            }
        except FatalDownloadError as exc:
            last_error = exc
            log(f"[FAIL] {name}: {exc}")
            break
        except (requests.RequestException, RetryableError, OSError) as exc:
            last_error = exc
            if attempt < max_attempts:
                delay = min(2 ** min(attempt, 5), 20) + (0.25 * (attempt % 3))
                log(f"[retry {attempt}/{max_attempts}] {name}: {type(exc).__name__}: {str(exc)[:140]}")
                time.sleep(delay)
    return {
        "name": name,
        "status": "failed",
        "bytes": part.stat().st_size if part.exists() else 0,
        "seconds": time.time() - t0,
        "error": f"{type(last_error).__name__}: {last_error}" if last_error else "unknown",
    }


def run_downloads(tasks: list[dict], workers: int) -> list[dict]:
    results: list[dict] = []
    total = len(tasks)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_file, **task): task for task in tasks}
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            if res["status"] == "skipped":
                log(f"[{done}/{total}] skip {res['name']}")
            elif res["status"] == "failed":
                log(f"[{done}/{total}] FAIL {res['name']}: {res.get('error', '')}")
            else:
                mb = res["bytes"] / 1024 / 1024
                speed = mb / max(res["seconds"], 1e-6)
                log(f"[{done}/{total}] {res['status']} {res['name']} ({mb:.2f} МБ, {speed:.2f} МБ/с)")
    return results


# --------------------------------------------------------------------------- #
# Распаковка
# --------------------------------------------------------------------------- #
def expected_extracted_path(seq_id: str, member_name: str) -> Path:
    """Плоский путь распакованного файла: data/extracted/Sxxxx/<member>."""
    return DATA_EXTRACTED / seq_id / member_name


def verify_sequence_dir(seq_id: str, rows: list[dict]) -> list[str]:
    """Проверяет распакованные файлы последовательности по CONTENTS.csv."""
    problems: list[str] = []
    seq_dir = DATA_EXTRACTED / seq_id
    if not seq_dir.is_dir():
        return [f"{seq_id}: каталог {seq_dir} отсутствует"]
    expected_names = set()
    for row in rows:
        member = PurePosixPath(row["path"]).name
        expected_names.add(member)
        dest = expected_extracted_path(seq_id, member)
        if not dest.exists():
            problems.append(f"{seq_id}/{member}: файл отсутствует")
            continue
        size = dest.stat().st_size
        if size != row["size"]:
            problems.append(f"{seq_id}/{member}: размер {size} != {row['size']}")
            continue
        digest = sha256_file(dest)
        if digest != row["sha256"]:
            problems.append(f"{seq_id}/{member}: SHA-256 не совпал")
    actual_names = {p.name for p in seq_dir.iterdir() if p.is_file()}
    extra = actual_names - expected_names
    if extra:
        problems.append(f"{seq_id}: лишние файлы {sorted(extra)}")
    missing_members = expected_names - actual_names
    if missing_members and not any("отсутствует" in p for p in problems):
        problems.append(f"{seq_id}: не хватает файлов {sorted(missing_members)}")
    return problems


def extract_sequence(zip_path: Path, rows: list[dict], *, skip_existing: bool = False) -> dict:
    """Распаковывает один архив плоско в data/extracted/<seq>/ и проверяет его."""
    seq_id = zip_path.stem
    t0 = time.time()
    try:
        if skip_existing and not verify_sequence_dir(seq_id, rows):
            return {"seq": seq_id, "status": "skipped", "problems": [], "seconds": 0.0}

        seq_dir = DATA_EXTRACTED / seq_id
        seq_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = PurePosixPath(info.filename.replace("\\", "/")).parts
                if any(p == "__MACOSX" for p in parts) or parts[-1].startswith("._"):
                    continue
                member = parts[-1]  # плоско: только имя файла
                dest = seq_dir / member
                tmp = seq_dir / (member + ".extracting")
                with zf.open(info) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK_SIZE)
                os.replace(tmp, dest)
        problems = verify_sequence_dir(seq_id, rows)
        return {
            "seq": seq_id,
            "status": "ok" if not problems else "invalid",
            "problems": problems,
            "seconds": time.time() - t0,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "seq": seq_id,
            "status": "failed",
            "problems": [f"{seq_id}: ошибка распаковки {type(exc).__name__}: {exc}"],
            "seconds": time.time() - t0,
        }


def run_extractions(workers: int, *, skip_existing: bool = False) -> list[dict]:
    contents = load_contents()
    tasks = []
    missing_archives = []
    for seq_id in SEQ_IDS:
        archive = f"{seq_id}.zip"
        zip_path = DATA_RAW_SYNTHETIC / archive
        if archive not in contents:
            missing_archives.append(archive)
            continue
        if not zip_path.exists():
            missing_archives.append(archive)
            continue
        tasks.append((zip_path, contents[archive]))

    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_sequence, zp, rows, skip_existing=skip_existing) for zp, rows in tasks]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    for res in sorted(results, key=lambda r: r["seq"]):
        if res["status"] == "skipped":
            log(f"[extract] skip {res['seq']}")
        elif res["status"] == "ok":
            log(f"[extract] ok   {res['seq']} ({res['seconds']:.1f} с)")
        else:
            log(f"[extract] FAIL {res['seq']}: {'; '.join(res['problems'][:3])}")
    for archive in missing_archives:
        log(f"[extract] нет архива или строк в CONTENTS.csv: {archive}")
    return results


# --------------------------------------------------------------------------- #
# Проверка
# --------------------------------------------------------------------------- #
def verify_all(expected: dict, *, check_extracted: bool = True) -> dict:
    report: dict = {"synthetic_raw": {"ok": [], "failed": []}, "real_raw": {"ok": [], "failed": []},
                    "extracted": {"ok": [], "failed": []}, "problems": []}

    # --- сырые синтетические файлы ---
    synth_names = list(expected["synthetic"].keys())
    # Проверяем все 72 архива и 5 вспомогательных файлов (остальные файлы записи не обязательны)
    required = [f"{s}.zip" for s in SEQ_IDS] + SYNTH_AUX_FILES
    for name in required:
        exp = expected["synthetic"].get(name)
        dest = DATA_RAW_SYNTHETIC / name
        if exp is None:
            report["synthetic_raw"]["failed"].append(f"{name}: нет в метаданных")
            continue
        if not dest.exists():
            report["synthetic_raw"]["failed"].append(f"{name}: файл отсутствует")
            continue
        size = dest.stat().st_size
        if exp["size"] is not None and size != exp["size"]:
            report["synthetic_raw"]["failed"].append(f"{name}: размер {size} != {exp['size']}")
            continue
        if exp.get("sha256"):
            actual = sha256_file(dest)
            if actual != exp["sha256"]:
                report["synthetic_raw"]["failed"].append(f"{name}: SHA-256 не совпал")
                continue
        elif exp.get("md5"):
            actual = md5_file(dest)
            if actual != exp["md5"]:
                report["synthetic_raw"]["failed"].append(f"{name}: MD5 не совпал")
                continue
        report["synthetic_raw"]["ok"].append(name)

    # --- сырые реальные файлы ---
    for name in REAL_FILES:
        exp = expected["real"].get(name, {})
        dest = DATA_RAW_REAL / name
        if not dest.exists():
            report["real_raw"]["failed"].append(f"{name}: файл отсутствует")
            continue
        size = dest.stat().st_size
        if exp.get("size") is not None and size != exp["size"]:
            report["real_raw"]["failed"].append(f"{name}: размер {size} != {exp['size']}")
            continue
        if exp.get("md5"):
            actual = md5_file(dest)
            if actual != exp["md5"]:
                report["real_raw"]["failed"].append(f"{name}: MD5 не совпал")
                continue
        report["real_raw"]["ok"].append(name)

    # --- распакованные файлы ---
    if check_extracted:
        contents = load_contents()
        for seq_id in SEQ_IDS:
            archive = f"{seq_id}.zip"
            rows = contents.get(archive)
            if not rows:
                report["extracted"]["failed"].append(f"{seq_id}: нет строк в CONTENTS.csv")
                continue
            problems = verify_sequence_dir(seq_id, rows)
            if problems:
                report["extracted"]["failed"].extend(problems)
            else:
                report["extracted"]["ok"].append(seq_id)

    report["problems"] = (
        report["synthetic_raw"]["failed"] + report["real_raw"]["failed"] + report["extracted"]["failed"]
    )
    return report


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_tasks(expected: dict, *, skip_existing: bool) -> list[dict]:
    tasks: list[dict] = []
    for seq_id in SEQ_IDS:
        name = f"{seq_id}.zip"
        exp = expected["synthetic"].get(name, {})
        tasks.append(
            {
                "name": name,
                "url": URL_TEMPLATE.format(record=SYNTH_RECORD, name=name),
                "dest": DATA_RAW_SYNTHETIC / name,
                "expected_size": exp.get("size"),
                "expected_sha256": exp.get("sha256"),
                "skip_existing": skip_existing,
            }
        )
    for name in SYNTH_AUX_FILES:
        exp = expected["synthetic"].get(name, {})
        tasks.append(
            {
                "name": name,
                "url": URL_TEMPLATE.format(record=SYNTH_RECORD, name=name),
                "dest": DATA_RAW_SYNTHETIC / name,
                "expected_size": exp.get("size"),
                "expected_sha256": exp.get("sha256"),
                "skip_existing": skip_existing,
            }
        )
    for name in REAL_FILES:
        exp = expected["real"].get(name, {})
        tasks.append(
            {
                "name": name,
                "url": URL_TEMPLATE.format(record=REAL_RECORD, name=name),
                "dest": DATA_RAW_REAL / name,
                "expected_size": exp.get("size"),
                "expected_md5": exp.get("md5"),
                "skip_existing": skip_existing,
            }
        )
    return tasks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=6, help="число потоков загрузки/распаковки (по умолчанию 6)")
    p.add_argument("--skip-existing", action="store_true",
                   help="пропускать уже скачанные (валидные) и уже распакованные (валидные) файлы")
    p.add_argument("--skip-download", action="store_true", help="не скачивать, только распаковать/проверить")
    p.add_argument("--skip-extract", action="store_true", help="не распаковывать")
    p.add_argument("--verify-only", action="store_true", help="только проверить целостность")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    args = parse_args(argv)
    workers = max(1, int(args.workers))
    t_start = time.time()
    expected = load_expected()

    print(f"Репозиторий: {REPO_ROOT}")
    print(f"Синтетика:   {DATA_RAW_SYNTHETIC}")
    print(f"Реальные:    {DATA_RAW_REAL}")
    print(f"Распаковано: {DATA_EXTRACTED}")
    print(f"Потоков: {workers}")

    # 1) Скачивание
    if not args.verify_only and not args.skip_download:
        DATA_RAW_SYNTHETIC.mkdir(parents=True, exist_ok=True)
        DATA_RAW_REAL.mkdir(parents=True, exist_ok=True)
        tasks = build_tasks(expected, skip_existing=args.skip_existing)
        print(f"\n=== Скачивание: {len(tasks)} файлов ===")
        results = run_downloads(tasks, workers)
        failed = [r for r in results if r["status"] == "failed"]
        skipped = [r for r in results if r["status"] == "skipped"]
        print(f"Скачивание завершено: ok={len(results) - len(failed) - len(skipped)}, "
              f"skipped={len(skipped)}, failed={len(failed)}")
        if failed:
            for r in failed:
                print(f"  FAIL {r['name']}: {r.get('error', '')}")

    # 2) Распаковка
    if not args.verify_only and not args.skip_extract:
        print("\n=== Распаковка Sxxxx.zip -> data/extracted/Sxxxx/ ===")
        DATA_EXTRACTED.mkdir(parents=True, exist_ok=True)
        ext_results = run_extractions(workers, skip_existing=args.skip_existing)
        bad = [r for r in ext_results if r["status"] not in ("ok", "skipped")]
        n_skip = sum(1 for r in ext_results if r["status"] == "skipped")
        print(f"Распаковка завершена: ok={len(ext_results) - len(bad) - n_skip}, skipped={n_skip}, problems={len(bad)}")

    # 3) Проверка
    print("\n=== Проверка целостности ===")
    report = verify_all(expected, check_extracted=not args.skip_extract)
    print(f"Сырые синтетические: {len(report['synthetic_raw']['ok'])}/77 OK, "
          f"ошибок: {len(report['synthetic_raw']['failed'])}")
    print(f"Сырые реальные:      {len(report['real_raw']['ok'])}/2 OK, "
          f"ошибок: {len(report['real_raw']['failed'])}")
    print(f"Распакованные:       {len(report['extracted']['ok'])}/72 последовательностей OK, "
          f"ошибок: {len(report['extracted']['failed'])}")
    if report["problems"]:
        print("ПРОБЛЕМЫ:")
        for p in report["problems"][:60]:
            print(f"  - {p}")
        if len(report["problems"]) > 60:
            print(f"  ... и ещё {len(report['problems']) - 60}")
    else:
        print("Все проверки пройдены успешно.")

    print(f"\nГотово за {time.time() - t_start:.1f} с.")
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
