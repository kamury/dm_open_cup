"""Коэффициент безопасности полёта для каждого трека в tracks/<номер>/.

Коэффициент = время на высоте больше 300 м над рельефом / общее время полёта
(от взлёта до посадки; время на земле не учитывается).

* Высота полёта — GPS-высота из B-записей IGC (барометрическая во многих
  треках нулевая или некорректна).
* Высота рельефа — SRTM 30 м через онлайн-API OpenTopoData
  (https://www.opentopodata.org). Рельеф запрашивается в опорных точках
  примерно через каждые 150 м пути (или 30 с), между ними интерполируется.
  Ответы сохраняются в elevation_cache.json, повторные запуски почти не
  обращаются к API (лимит бесплатного API — 1000 запросов в день).
* Взлёт и посадка определяются по путевой скорости.

Результат: таблица «папка / трек 1 / трек 2 / трек 3» в safety.txt.
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

AGL_LIMIT_M = 300.0          # порог высоты над рельефом
API_URL = "https://api.opentopodata.org/v1/srtm30m"
API_BATCH = 100              # точек на запрос (ограничение API)
API_PAUSE_S = 1.1            # пауза между запросами (ограничение API: 1/с)
SAMPLE_DIST_M = 150.0        # шаг опорных точек рельефа по пути
SAMPLE_MAX_S = 30.0          # ...и не реже, чем раз в столько секунд
FLY_SPEED_MS = 4.0           # скорость, выше которой считаем, что летим
SPEED_WINDOW_S = 20.0        # окно усреднения скорости
MIN_FLY_RUN_S = 60.0         # минимальная длительность «движения» для взлёта/посадки

ROOT = Path(__file__).resolve().parent
TRACKS_DIR = ROOT / "tracks"
OUT_FILE = ROOT / "safety.txt"
CACHE_FILE = ROOT / "elevation_cache.json"
EARTH_R = 6371000.0


# ---------- чтение трека ----------

def read_igc(path):
    """Возвращает (t, lat, lon, alt): время в секундах, координаты, GPS-высота."""
    t, lat, lon, alt = [], [], [], []
    day = 0
    prev = None
    with open(path, encoding="latin-1") as f:
        for line in f:
            if not line.startswith("B") or len(line) < 35:
                continue
            try:
                sec = int(line[1:3]) * 3600 + int(line[3:5]) * 60 + int(line[5:7])
                la = int(line[7:9]) + int(line[9:14]) / 60000.0
                lo = int(line[15:18]) + int(line[18:23]) / 60000.0
                ga = int(line[30:35])
            except ValueError:
                continue
            if line[14] == "S":
                la = -la
            if line[23] == "W":
                lo = -lo
            if (la == 0 and lo == 0) or ga == 0:
                continue                     # пустая/битая запись
            if prev is not None and sec + day < prev - 3600:
                day += 86400                 # переход через полночь
            s = sec + day
            if prev is not None and s <= prev:
                continue                     # дубль по времени
            prev = s
            t.append(s); lat.append(la); lon.append(lo); alt.append(ga)
    return (np.array(t, float), np.array(lat), np.array(lon), np.array(alt, float))


def step_dist(lat, lon):
    """Расстояния между соседними точками (м)."""
    la, lo = np.radians(lat), np.radians(lon)
    a = (np.sin(np.diff(la) / 2) ** 2
         + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2) ** 2)
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def flight_bounds(t, lat, lon):
    """Индексы взлёта и посадки по путевой скорости."""
    dist = np.concatenate(([0.0], np.cumsum(step_dist(lat, lon))))
    j = np.searchsorted(t, t + SPEED_WINDOW_S)
    j = np.minimum(j, len(t) - 1)
    dt = t[j] - t
    speed = np.where(dt > 0, (dist[j] - dist) / np.maximum(dt, 1e-9), 0.0)
    moving = speed > FLY_SPEED_MS

    runs = []                                # непрерывные отрезки движения
    start = None
    for i, m in enumerate(moving):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1)); start = None
    if start is not None:
        runs.append((start, len(t) - 1))
    runs = [(a, b) for a, b in runs if t[b] - t[a] >= MIN_FLY_RUN_S]
    if not runs:
        return None
    a = runs[0][0]
    b = min(len(t) - 1, np.searchsorted(t, t[runs[-1][1]] + SPEED_WINDOW_S))
    return a, b


# ---------- рельеф ----------

def key(la, lo):
    return f"{la:.4f},{lo:.4f}"


def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def fetch_elevations(keys, cache):
    """Запрашивает в API высоты рельефа для ключей, которых нет в кэше."""
    missing = sorted({k for k in keys if k not in cache})
    if not missing:
        return
    n_req = (len(missing) + API_BATCH - 1) // API_BATCH
    print(f"  запрос рельефа: {len(missing)} точек, {n_req} запросов к API")
    for r in range(n_req):
        chunk = missing[r * API_BATCH:(r + 1) * API_BATCH]
        body = json.dumps({"locations": "|".join(chunk)}).encode()
        for attempt in range(5):
            req = urllib.request.Request(
                API_URL, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 4:
                    time.sleep(5 * (attempt + 1))
                    continue
                save_cache(cache)
                sys.exit(f"Ошибка API ({e.code}): {e.read()[:300]!r}\n"
                         "Уже полученные высоты сохранены в кэш; "
                         "перезапустите скрипт позже.")
            except urllib.error.URLError as e:
                if attempt < 4:
                    time.sleep(5)
                    continue
                save_cache(cache)
                sys.exit(f"Нет связи с API: {e}")
        if data.get("status") != "OK":
            save_cache(cache)
            sys.exit(f"Ошибка API: {data}")
        for k, res in zip(chunk, data["results"]):
            cache[k] = res["elevation"]      # None, если в SRTM «дыра»
        save_cache(cache)
        time.sleep(API_PAUSE_S)


def sample_indices(t, lat, lon):
    """Опорные точки: через каждые SAMPLE_DIST_M пути или SAMPLE_MAX_S секунд."""
    dist = np.concatenate(([0.0], np.cumsum(step_dist(lat, lon))))
    idx = [0]
    for i in range(1, len(t)):
        if (dist[i] - dist[idx[-1]] >= SAMPLE_DIST_M
                or t[i] - t[idx[-1]] >= SAMPLE_MAX_S):
            idx.append(i)
    if idx[-1] != len(t) - 1:
        idx.append(len(t) - 1)
    return np.array(idx)


# ---------- расчёт ----------

def prepare(path):
    """Читает трек, обрезает по взлёту/посадке, возвращает данные и ключи рельефа."""
    t, lat, lon, alt = read_igc(path)
    if len(t) < 10:
        return None, "мало точек"
    fb = flight_bounds(t, lat, lon)
    if fb is None:
        return None, "полёт не найден"
    a, b = fb
    t, lat, lon, alt = t[a:b + 1], lat[a:b + 1], lon[a:b + 1], alt[a:b + 1]
    si = sample_indices(t, lat, lon)
    keys = [key(lat[i], lon[i]) for i in si]
    return (t, lat, lon, alt, si, keys), None


def safety_coef(prep, cache):
    t, lat, lon, alt, si, keys = prep
    elev = np.array([np.nan if cache.get(k) is None else cache[k] for k in keys])
    ok = np.isfinite(elev)
    if ok.sum() < 2:
        return None, "нет данных рельефа"
    terrain = np.interp(t, t[si][ok], elev[ok])
    agl = alt - terrain
    dt = np.diff(t)                          # интервал до следующей точки
    above = agl[:-1] > AGL_LIMIT_M
    total = dt.sum()
    coef = dt[above].sum() / total
    info = (f"полёт {total / 3600:.2f} ч, выше {AGL_LIMIT_M:.0f} м: "
            f"{dt[above].sum() / 3600:.2f} ч")
    return coef, info


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    folders = sorted(p for p in TRACKS_DIR.iterdir() if p.is_dir())
    preps = {}
    for folder in folders:
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() == ".igc")[:3]
        preps[folder.name] = [(f.name, *prepare(f)) for f in files]

    cache = load_cache()
    all_keys = [k for tracks in preps.values() for _, p, _ in tracks if p
                for k in p[5]]
    fetch_elevations(all_keys, cache)

    rows = []
    for name, tracks in preps.items():
        print(f"[{name}]")
        row = [name]
        for fname, prep, err in tracks:
            coef, info = (None, err) if prep is None else safety_coef(prep, cache)
            if coef is None:
                print(f"  {fname}: -  ({info})")
                row.append("-")
            else:
                print(f"  {fname}: {coef:.3f}  ({info})")
                row.append(f"{coef:.3f}")
        row += ["-"] * (4 - len(row))
        rows.append(row)

    header = ["Папка", "Трек 1", "Трек 2", "Трек 3"]
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(4)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
             for r in [header] + rows]
    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nРезультат записан в {OUT_FILE}")


if __name__ == "__main__":
    main()
