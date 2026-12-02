"""Расчёт штрафов за совпадение треков (IGC) в папках tracks/<номер>/.

Для каждой папки (треки берутся по порядку имён файлов):
  * трек #2 сравнивается с #1: если старты дальше 500 км — штраф 0%;
    иначе штраф = длина участков #2, лежащих ближе 3 км к #1,
    в процентах от длины #2;
  * трек #3 сравнивается с #1 и #2 совместно: участок #3 штрафуется,
    если он ближе 3 км хотя бы к одному из них (опорный трек со стартом
    дальше 500 км не учитывается); штраф — в процентах от длины #3.
Таблица «папка / штраф #2 / штраф #3» пишется в penalties.txt.
"""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

EARTH_R = 6371.0          # км
START_LIMIT_KM = 500.0    # старты дальше этого — пару не сравниваем
NEAR_KM = 3.0             # порог "близости" треков
DENSIFY_KM = 0.05         # шаг доуплотнения опорного трека (точность ~25 м)

ROOT = Path(__file__).resolve().parent
TRACKS_DIR = ROOT / "tracks"
OUT_FILE = ROOT / "penalties.txt"


def read_igc(path):
    """Возвращает массив [[lat, lon], ...] в градусах из B-записей IGC."""
    pts = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            if not line.startswith("B") or len(line) < 24:
                continue
            try:
                lat = int(line[7:9]) + int(line[9:14]) / 60000.0
                lon = int(line[15:18]) + int(line[18:23]) / 60000.0
            except ValueError:
                continue
            if line[14] == "S":
                lat = -lat
            if line[23] == "W":
                lon = -lon
            if lat == 0 and lon == 0:
                continue
            pts.append((lat, lon))
    return np.array(pts, dtype=float)


def to_xyz(latlon):
    """Градусы -> декартовы координаты на сфере (км)."""
    lat = np.radians(latlon[:, 0])
    lon = np.radians(latlon[:, 1])
    return EARTH_R * np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )


def segment_lengths(xyz):
    """Длины отрезков между соседними точками (км, по дуге)."""
    chord = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    return 2 * EARTH_R * np.arcsin(np.clip(chord / (2 * EARTH_R), 0, 1))


def densify(xyz, step):
    """Добавляет промежуточные точки, чтобы шаг был не больше step км."""
    if len(xyz) < 2:
        return xyz
    seg = segment_lengths(xyz)
    n = np.maximum(1, np.ceil(seg / step).astype(int))
    parts = []
    for a, b, k in zip(xyz[:-1], xyz[1:], n):
        t = np.arange(k)[:, None] / k
        parts.append(a + (b - a) * t)
    parts.append(xyz[-1:])
    return np.vstack(parts)


def haversine(p, q):
    lat1, lon1, lat2, lon2 = map(np.radians, (p[0], p[1], q[0], q[1]))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def track_penalty(target, refs):
    """Штраф (%) трека target относительно опорных треков refs.

    Опорный трек учитывается, только если его старт ближе START_LIMIT_KM
    к старту target. Точка target считается «близкой», если она ближе
    NEAR_KM хотя бы к одному из учитываемых опорных треков. Штраф — длина
    участков target между близкими точками в процентах от длины target.
    """
    if len(target) < 2:
        return 0.0, "мало точек"
    xyz = to_xyz(target)
    near = np.zeros(len(target), dtype=bool)
    notes = []
    for name, ref in refs:
        if len(ref) < 2:
            notes.append(f"{name}: мало точек")
            continue
        start_dist = haversine(ref[0], target[0])
        if start_dist > START_LIMIT_KM:
            notes.append(f"{name}: старты в {start_dist:.0f} км, не учитывается")
            continue
        notes.append(f"{name}: старты в {start_dist:.1f} км")
        tree = cKDTree(densify(to_xyz(ref), DENSIFY_KM))
        d, _ = tree.query(xyz, distance_upper_bound=NEAR_KM)
        near |= np.isfinite(d) & (d < NEAR_KM)

    seg = segment_lengths(xyz)
    total = seg.sum()
    if total == 0:
        return 0.0, "нулевая длина"
    near_seg = near[:-1] & near[1:]          # отрезок целиком в зоне близости
    near_len = seg[near_seg].sum()
    n_sections = int(np.sum(np.diff(np.concatenate(([0], near_seg.astype(int)))) == 1))
    pct = near_len / total * 100
    info = "; ".join(notes) + (f" | участков {n_sections}, "
                               f"{near_len:.1f} из {total:.1f} км")
    return pct, info


def main():
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    results = []
    for folder in sorted(p for p in TRACKS_DIR.iterdir() if p.is_dir()):
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() == ".igc")[:3]
        tracks = [(f.name, read_igc(f)) for f in files]
        print(f"[{folder.name}]")
        row = [folder.name]
        # трек #2 сравниваем с #1, трек #3 — с #1 и #2 совместно
        for k in (1, 2):
            if k < len(tracks):
                pct, info = track_penalty(tracks[k][1], tracks[:k])
                print(f"  трек #{k + 1} ({tracks[k][0]}): {pct:6.2f}%  ({info})")
                row.append(f"{pct:.2f}%")
            else:
                row.append("-")
        results.append(row)

    header = ["Папка", "Штраф #2", "Штраф #3"]
    widths = [max(len(r[i]) for r in results + [header]) for i in range(3)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
             for r in [header] + results]
    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nРезультат записан в {OUT_FILE}")


if __name__ == "__main__":
    main()
