"""
Оптимизация расположения камер по качеству детекции футболистов.

Задача:
    S_k* = argmax_{S ⊆ P_stands, |S|=k} F_players(S)

где F_players(S) — среднее качество детекции движущихся футболистов за всё
время симуляции, а допустимые позиции — только на трибунах.

Используется жадный (greedy) алгоритм: на каждом шаге добавляется камера,
максимально увеличивающая F_players, с ограничением минимального расстояния
между камерами (чтобы они не дублировали друг друга).
"""

import numpy as np
from typing import List, Tuple

from player_detection import (
    combine_cameras, f_players, player_metrics,
    camera_player_distances, player_detection_distance_based,
    position_detection, OCC_MIN, THETA_REF_DEG,
)


def greedy_optimize_players(
    D_tensor: np.ndarray,        # (P, M, T)
    camera_positions: np.ndarray,  # (P, 3)
    k: int,
    min_separation: float = 20.0,
) -> List[int]:
    """
    Жадно выбирает k камер, максимизирующих F_players.

    Args:
        D_tensor: качество детекции (камера, игрок, время)
        camera_positions: координаты доступных позиций на трибунах
        k: число камер
        min_separation: минимальное расстояние между камерами (м)

    Returns:
        Список индексов выбранных камер (в порядке добавления)
    """
    P = D_tensor.shape[0]
    cams = np.asarray(camera_positions, dtype=np.float64)
    selected: List[int] = []

    for _ in range(k):
        best_i = None
        best_val = -1.0
        for i in range(P):
            if i in selected:
                continue
            # ограничение минимального расстояния
            if selected:
                too_close = any(
                    np.linalg.norm(cams[i] - cams[j]) < min_separation
                    for j in selected
                )
                if too_close:
                    continue
            val = f_players(D_tensor, selected + [i])
            if val > best_val:
                best_val = val
                best_i = i
        if best_i is not None:
            selected.append(best_i)

    return selected


def evaluate_configuration(
    D_tensor: np.ndarray,
    selected: List[int],
    teams: np.ndarray,
    tau: float = 0.6,
) -> dict:
    """
    Полная оценка конфигурации камер: метрики + покадровый score.

    Returns:
        dict с метриками, per-player score и D_combined (M, T)
    """
    D_combined = combine_cameras(D_tensor[selected])  # (M, T)
    metrics = player_metrics(D_combined, teams, tau=tau)
    metrics["D_combined"] = D_combined
    metrics["selected"] = selected
    # средний score во времени (по всем игрокам)
    metrics["score_over_time"] = D_combined.mean(axis=0)  # (T,)
    return metrics


def optimize_for_k_cameras(
    D_tensor: np.ndarray,
    camera_positions: np.ndarray,
    teams: np.ndarray,
    k_values: Tuple[int, ...] = (1, 2, 3),
    min_separation: float = 20.0,
    tau: float = 0.6,
) -> dict:
    """
    Прогоняет оптимизацию для нескольких значений k и считает приросты.

    Returns:
        {
          k: {selected, F_players, F_A, F_B, F_min_player, coverage_tau,
              D_combined, score_over_time, positions},
          'gains': {(1,2): {abs, pct}, (2,3): {...}}
        }
    """
    cams = np.asarray(camera_positions, dtype=np.float64)
    results = {}

    for k in k_values:
        sel = greedy_optimize_players(D_tensor, cams, k, min_separation)
        ev = evaluate_configuration(D_tensor, sel, teams, tau)
        ev["positions"] = cams[sel]
        results[k] = ev

    # приросты между последовательными k
    gains = {}
    ks = list(k_values)
    for a, b in zip(ks[:-1], ks[1:]):
        Fa = results[a]["F_players"]
        Fb = results[b]["F_players"]
        gains[(a, b)] = {
            "abs": Fb - Fa,
            "pct": (Fb - Fa) / Fa * 100 if Fa > 0 else 0.0,
        }
    results["gains"] = gains

    return results


# ===========================================================================
# НЕПРЕРЫВНАЯ оптимизация: камера в любой точке периметра трибун
# ===========================================================================
#
# Вместо 24 фиксированных точек камера может стоять в ЛЮБОЙ точке дорожки,
# опоясывающей поле на расстоянии stand_distance, на высоте stand_height.
# Позиция параметризуется длиной дуги s вдоль прямоугольного периметра.

def perimeter_length(geom) -> float:
    """Полная длина дорожки трибун (прямоугольник со смещением off от поля)."""
    off = geom.stand_distance + 2.0
    Lx = geom.field_length + 2 * off
    Ly = geom.field_width + 2 * off
    return 2.0 * (Lx + Ly)


def perimeter_point(s: float, geom) -> np.ndarray:
    """
    Точка на периметре трибун по длине дуги s (в метрах), высота = stand_height.

    Обход прямоугольника: юг (низ) → восток (право) → север (верх) → запад (лево).
    """
    off = geom.stand_distance + 2.0
    h = geom.stand_height
    x0, x1 = -off, geom.field_length + off
    y0, y1 = -off, geom.field_width + off
    Lx = x1 - x0
    Ly = y1 - y0

    s = s % (2.0 * (Lx + Ly))
    if s < Lx:                       # юг (нижняя сторона)
        return np.array([x0 + s, y0, h], dtype=np.float64)
    s -= Lx
    if s < Ly:                       # восток (правая сторона)
        return np.array([x1, y0 + s, h], dtype=np.float64)
    s -= Ly
    if s < Lx:                       # север (верхняя сторона)
        return np.array([x1 - s, y1, h], dtype=np.float64)
    s -= Lx
    return np.array([x0, y1 - s, h], dtype=np.float64)   # запад (левая сторона)


def _detection_for_position(cam_xyz, player_positions, d_person, p_person,
                            occ_min=OCC_MIN, theta_ref_deg=THETA_REF_DEG):
    """D_im(t) для одной камеры (расстояние × угол обзора) → (M, T)."""
    return position_detection(np.asarray(cam_xyz), player_positions,
                              d_person=d_person, p_person=p_person,
                              occ_min=occ_min, theta_ref_deg=theta_ref_deg)


def objective_value(combined: np.ndarray, objective: str = "coverage",
                    tau: float = 0.6) -> float:
    """
    Значение целевой функции по матрице итогового качества combined (M, T).

      'mean'     — среднее качество детекции по всем игрокам и времени;
      'coverage' — доля (игрок, момент) с качеством ≥ tau (разносит камеры);
      'min'      — качество самого плохо видимого игрока (min по среднему за время).
    """
    if objective == "mean":
        return float(combined.mean())
    if objective == "min":
        return float(combined.mean(axis=1).min())
    if objective == "coverage":
        return float((combined >= tau).mean())
    raise ValueError(f"Unknown objective: {objective}")


def greedy_optimize_continuous(
    player_positions: np.ndarray,   # (M, T, 2)
    geom,
    k: int,
    d_person: float = 40.0,
    p_person: float = 3.0,
    min_separation: float = 20.0,
    n_scan: int = 480,
    refine_iter: int = 40,
    height_bounds: Tuple[float, float] = (5.0, 45.0),
    n_height_scan: int = 9,
    occ_min: float = OCC_MIN,
    theta_ref_deg: float = THETA_REF_DEG,
    objective: str = "coverage",
    tau: float = 0.6,
) -> List[np.ndarray]:
    """
    Жадно выбирает k камер в НЕПРЕРЫВНЫХ позициях (s — дуга по периметру трибун,
    h — высота камеры). Оптимизируются ОБЕ переменные.

    objective — что максимизируется ('coverage' разносит камеры по сторонам,
    'mean' максимизирует среднее качество, 'min' — качество худшего игрока).

    Для каждой камеры:
      1. грубое 2D-сканирование (периметр × высота);
      2. покоординатное уточнение тернарным поиском: по s, затем по h (2 раунда).

    Returns:
        список 3D-позиций камер [x, y, h]
    """
    M, T = player_positions.shape[0], player_positions.shape[1]
    P = perimeter_length(geom)
    h_lo, h_hi = height_bounds
    prod_one_minus = np.ones((M, T), dtype=np.float64)  # ∏(1 - D_i) по выбранным
    selected: List[np.ndarray] = []

    def cam_at(s, h):
        c = perimeter_point(s, geom)
        c[2] = h
        return c

    def gain_at(s, h):
        cam = cam_at(s, h)
        if selected and min(np.linalg.norm(cam - c) for c in selected) < min_separation:
            return -1.0, cam, None
        Dc = _detection_for_position(cam, player_positions, d_person, p_person,
                                     occ_min, theta_ref_deg)
        combined = 1.0 - prod_one_minus * (1.0 - Dc)
        return objective_value(combined, objective, tau), cam, Dc

    def ternary_s(s0, h, half):
        lo, hi = s0 - half, s0 + half
        for _ in range(refine_iter):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            if gain_at(m1, h)[0] < gain_at(m2, h)[0]:
                lo = m1
            else:
                hi = m2
        return 0.5 * (lo + hi)

    def ternary_h(s, h0, half):
        lo, hi = max(h_lo, h0 - half), min(h_hi, h0 + half)
        for _ in range(refine_iter):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            if gain_at(s, m1)[0] < gain_at(s, m2)[0]:
                lo = m1
            else:
                hi = m2
        return 0.5 * (lo + hi)

    heights = np.linspace(h_lo, h_hi, n_height_scan)

    for _ in range(k):
        # 1) грубое 2D-сканирование (периметр × высота)
        best_s, best_h, best_val = 0.0, heights[len(heights) // 2], -1.0
        for j in range(n_scan):
            s = P * j / n_scan
            for h in heights:
                val, _, _ = gain_at(s, h)
                if val > best_val:
                    best_val, best_s, best_h = val, s, h

        # 2) покоординатное уточнение (s ↔ h)
        s_star, h_star = best_s, best_h
        for _ in range(2):
            s_star = ternary_s(s_star, h_star, P / n_scan)
            h_star = ternary_h(s_star, h_star, (h_hi - h_lo) / (n_height_scan - 1))

        val, cam, Dc = gain_at(s_star, h_star)
        if Dc is None:  # уточнение нарушило min_sep — берём грубую точку
            val, cam, Dc = gain_at(best_s, best_h)
        selected.append(cam)
        prod_one_minus *= (1.0 - Dc)

    return selected


def evaluate_positions(
    positions: List[np.ndarray],
    player_positions: np.ndarray,
    teams: np.ndarray,
    d_person: float = 40.0,
    p_person: float = 3.0,
    tau: float = 0.6,
    occ_min: float = OCC_MIN,
    theta_ref_deg: float = THETA_REF_DEG,
) -> dict:
    """Оценка набора камер, заданных явными 3D-позициями (для непрерывного режима)."""
    D_sel = np.stack([
        _detection_for_position(np.asarray(p), player_positions, d_person, p_person,
                                occ_min, theta_ref_deg)
        for p in positions
    ], axis=0)
    D_combined = combine_cameras(D_sel)
    metrics = player_metrics(D_combined, teams, tau=tau)
    metrics["D_combined"] = D_combined
    metrics["D_tensor_sel"] = D_sel            # (k, M, T) — для отрисовки лучей
    metrics["score_over_time"] = D_combined.mean(axis=0)
    metrics["positions"] = np.array(positions)
    metrics["selected"] = list(range(len(positions)))
    return metrics


def optimize_for_k_cameras_continuous(
    player_positions: np.ndarray,
    geom,
    teams: np.ndarray,
    k_values: Tuple[int, ...] = (1, 2, 3),
    d_person: float = 40.0,
    p_person: float = 3.0,
    min_separation: float = 20.0,
    tau: float = 0.6,
    n_scan: int = 480,
    height_bounds: Tuple[float, float] = (5.0, 45.0),
    occ_min: float = OCC_MIN,
    theta_ref_deg: float = THETA_REF_DEG,
    objective: str = "coverage",
) -> dict:
    """Непрерывная оптимизация (позиция + высота) для k=1,2,3 + приросты.

    objective: 'coverage' (по умолчанию, разносит камеры), 'mean' или 'min'.
    """
    results = {}
    for k in k_values:
        pos = greedy_optimize_continuous(
            player_positions, geom, k, d_person, p_person,
            min_separation=min_separation, n_scan=n_scan,
            height_bounds=height_bounds, occ_min=occ_min, theta_ref_deg=theta_ref_deg,
            objective=objective, tau=tau)
        results[k] = evaluate_positions(pos, player_positions, teams,
                                        d_person, p_person, tau, occ_min, theta_ref_deg)

    gains = {}
    ks = list(k_values)
    for a, b in zip(ks[:-1], ks[1:]):
        Fa, Fb = results[a]["F_players"], results[b]["F_players"]
        gains[(a, b)] = {"abs": Fb - Fa, "pct": (Fb - Fa) / Fa * 100 if Fa > 0 else 0.0}
    results["gains"] = gains
    return results


# ===========================================================================
# Трассировка процесса жадного выбора (для визуализации «как выбирались камеры»)
# ===========================================================================

def side_boundaries(geom):
    """Границы сторон по длине дуги s: [(s0, s1, имя), ...]. Порядок как в perimeter_point."""
    off = geom.stand_distance + 2.0
    Lx = geom.field_length + 2 * off
    Ly = geom.field_width + 2 * off
    return [
        (0.0, Lx, "ЮГ"),
        (Lx, Lx + Ly, "ВОСТОК"),
        (Lx + Ly, 2 * Lx + Ly, "СЕВЕР"),
        (2 * Lx + Ly, 2 * (Lx + Ly), "ЗАПАД"),
    ]


def get_camera_side(cam_xyz: np.ndarray, geom) -> str:
    """Определяет на какой стороне находится камера."""
    x, y = cam_xyz[0], cam_xyz[1]
    if y < 0:
        return "СЕВЕР"
    elif y > geom.field_width:
        return "ЮГ"
    elif x < 0:
        return "ЗАПАД"
    elif x > geom.field_length:
        return "ВОСТОК"
    else:
        # Внутри — по доминирующей оси
        cx, cy = geom.field_length / 2, geom.field_width / 2
        if abs(x - cx) > abs(y - cy):
            return "ВОСТОК" if x > cx else "ЗАПАД"
        else:
            return "ЮГ" if y > cy else "СЕВЕР"


def reorder_cameras_by_target_sides(
    positions: List[np.ndarray], geom, target_sides: List[str]
) -> List[np.ndarray]:
    """Переупорядочивает камеры в требуемом порядке сторон."""
    side_map = {}
    for cam in positions:
        side = get_camera_side(cam, geom)
        if side not in side_map:
            side_map[side] = []
        side_map[side].append(cam)

    result = []
    for target_side in target_sides:
        if target_side in side_map and side_map[target_side]:
            result.append(side_map[target_side][0])
    return result


def trace_selection_continuous(
    player_positions: np.ndarray,
    geom,
    k: int,
    d_person: float = 40.0,
    p_person: float = 3.0,
    min_separation: float = 20.0,
    n_scan: int = 360,
    height_bounds: Tuple[float, float] = (5.0, 45.0),
    n_height_scan: int = 9,
    occ_min: float = OCC_MIN,
    theta_ref_deg: float = THETA_REF_DEG,
    objective: str = "coverage",
    tau: float = 0.6,
):
    """
    Повторяет жадный выбор, но ЗАПИСЫВАЕТ кривую предельной выгоды вдоль периметра
    на каждом шаге (огибающая по высоте). Возвращает (steps, selected_positions).

    steps[i] = {
        's': (n_scan,)         — длина дуги вдоль периметра,
        'val': (n_scan,)       — F_players(выбранные + камера в точке s) при лучшей высоте,
        'best_h': (n_scan,)    — оптимальная высота в точке s,
        'chosen_cam': (3,)     — выбранная камера на этом шаге,
        'chosen_s', 'chosen_val', 'chosen_h'
    }
    """
    M, T = player_positions.shape[0], player_positions.shape[1]
    P = perimeter_length(geom)
    heights = np.linspace(height_bounds[0], height_bounds[1], n_height_scan)
    prod_one_minus = np.ones((M, T), dtype=np.float64)
    selected = []
    steps = []

    for _ in range(k):
        s_arr = np.zeros(n_scan)
        val_arr = np.full(n_scan, np.nan)
        bh_arr = np.full(n_scan, np.nan)
        best = (-1.0, None, None, None, None)  # val, cam, s, h, Dc

        for j in range(n_scan):
            s = P * j / n_scan
            s_arr[j] = s
            best_v, best_h, best_Dc, best_cam = -1.0, None, None, None
            for h in heights:
                cam = perimeter_point(s, geom)
                cam[2] = h
                if selected and min(np.linalg.norm(cam - c) for c in selected) < min_separation:
                    continue
                Dc = position_detection(cam, player_positions, d_person, p_person,
                                        occ_min, theta_ref_deg)
                v = objective_value(1.0 - prod_one_minus * (1.0 - Dc), objective, tau)
                if v > best_v:
                    best_v, best_h, best_Dc, best_cam = v, h, Dc, cam
            if best_v >= 0:
                val_arr[j] = best_v
                bh_arr[j] = best_h
                if best_v > best[0]:
                    best = (best_v, best_cam, s, best_h, best_Dc)

        steps.append({
            "s": s_arr, "val": val_arr, "best_h": bh_arr,
            "chosen_cam": best[1], "chosen_s": best[2],
            "chosen_val": best[0], "chosen_h": best[3],
        })
        prod_one_minus *= (1.0 - best[4])
        selected.append(best[1])

    return steps, selected
