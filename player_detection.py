"""
Качество детекции футболистов камерами на трибунах.

Ключевое отличие от score по зонам: здесь оценивается, насколько хорошо
каждый КОНКРЕТНЫЙ движущийся игрок детектируется в каждый момент времени.

Качество детекции игрока зависит от:
  1. расстояния камера→игрок (дальше → хуже);
  2. видимого размера игрока в кадре (size ~ H/d).

Модели реализованы векторно (numpy) для скорости при большом числе
(позиция камеры × игрок × время) комбинаций.
"""

import numpy as np
from typing import List, Optional


# ---------------------------------------------------------------------------
# 1. Усиленная функция качества вблизи камеры (для heatmap по полю/зонам)
# ---------------------------------------------------------------------------

def quality_field(
    distance: np.ndarray,
    d0: float = 30.0,
    p: float = 3.0,
    near_bonus: float = 0.15,
    r_near: float = 20.0,
) -> np.ndarray:
    """
    Качество детекции точки поля как функция расстояния до камеры.

        q(x,y) = 1 / (1 + (d/d0)^p)
        q_final = min(1, q + b * max(0, 1 - d/r_near))

    Параметры:
        d0      — характерная дистанция качественной детекции (м).
                  Меньше d0 → быстрее падает качество с расстоянием.
        p       — резкость убывания. Больше p → более резкая граница
                  между "видно хорошо" и "видно плохо".
        near_bonus (b) — добавка за близость к камере [0..1].
        r_near  — радиус ближней зоны, где действует бонус (м).

    distance: скаляр или массив расстояний.
    """
    distance = np.asarray(distance, dtype=np.float64)
    q = 1.0 / (1.0 + (distance / d0) ** p)
    bonus = near_bonus * np.maximum(0.0, 1.0 - distance / r_near)
    return np.minimum(1.0, q + bonus)


# ---------------------------------------------------------------------------
# 2. Качество детекции конкретного игрока одной камерой
# ---------------------------------------------------------------------------

def player_detection_distance_based(
    distance: np.ndarray,
    d_person: float = 30.0,
    p_person: float = 3.0,
) -> np.ndarray:
    """
    Основная модель: качество детекции игрока убывает с расстоянием.

        D_im = 1 / (1 + (d_im / d_person)^p_person)

    d_person   — дистанция, на которой игрок ещё хорошо детектируется (м);
    p_person   — резкость падения качества.
    """
    distance = np.asarray(distance, dtype=np.float64)
    return 1.0 / (1.0 + (distance / d_person) ** p_person)


def player_detection_size_based(
    distance: np.ndarray,
    person_height: float = 1.8,
    focal: float = 1200.0,
    size_min: float = 28.0,
    a: float = 0.25,
) -> np.ndarray:
    """
    Альтернативная модель через видимый размер игрока в кадре.

        size_im = f * H_person / d_im      (высота в "пикселях")
        D_im    = sigma( a * (size_im - size_min) )

    Чем дальше игрок, тем меньше его видимый размер, тем хуже детекция.
    Логистическая функция даёт мягкий порог уверенной детекции.
    """
    distance = np.asarray(distance, dtype=np.float64)
    size_im = focal * person_height / np.maximum(distance, 1e-6)
    return 1.0 / (1.0 + np.exp(-a * (size_im - size_min)))


def visible_size(distance: np.ndarray, person_height: float = 1.8,
                 focal: float = 1200.0) -> np.ndarray:
    """Видимый размер игрока в кадре (для пояснений/диагностики)."""
    distance = np.asarray(distance, dtype=np.float64)
    return focal * person_height / np.maximum(distance, 1e-6)


# ---------------------------------------------------------------------------
# 2b. Угол обзора (перекрытие игроков) — даёт оптимум по высоте камеры
# ---------------------------------------------------------------------------
#
# При малом угле возвышения камеры игроки заслоняют друг друга (occlusion);
# при большом угле (вид сверху) перекрытие меньше. Угол растёт с высотой
# камеры h и падает с горизонтальным расстоянием d_h:
#       theta = arctan(h / d_h)
# Фактор видимости: occ_min при theta→0 и → 1 при theta ≥ theta_ref.
# Высокая камера улучшает угол, но увеличивает 3D-дистанцию → есть оптимум.

# Параметры модели угла (значения по умолчанию)
OCC_MIN = 0.35           # базовая видимость при «настильном» угле
THETA_REF_DEG = 35.0     # угол, при котором перекрытие практически снято


def angle_visibility(horizontal_dist: np.ndarray, height: float,
                     occ_min: float = OCC_MIN,
                     theta_ref_deg: float = THETA_REF_DEG) -> np.ndarray:
    """Фактор видимости [occ_min..1] из-за перекрытия игроков (зависит от угла)."""
    d_h = np.asarray(horizontal_dist, dtype=np.float64)
    theta = np.arctan2(height, np.maximum(d_h, 1e-6))
    af = np.clip(np.sin(theta) / np.sin(np.radians(theta_ref_deg)), 0.0, 1.0)
    return occ_min + (1.0 - occ_min) * af


def position_detection(
    cam_xyz: np.ndarray,           # (3,) позиция камеры [x, y, h]
    player_positions: np.ndarray,  # (M, T, 2)
    d_person: float = 40.0,
    p_person: float = 3.0,
    occ_min: float = OCC_MIN,
    theta_ref_deg: float = THETA_REF_DEG,
) -> np.ndarray:
    """
    Единая модель качества детекции игрока одной камерой: расстояние × угол.

        D = D_dist(d_3D) * vis_angle(theta)

    Высота камеры влияет двояко: ↑h → ↑3D-дистанция (хуже) и ↑угол (лучше).
    Returns: (M, T)
    """
    cam = np.asarray(cam_xyz, dtype=np.float64)
    pos = np.asarray(player_positions, dtype=np.float64)
    dx = pos[:, :, 0] - cam[0]
    dy = pos[:, :, 1] - cam[1]
    d_h = np.sqrt(dx ** 2 + dy ** 2)
    h = cam[2]
    d3 = np.sqrt(d_h ** 2 + h ** 2)
    D_dist = 1.0 / (1.0 + (d3 / d_person) ** p_person)
    return D_dist * angle_visibility(d_h, h, occ_min, theta_ref_deg)


# ---------------------------------------------------------------------------
# 3. Тензор качества: камера × игрок × время
# ---------------------------------------------------------------------------

def camera_player_distances(
    camera_positions: np.ndarray,  # (P, 3)
    player_positions: np.ndarray,  # (M, T, 2)
) -> np.ndarray:
    """
    3D-расстояния от каждой камеры до каждого игрока в каждый момент.

    Игроки находятся на земле (z=0), камеры подняты на трибунах (z=h).

    Returns:
        distances (P, M, T)
    """
    cams = np.asarray(camera_positions, dtype=np.float64)   # (P, 3)
    pos = np.asarray(player_positions, dtype=np.float64)    # (M, T, 2)
    P = cams.shape[0]
    M, T, _ = pos.shape

    dist = np.zeros((P, M, T), dtype=np.float64)
    for pi in range(P):
        dx = pos[:, :, 0] - cams[pi, 0]
        dy = pos[:, :, 1] - cams[pi, 1]
        dz = cams[pi, 2]  # игрок на z=0
        dist[pi] = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    return dist


def detection_tensor(
    camera_positions: np.ndarray,
    player_positions: np.ndarray,
    d_person: float = 30.0,
    p_person: float = 3.0,
) -> np.ndarray:
    """
    Качество детекции D_im(t) для каждой камеры, игрока, момента времени.

    Returns:
        D (P, M, T) — качество детекции игрока m камерой p в момент t
    """
    dist = camera_player_distances(camera_positions, player_positions)
    return player_detection_distance_based(dist, d_person=d_person, p_person=p_person)


# ---------------------------------------------------------------------------
# 4. Объединение качества от нескольких камер (вероятностное)
# ---------------------------------------------------------------------------

def combine_cameras(D_subset: np.ndarray) -> np.ndarray:
    """
    Вероятностное объединение качества от набора камер:

        D_m(t; S) = 1 - ∏_{i∈S} (1 - D_im(t))

    Args:
        D_subset: (k, M, T) — качество детекции от k выбранных камер
    Returns:
        (M, T) — итоговое качество детекции игрока во времени
    """
    if D_subset.shape[0] == 0:
        return np.zeros(D_subset.shape[1:], dtype=np.float64)
    return 1.0 - np.prod(1.0 - D_subset, axis=0)


# ---------------------------------------------------------------------------
# 5. Метрики по футболистам
# ---------------------------------------------------------------------------

def player_metrics(
    D_combined: np.ndarray,   # (M, T)
    teams: np.ndarray,        # (M,)
    tau: float = 0.6,
) -> dict:
    """
    Считает агрегированные метрики качества детекции футболистов.

        F_players      = средн. по всем игрокам и времени
        F_A, F_B       = средн. по командам
        F_min_player   = min_m ( средн_t D_m )
        coverage_tau   = доля (игрок, момент) с D >= tau

    Returns:
        словарь метрик
    """
    per_player_mean = D_combined.mean(axis=1)  # (M,) средн. по времени

    return {
        "F_players": float(D_combined.mean()),
        "F_A": float(D_combined[teams == 0].mean()),
        "F_B": float(D_combined[teams == 1].mean()),
        "F_min_player": float(per_player_mean.min()),
        "coverage_tau": float((D_combined >= tau).mean()),
        "per_player_mean": per_player_mean,
    }


def ball_detection(
    cam_xyz: np.ndarray,           # (3,) позиция камеры [x, y, h]
    ball_positions: np.ndarray,    # (T, 2) позиции мяча во времени
    d_ball: float = 25.0,          # мяч мельче игрока, параметр меньше
    p_ball: float = 3.5,           # резче падает качество (мяч сложнее видеть)
    occ_min: float = OCC_MIN,
    theta_ref_deg: float = THETA_REF_DEG,
) -> np.ndarray:
    """
    Модель качества детекции мяча одной камерой.

    Мяч меньше игрока (диаметр ~0.22м), поэтому d_ball < d_person (25 vs 40).

    Returns: (T,) качество детекции мяча в каждый момент времени
    """
    cam = np.asarray(cam_xyz, dtype=np.float64)
    ball = np.asarray(ball_positions, dtype=np.float64)
    dx = ball[:, 0] - cam[0]
    dy = ball[:, 1] - cam[1]
    d_h = np.sqrt(dx ** 2 + dy ** 2)
    h = cam[2]
    d3 = np.sqrt(d_h ** 2 + h ** 2)
    D_dist = 1.0 / (1.0 + (d3 / d_ball) ** p_ball)
    return D_dist * angle_visibility(d_h, h, occ_min, theta_ref_deg)


def f_players(D_tensor: np.ndarray, selected: List[int]) -> float:
    """
    Целевая функция оптимизации: среднее качество детекции футболистов
    для набора камер `selected` (индексы в D_tensor).

        F_players(S) = mean_{m,t} [ 1 - ∏_{i∈S}(1 - D_im(t)) ]
    """
    if not selected:
        return 0.0
    combined = combine_cameras(D_tensor[selected])
    return float(combined.mean())
