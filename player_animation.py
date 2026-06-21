"""
Динамическая визуализация: камеры стоят на трибунах, футболисты двигаются,
над каждым игроком в реальном времени обновляется его score детекции.

Использует matplotlib.animation.FuncAnimation.

Pipeline:
  1. камеры уже зафиксированы (оптимальны для траекторий) — не двигаются;
  2. на каждом кадре t обновляются позиции игроков и мяча;
  3. пересчитывается D_im(t) и итоговый D_m(t;S) = 1 - ∏(1 - D_im(t));
  4. обновляются: цвет/позиция игроков, подписи score, лучи камера→игрок,
     заголовок с текущим средним score.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle, Patch

from player_detection import (
    camera_player_distances,
    player_detection_distance_based,
    position_detection,
    combine_cameras,
)
from player_visualization import draw_field, CAM_COLORS


def _score_color(s):
    """Цвет по уровню score: зелёный / оранжевый / красный."""
    if s >= 0.75:
        return "#33dd55"
    if s >= 0.5:
        return "#ffbb33"
    return "#ff4444"


def build_animation(
    sim,
    camera_positions,
    selected,
    d_person=30.0,
    p_person=3.0,
    draw_all_rays=False,
    ray_score_threshold=0.25,
    show_labels=True,
    figsize=(15, 9),
    title_prefix="",
    interval=60,
):
    """
    Строит FuncAnimation движения игроков с живым score детекции.

    Args:
        sim: MatchSimulation (positions (M,T,2), ball (T,2), teams, is_gk)
        camera_positions: (P,3) все позиции на трибунах
        selected: индексы выбранных камер
        d_person, p_person: параметры score детекции игрока
        draw_all_rays: True — лучи от всех камер ко всем игрокам;
                       False — только от лучшей камеры к каждому игроку
        ray_score_threshold: не рисовать лучи слабее этого порога
        show_labels: показывать ли подпись "P{m}: score" над игроком
        interval: задержка между кадрами (мс)

    Returns:
        (fig, anim)
    """
    L, W = sim.field_length, sim.field_width
    M, T = sim.n_players, sim.n_steps
    cams = np.asarray(camera_positions)
    sel_cams = cams[selected]
    k = len(selected)

    # Предрасчёт качества: D_sel (k, M, T) и объединённое D_comb (M, T)
    D_sel = np.stack([
        position_detection(cam, sim.positions, d_person=d_person, p_person=p_person)
        for cam in sel_cams
    ], axis=0) if k > 0 else np.zeros((0, M, T))
    D_comb = combine_cameras(D_sel) if k > 0 else np.zeros((M, T))

    # индекс лучшей камеры для каждого игрока в каждый момент (для draw_all_rays=False)
    if k > 0:
        best_cam = np.argmax(D_sel, axis=0)  # (M, T)
    else:
        best_cam = np.zeros((M, T), dtype=int)

    # --- фигура и статичные элементы ---
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0a0a0a")
    draw_field(ax, L, W)

    # камеры (неподвижны)
    for idx, cam in enumerate(sel_cams):
        col = CAM_COLORS[idx % len(CAM_COLORS)]
        ax.scatter(cam[0], cam[1], s=340, c=col, marker="*", ec="white", lw=2, zorder=20)
        ax.text(cam[0], cam[1] - 4, f"Cam {idx+1}\n({cam[0]:.0f},{cam[1]:.0f},h={cam[2]:.0f})",
                ha="center", va="top", fontsize=8, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=col, alpha=0.85), zorder=21)

    ax.set_xlim(-18, L + 18)
    ax.set_ylim(-22, W + 18)
    ax.set_aspect("equal")
    ax.tick_params(colors="white")
    ax.set_xlabel("Длина (м)", color="white", fontsize=11)
    ax.set_ylabel("Ширина (м)", color="white", fontsize=11)

    # --- динамические артисты ---
    # лучи: заранее создаём пул линий (макс k*M), будем включать/выключать
    n_rays = k * M if draw_all_rays else M
    ray_lines = [ax.plot([], [], lw=1, zorder=4)[0] for _ in range(n_rays)]

    # игроки
    player_scatter = ax.scatter(
        sim.positions[:, 0, 0], sim.positions[:, 0, 1],
        s=120, c="#cccccc", ec="white", lw=1.0, zorder=10)

    # подписи score
    labels = []
    if show_labels:
        for m in range(M):
            t = ax.text(0, 0, "", fontsize=7, ha="center", va="bottom",
                        color="white", fontweight="bold", zorder=12)
            labels.append(t)

    # мяч
    ball_scatter = ax.scatter([sim.ball[0, 0]], [sim.ball[0, 1]],
                              s=70, c="white", marker="o", ec="black", lw=1.2, zorder=15)

    title = ax.set_title("", color="white", fontsize=13, fontweight="bold", pad=12)

    legend = [
        Patch(facecolor="#33dd55", label="score ≥ 0.75"),
        Patch(facecolor="#ffbb33", label="0.5 – 0.75"),
        Patch(facecolor="#ff4444", label="score < 0.5"),
        Patch(facecolor="white", edgecolor="black", label="Мяч"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=8,
              facecolor="#1a1a1a", edgecolor="white", labelcolor="white", framealpha=0.9)

    def update(t):
        pos = sim.positions[:, t, :]          # (M, 2)
        scores = D_comb[:, t]                 # (M,)

        # игроки: позиция + цвет по score
        player_scatter.set_offsets(pos)
        player_scatter.set_color([_score_color(s) for s in scores])
        # размер чуть растёт со score (заметнее уверенно детектируемые)
        player_scatter.set_sizes(70 + 120 * scores)

        # мяч
        ball_scatter.set_offsets(sim.ball[t][None, :])

        # подписи
        if show_labels:
            for m in range(M):
                labels[m].set_position((pos[m, 0], pos[m, 1] + 1.6))
                labels[m].set_text(f"P{m}: {scores[m]:.2f}")
                labels[m].set_color(_score_color(scores[m]))

        # лучи
        ri = 0
        if draw_all_rays:
            for ci in range(k):
                cam = sel_cams[ci]
                for m in range(M):
                    q = D_sel[ci, m, t]
                    line = ray_lines[ri]; ri += 1
                    if q < ray_score_threshold:
                        line.set_data([], [])
                        continue
                    line.set_data([cam[0], pos[m, 0]], [cam[1], pos[m, 1]])
                    line.set_color(CAM_COLORS[ci % len(CAM_COLORS)])
                    line.set_alpha(min(1.0, 0.15 + 0.85 * q))
                    line.set_linewidth(0.3 + 2.0 * q)
        else:
            for m in range(M):
                ci = int(best_cam[m, t])
                cam = sel_cams[ci]
                q = D_sel[ci, m, t]
                line = ray_lines[ri]; ri += 1
                if q < ray_score_threshold:
                    line.set_data([], [])
                    continue
                line.set_data([cam[0], pos[m, 0]], [cam[1], pos[m, 1]])
                line.set_color(CAM_COLORS[ci % len(CAM_COLORS)])
                line.set_alpha(min(1.0, 0.15 + 0.85 * q))
                line.set_linewidth(0.3 + 2.0 * q)

        title.set_text(f"{title_prefix}k={k} cameras | frame={t} | "
                       f"mean detection score={scores.mean():.3f}")

        return [player_scatter, ball_scatter, title, *ray_lines, *labels]

    anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
    return fig, anim


def build_ball_animation(
    sim,
    camera_positions,
    selected,
    d_ball=25.0,
    p_ball=3.5,
    figsize=(15, 9),
    title_prefix="",
    interval=60,
):
    """
    Анимация движения мяча с показом качества детекции.

    Args:
        sim: MatchSimulation (ball (T,2), positions для контекста)
        camera_positions: (P,3) все позиции на трибунах
        selected: индексы выбранных камер
        d_ball, p_ball: параметры детекции мяча
        interval: задержка между кадрами (мс)

    Returns:
        (fig, anim)
    """
    from player_detection import ball_detection, combine_cameras

    L, W = sim.field_length, sim.field_width
    T = sim.n_steps
    cams = np.asarray(camera_positions)
    sel_cams = cams[selected]
    k = len(selected)

    # Предрасчёт качества мяча: D_sel (k, T) и объединённое D_ball (T,)
    # d_ball=40 (как игроки, но p_ball выше — мяч сложнее видеть)
    D_sel = np.stack([
        ball_detection(cam, sim.ball, d_ball=40.0, p_ball=3.0)
        for cam in sel_cams
    ], axis=0) if k > 0 else np.zeros((0, T))
    D_ball = combine_cameras(D_sel) if k > 0 else np.zeros(T)

    # Индекс лучшей камеры для мяча в каждый момент
    if k > 0:
        best_cam = np.argmax(D_sel, axis=0)  # (T,)
    else:
        best_cam = np.zeros(T, dtype=int)

    # --- фигура и статичные элементы ---
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0a0a0a")
    draw_field(ax, L, W)

    # камеры
    for idx, cam in enumerate(sel_cams):
        col = CAM_COLORS[idx % len(CAM_COLORS)]
        ax.scatter(cam[0], cam[1], s=340, c=col, marker="*", ec="white", lw=2, zorder=20)
        ax.text(cam[0], cam[1] - 4, f"Cam {idx+1}\n({cam[0]:.0f},{cam[1]:.0f},h={cam[2]:.0f})",
                ha="center", va="top", fontsize=8, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=col, alpha=0.85), zorder=21)

    ax.set_xlim(-18, L + 18)
    ax.set_ylim(-22, W + 18)
    ax.set_aspect("equal")
    ax.tick_params(colors="white")
    ax.set_xlabel("Длина (м)", color="white", fontsize=11)
    ax.set_ylabel("Ширина (м)", color="white", fontsize=11)

    # --- динамические артисты ---
    # лучи: пул из k линий (по одной от каждой камеры к мячу)
    ray_lines = [ax.plot([], [], lw=1, zorder=4)[0] for _ in range(k)]

    # мяч
    ball_scatter = ax.scatter([sim.ball[0, 0]], [sim.ball[0, 1]],
                              s=120, c="white", marker="o", ec="black", lw=1.5, zorder=15)

    # подпись качества мяча
    ball_text = ax.text(0, 0, "", fontsize=11, ha="center", va="bottom",
                        color="white", fontweight="bold", zorder=16,
                        bbox=dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.7))

    title = ax.set_title("", color="white", fontsize=13, fontweight="bold", pad=12)

    legend = [
        Patch(facecolor="#33dd55", label="D ≥ 0.75 (отлично)"),
        Patch(facecolor="#ffbb33", label="0.5 ≤ D < 0.75 (средне)"),
        Patch(facecolor="#ff4444", label="D < 0.5 (плохо)"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=9,
              facecolor="#1a1a1a", edgecolor="white", labelcolor="white", framealpha=0.9)

    def _ball_color(d):
        """Цвет мяча по качеству детекции."""
        if d >= 0.75:
            return "#33dd55"
        if d >= 0.5:
            return "#ffbb33"
        return "#ff4444"

    def update(t):
        bx, by = sim.ball[t]
        d_ball_t = D_ball[t]

        # мяч: позиция + цвет по качеству
        ball_scatter.set_offsets([[bx, by]])
        ball_scatter.set_color([_ball_color(d_ball_t)])
        ball_scatter.set_sizes([80 + 200 * d_ball_t])  # размер растёт со качеством

        # подпись качества мяча
        ball_text.set_position((bx, by + 3))
        ball_text.set_text(f"D={d_ball_t:.3f}")
        ball_text.set_color(_ball_color(d_ball_t))

        # лучи от камер к мячу (видны всегда, даже при низком качестве)
        for ci in range(k):
            cam = sel_cams[ci]
            d = D_sel[ci, t]
            line = ray_lines[ci]
            if d < 0.01:  # совсем минимальный порог
                line.set_data([], [])
                continue
            line.set_data([cam[0], bx], [cam[1], by])
            line.set_color(CAM_COLORS[ci % len(CAM_COLORS)])
            line.set_alpha(min(1.0, 0.25 + 0.75 * d))  # видны ярче даже при d=0
            line.set_linewidth(0.6 + 2.5 * d)  # толще всегда

        title.set_text(f"{title_prefix}k={k} камер | frame={t} | "
                      f"D_ball={d_ball_t:.3f} | mean_D={D_ball.mean():.3f}")

        return [ball_scatter, ball_text, title, *ray_lines]

    anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
    return fig, anim
