"""
Визуализация качества детекции футболистов.

Содержит:
  - draw_field         — поле с разметкой и трибунами;
  - plot_configuration — поле + камеры + лучи к игрокам + траектории + текущие
                         позиции, окрашенные по качеству детекции;
  - plot_detection_heatmap — heatmap среднего качества детекции по полю;
  - plot_score_over_time   — средний score детекции во времени;
  - plot_summary           — итоговый score и приросты для k=1,2,3.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Patch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from player_detection import (
    quality_field,
    camera_player_distances,
    player_detection_distance_based,
    position_detection,
    angle_visibility,
    combine_cameras,
)

CAM_COLORS = ["#ff3b3b", "#3b7bff", "#3bff6e", "#ffcc00", "#cc3bff"]


def draw_field(ax, L, W, stand_band=14.0):
    """Рисует футбольное поле с разметкой и трибунами вокруг."""
    # Трибуны
    ax.add_patch(Rectangle((-stand_band, -stand_band), L + 2 * stand_band, stand_band,
                           facecolor="#3a3a3a", alpha=0.55, zorder=0))
    ax.add_patch(Rectangle((-stand_band, W), L + 2 * stand_band, stand_band,
                           facecolor="#3a3a3a", alpha=0.55, zorder=0))
    ax.add_patch(Rectangle((-stand_band, 0), stand_band, W,
                           facecolor="#3a3a3a", alpha=0.55, zorder=0))
    ax.add_patch(Rectangle((L, 0), stand_band, W,
                           facecolor="#3a3a3a", alpha=0.55, zorder=0))

    # Газон
    ax.add_patch(Rectangle((0, 0), L, W, facecolor="#1f5c1f", ec="white", lw=2.5, zorder=1))

    # Разметка
    ax.plot([L / 2, L / 2], [0, W], "w-", lw=1.4, zorder=2)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec="white", lw=1.2, zorder=2))
    ax.plot(L / 2, W / 2, "w.", ms=5, zorder=2)

    pen_h, pen_w = 16.5, 40.32
    ax.add_patch(Rectangle((0, (W - pen_w) / 2), pen_h, pen_w, fill=False, ec="white", lw=1.1, zorder=2))
    ax.add_patch(Rectangle((L - pen_h, (W - pen_w) / 2), pen_h, pen_w, fill=False, ec="white", lw=1.1, zorder=2))

    g_h, g_w = 5.5, 18.32
    ax.add_patch(Rectangle((0, (W - g_w) / 2), g_h, g_w, fill=False, ec="white", lw=1.1, zorder=2))
    ax.add_patch(Rectangle((L - g_h, (W - g_w) / 2), g_h, g_w, fill=False, ec="white", lw=1.1, zorder=2))

    ax.plot(11, W / 2, "w.", ms=4, zorder=2)
    ax.plot(L - 11, W / 2, "w.", ms=4, zorder=2)
    ax.plot([0, 0], [(W - 7.32) / 2, (W + 7.32) / 2], "y-", lw=3, zorder=2)
    ax.plot([L, L], [(W - 7.32) / 2, (W + 7.32) / 2], "y-", lw=3, zorder=2)


def plot_configuration(sim, camera_positions, selected, D_tensor,
                       frame=None, title="", figsize=(16, 10),
                       d_person=30.0, p_person=3.0):
    """
    Полная визуализация конфигурации камер для одного кадра времени.

    Показывает: поле, трибуны, камеры, лучи камера→игрок (яркость ∝ качеству),
    траектории игроков, текущие позиции, окрашенные по итоговому качеству.
    """
    L, W = sim.field_length, sim.field_width
    T = sim.n_steps
    if frame is None:
        frame = T // 2

    cams = np.asarray(camera_positions)
    sel_cams = cams[selected]

    # Итоговое качество детекции каждого игрока в этом кадре
    D_comb = combine_cameras(D_tensor[selected])  # (M, T)
    q_frame = D_comb[:, frame]                    # (M,)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0a0a0a")

    draw_field(ax, L, W)

    norm = Normalize(vmin=0, vmax=1)
    cmap = plt.cm.RdYlGn

    # Траектории игроков (бледные линии)
    for m in range(sim.n_players):
        col = "#4488ff" if sim.teams[m] == 0 else "#ff5555"
        ax.plot(sim.positions[m, :, 0], sim.positions[m, :, 1],
                color=col, lw=0.5, alpha=0.18, zorder=3)

    # Лучи камера→игрок, яркость ∝ качеству детекции этого игрока этой камерой
    for ci, cam in zip(selected, sel_cams):
        D_ic = position_detection(cam, sim.positions,
                                  d_person=d_person, p_person=p_person)  # (M, T)
        for m in range(sim.n_players):
            q = D_ic[m, frame]
            if q < 0.05:
                continue
            ax.plot([cam[0], sim.positions[m, frame, 0]],
                    [cam[1], sim.positions[m, frame, 1]],
                    color="#dddddd", lw=0.3 + 1.6 * q, alpha=0.10 + 0.45 * q, zorder=4)

    # Текущие позиции игроков, цвет = итоговое качество детекции
    for m in range(sim.n_players):
        x, y = sim.positions[m, frame]
        marker = "s" if sim.is_gk[m] else ("o" if sim.teams[m] == 0 else "^")
        ax.scatter(x, y, s=130 if sim.is_gk[m] else 95,
                   c=[cmap(norm(q_frame[m]))], marker=marker,
                   ec="white", lw=1.0, zorder=6)

    # Мяч
    bx, by = sim.ball[frame]
    ax.scatter(bx, by, s=70, c="white", marker="o", ec="black", lw=1.2, zorder=7)

    # Камеры
    for idx, (ci, cam) in enumerate(zip(selected, sel_cams)):
        col = CAM_COLORS[idx % len(CAM_COLORS)]
        ax.scatter(cam[0], cam[1], s=320, c=col, marker="*", ec="white", lw=2, zorder=10)
        ax.text(cam[0], cam[1] - 4, f"C{idx + 1}\n(h={cam[2]:.0f}m)",
                ha="center", va="top", fontsize=9, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=col, alpha=0.85), zorder=11)

    ax.set_xlim(-18, L + 18)
    ax.set_ylim(-18, W + 18)
    ax.set_aspect("equal")
    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Длина (м)", color="white", fontsize=11)
    ax.set_ylabel("Ширина (м)", color="white", fontsize=11)
    ax.tick_params(colors="white")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02, fraction=0.035)
    cbar.set_label("D (качество детекции)", color="white", fontsize=10)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.set_ticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color="white")
    cbar.ax.tick_params(colors="white")

    legend = [
        Patch(facecolor="#4488ff", label="Команда A"),
        Patch(facecolor="#ff5555", label="Команда B"),
        Patch(facecolor="white", edgecolor="black", label="Мяч"),
        Patch(facecolor=CAM_COLORS[0], label="Камера"),
        Patch(facecolor="#55dd77", label="D≥0.75"),
        Patch(facecolor="#ffbb33", label="0.5≤D<0.75"),
        Patch(facecolor="#ff4444", label="D<0.5"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=8,
              facecolor="#1a1a1a", edgecolor="white", labelcolor="white", framealpha=0.9)

    plt.tight_layout()
    return fig


def plot_detection_heatmap(camera_positions, selected, sim,
                           title="", figsize=(15, 9),
                           d_person=30.0, p_person=3.0, grid_res=120):
    """
    Heatmap итогового качества детекции по полю: в каждой точке поля считается
    D(x,y; S) = 1 - ∏(1 - D_i(x,y)) для выбранных камер (статично по геометрии).
    """
    L, W = sim.field_length, sim.field_width
    cams = np.asarray(camera_positions)[selected]

    xs = np.linspace(0, L, grid_res)
    ys = np.linspace(0, W, int(grid_res * W / L))
    XX, YY = np.meshgrid(xs, ys)

    # качество от каждой камеры в каждой точке (расстояние × угол обзора)
    one_minus = np.ones_like(XX)
    for cam in cams:
        d_h = np.sqrt((XX - cam[0]) ** 2 + (YY - cam[1]) ** 2)
        d3 = np.sqrt(d_h ** 2 + cam[2] ** 2)
        D_dist = 1.0 / (1.0 + (d3 / d_person) ** p_person)
        Di = D_dist * angle_visibility(d_h, cam[2])
        one_minus *= (1.0 - Di)
    D = 1.0 - one_minus

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0a0a0a")

    im = ax.imshow(D, extent=[0, L, 0, W], origin="lower",
                   cmap="RdYlGn", vmin=0, vmax=1, aspect="equal", zorder=1)

    # контурные линии с числовыми подписями
    cs = ax.contour(np.linspace(0, L, D.shape[1]), np.linspace(0, W, D.shape[0]), D,
                    levels=[0.2, 0.4, 0.6, 0.8], colors="white", linewidths=0.7,
                    alpha=0.4, zorder=2)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f", colors="white")

    # разметка поля полупрозрачно поверх heatmap
    ax.plot([L / 2, L / 2], [0, W], "w-", lw=1.2, alpha=0.5, zorder=3)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec="white", lw=1.0, alpha=0.5, zorder=3))
    ax.plot(L / 2, W / 2, "w.", ms=4, alpha=0.5, zorder=3)
    pen_h, pen_w = 16.5, 40.32
    ax.add_patch(Rectangle((0, (W - pen_w) / 2), pen_h, pen_w, fill=False, ec="white", lw=0.9, alpha=0.5, zorder=3))
    ax.add_patch(Rectangle((L - pen_h, (W - pen_w) / 2), pen_h, pen_w, fill=False, ec="white", lw=0.9, alpha=0.5, zorder=3))
    g_h, g_w = 5.5, 18.32
    ax.add_patch(Rectangle((0, (W - g_w) / 2), g_h, g_w, fill=False, ec="white", lw=0.9, alpha=0.5, zorder=3))
    ax.add_patch(Rectangle((L - g_h, (W - g_w) / 2), g_h, g_w, fill=False, ec="white", lw=0.9, alpha=0.5, zorder=3))

    # камеры
    for idx, cam in enumerate(cams):
        col = CAM_COLORS[idx % len(CAM_COLORS)]
        ax.scatter(cam[0], cam[1], s=300, c=col, marker="*", ec="white", lw=2, zorder=10)

    ax.set_xlim(-18, L + 18)
    ax.set_ylim(-18, W + 18)
    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=14)
    ax.tick_params(colors="white")
    cbar = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cbar.set_label("Качество детекции D(x,y)", color="white", fontsize=10)
    cbar.ax.tick_params(colors="white")
    # явные метки на colorbar
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.set_ticklabels(["0.0\n(плохо)", "0.2", "0.4", "0.6", "0.8", "1.0\n(отлично)"],
                        fontsize=8, color="white")
    plt.tight_layout()
    return fig


def plot_score_over_time(results, k_values=(1, 2, 3), figsize=(13, 5)):
    """Средний score детекции футболистов во времени для каждого k."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    colors = ["#ff5555", "#5588ff", "#55dd77"]
    for k, col in zip(k_values, colors):
        s = results[k]["score_over_time"]
        ax.plot(np.arange(len(s)), s, color=col, lw=2.0, label=f"{k} камер: F={results[k]['F_players']:.3f}")

    # линии порогов
    ax.axhline(0.6, color="#ff88ff", lw=1.2, linestyle=":", alpha=0.5, label="τ=0.6 (уверенная)")
    ax.axhline(0.4, color="#ffaa66", lw=0.8, linestyle=":", alpha=0.4)
    ax.text(0, 0.41, "D=0.4", fontsize=8, color="#ffaa66", alpha=0.7)
    ax.text(0, 0.61, "D=0.6", fontsize=8, color="#ff88ff", alpha=0.7)

    ax.set_xlabel("Временной шаг t", color="white", fontsize=11, fontweight="bold")
    ax.set_ylabel("Средний score детекции D [0..1]", color="white", fontsize=11, fontweight="bold")
    ax.set_title("Качество детекции во времени", color="white", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.2, color="white")
    ax.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white", fontsize=9, loc="lower right")
    plt.tight_layout()
    return fig


def plot_summary(results, k_values=(1, 2, 3), figsize=(15, 5)):
    """Итоговый score, coverage и приросты для k=1,2,3."""
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")

    ks = list(k_values)
    F = [results[k]["F_players"] for k in ks]
    cov = [results[k]["coverage_tau"] for k in ks]
    fmin = [results[k]["F_min_player"] for k in ks]
    bar_cols = ["#ff5555", "#5588ff", "#55dd77"]

    # 1: F_players + F_min
    ax = axes[0]; ax.set_facecolor("#1a1a1a")
    ax.bar(ks, F, color=bar_cols, alpha=0.85, ec="white", lw=1.5, label="F_players (среднее)")
    ax.plot(ks, fmin, "o--", color="#ffff88", lw=2.0, markersize=8, label="F_min (худший игрок)")
    ax.axhline(0.6, color="#ff88ff", lw=1.2, linestyle=":", alpha=0.6, label="τ=0.6 (порог)")
    for x, y in zip(ks, F):
        ax.text(x, y + 0.01, f"{y:.3f}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_title("Качество детекции футболистов", color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Число камер", color="white"); ax.set_xticks(ks)
    ax.set_ylabel("Качество D [0..1]", color="white", fontsize=9)
    ax.tick_params(colors="white"); ax.grid(True, alpha=0.2, axis="y", color="white")
    ax.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white", fontsize=8)

    # 2: coverage
    ax = axes[1]; ax.set_facecolor("#1a1a1a")
    ax.bar(ks, [c * 100 for c in cov], color=bar_cols, alpha=0.85, ec="white", lw=1.5)
    for x, c in zip(ks, cov):
        ax.text(x, c * 100 + 1, f"{c*100:.0f}%", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_title("Доля уверенной детекции (D≥0.6)", color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("Число камер", color="white"); ax.set_xticks(ks)
    ax.tick_params(colors="white"); ax.grid(True, alpha=0.2, axis="y", color="white")

    # 3: приросты
    ax = axes[2]; ax.set_facecolor("#1a1a1a")
    gains = results["gains"]
    labels = [f"{a}→{b}" for (a, b) in gains.keys()]
    vals = [g["pct"] for g in gains.values()]
    ax.bar(labels, vals, color=["#5588ff", "#55dd77"][:len(vals)], alpha=0.85, ec="white", lw=1.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, f"{v:+.1f}%", ha="center", color="white", fontsize=10, fontweight="bold")
    ax.set_title("Относительный прирост качества", color="white", fontsize=12, fontweight="bold")
    ax.set_ylabel("Прирост (%)", color="white")
    ax.tick_params(colors="white"); ax.grid(True, alpha=0.2, axis="y", color="white")
    ax.axhline(0, color="white", lw=0.5, alpha=0.5)

    plt.tight_layout()
    return fig


def plot_heatmaps_comparison(results, geom, k_values=(1, 2, 3), figsize=(18, 5),
                             d_person=30.0, p_person=3.0, grid_res=120):
    """Heatmap-ы качества детекции для k=1,2,3 рядом (сравнение)."""
    L, W = geom.field_length, geom.field_width
    fig, axes = plt.subplots(1, len(k_values), figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")

    ims = []
    for idx, k in enumerate(k_values):
        ax = axes[idx] if len(k_values) > 1 else axes
        ax.set_facecolor("#0a0a0a")
        r = results[k]
        cams = np.asarray(r["positions"])
        selected = r["selected"]

        # рассчёт D для каждой точки поля
        xs = np.linspace(0, L, grid_res)
        ys = np.linspace(0, W, int(grid_res * W / L))
        XX, YY = np.meshgrid(xs, ys)
        one_minus = np.ones_like(XX)
        for cam in cams:
            d_h = np.sqrt((XX - cam[0]) ** 2 + (YY - cam[1]) ** 2)
            d3 = np.sqrt(d_h ** 2 + cam[2] ** 2)
            D_dist = 1.0 / (1.0 + (d3 / d_person) ** p_person)
            from player_detection import angle_visibility
            Di = D_dist * angle_visibility(d_h, cam[2])
            one_minus *= (1.0 - Di)
        D = 1.0 - one_minus

        im = ax.imshow(D, extent=[0, L, 0, W], origin="lower",
                       cmap="RdYlGn", vmin=0, vmax=1, aspect="equal", zorder=1)
        ims.append(im)

        # контуры
        cs = ax.contour(xs, ys, D, levels=[0.4, 0.6, 0.8], colors="white",
                       linewidths=0.5, alpha=0.35, zorder=2)
        ax.clabel(cs, inline=True, fontsize=6, fmt="%.1f", colors="white")

        # разметка
        ax.plot([L / 2, L / 2], [0, W], "w-", lw=0.8, alpha=0.4, zorder=3)
        ax.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec="white", lw=0.7, alpha=0.4, zorder=3))
        pen_h, pen_w = 16.5, 40.32
        ax.add_patch(Rectangle((0, (W - pen_w) / 2), pen_h, pen_w, fill=False, ec="white", lw=0.7, alpha=0.4, zorder=3))
        ax.add_patch(Rectangle((L - pen_h, (W - pen_w) / 2), pen_h, pen_w, fill=False, ec="white", lw=0.7, alpha=0.4, zorder=3))

        # камеры
        for ci, cam in enumerate(cams):
            col = CAM_COLORS[ci % len(CAM_COLORS)]
            ax.scatter(cam[0], cam[1], s=250, c=col, marker="*", ec="white", lw=1.5, zorder=10)

        ax.set_xlim(-18, L + 18)
        ax.set_ylim(-18, W + 18)
        ax.set_title(f"{k} камер | F={r['F_players']:.3f} | cov={r['coverage_tau']*100:.0f}%",
                    color="white", fontsize=11, fontweight="bold")
        ax.tick_params(colors="white")
        ax.set_xticks([]); ax.set_yticks([])

    # одна colorbar на всех
    cbar = fig.colorbar(ims[0], ax=axes, pad=0.02, fraction=0.03, aspect=30)
    cbar.set_label("D(x,y)", color="white", fontsize=10)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.ax.tick_params(colors="white", labelsize=8)

    plt.tight_layout()
    return fig


def plot_selection_process(steps, geom, side_bounds, figsize=(15, 11)):
    """
    Показывает, КАК жадный алгоритм выбирал камеры.

    Верх: «развёрнутый» периметр трибун (ось X = длина дуги s). Для каждого шага
          — кривая предельной выгоды F_players(выбранные + камера в точке s);
          звезда отмечает выбранный пик. После установки камеры кривая меняется.
    Низ:  поле с камерами в порядке выбора (①②③) и подписью высоты.
    """
    k = len(steps)
    fig = plt.figure(figsize=figsize, facecolor="#0f0f0f")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.28)

    # --- ВЕРХ: развёрнутый периметр ---
    ax = fig.add_subplot(gs[0]); ax.set_facecolor("#1a1a1a")
    step_colors = ["#ff5555", "#5588ff", "#55dd77", "#ffaa33"]

    # цветные полосы сторон трибун
    for s0, s1, name in side_bounds:
        ax.axvspan(s0, s1, color="#ffffff", alpha=0.04)
        ax.axvline(s1, color="#ffffff", alpha=0.15, lw=0.8)
        ax.text((s0 + s1) / 2, 1.005, name, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color="#aaaaaa", fontsize=9, fontweight="bold")

    for i, st in enumerate(steps):
        col = step_colors[i % len(step_colors)]
        ax.plot(st["s"], st["val"], color=col, lw=2.0,
                label=f"шаг {i+1}: камера в пике (цель={st['chosen_val']:.3f}, h={st['chosen_h']:.0f}м)")
        ax.scatter([st["chosen_s"]], [st["chosen_val"]], s=260, marker="*",
                   c=col, ec="white", lw=1.6, zorder=10)

    ax.set_xlabel("Положение вдоль периметра трибун, s (м)", color="white", fontsize=11, fontweight="bold")
    ax.set_ylabel("Значение цели при добавлении камеры в точку s", color="white", fontsize=11, fontweight="bold")
    ax.set_title("Как выбирались камеры: пик кривой выгоды на каждом шаге greedy",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.18, color="white")
    ax.legend(facecolor="#111", edgecolor="white", labelcolor="white", fontsize=9, loc="upper right")

    # --- НИЗ: поле с порядком установки камер ---
    ax2 = fig.add_subplot(gs[1]); ax2.set_facecolor("#0a0a0a")
    L, W = geom.field_length, geom.field_width
    draw_field(ax2, L, W)
    for i, st in enumerate(steps):
        cam = st["chosen_cam"]
        col = step_colors[i % len(step_colors)]
        ax2.scatter(cam[0], cam[1], s=420, marker="*", c=col, ec="white", lw=2, zorder=20)
        ax2.text(cam[0], cam[1] - 5, f"{i+1}", ha="center", va="top",
                 color="white", fontsize=13, fontweight="bold",
                 bbox=dict(boxstyle="circle,pad=0.25", facecolor=col, ec="white"))
        ax2.text(cam[0], cam[1] + 5, f"h={cam[2]:.0f}м", ha="center", va="bottom",
                 color=col, fontsize=9, fontweight="bold")
    ax2.set_xlim(-18, L + 18); ax2.set_ylim(-20, W + 18)
    ax2.set_aspect("equal"); ax2.tick_params(colors="white")
    ax2.set_title("Порядок установки камер (①→②→③)", color="white", fontsize=12, fontweight="bold")

    return fig


def plot_height_effect(geom, player_positions, s=None, d_person=40.0, p_person=3.0,
                       figsize=(10, 5)):
    """
    Показывает, как высота камеры h влияет на качество детекции для фиксированной позиции s.

    Две кривые:
      - D_dist(h): только расстояние (падает с h)
      - D_angle(h): только угол (растёт с h)
      - D_combined(h) = D_dist × D_angle: итоговое качество (имеет максимум ~18-20м)
    """
    from player_detection import position_detection
    from player_optimization import perimeter_point, perimeter_length

    if s is None:
        s = perimeter_length(geom) * 0.25  # четверть периметра

    L, W = geom.field_length, geom.field_width
    heights = np.linspace(2, 45, 100)

    # игроки в центре поля, все времени
    M, T = player_positions.shape[0], player_positions.shape[1]
    center_pos = np.full((M, T, 2), [L/2, W/2], dtype=np.float64)

    D_vals = []
    D_dist_vals = []
    D_angle_vals = []
    for h in heights:
        cam = perimeter_point(s, geom)
        cam[2] = h
        D = position_detection(cam, center_pos, d_person, p_person)
        D_combined = D.mean()
        D_vals.append(D_combined)

        # отдельно расстояние
        dx = center_pos[:, :, 0] - cam[0]
        dy = center_pos[:, :, 1] - cam[1]
        d_h = np.sqrt(dx**2 + dy**2)
        d3 = np.sqrt(d_h**2 + h**2)
        D_dist = (1.0 / (1.0 + (d3 / d_person) ** p_person)).mean()
        D_dist_vals.append(D_dist)

        # отдельно угол
        from player_detection import angle_visibility
        D_angle = angle_visibility(d_h, h).mean()
        D_angle_vals.append(D_angle)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    ax.plot(heights, D_dist_vals, color="#ff6666", lw=2.0, label="D_dist(h) — влияние дистанции")
    ax.plot(heights, D_angle_vals, color="#6699ff", lw=2.0, label="D_angle(h) — влияние угла")
    ax.plot(heights, D_vals, color="#55dd77", lw=2.8, label="D(h) = D_dist × D_angle (итого)",
            marker="o", markersize=3, markevery=10)

    # оптимальная высота
    best_h = heights[np.argmax(D_vals)]
    best_D = max(D_vals)
    ax.scatter([best_h], [best_D], s=200, c="#ffff00", marker="*", ec="white", lw=2, zorder=10,
              label=f"Оптимум: h={best_h:.1f}м (D={best_D:.3f})")

    ax.axvline(25.0, color="#ffffff", lw=1.0, linestyle=":", alpha=0.4, label="h=25м (макс трибуна)")
    ax.axhline(0.6, color="#ff88ff", lw=1.0, linestyle=":", alpha=0.4, label="τ=0.6 (порог)")

    ax.set_xlabel("Высота камеры h (м)", color="white", fontsize=11, fontweight="bold")
    ax.set_ylabel("Качество детекции D", color="white", fontsize=11, fontweight="bold")
    ax.set_title("Как высота камеры влияет на качество: оптимум ~18-20м, не 25м!",
                 color="white", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 46)
    ax.set_ylim(0, 1.0)
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.2, color="white")
    ax.legend(facecolor="#111", edgecolor="white", labelcolor="white", fontsize=9, loc="best")

    return fig


def plot_ball_analysis(results, sim, geom, k_values=(1, 2, 3),
                       d_ball=40.0, p_ball=3.0, figsize=(15, 10)):
    """
    Анализ качества детекции мяча при камерах, оптимизированных под игроков.
    
    Три панели:
      1. Качество мяча во времени для k=1,2,3
      2. Heatmap качества мяча по полю (k=3)
      3. Сравнение: F_players vs F_ball
    """
    from player_detection import ball_detection, combine_cameras

    fig = plt.figure(figsize=figsize, facecolor="#0f0f0f")
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    L, W = geom.field_length, geom.field_width
    T = sim.n_steps

    # --- панель 1: качество мяча во времени ---
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#1a1a1a")

    colors = ["#ff5555", "#5588ff", "#55dd77"]
    for k, col in zip(k_values, colors):
        r = results[k]
        cams = np.asarray(r["positions"])
        
        # объединённое качество мяча от k камер
        D_ball_sel = np.stack([
            ball_detection(cam, sim.ball, d_ball, p_ball)
            for cam in cams
        ], axis=0)  # (k, T)
        D_ball_comb = combine_cameras(D_ball_sel)  # (T,)
        F_ball = D_ball_comb.mean()
        
        ax1.plot(np.arange(T), D_ball_comb, color=col, lw=2.0,
                label=f"{k} камер: F_ball={F_ball:.3f}")

    ax1.axhline(0.6, color="#ff88ff", lw=1.0, linestyle=":", alpha=0.5, label="τ=0.6")
    ax1.set_xlabel("Временной шаг t", color="white", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Качество детекции мяча D [0..1]", color="white", fontsize=11, fontweight="bold")
    ax1.set_title("Качество детекции МЯЧА при камерах, оптимизированных под игроков",
                 color="white", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 1.0)
    ax1.tick_params(colors="white")
    ax1.grid(True, alpha=0.2, color="white")
    ax1.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white", fontsize=10)

    # --- панель 2: heatmap мяча (k=3) ---
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#0a0a0a")

    r = results[3]
    cams = np.asarray(r["positions"])
    
    # heatmap мяча: среднее качество в центре поля (где мяч обычно находится)
    # не точка по точке, а сценарий: "если мяч в центре, видится ли хорошо?"
    xs = np.linspace(0, L, 100)
    ys = np.linspace(0, W, int(100 * W / L))
    XX, YY = np.meshgrid(xs, ys)

    # усредним качество мяча в центре поля по времени от всех камер
    D_ball_center_time = []
    for t in range(T):
        one_minus_t = 1.0
        for cam in cams:
            d_h = np.sqrt((XX - cam[0]) ** 2 + (YY - cam[1]) ** 2)
            d3 = np.sqrt(d_h ** 2 + cam[2] ** 2)
            D_dist = 1.0 / (1.0 + (d3 / d_ball) ** p_ball)
            Di = D_dist * angle_visibility(d_h, cam[2])
            one_minus_t = one_minus_t * (1.0 - Di)
        D_ball_center_time.append(1.0 - one_minus_t)

    # среднее по времени
    D_ball_hm = np.mean(np.stack(D_ball_center_time, axis=0), axis=0)

    im = ax2.imshow(D_ball_hm, extent=[0, L, 0, W], origin="lower",
                    cmap="RdYlGn", vmin=0, vmax=1, aspect="equal", zorder=1)
    
    # разметка поля
    ax2.plot([L / 2, L / 2], [0, W], "w-", lw=0.8, alpha=0.4, zorder=3)
    ax2.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec="white", lw=0.7, alpha=0.4, zorder=3))
    
    # камеры
    for ci, cam in enumerate(cams):
        col = CAM_COLORS[ci % len(CAM_COLORS)]
        ax2.scatter(cam[0], cam[1], s=250, c=col, marker="*", ec="white", lw=1.5, zorder=10)

    ax2.set_xlim(-18, L + 18)
    ax2.set_ylim(-18, W + 18)
    ax2.set_title("Heatmap мяча (k=3)", color="white", fontsize=11, fontweight="bold")
    ax2.tick_params(colors="white")
    ax2.set_xticks([]); ax2.set_yticks([])
    
    cbar = plt.colorbar(im, ax=ax2, pad=0.02, fraction=0.04)
    cbar.set_label("D_ball", color="white", fontsize=9)
    cbar.ax.tick_params(colors="white", labelsize=7)

    # --- панель 3: сравнение игроки vs мяч ---
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#1a1a1a")

    ks = list(k_values)
    F_players_vals = [results[k]["F_players"] for k in ks]
    F_ball_vals = []
    
    for k in ks:
        r = results[k]
        cams = np.asarray(r["positions"])
        D_ball_sel = np.stack([
            ball_detection(cam, sim.ball, d_ball, p_ball)
            for cam in cams
        ], axis=0)
        D_ball_comb = combine_cameras(D_ball_sel)
        F_ball_vals.append(D_ball_comb.mean())

    x = np.arange(len(ks))
    width = 0.35
    
    ax3.bar(x - width/2, F_players_vals, width, label="F_players", color="#5588ff", alpha=0.85, ec="white")
    ax3.bar(x + width/2, F_ball_vals, width, label="F_ball", color="#ffaa33", alpha=0.85, ec="white")
    
    for i, (fp, fb) in enumerate(zip(F_players_vals, F_ball_vals)):
        ax3.text(i - width/2, fp + 0.01, f"{fp:.3f}", ha="center", fontsize=9, color="white", fontweight="bold")
        ax3.text(i + width/2, fb + 0.01, f"{fb:.3f}", ha="center", fontsize=9, color="white", fontweight="bold")

    ax3.set_xlabel("Число камер", color="white", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Среднее качество F [0..1]", color="white", fontsize=11, fontweight="bold")
    ax3.set_title("Сравнение: игроки vs мяч", color="white", fontsize=11, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(ks)
    ax3.set_ylim(0, 1.0)
    ax3.tick_params(colors="white")
    ax3.grid(True, alpha=0.2, axis="y", color="white")
    ax3.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white", fontsize=10)

    return fig
