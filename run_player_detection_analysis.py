"""
Запуск полного анализа качества детекции футболистов.

Прогоняет:
  1. симуляцию движения 22 игроков + мяч (T шагов);
  2. расчёт тензора качества детекции (камера × игрок × время);
  3. оптимизацию камер на трибунах для k=1,2,3 по F_players;
  4. метрики (F_players, F_A, F_B, F_min, coverage);
  5. визуализации (по картинке на каждый k + heatmap + score во времени + summary).

Запуск:
    python3 scripts/run_player_detection_analysis.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stadium_geometry import StadiumGeometry, get_stand_positions
from player_simulation import simulate_match
from player_detection import detection_tensor
from player_optimization import (
    optimize_for_k_cameras_continuous, trace_selection_continuous, side_boundaries,
)
from player_visualization import (
    plot_configuration, plot_detection_heatmap,
    plot_score_over_time, plot_summary, plot_selection_process,
    plot_heatmaps_comparison, plot_ball_analysis,
)

# ---------------------------------------------------------------- параметры
T = 200                # временных шагов
TAU = 0.6              # порог уверенной детекции
D_PERSON = 40.0        # дистанция качественной детекции игрока (м)
P_PERSON = 3.0         # резкость падения
MIN_SEP = 20.0         # мин. расстояние между камерами
OUT = ROOT / "outputs" / "player_detection"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 80)
    print("АНАЛИЗ КАЧЕСТВА ДЕТЕКЦИИ ДВИЖУЩИХСЯ ФУТБОЛИСТОВ")
    print("=" * 80)

    geom = StadiumGeometry(field_length=105.0, field_width=68.0,
                           stand_distance=5.0, stand_height=25.0)
    stand_positions = np.array(get_stand_positions(geom, n_positions_per_stand=6))
    print(f"🎥 Доступных позиций камер на трибунах: {len(stand_positions)}")

    print(f"⚽ Симуляция движения 22 игроков, T={T} шагов...")
    sim = simulate_match(geom.field_length, geom.field_width,
                         n_per_team=11, T=T, seed=42)

    print("🔍 НЕПРЕРЫВНАЯ оптимизация камер (периметр трибун) для k=1,2,3...")
    results = optimize_for_k_cameras_continuous(
        sim.positions, geom, sim.teams,
        k_values=(1, 2, 3), d_person=D_PERSON, p_person=P_PERSON,
        min_separation=MIN_SEP, tau=TAU, n_scan=480)

    # ---------------------------------------------------------- вывод метрик
    print("\n" + "=" * 80)
    print(f"{'k':>2} | {'F_players':>9} | {'F_A':>6} | {'F_B':>6} | "
          f"{'F_min':>6} | {'cov(τ=0.6)':>10} | позиции (x,y)")
    print("-" * 80)
    for k in (1, 2, 3):
        r = results[k]
        pos_str = " ; ".join(f"({p[0]:.0f},{p[1]:.0f})" for p in r["positions"])
        print(f"{k:>2} | {r['F_players']:>9.4f} | {r['F_A']:>6.3f} | {r['F_B']:>6.3f} | "
              f"{r['F_min_player']:>6.3f} | {r['coverage_tau']*100:>9.1f}% | {pos_str}")
    print("-" * 80)
    for (a, b), g in results["gains"].items():
        print(f"  Прирост {a}→{b}:  ΔF = {g['abs']:+.4f}   ({g['pct']:+.1f}%)")
    print("=" * 80)

    # ---------------------------------------------------------- визуализации
    print("\n🎨 Генерация изображений...")
    for k in (1, 2, 3):
        r = results[k]
        fig = plot_configuration(
            sim, r["positions"], r["selected"], r["D_tensor_sel"],
            frame=T // 2,
            title=f"{k} КАМЕРА(Ы) | F_players={r['F_players']:.3f} | "
                  f"coverage={r['coverage_tau']*100:.0f}% | min-player={r['F_min_player']:.3f}",
            d_person=D_PERSON, p_person=P_PERSON)
        fig.savefig(OUT / f"config_{k}cam.png", dpi=140, facecolor=fig.get_facecolor(),
                    bbox_inches="tight")
        plt.close(fig)
        print(f"   ✓ config_{k}cam.png")

        fig = plot_detection_heatmap(
            r["positions"], r["selected"], sim,
            title=f"Heatmap качества детекции — {k} камера(ы)",
            d_person=D_PERSON, p_person=P_PERSON)
        fig.savefig(OUT / f"heatmap_{k}cam.png", dpi=140, facecolor=fig.get_facecolor(),
                    bbox_inches="tight")
        plt.close(fig)
        print(f"   ✓ heatmap_{k}cam.png")

    fig = plot_score_over_time(results)
    fig.savefig(OUT / "score_over_time.png", dpi=140, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close(fig)
    print("   ✓ score_over_time.png")

    fig = plot_summary(results)
    fig.savefig(OUT / "summary.png", dpi=140, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close(fig)
    print("   ✓ summary.png")

    # как именно выбирались камеры (кривые выгоды по периметру)
    steps, _ = trace_selection_continuous(sim.positions, geom, 3,
                                          d_person=D_PERSON, p_person=P_PERSON,
                                          min_separation=MIN_SEP, n_scan=360)
    fig = plot_selection_process(steps, geom, side_boundaries(geom))
    fig.savefig(OUT / "selection_process.png", dpi=140, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close(fig)
    print("   ✓ selection_process.png")

    # сравнение heatmap для k=1,2,3
    fig = plot_heatmaps_comparison(results, geom, k_values=(1, 2, 3),
                                   d_person=D_PERSON, p_person=P_PERSON)
    fig.savefig(OUT / "heatmaps_comparison.png", dpi=140, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close(fig)
    print("   ✓ heatmaps_comparison.png")

    # анализ мяча при камерах, оптимизированных под игроков
    fig = plot_ball_analysis(results, sim, geom, k_values=(1, 2, 3),
                            d_ball=40.0, p_ball=3.0)
    fig.savefig(OUT / "ball_analysis.png", dpi=140, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close(fig)
    print("   ✓ ball_analysis.png")

    print(f"\n✅ Готово. Все изображения в {OUT}")


if __name__ == "__main__":
    main()
