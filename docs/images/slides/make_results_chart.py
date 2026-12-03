"""발표용 결과 차트: 이전 5회 반복(Canva) vs 이번 4-fold(GitHub tune.py)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
          "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "NanumGothic"

INK, INK2, GRID, BG = "#1A2433", "#5B6675", "#E3E7ED", "#FFFFFF"
BASE, TUNED = "#E8A23A", "#1F4E9A"

metrics = ["라벨 정확도", "Hit@1", "Hit@3"]
old = {"base": [(78.4, 3.3), (66.8, 5.8), (79.6, 6.0)],
       "tuned": [(84.8, 2.3), (68.4, 4.7), (84.4, 7.5)]}
new = {"base": [(79.5, 4.1), (64.7, 1.1), (78.6, 5.0)],
       "tuned": [(87.0, 3.5), (66.7, 3.5), (82.0, 2.7)]}

fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), dpi=200, sharey=True)
fig.patch.set_facecolor(BG)
W = 0.34
titles = ["이전 발표 · 5회 무작위 분할 반복\n(Canva 슬라이드 17 · 11월 21일)",
          "이번 · 4-fold 교차검증 + 설정 탐색 루프\n(GitHub tune.py · 11월 24일)"]
for ax, data, title in zip(axes, [old, new], titles):
    ax.set_facecolor(BG)
    for j, (key, color, name) in enumerate([("base", BASE, "기준 설정"), ("tuned", TUNED, "선택된 설정")]):
        xs = [i + (j - 0.5) * (W + 0.03) for i in range(3)]
        vals = [m for m, _ in data[key]]
        sds = [s for _, s in data[key]]
        ax.bar(xs, vals, W, color=color, label=name, zorder=2, edgecolor=BG, linewidth=1)
        ax.errorbar(xs, vals, yerr=sds, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=4, zorder=3)
        for x, v, s in zip(xs, vals, sds):
            ax.text(x, 4, f"{v:.1f}", ha="center", va="bottom", fontsize=12.5,
                    color="#FFFFFF" if key == "tuned" else INK, fontweight="bold", zorder=5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(metrics, fontsize=13, color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=12, linespacing=1.5)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK2, labelsize=11, length=0)
    ax.tick_params(axis="x", length=0)

axes[0].set_ylabel("테스트 정확도 (%) · 평균 ± 표준편차", fontsize=12, color=INK2)

# 95% 목표(검증 데이터의 라벨 정확도) — 오른쪽 패널 라벨 그룹에만
ax = axes[1]
ax.plot([-0.45, 0.45], [95, 95], linestyle=(0, (5, 3)), color=INK, linewidth=1.6, zorder=4)
ax.text(-0.45, 96.8, "목표 95% (검증 데이터 라벨)", fontsize=11, color=INK, ha="left")
ax.annotate("실제 검증 86~94% → 목표 미달,\n4개 폴드 모두 288개 조합을 끝까지 탐색",
            xy=(0.45, 95), xytext=(0.62, 88), fontsize=10.5, color=INK2, va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=1))

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=12,
           bbox_to_anchor=(0.985, 1.0))
fig.text(0.01, 0.01, "두 평가는 분할 방식·절차가 달라 서로 직접 비교하지 않는다. 4-fold 기준 설정 = 재정렬 ON · 후보 10 · 가점 0 · 게이트 0.25 · 유사질문 분류 없음.",
         fontsize=10, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(sys.argv[1], facecolor=BG)
