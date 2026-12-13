import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from swish_or_brick.consistency import mean_abs, shooter_session_z  # noqa: E402
from swish_or_brick.features import FEATURES  # noqa: E402

THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "mehmet": "#257de0", "father": "#f47230", "neutral": "#9c9c9c"},
    "dark": {"surface": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#2a2f37",
             "mehmet": "#338ced", "father": "#e76624", "neutral": "#6e7681"},
}
NAMES = {"mehmet": "Mehmet", "father": "Selçuk"}
FONT = next((f for f in ["Inter", "Segoe UI", "Arial"] if f in {x.name for x in font_manager.fontManager.ttflist}),
            "DejaVu Sans")
LABELS = {"elbow": "Elbow angle", "upper_arm": "Upper-arm angle", "knee_bend": "Deepest knee angle",
          "trunk_lean": "Trunk lean", "release_height": "Release height", "wrist_speed": "Wrist speed",
          "knee_to_release_ms": "Knee-to-release time"}


def style(theme):
    c = THEMES[theme]
    plt.rcParams.update({
        "font.family": FONT, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "figure.facecolor": c["surface"], "axes.facecolor": c["surface"],
        "savefig.facecolor": c["surface"], "text.color": c["text"], "axes.labelcolor": c["muted"],
        "xtick.color": c["muted"], "ytick.color": c["muted"], "axes.edgecolor": c["grid"],
        "axes.grid": True, "grid.color": c["grid"], "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    })
    return c

def heading(ax, c, title, subtitle=None):
    ax.set_title(title, pad=30 if subtitle else 12)
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=c["muted"], fontsize=10, va="bottom")

def wilson(made, n, z=1.96):
    p = made / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

def save(fig, out, name, theme):
    fig.savefig(out / f"{name}-{theme}.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def consistency(table, a4, out, theme):
    c = style(theme)
    measure = mean_abs(shooter_session_z(table))
    rows = table.assign(measure=measure).dropna(subset=["measure", "made"])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(5)
    for offset, shooter in [(-0.06, "mehmet"), (0.06, "father")]:
        own = rows[rows["shooter"] == shooter]
        fifth = pd.qcut(own["measure"], 5, labels=False)
        g = own.groupby(fifth)["made"].agg(["sum", "count"])
        rate = (g["sum"] / g["count"]).to_numpy()
        low, high = wilson(g["sum"], g["count"])
        ax.vlines(x + offset, np.asarray(low) * 100, np.asarray(high) * 100, color=c[shooter], linewidth=2, alpha=0.4)
        ax.plot(x + offset, rate * 100, color=c[shooter], marker="o", markersize=8,
                markeredgecolor=c["surface"], markeredgewidth=2)
        ax.annotate(f"{NAMES[shooter]}  {rate[0] * 100:.0f}% → {rate[-1] * 100:.0f}%", (4 + offset, rate[-1] * 100),
                    xytext=(14, 0), textcoords="offset points", va="center", color=c[shooter],
                    fontsize=10, fontweight="semibold")
    ax.set_xticks(x, ["Most typical\nfifth", "2nd", "3rd", "4th", "Most unusual\nfifth"])
    ax.set_xlim(-0.3, 5.1)
    ax.set_ylabel("Make rate (%)")
    ax.set_ylim(30, 70)
    main = a4.iloc[0]
    heading(ax, c, "Shots that differ from that day's usual form go in less often",
            f"Raw make rate by each shooter's own fifths. Model on both ({int(main.shots):,} shots): "
            f"{main.effect_per_sd * 100:.1f} points per 1 SD (95% CI {main.low * 100:.1f} to {main.high * 100:.1f}), p = {main.p:.3f}")
    save(fig, out, "consistency", theme)

def warm_up(table, a6, out, theme, width=25):
    c = style(theme)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for shooter in ["mehmet", "father"]:
        rows = table[(table["shooter"] == shooter) & table["made"].notna()]
        bins = ((rows["shot_number"] - 1) // width).clip(upper=5)
        g = rows.groupby(bins).agg(sum=("made", "sum"), count=("made", "count"), at=("shot_number", "mean"))
        x = g["at"].reset_index(drop=True)
        low, high = wilson(g["sum"], g["count"])
        ax.fill_between(x, np.asarray(low) * 100, np.asarray(high) * 100, color=c[shooter], alpha=0.12, linewidth=0)
        ax.plot(x, (g["sum"] / g["count"]).to_numpy() * 100, color=c[shooter], marker="o", markersize=7,
                markeredgecolor=c["surface"], markeredgewidth=1.5)
        trend = a6.set_index("shooter").loc[shooter]
        ax.annotate(f"{NAMES[shooter]}  {trend.points_per_100_shots:+.0f} pts / 100 shots (p = {trend.p:.2f})",
                    (x.iloc[-1], (g["sum"] / g["count"]).iloc[-1] * 100), xytext=(10, 0),
                    textcoords="offset points", va="center", color=c[shooter], fontsize=10, fontweight="semibold")
    ax.set_xlabel("Shot number in the session (bins of 25, last bin 126–188; dot at the bin's average)")
    ax.set_ylabel("Make rate (%)")
    ax.set_xlim(0, 160)
    heading(ax, c, "Mehmet improves over a session; Selçuk stays flat",
            "Make rate per 25 shots with 95% intervals; trend from a model with one level per session")
    save(fig, out, "warm_up", theme)

def hot_hand(a5, out, theme):
    c = style(theme)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, shooter in zip(axes, ["mehmet", "father"]):
        rows = a5[a5["shooter"] == shooter]
        y = np.arange(len(rows))[::-1]
        ax.hlines(y, rows["low"] * 100, rows["high"] * 100, color=c[shooter], alpha=0.45, linewidth=2)
        ax.scatter(rows["difference"] * 100, y, color=c[shooter], s=70, zorder=3,
                   edgecolor=c["surface"], linewidth=1.5, label="Observed")
        ax.scatter(rows["shuffle_mean"] * 100, y, facecolor="none", edgecolor=c["muted"], s=70, zorder=3,
                   linewidth=1.5, label="Expected without a hot hand")
        for yi, (_, r) in zip(y, rows.iterrows()):
            ax.annotate(f"p = {r.p:.2f}", (r.high * 100, yi), xytext=(6, 0), textcoords="offset points",
                        va="center", color=c["muted"], fontsize=9)
        ax.axvline(0, color=c["muted"], linewidth=1)
        ax.set_yticks(y, [f"after {k} make{'s' if k > 1 else ''}\nvs {k} miss{'es' if k > 1 else ''}"
                          for k in rows["streak"]])
        ax.set_title(NAMES[shooter], color=c[shooter])
        ax.set_xlabel("Make-rate difference (points)")
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 1.02), ncol=2, fontsize=9)
    fig.suptitle("No reliable hot hand once streak bias is accounted for", x=0.01, ha="left", fontweight="semibold", y=1.18)
    fig.text(0.01, 1.085, "Pre-registered test: after 1 make (p = 0.15). After 2 makes is a hint only, not corrected.",
             color=c["muted"], fontsize=9.5)
    save(fig, out, "hot_hand", theme)

def best_range(a1b, out, theme):
    c = style(theme)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(FEATURES))[::-1]
    for offset, shooter in [(0.17, "mehmet"), (-0.17, "father")]:
        rows = a1b[a1b["shooter"] == shooter].set_index("feature").loc[FEATURES]
        ax.hlines(y + offset, rows["low"] * 100, rows["high"] * 100, color=c[shooter], alpha=0.5, linewidth=2)
        ax.scatter(rows["gain"] * 100, y + offset, color=c[shooter], s=55, zorder=3, edgecolor=c["surface"],
                   linewidth=1.5, label=NAMES[shooter])
    ax.axvline(0, color=c["muted"], linewidth=1)
    ax.set_yticks(y, [LABELS[f] for f in FEATURES])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Make-rate gain of the 'best fifth' in held-out sessions (points, 95% CI)")
    heading(ax, c, "No feature has a best range that holds in new sessions",
            "Best fifth chosen on 7 sessions, checked on the 8th; none passes Holm")
    ax.legend(loc="lower right", fontsize=10)
    save(fig, out, "best_range", theme)

def shots_needed(needed, out, theme):
    c = style(theme)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, d in zip(axes, [20, 10]):
        for shooter in ["mehmet", "father"]:
            rows = needed[(needed["shooter"] == shooter) & (needed["d"] == d)]
            ax.plot(rows["shots"], rows["power"] * 100, color=c[shooter], marker="o", markersize=7,
                    markeredgecolor=c["surface"], markeredgewidth=1.5, label=NAMES[shooter])
        ax.axhline(80, color=c["muted"], linewidth=1, linestyle=(0, (4, 3)))
        ax.axvline(1000, color=c["neutral"], linewidth=1)
        ax.text(1060, 90, "our data", color=c["muted"], fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks([1000, 2000, 4000, 8000], ["1k", "2k", "4k", "8k"])
        ax.minorticks_off()
        ax.set_title(f"Best range +{d} points")
        ax.set_xlabel("Shots per shooter")
    axes[0].set_ylabel("Chance of detecting it (%)")
    axes[0].text(5200, 74, "80%", color=c["muted"], fontsize=9)
    axes[1].legend(loc="lower right", fontsize=10)
    fig.suptitle("How many shots does a form analysis need?", x=0.01, ha="left", fontweight="semibold", y=1.2)
    fig.text(0.01, 1.04, "Chance of finding one feature's best range, simulated. Before Holm correction across 7 features;"
             "\nwith it, roughly twice as many shots are needed.", color=c["muted"], fontsize=9.5)
    save(fig, out, "shots_needed", theme)

def styles(a3, timing, out, theme):
    c = style(theme)
    spread = timing[timing["fps"] == 60].set_index("feature")["shot_to_shot_spread"]
    rows = a3.set_index("feature").loc[FEATURES]
    scaled = rows[["father_minus_mehmet", "low", "high"]].div(spread.loc[FEATURES], axis=0)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(FEATURES))[::-1]
    ax.hlines(y, scaled["low"], scaled["high"], color=c["neutral"], alpha=0.6, linewidth=2)
    ax.scatter(scaled["father_minus_mehmet"], y, color=c["text"], s=60, zorder=3, edgecolor=c["surface"],
               linewidth=1.5)
    units = {"elbow": "°", "upper_arm": "°", "knee_bend": "°", "trunk_lean": "°", "release_height": " torso",
             "wrist_speed": " torso/s", "knee_to_release_ms": " ms"}
    for yi, f in zip(y, FEATURES):
        ax.annotate(f"{rows.loc[f, 'father_minus_mehmet']:+.{2 if f in ('release_height', 'wrist_speed') else 1}f}{units[f]}",
                    (scaled.loc[f, "high"], yi), xytext=(6, 0), textcoords="offset points", va="center",
                    color=c["muted"], fontsize=9)
    ax.axvline(0, color=c["muted"], linewidth=1)
    ax.set_ylim(-0.6, len(FEATURES) - 0.2)
    for x, text, side, who in [(-0.25, "← Selçuk lower", "right", "father"), (0.25, "Selçuk higher →", "left", "father")]:
        ax.text(x, len(FEATURES) - 0.45, text, ha=side, va="center", color=c[who], fontsize=10, fontweight="semibold")
    ax.set_yticks(y, [LABELS[f] for f in FEATURES])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in typical shot-to-shot spreads (95% CI); raw difference at right")
    heading(ax, c, "Two styles: Selçuk bends deeper and releases lower",
            "Selçuk minus Mehmet within each session (camera angle cancels), averaged over 8 sessions")
    save(fig, out, "styles", theme)

def leakage(m1, out, theme):
    c = style(theme)
    fig, ax = plt.subplots(figsize=(6, 4))
    for (shooter, model), rows in m1.groupby(["shooter", "model"], sort=False):
        rows = rows.set_index("split")
        values = [rows.loc["held-out session", "pooled_auc_mechanics"], rows.loc["random 5-fold", "pooled_auc_mechanics"]]
        style_line = "-" if model == "logistic" else (0, (4, 3))
        ax.plot([0, 1], values, color=c[shooter], linestyle=style_line, marker="o", markersize=7,
                markeredgecolor=c["surface"], markeredgewidth=1.5)
        ax.annotate(f"{NAMES[shooter]}, {model}", (1, values[1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=c[shooter], fontsize=9)
    ax.axhline(0.5, color=c["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.02, 0.503, "coin flip", color=c["muted"], fontsize=9)
    ax.set_xticks([0, 1], ["Held-out sessions\n(correct)", "Random split\n(leaky)"])
    ax.set_xlim(-0.2, 1.9)
    ax.set_ylabel("Pooled AUC")
    heading(ax, c, "A random split inflates AUC, but only a little here", "Pooled AUC of the A1a models, same data")
    ax.grid(axis="x", visible=False)
    save(fig, out, "leakage", theme)

def timing(rel, out, theme):
    c = style(theme)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    order = rel[rel["fps"] == 60].set_index("feature")["ratio"].sort_values().index
    y = np.arange(len(order))
    for offset, fps, colour in [(0.18, 30, c["neutral"]), (-0.18, 60, c["mehmet"])]:
        ratio = rel[rel["fps"] == fps].set_index("feature").loc[order, "ratio"]
        ax.barh(y + offset, ratio, height=0.32, color=colour, label=f"{fps} fps")
    ax.axvline(1, color=c["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1.05, 0.05, "1 = a one-frame error moves the value\nby one typical shot-to-shot difference", color=c["muted"], fontsize=9)
    for yi, f in enumerate(order):
        if rel[(rel["fps"] == 30) & (rel["feature"] == f)]["ratio"].iloc[0] < 0.05:
            ax.text(0.05, yi, "no change", va="center", color=c["muted"], fontsize=9)
    ax.set_yticks(y, [LABELS[f] for f in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change from a 1-frame release error ÷ shot-to-shot spread")
    heading(ax, c, "Release-moment features are fragile; knee depth and trunk lean are not",
            "How much a one-frame shift of the release moves each feature, relative to shot-to-shot spread")
    ax.legend(loc="lower right", fontsize=10)
    save(fig, out, "timing", theme)


if __name__ == "__main__":
    from swish_or_brick.config import DATA_DIR, ROOT, TABLE_PATH

    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(TABLE_PATH)
    read = lambda name: pd.read_csv(DATA_DIR / f"{name}.csv")
    for theme in THEMES:
        consistency(table, read("results_a4"), out, theme)
        warm_up(table, read("results_a6"), out, theme)
        hot_hand(read("results_a5"), out, theme)
        best_range(read("results_a1b"), out, theme)
        shots_needed(read("power_simulation_needed"), out, theme)
        styles(read("results_a3"), read("reliability_timing"), out, theme)
        leakage(read("results_m1"), out, theme)
        timing(read("reliability_timing"), out, theme)
    print(sorted(p.name for p in out.glob("*.png")))