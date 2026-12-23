"""Small plots shared by the desktop app and command-line report."""
from __future__ import annotations
import numpy as np
from matplotlib.figure import Figure


def membership_figure(genes: np.ndarray, lang: str = "ar") -> Figure:
    fig = Figure(figsize=(8, 3.5), dpi=100)
    axes = fig.subplots(1, 2)
    grid = np.linspace(0, 100, 401)
    titles = ("Burst time", "Waiting time") if lang == "en" else ("زمن التنفيذ", "زمن الانتظار")
    labels = ("Short", "Medium", "Long") if lang == "en" else ("قصير", "متوسط", "طويل")
    xlabel = "Milliseconds" if lang == "en" else "مللي ثانية"
    for ax, g, title in zip(axes, (genes[:7], genes[7:]), titles):
        s, m, l = np.sort(g[:2]), np.sort(g[2:5]), np.sort(g[5:7])
        from fuzzy_scheduler import trapmf
        sets = [(0, 0, s[0], s[1]), (m[0], m[1], m[1], m[2]), (l[0], l[1], 100, 100)]
        for label, params, color in zip(labels, sets, ("#21a179", "#4185d4", "#e59c38")):
            ax.plot(grid, trapmf(grid, *params), label=label, color=color, lw=2)
        ax.set(title=title, xlabel=xlabel, ylim=(-.03, 1.06), xlim=(0, 100))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=8)
        ax.tick_params(labelsize=8); ax.grid(alpha=.2)
    fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.18, wspace=.28)
    return fig


def gantt_figure(logs: dict[str, list[dict]], lang: str = "ar") -> Figure:
    fig = Figure(figsize=(9, 2.3), dpi=100); ax = fig.subplots()
    policies = list(logs)
    colors = ["#287271", "#3a86ff", "#ee9b00", "#9b5de5", "#e76f51", "#2a9d8f", "#577590", "#f15bb5", "#90be6d", "#f9c74f"]
    for row, name in enumerate(policies):
        for i, item in enumerate(logs[name]):
            length = item["burst"]
            ax.barh(row, length, left=item["start"], color=colors[i % len(colors)], edgecolor="white")
            if length >= 4: ax.text(item["start"] + length / 2, row, item["pid"], ha="center", va="center", color="white", fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Time (ms)" if lang == "en" else "الزمن (مللي ثانية)")
    ax.set_title("Execution timeline (Gantt)" if lang == "en" else "مخطط جانت: ترتيب تشغيل العمليات")
    ax.grid(axis="x", alpha=.2); ax.tick_params(axis="x", labelsize=8)
    fig.subplots_adjust(left=.025, right=.99, top=.92, bottom=.22)
    return fig


def surface_figure(controller, ann=None, lang: str = "ar") -> Figure:
    fig = Figure(figsize=(8, 3.8), dpi=100)
    axes = fig.subplots(1, 2) if ann is not None else [fig.subplots()]
    b, w = np.meshgrid(np.arange(0, 41), np.arange(0, 101), indexing="ij")
    truth = controller.priority(b, w)
    true_title = "Fuzzy controller" if lang == "en" else "المتحكم الضبابي"
    burst_label, wait_label = ("Burst time", "Waiting time") if lang == "en" else ("زمن التنفيذ", "زمن الانتظار")
    priority_label = "Priority" if lang == "en" else "الأولوية"
    for ax, z, title in [(axes[0], truth, true_title)]:
        image = ax.imshow(z.T, origin="lower", aspect="auto", extent=[0, 40, 0, 100], cmap="viridis", vmin=0, vmax=100)
        ax.set(title=title, xlabel=burst_label, ylabel=wait_label); fig.colorbar(image, ax=ax, label=priority_label)
    if ann is not None:
        pred = ann.predict(b, w); image = axes[1].imshow((pred - truth).T, origin="lower", aspect="auto", extent=[0, 40, 0, 100], cmap="coolwarm", vmin=-6, vmax=6)
        err_title = "ANN − fuzzy error" if lang == "en" else "خطأ الشبكة − الضبابي"
        err_label = "Priority error" if lang == "en" else "فرق الأولوية"
        axes[1].set(title=err_title, xlabel=burst_label, ylabel=wait_label); fig.colorbar(image, ax=axes[1], label=err_label)
    fig.tight_layout(pad=1.4); return fig

