"""Biểu đồ PNG cho báo cáo (matplotlib, không bắt buộc: thiếu matplotlib thì bỏ qua, vẫn có CSV).

Màu: bảng phân loại cố định (xanh, cam, xanh ngọc, vàng) đã kiểm tra phân biệt được với người mù màu;
xanh ngọc/vàng tương phản thấp trên nền sáng nên mọi biểu đồ có chú thích + nhãn trực tiếp + CSV đi kèm.
Ma trận nhầm lẫn dùng thang một màu (xanh nhạt -> đậm). Không dùng trục kép.
"""
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_MUTED, GRID, SURFACE = "#1f1f1e", "#6b6b68", "#e6e6e3", "#fcfcfb"
CLASS_VI = {"xe_may": "Xe máy", "o_to_con": "Ô tô con", "xe_tai": "Xe tải", "xe_buyt": "Xe buýt", "nen": "Nền"}


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def _style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def pr_curves(path, result, detector):
    plt = _plt()
    if plt is None:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=120, facecolor=SURFACE)
    _style(ax, "Đường Precision–Recall (IoU 0.5) – %s" % detector)
    for i, row in enumerate(result["per_class"]):
        curve = result["pr_curves"].get(row["class"])
        if not curve or not curve["recall"]:
            continue
        color = CATEGORICAL[i % len(CATEGORICAL)]
        label = "%s (AP50 %.3f)" % (CLASS_VI.get(row["class"], row["class"]), row["ap50"] or 0)
        ax.plot(curve["recall"], curve["precision"], color=color, linewidth=2, label=label)
        ax.annotate(CLASS_VI.get(row["class"], row["class"]), (curve["recall"][-1], curve["precision"][-1]),
                    xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall", color=INK_MUTED)
    ax.set_ylabel("Precision", color=INK_MUTED)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    else:
        ax.text(0.5, 0.5, "Không có dự đoán nào", ha="center", color=INK_MUTED, transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return True


def confusion(path, result, detector):
    plt = _plt()
    if plt is None:
        return False
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    labels = [CLASS_VI.get(l, l) for l in result["confusion"]["labels"]]
    mat = np.array(result["confusion"]["matrix"], dtype=float)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#9ec5f4", "#3987e5", "#184f95"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=120, facecolor=SURFACE)
    ax.imshow(mat, cmap=cmap)
    ax.set_title("Ma trận nhầm lẫn (IoU 0.5, conf %.2f) – %s" % (result["op_conf"], detector), color=INK, fontsize=10, loc="left")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8, color=INK_MUTED)
    ax.set_yticklabels(labels, fontsize=8, color=INK_MUTED)
    ax.set_xlabel("Dự đoán", color=INK_MUTED)
    ax.set_ylabel("Ground truth", color=INK_MUTED)
    vmax = mat.max() or 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] or (i < mat.shape[0] - 1 and j < mat.shape[1] - 1):
                ax.text(j, i, "%d" % mat[i, j], ha="center", va="center", fontsize=8,
                        color="#ffffff" if mat[i, j] > 0.55 * vmax else INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return True


def grouped_bars(path, title, groups, series, ylabel, ylim=(0, 1.05), fmt="%.3f"):
    """groups: tên nhóm trục x; series: [(tên, [giá trị theo nhóm])] -> cột nhóm, có nhãn giá trị."""
    plt = _plt()
    if plt is None:
        return False
    import numpy as np
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120, facecolor=SURFACE)
    _style(ax, title)
    ax.grid(axis="x", visible=False)
    n = max(len(series), 1)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (name, values) in enumerate(series):
        vals = [v if v is not None else 0 for v in values]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width * 0.94, color=CATEGORICAL[i % len(CATEGORICAL)],
                      label=name, edgecolor=SURFACE, linewidth=1)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (ylim[1] - ylim[0]) * 0.01,
                    "-" if v is None else fmt % v, ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9, color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=8, ncol=n, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return True
