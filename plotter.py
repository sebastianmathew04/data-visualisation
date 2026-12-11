import base64
import io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CHART_TYPES = [
    ("scatter", "Scatter Plot"),
    ("bar", "Bar Graph"),
    ("line", "Line Chart"),
    ("histogram", "Histogram"),
    ("box", "Box Plot"),
    ("violin", "Violin Plot"),
    ("area", "Area Chart"),
    ("pie", "Pie Chart"),
]


def analyze_dataset(df: pd.DataFrame) -> dict:
    """Extract categorical and numerical columns along with summary metadata."""
    numerical_cols = []
    categorical_cols = []

    for col in df.columns:
        series = df[col]
        info = {
            "name": col,
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            info["min"] = round(float(series.min()), 2) if series.notna().any() else None
            info["max"] = round(float(series.max()), 2) if series.notna().any() else None
            numerical_cols.append(info)
        else:
            sample_vals = series.dropna().astype(str).unique()[:4].tolist()
            info["samples"] = sample_vals
            categorical_cols.append(info)

    return {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "all_columns": df.columns.tolist(),
        "categorical": categorical_cols,
        "numerical": numerical_cols,
        "preview_headers": df.columns.tolist(),
        "preview_rows": df.head(5).fillna("").astype(str).values.tolist(),
    }


MAX_PLOT_POINTS = 50_000
EXPORT_FORMATS = {"png", "svg", "pdf"}


def read_csv_flexible(filepath: str) -> pd.DataFrame:
    """Read a CSV file of any size with encoding fallbacks and low_memory=False."""
    last_error = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(filepath, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error if last_error else ValueError("Unable to decode CSV file.")


def _fig_to_bytes(fig: plt.Figure, fmt: str = "png") -> bytes:
    """Render a Matplotlib figure to raw bytes in the requested format."""
    buf = io.BytesIO()
    save_kwargs = {
        "format": fmt,
        "bbox_inches": "tight",
        "facecolor": fig.get_facecolor(),
        "edgecolor": "none",
    }
    if fmt == "png":
        save_kwargs["dpi"] = 150
    fig.savefig(buf, **save_kwargs)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _fig_to_base64(fig: plt.Figure) -> str:
    """Render a Matplotlib figure to a base64-encoded PNG data URI."""
    encoded = base64.b64encode(_fig_to_bytes(fig, fmt="png")).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _format_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent styling matching the red matte dashboard theme."""
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=14, color="#f8f4f4")
    ax.set_xlabel(xlabel, fontsize=10.5, fontweight="medium", labelpad=9, color="#cbbec1")
    ax.set_ylabel(ylabel, fontsize=10.5, fontweight="medium", labelpad=9, color="#cbbec1")
    ax.tick_params(colors="#9e8b90", labelsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.65, color="#2c1f23")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#3a282d")
    ax.spines["bottom"].set_color("#3a282d")


def _build_figure(
    df: pd.DataFrame, x_col: str, y_col: str, chart_type: str, custom_title: str | None = None
) -> tuple[plt.Figure | None, str | None]:
    """Build a Matplotlib figure for the selected columns and chart type."""
    if x_col not in df.columns:
        return None, f"Column '{x_col}' was not found in the dataset."
    if y_col and y_col not in df.columns:
        return None, f"Column '{y_col}' was not found in the dataset."

    title_override = custom_title.strip() if custom_title and custom_title.strip() else None

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    fig.patch.set_facecolor("#140f11")
    ax.set_facecolor("#191215")

    x_is_num = pd.api.types.is_numeric_dtype(df[x_col]) and not pd.api.types.is_bool_dtype(df[x_col])
    y_is_num = (
        y_col in df.columns
        and pd.api.types.is_numeric_dtype(df[y_col])
        and not pd.api.types.is_bool_dtype(df[y_col])
    )

    try:
        if chart_type == "scatter":
            if not (x_is_num and y_is_num):
                plt.close(fig)
                return None, "Scatter Plot requires both X and Y axes to be numerical columns."
            plot_df = df[[x_col, y_col]].dropna()
            note = ""
            if len(plot_df) > MAX_PLOT_POINTS:
                plot_df = plot_df.sample(n=MAX_PLOT_POINTS, random_state=42)
                note = f" (sampled {MAX_PLOT_POINTS:,} pts)"
            ax.scatter(
                plot_df[x_col],
                plot_df[y_col],
                alpha=0.85,
                color="#ef4444",
                edgecolors="#fecaca",
                linewidth=0.65,
                s=58,
            )
            _format_axes(ax, f"{y_col} vs {x_col} (Scatter Plot){note}", x_col, y_col)

        elif chart_type == "bar":
            if not y_is_num:
                plt.close(fig)
                return None, "Bar Graph requires a numerical Y-axis column."
            grouped = df.groupby(x_col, dropna=True)[y_col].mean()
            if len(grouped) > 25:
                grouped = grouped.nlargest(25)
                subtitle = " (Top 25)"
            else:
                subtitle = ""
            grouped.plot(kind="bar", ax=ax, color="#dc2626", edgecolor="#f87171", linewidth=0.85, width=0.62)
            _format_axes(ax, f"Average {y_col} by {x_col}{subtitle}", x_col, f"Mean {y_col}")
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

        elif chart_type == "line":
            if not y_is_num:
                plt.close(fig)
                return None, "Line Chart requires a numerical Y-axis column."
            plot_df = df[[x_col, y_col]].dropna()
            if x_is_num:
                plot_df = plot_df.sort_values(by=x_col)
                ax.plot(
                    plot_df[x_col],
                    plot_df[y_col],
                    marker="o",
                    markersize=4.5,
                    markerfacecolor="#dc2626",
                    markeredgecolor="#fecaca",
                    markeredgewidth=0.7,
                    linewidth=2.4,
                    color="#f87171",
                )
            else:
                grouped = plot_df.groupby(x_col, sort=False)[y_col].mean()
                if len(grouped) > 30:
                    grouped = grouped.iloc[:30]
                ax.plot(
                    grouped.index.astype(str),
                    grouped.values,
                    marker="o",
                    markersize=5.5,
                    markerfacecolor="#dc2626",
                    markeredgecolor="#fecaca",
                    markeredgewidth=0.7,
                    linewidth=2.4,
                    color="#f87171",
                )
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            _format_axes(ax, f"{y_col} over {x_col} (Line Chart)", x_col, y_col)

        elif chart_type == "histogram":
            target_col = x_col if x_is_num else (y_col if y_is_num else None)
            if not target_col:
                plt.close(fig)
                return None, "Histogram requires at least one numerical column (X or Y)."
            values = df[target_col].dropna()
            ax.hist(
                values,
                bins=min(25, max(5, int(len(values) ** 0.5))),
                color="#dc2626",
                edgecolor="#191215",
                linewidth=0.9,
                alpha=0.9,
            )
            _format_axes(ax, f"Distribution of {target_col} (Histogram)", target_col, "Frequency")

        elif chart_type == "box":
            if not y_is_num:
                plt.close(fig)
                return None, "Box Plot requires a numerical Y-axis column."
            box_style = dict(
                patch_artist=True,
                boxprops=dict(facecolor="#b91c1c", color="#fca5a5", linewidth=1.2),
                medianprops=dict(color="#fecaca", linewidth=2),
                whiskerprops=dict(color="#9e8b90", linewidth=1.1),
                capprops=dict(color="#9e8b90", linewidth=1.1),
                flierprops=dict(markeredgecolor="#fca5a5", markersize=4, alpha=0.8),
            )
            if x_is_num or x_col == y_col:
                ax.boxplot(df[y_col].dropna(), **box_style)
                ax.set_xticklabels([y_col])
                _format_axes(ax, f"Box Plot of {y_col}", "", y_col)
            else:
                categories = df[x_col].dropna().unique()[:15]
                data = [df.loc[df[x_col] == cat, y_col].dropna().values for cat in categories]
                ax.boxplot(data, labels=[str(c) for c in categories], **box_style)
                _format_axes(ax, f"{y_col} by {x_col} (Box Plot)", x_col, y_col)
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

        elif chart_type == "violin":
            if not y_is_num:
                plt.close(fig)
                return None, "Violin Plot requires a numerical Y-axis column."
            if x_is_num or x_col == y_col:
                vals = df[y_col].dropna().values
                vp = ax.violinplot([vals], showmeans=True, showmedians=True)
                ax.set_xticks([1])
                ax.set_xticklabels([y_col])
                _format_axes(ax, f"Violin Plot of {y_col}", "", y_col)
            else:
                categories = df[x_col].dropna().unique()[:12]
                data = [df.loc[df[x_col] == cat, y_col].dropna().values for cat in categories]
                data = [d for d in data if len(d) > 0]
                if not data:
                    plt.close(fig)
                    return None, "Not enough non-null data points to render a Violin Plot."
                vp = ax.violinplot(data, showmeans=True, showmedians=True)
                ax.set_xticks(range(1, len(categories) + 1))
                ax.set_xticklabels([str(c) for c in categories])
                _format_axes(ax, f"{y_col} by {x_col} (Violin Plot)", x_col, y_col)
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            for body in vp["bodies"]:
                body.set_facecolor("#b91c1c")
                body.set_edgecolor("#fca5a5")
                body.set_alpha(0.8)
            for key in ("cmeans", "cmedians", "cbars", "cmins", "cmaxes"):
                if key in vp:
                    vp[key].set_color("#fecaca" if key in ("cmeans", "cmedians") else "#9e8b90")

        elif chart_type == "area":
            if not y_is_num:
                plt.close(fig)
                return None, "Area Chart requires a numerical Y-axis column."
            plot_df = df[[x_col, y_col]].dropna()
            if x_is_num:
                plot_df = plot_df.sort_values(by=x_col)
                x_vals = plot_df[x_col]
                y_vals = plot_df[y_col]
            else:
                grouped = plot_df.groupby(x_col, sort=False)[y_col].mean().iloc[:30]
                x_vals = grouped.index.astype(str)
                y_vals = grouped.values
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            ax.fill_between(range(len(x_vals)) if not x_is_num else x_vals, y_vals, color="#dc2626", alpha=0.26)
            ax.plot(range(len(x_vals)) if not x_is_num else x_vals, y_vals, color="#f87171", linewidth=2.2)
            if not x_is_num:
                ax.set_xticks(range(len(x_vals)))
                ax.set_xticklabels(x_vals)
            _format_axes(ax, f"{y_col} over {x_col} (Area Chart)", x_col, y_col)

        elif chart_type == "pie":
            if y_is_num and not x_is_num:
                series = df.groupby(x_col, dropna=True)[y_col].sum()
                title = f"Share of {y_col} by {x_col}"
            else:
                series = df[x_col].dropna().value_counts()
                title = f"Category Share of {x_col}"
            series = series[series > 0].nlargest(10)
            if series.empty:
                plt.close(fig)
                return None, "Pie Chart requires positive values to display."

            pie_colors = [
                "#dc2626", "#f87171", "#991b1b", "#fb923c", "#e11d48",
                "#f43f5e", "#b45309", "#be123c", "#fda4af", "#f59e0b",
            ]
            total = float(series.sum())
            min_pct = (float(series.min()) / total) * 100
            wedge_lw = 0.5 if min_pct < 1.5 else 1.4
            wedges, _, autotexts = ax.pie(
                series.values,
                labels=None,
                colors=pie_colors[:len(series)],
                autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "",
                pctdistance=0.72,
                startangle=140,
                wedgeprops=dict(edgecolor="#140f11", linewidth=wedge_lw),
            )
            for txt in autotexts:
                txt.set_color("#ffffff")
                txt.set_fontsize(9.5)
                txt.set_fontweight("bold")

            legend_labels = [
                f"{idx} ({(val / total) * 100:.1f}%)" for idx, val in zip(series.index, series.values)
            ]
            leg = ax.legend(
                wedges,
                legend_labels,
                title=x_col,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,
                fontsize=9.5,
                title_fontsize=10,
                labelcolor="#cbbec1",
            )
            leg.get_title().set_color("#f8f4f4")
            ax.set_title(title_override or title, fontsize=13.5, fontweight="bold", pad=14, color="#f8f4f4")
            ax.axis("equal")

        else:
            plt.close(fig)
            return None, f"Unsupported chart type: '{chart_type}'."

        if title_override and chart_type != "pie":
            ax.set_title(title_override, fontsize=13.5, fontweight="bold", pad=14, color="#f8f4f4")

        fig.tight_layout()
        return fig, None

    except Exception as exc:
        plt.close(fig)
        return None, f"Could not generate chart: {exc}"


def generate_plot(
    df: pd.DataFrame, x_col: str, y_col: str, chart_type: str, custom_title: str | None = None
) -> tuple[str | None, str | None]:
    """Generate a base64 PNG data URI for inline display."""
    fig, error = _build_figure(df, x_col, y_col, chart_type, custom_title=custom_title)
    if error or fig is None:
        return None, error
    return _fig_to_base64(fig), None


def render_plot_bytes(
    df: pd.DataFrame, x_col: str, y_col: str, chart_type: str, fmt: str = "png", custom_title: str | None = None
) -> tuple[bytes | None, str | None]:
    """Render the chart as raw bytes in png, svg, or pdf format for file download."""
    fmt = fmt.lower()
    if fmt not in EXPORT_FORMATS:
        return None, f"Unsupported export format '{fmt}'."
    fig, error = _build_figure(df, x_col, y_col, chart_type, custom_title=custom_title)
    if error or fig is None:
        return None, error
    return _fig_to_bytes(fig, fmt=fmt), None
