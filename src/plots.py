"""Funciones de gráficos copiadas de docs/pruebas/0x_prueba.ipynb.

Reciben `df` (capa 1 con `date` ya convertida a datetime) como argumento.
`bokeh_panels` requiere haber llamado a bokeh.io.output_notebook() en el notebook.

Uso desde un notebook en codigo_tfm/:
    from src.plots import plot_sensor_clocks, sensor_clock_panels, bokeh_panels
"""

import matplotlib.pyplot as plt
import numpy as np
from bokeh.layouts import column
from bokeh.models import HoverTool
from bokeh.plotting import figure, show

from src.utils import GAP_MS, SENSOR_COLS, magnitude

# Paleta
SENSOR_COLORS = {"acc": "#2a78d6", "gyr": "#eb6834"}
AXIS_COLORS = {"x": "#2a78d6", "y": "#eb6834", "z": "#1baf7a"}


# --- Gráfico estático (matplotlib) ----------------------------------------------------------

def plot_sensor_clocks(df, player, stroke, center=None, half_window_s=None, title=""):
    """|ACC| y |GYR| con sus timestamps reales, eje X compartido (s desde el inicio de la sesión)."""
    session = df[(df["player_id"] == player) & (df["stroke"] == stroke)]
    t_start = session["date"].min()
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
    for ax, sensor in zip(axes, ["acc", "gyr"]):
        s = session[session["sensor"] == sensor]
        t = (s["date"] - t_start).dt.total_seconds().to_numpy()
        y = magnitude(s, sensor).to_numpy()
        # Cortar la línea en los huecos (> GAP_MS) para no dibujar señal donde no hay muestras
        gap_idx = np.where(np.diff(t) > GAP_MS / 1000)[0] + 1
        t, y = np.insert(t, gap_idx, np.nan), np.insert(y, gap_idx, np.nan)
        zoom = center is not None
        ax.plot(t, y, color=SENSOR_COLORS[sensor], linewidth=1 if zoom else 0.6,
                marker="o" if zoom else None, markersize=3.5)
        ax.set_ylabel(f"|{sensor.upper()}|")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e5e1", linewidth=0.8)
    if center is not None:
        c = (center - t_start).total_seconds()
        axes[0].set_xlim(c - half_window_s, c + half_window_s)
        for ax in axes:
            ax.axvline(c, color="#52514e", linewidth=1, linestyle="--")
    axes[0].set_title(f"J{player} {stroke} · {title}", loc="left", fontsize=10)
    axes[1].set_xlabel("s desde el inicio de la sesión (timestamps propios de cada sensor)")
    plt.show()


# --- Gráficos interactivos (bokeh) -----------------------------------------------------------
# Cada gráfico se describe como una lista de paneles con eje X compartido:
#   panel = (titulo, etiqueta_y, [(nombre, color, t, y), ...])

def t_start_global(df, s):
    """Inicio de la sesión completa (ambos sensores) a la que pertenece s."""
    player, stroke = s["player_id"].iloc[0], s["stroke"].iloc[0]
    return df.loc[(df["player_id"] == player) & (df["stroke"] == stroke), "date"].min()


def series_with_gaps(df, s, values):
    """t (s desde t_start) e y como arrays, con NaN en los huecos > GAP_MS para cortar la línea."""
    t = (s["date"] - t_start_global(df, s)).dt.total_seconds().to_numpy()
    y = np.asarray(values, dtype=float)
    gap_idx = np.where(np.diff(t) > GAP_MS / 1000)[0] + 1
    return np.insert(t, gap_idx, np.nan), np.insert(y, gap_idx, np.nan)


def bokeh_panels(panels, title, height_per_panel=230, width=1000):
    """Requiere haber llamado a bokeh.io.output_notebook() en el notebook."""
    figs = []
    for i, (panel_title, ylabel, lines) in enumerate(panels):
        shared_x = {"x_range": figs[0].x_range} if figs else {}
        f = figure(height=height_per_panel, width=width, title=title if i == 0 else panel_title,
                   tools="xpan,xwheel_zoom,box_zoom,reset,save", active_scroll="xwheel_zoom", **shared_x)
        for name, color, t, y in lines:
            f.line(t, y, color=color, line_width=1, legend_label=name)
        f.add_tools(HoverTool(tooltips=[("t (s)", "@x{0.000}"), ("valor", "@y{0.00}")], mode="vline"))
        f.yaxis.axis_label = ylabel
        f.legend.location, f.legend.click_policy = "top_right", "hide"
        figs.append(f)
    figs[-1].xaxis.axis_label = "s desde el inicio de la sesión"
    show(column(*figs))


def sensor_clock_panels(df, player, stroke):
    """|ACC| y |GYR| de una sesión, cada uno con sus propios timestamps."""
    sess = df[(df["player_id"] == player) & (df["stroke"] == stroke)]
    panels = []
    for sensor in ["acc", "gyr"]:
        s = sess[sess["sensor"] == sensor]
        t, y = series_with_gaps(df, s, magnitude(s, sensor))
        label = f"|{sensor.upper()}|"
        panels.append((label, label, [(label, SENSOR_COLORS[sensor], t, y)]))
    return panels


def zscore_overlay_panels(df, player, stroke):
    """|ACC| y |GYR| con z-score por sensor dentro de la sesión, en un solo panel."""
    sess = df[(df["player_id"] == player) & (df["stroke"] == stroke)]
    lines = []
    for sensor in ["gyr", "acc"]:
        s = sess[sess["sensor"] == sensor]
        mag = magnitude(s, sensor)
        t, y = series_with_gaps(df, s, (mag - mag.mean()) / mag.std())
        lines.append((f"|{sensor.upper()}| (z-score)", SENSOR_COLORS[sensor], t, y))
    return [("|ACC| y |GYR| (z-score)", "z (desv. típicas)", lines)]


def axes_panels(df, player, stroke):
    """Ejes x, y, z de cada sensor, un panel por sensor (eje X compartido)."""
    sess = df[(df["player_id"] == player) & (df["stroke"] == stroke)]
    panels = []
    for sensor in ["acc", "gyr"]:
        s = sess[sess["sensor"] == sensor]
        lines = []
        for col in SENSOR_COLS[sensor]:
            t, y = series_with_gaps(df, s, s[col])
            lines.append((col, AXIS_COLORS[col.split("_")[1]], t, y))
        panels.append((f"{sensor.upper()}: ejes x, y, z", f"{sensor.upper()} (unidades del sensor)", lines))
    return panels
