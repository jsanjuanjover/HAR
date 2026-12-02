"""Funciones copiadas de 00_load_dataset.ipynb, 01_preprocessing.ipynb y docs/pruebas/0x_prueba.ipynb.

Los gráficos están en src/plots.py.

Uso desde un notebook en codigo_tfm/:
    from src.utils import load_sensor_csv, magnitude
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Constantes (definidas en el notebook)
SENSOR_COLS = {
    "acc": ["acc_x", "acc_y", "acc_z"],
    "gyr": ["gyr_x", "gyr_y", "gyr_z"],
}
GAP_MS = 100


# --- Carga (00_load_dataset) ----------------------------------------------------------------

def load_sensor_csv(path: Path, raw_dir: Path) -> pd.DataFrame:
    """Lee CSV jN_<golpe>_<sensor>.csv y añade metadatos."""
    player, stroke, sensor = path.stem.split("_")
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    df["date"] = pd.to_datetime(df["date"])
    df["player_id"] = int(player.removeprefix("j"))
    df["stroke"] = stroke
    df["sensor"] = sensor
    df["source_file"] = str(path.relative_to(raw_dir))
    return df


# --- Señal ----------------------------------------------------------------------------------

def magnitude(frame, sensor):
    """Raíz de la suma de cuadrados de los tres ejes del sensor (pierde la dirección)."""
    cols = SENSOR_COLS[sensor]
    return (frame[cols] ** 2).sum(axis=1) ** 0.5


# --- Capa 2: interpolación (01_preprocessing) -----------------------------------------------

def interp_with_gaps(t_src, y_src, t_grid, gap_s):
    """Interpolación lineal en t_grid; NaN si el punto cae entre dos muestras separadas más de gap_s."""
    y = np.interp(t_grid, t_src, y_src)
    right = np.searchsorted(t_src, t_grid, side="right").clip(1, len(t_src) - 1)
    left = right - 1
    in_gap = ((t_src[right] - t_src[left]) > gap_s) & (t_grid > t_src[left]) & (t_grid < t_src[right])
    y[in_gap] = np.nan
    return y
