"""Funciones copiadas de 00_load_dataset.ipynb, 01_preprocessing.ipynb, 02_segmentation.ipynb, 03_loso_features.ipynb y docs/pruebas/0x_prueba.ipynb.

Los gráficos están en src/plots.py.

Uso desde un notebook en codigo_tfm/:
    from src.utils import load_sensor_csv, magnitude, lowpass_filtfilt
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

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
    """Raíz de la suma de cuadrados de los tres ejes del sensor (pierde la dirección).

    skipna=False: si falta algún eje (p. ej. huecos de J4 en la capa 2), la magnitud es NaN y no 0.
    """
    cols = SENSOR_COLS[sensor]
    return (frame[cols] ** 2).sum(axis=1, skipna=False) ** 0.5


# --- Capa 2: interpolación (01_preprocessing) -----------------------------------------------

def interp_with_gaps(t_src, y_src, t_grid, gap_s):
    """Interpolación lineal en t_grid; NaN si el punto cae entre dos muestras separadas más de gap_s."""
    y = np.interp(t_grid, t_src, y_src)
    right = np.searchsorted(t_src, t_grid, side="right").clip(1, len(t_src) - 1)
    left = right - 1
    in_gap = ((t_src[right] - t_src[left]) > gap_s) & (t_grid > t_src[left]) & (t_grid < t_src[right])
    y[in_gap] = np.nan
    return y


# --- Calidad: saturación (01_preprocessing) -------------------------------------------------

def longest_run(mask):
    """Longitud de la racha más larga de True consecutivos (mask: Serie booleana)."""
    m = mask.to_numpy()
    if not m.any():
        return 0
    edges = np.diff(np.concatenate(([0], m.astype(int), [0])))
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())


# --- Tramos contiguos y espectro (01_preprocessing) -----------------------------------------

def contiguous_segments(t_s, gap_s):
    """Índices [inicio, fin) de los tramos de t_s separados por saltos > gap_s."""
    cuts = np.flatnonzero(np.diff(t_s) > gap_s) + 1
    edges = np.concatenate(([0], cuts, [len(t_s)]))
    return list(zip(edges[:-1], edges[1:]))


def session_psd(g, cols, gap_s=GAP_MS / 1000, nperseg_s=5.0):
    """PSD de Welch de una sesión-sensor: suma de los 3 ejes, por tramos contiguos y
    promediada entre tramos con peso = nº de muestras. Devuelve (f, psd, fs, n_tramos).

    g: filas de una sesión y un sensor, ordenadas por `date` (datetime).
    nperseg_s: s por segmento de Welch (5 s -> resolución ~0.2 Hz); en el notebook, NPERSEG_S.
    """
    t = (g["date"] - g["date"].iloc[0]).dt.total_seconds().to_numpy()
    segs = contiguous_segments(t, gap_s)
    fs = 1 / np.median(np.diff(t))      # fs nominal: Welch asume muestreo uniforme
    nperseg = int(round(nperseg_s * fs))
    psd_sum, weight, f = 0, 0, None
    for a, b in segs:
        if b - a < nperseg:              # tramo demasiado corto para un segmento completo
            continue
        x = g[cols].to_numpy()[a:b]
        # detrend="constant": quita la media de cada segmento (gravedad/offset), si no domina la energía
        f, p = signal.welch(x, fs=fs, nperseg=nperseg, detrend="constant", axis=0)
        psd_sum = psd_sum + p.sum(axis=1) * (b - a)
        weight += b - a
    return f, psd_sum / weight, fs, len(segs)


def energy_freqs(f, psd, levels=(0.95, 0.99)):
    """Energía acumulada normalizada a 1 y frecuencia a la que alcanza cada nivel."""
    cum = np.cumsum(psd)
    cum = cum / cum[-1]
    return cum, {f"f{int(l * 100)}_hz": f[np.searchsorted(cum, l)] for l in levels}


def mean_psd(rows):
    """Media de PSD ponderada por nº de muestras.

    rows: DataFrame con columnas `psd_c` (PSD ya en la rejilla común de frecuencias) y `n` (nº de muestras).
    """
    return np.average(np.vstack(rows["psd_c"]), axis=0, weights=rows["n"])


# --- Filtrado (01_preprocessing) ------------------------------------------------------------

def lowpass_filtfilt(x, fs, fc, order):
    """Butterworth paso bajo con fase cero (filtfilt) a lo largo del eje 0.

    fc y order sin valor por defecto: son decisiones del experimento (en el notebook, FC_HZ y FILTER_ORDER).
    Con filtfilt el orden efectivo es 2 * order y la atenuación en fc es -6 dB.
    """
    b, a = signal.butter(order, fc, btype="low", fs=fs)
    return signal.filtfilt(b, a, x, axis=0)


# --- Segmentación (02_segmentation) -----------------------------------------------------------

def detect_strokes(mag, alpha, distance):
    """Índices de los picos de mag con height = alpha * p99 de la sesión y distancia mínima `distance`.
    Busca por tramos sin NaN (cortes de J4), para no detectar picos en los bordes de un corte."""
    mag = np.asarray(mag, dtype=float)
    height = alpha * np.nanquantile(mag, 0.99)
    valid = ~np.isnan(mag)
    edges = np.diff(np.concatenate(([0], valid.astype(int), [0])))
    peaks = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        p, _ = signal.find_peaks(mag[start:end], height=height, distance=distance)
        peaks.append(p + start)
    return np.concatenate(peaks), height


def extract_windows(x, peaks, pre, post):
    """Ventanas x[p - pre : p + post + 1] de cada pico. Devuelve (ventanas, completa), donde `completa`
    es False si la ventana se sale de la señal o contiene NaN (esas no están en `ventanas`)."""
    x = np.asarray(x, dtype=float)
    complete = np.array([p >= pre and p + post < len(x) and not np.isnan(x[p - pre:p + post + 1]).any()
                         for p in peaks], dtype=bool)
    wins = [x[p - pre:p + post + 1] for p in np.asarray(peaks)[complete]]
    return np.array(wins).reshape(-1, pre + 1 + post, x.shape[1]), complete


# --- Features (03_loso_features) --------------------------------------------------------------

def spectral_energy(x):
    """Energía espectral de cada señal (Liu 2020): suma de |FFT|^2 dividida por el nº de muestras de la ventana."""
    return (np.abs(np.fft.fft(x, axis=1)) ** 2).sum(axis=1) / x.shape[1]


def spectral_entropy(x):
    """Entropía espectral de cada señal (eje 1 = tiempo), entre 0 y 1: baja si la energía se concentra en
    pocas frecuencias, alta si se reparte entre muchas. Se quita la media y no se cuenta la de 0 Hz."""
    power = np.abs(np.fft.rfft(x - x.mean(axis=1, keepdims=True), axis=1))[:, 1:] ** 2
    p = power / power.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1) / np.log(p.shape[1])


def time_features(x, names, fs, pre, search_s):
    """55 features de tiempo por ventana. x: (ventanas, muestras, 8 señales) = 3 ACC, 3 GYR, |ACC| y |GYR|."""
    feats = {}

    # 6 estadísticos x 8 señales = 48
    for j, name in enumerate(names):
        s = x[:, :, j]
        feats[f"{name}_mean"] = s.mean(axis=1)
        feats[f"{name}_std"] = s.std(axis=1)
        feats[f"{name}_min"] = s.min(axis=1)
        feats[f"{name}_max"] = s.max(axis=1)
        feats[f"{name}_skew"] = stats.skew(s, axis=1)       # asimetría
        feats[f"{name}_kurt"] = stats.kurtosis(s, axis=1)   # curtosis (0 = distribución normal)

    # Correlación entre ejes del mismo sensor = 6
    z = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    for a, b in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]:
        feats[f"corr_{names[a]}_{names[b]}"] = (z[:, :, a] * z[:, :, b]).mean(axis=1)

    # Segundos entre el pico de |GYR| y el de |ACC| (negativo = antes), buscado a +-search_s = 1
    n = int(search_s * fs)
    gyr_near_peak = x[:, pre - n:pre + n + 1, 7]
    feats["gyr_peak_time_s"] = (gyr_near_peak.argmax(axis=1) - n) / fs
    return pd.DataFrame(feats)
