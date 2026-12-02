# Código del TFM: clasificación de golpes de tenis con IMU (ML vs DL)

Comparación controlada entre aprendizaje automático clásico y aprendizaje profundo para clasificar golpes de tenis a partir de acelerómetro y giroscopio (dataset `proves_stroke_count`, validación LOSO).

## Estructura

```
data/raw/proves_stroke_count/   datos originales (no se modifican)
data/interim/                   capa 1: capa1_raw_unificado.csv (ACC y GYR apilados, sin pérdida)
00_load_dataset.ipynb           construcción de la capa 1
01_preprocessing.ipynb          perfil, calidad de los datos (nulos, duplicados, Δt y huecos)
0x_prueba.ipynb                 pruebas: reloj ACC/GYR, gráficos bokeh, saturación
src/utils.py                    constantes, carga de CSV y magnitud
src/plots.py                    gráficos (matplotlib, bokeh)
docs/                           diario (HISTORY.md), decisiones y notas
docs/pruebas/                   pruebas didácticas: alineación ACC/GYR (script, figura e interpretación)
```

Las funciones de `src/` son, por ahora, copia de las de los notebooks; estos aún no las importan.

## Entorno

Python con `uv` (`pyproject.toml`, `uv.lock`). Ejecutar los notebooks y scripts desde esta carpeta con el `.venv`:

```bash
uv sync
.venv/bin/python docs/pruebas/fig_acc_gyr_alineacion.py
```
