"""Particiones LOSO (leave-one-subject-out), comunes a todos los modelos (ML y DL).

Uso desde un notebook en codigo_tfm/:
    from src.splits import load_folds
"""

import hashlib
import json

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut


def windows_id(player_id, stroke, t_peak_s):
    """Huella del conjunto de ventanas (qué golpes y en qué orden). Si cambia, los índices ya no valen."""
    text = "\n".join(f"{p},{s},{t:.3f}" for p, s, t in zip(player_id, stroke, t_peak_s))
    return hashlib.sha256(text.encode()).hexdigest()


def make_loso_folds(player_id):
    """Un fold externo por jugador (test). Dentro de su train, otro LOSO (validación) para ajustar
    hiperparámetros. Todos los índices se refieren al conjunto completo de ventanas."""
    player_id = np.asarray(player_id)
    logo = LeaveOneGroupOut()
    folds = []
    for train, test in logo.split(player_id, groups=player_id):
        inner = []
        for tr, val in logo.split(train, groups=player_id[train]):
            inner.append({"val_player": int(player_id[train[val[0]]]),
                          "train_idx": train[tr].tolist(), "val_idx": train[val].tolist()})
        folds.append({"test_player": int(player_id[test[0]]),
                      "train_idx": train.tolist(), "test_idx": test.tolist(), "inner": inner})
    return folds


def check_folds(folds, player_id):
    """Comprueba que ningún jugador está a ambos lados de una partición y que no se pierden ventanas."""
    player_id = np.asarray(player_id)
    everyone = set(player_id.tolist())

    def split_ok(left, right, right_player, whole):
        assert set(player_id[right].tolist()) == {right_player}, "el lado evaluado debe ser un solo jugador"
        assert right_player not in set(player_id[left].tolist()), f"fuga: J{right_player} está en train"
        assert sorted(left + right) == sorted(whole), "faltan o se repiten ventanas"

    assert sorted(f["test_player"] for f in folds) == sorted(everyone), "cada jugador es test una vez"
    for f in folds:
        split_ok(f["train_idx"], f["test_idx"], f["test_player"], range(len(player_id)))
        assert sorted(i["val_player"] for i in f["inner"]) == sorted(everyone - {f["test_player"]})
        for i in f["inner"]:
            split_ok(i["train_idx"], i["val_idx"], i["val_player"], f["train_idx"])


def save_folds(path, folds, player_id, stroke, t_peak_s, seed):
    """Guarda los folds con la semilla de los modelos y la huella de las ventanas."""
    check_folds(folds, player_id)
    path.write_text(json.dumps({"scheme": "LOSO externo + LOSO interno", "seed": seed,
                                "n_windows": len(player_id),
                                "windows_id": windows_id(player_id, stroke, t_peak_s), "folds": folds}))


def load_folds(path, player_id, stroke, t_peak_s):
    """Devuelve (folds, seed). Falla si las ventanas no son las mismas con las que se crearon."""
    saved = json.loads(path.read_text())
    assert saved["windows_id"] == windows_id(player_id, stroke, t_peak_s), (
        "las ventanas han cambiado desde que se crearon los folds: vuelve a ejecutar "
        "docs/pruebas/03_loso_features_extras.ipynb")
    check_folds(saved["folds"], player_id)
    return saved["folds"], saved["seed"]
