"""Limpia las reseñas, empareja las cinco notas y las parte en entrenamiento, validación y prueba.

python preparar.py <reseñas.csv o carpeta con .parquet> <salida.npz> --texto Text --nota Score
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from palabras import cortar

LARGO = 200


def cortar_varias(textos):
    return [cortar(t)[:LARGO] for t in textos]


def preparar(df, vocabulario=20000, por_nota=None, prueba=0.1, semilla=42, procesos=8):
    """df trae las columnas texto y nota (1 a 5)."""
    df = df.dropna()
    df = df.assign(texto=df.texto.astype(str).str.replace(r"<[^>]+>", " ", regex=True).str.split().str.join(" ")).drop_duplicates("texto")
    # Muchas reseñas se repiten casi iguales en varios productos. Se queda una por comienzo.
    comienzo = df.texto.str.slice(0, 200).str.lower().str.replace(r"[^a-z0-9]+", "", regex=True).str.slice(0, 50)
    df = df[~comienzo.duplicated()]
    menos = int(df.nota.value_counts().min())
    n = min(menos, por_nota or menos)
    df = df.groupby("nota", group_keys=False).sample(n=n, random_state=semilla).sample(frac=1, random_state=semilla).reset_index(drop=True)
    trozos = np.array_split(df.texto.to_numpy(), max(1, procesos * 4))
    with ProcessPoolExecutor(procesos) as p:
        cortadas = [c for t in p.map(cortar_varias, trozos) for c in t]
    corte = int(len(df) * prueba)
    parte = np.where(np.arange(len(df)) < corte, 2, np.where(np.arange(len(df)) < 2 * corte, 1, 0))  # 0 entrena, 1 valida, 2 prueba
    veces = Counter(w for c, p in zip(cortadas, parte) if p == 0 for w in c)
    palabras = ["", "[?]"] + [w for w, k in veces.most_common(vocabulario - 2) if k > 1]
    indice = {w: i for i, w in enumerate(palabras)}
    largos = np.array([max(1, len(c)) for c in cortadas], np.int32)
    x = np.zeros((len(df), LARGO), np.int32)
    for i, c in enumerate(cortadas):
        x[i, : len(c)] = [indice.get(w, 1) for w in c]
    return {"x": x, "largos": largos, "y": df.nota.to_numpy(np.int64) - 1, "parte": parte.astype(np.int8), "palabras": palabras, "textos": df.texto.to_numpy()}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("entrada"); a.add_argument("salida"); a.add_argument("--texto", default="Text"); a.add_argument("--nota", default="Score"); a.add_argument("--por-nota", type=int)
    o = a.parse_args()
    archivo = Path(o.entrada)
    df = pd.concat(map(pd.read_parquet, sorted(archivo.glob("*.parquet")))) if archivo.is_dir() else pd.read_csv(archivo, usecols=[o.texto, o.nota])
    df = df.rename(columns={o.texto: "texto", o.nota: "nota"})[["texto", "nota"]]
    d = preparar(df, por_nota=o.por_nota)
    np.savez(o.salida, x=d["x"], largos=d["largos"], y=d["y"], parte=d["parte"])
    Path(o.salida).with_suffix(".palabras.json").write_text(json.dumps(d["palabras"]), encoding="utf-8")
    Path(o.salida).with_suffix(".textos.json").write_text(json.dumps(list(d["textos"])), encoding="utf-8")
    print({"reseñas": len(d["y"]), "por nota": int((d["y"] == 0).sum()), "vocabulario": len(d["palabras"]), "largo medio": float(d["largos"].mean())})
