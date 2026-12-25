"""Entrena las tres redes pequeñas y mide sus aciertos en reseñas que no vieron.

python entrenar.py <datos.npz> <salida> [--vueltas 6]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from exportar import exportar
from redes import crear
from torch.nn.functional import cross_entropy

RITMO = {"mlp": 2e-3, "rnn": 5e-4, "lstm": 2e-3}


def lotes(indices, largos, tam, azar=None):
    """Junta reseñas de largo parecido para no leer relleno."""
    if azar is not None:
        indices = azar.permutation(indices)
        indices = np.concatenate([g[np.argsort(largos[g])] for g in np.array_split(indices, max(1, len(indices) // (tam * 50)))])
    else:
        indices = indices[np.argsort(largos[indices])]
    grupos = [indices[i : i + tam] for i in range(0, len(indices), tam)]
    return [grupos[i] for i in azar.permutation(len(grupos))] if azar is not None else grupos


@torch.no_grad()
def medir(red, d, cuales, tam=1024):
    red.eval()
    bien = buena = 0
    for g in lotes(cuales, d["largos"], tam):
        t = torch.from_numpy(g).to(d["X"].device)
        p = red(d["X"][t][:, : d["largos"][g].max()], d["L"][t]).softmax(1)
        bien += (p.argmax(1) == d["Y"][t]).sum().item()
        buena += ((p[:, 3:].sum(1) > 0.5) == (d["Y"][t] >= 3)).sum().item()
    return {"exacta": round(100 * bien / len(cuales), 1), "buena": round(100 * buena / len(cuales), 1)}


def entrenar(nombre, d, vocabulario, vueltas, tam=512, semilla=7, aparato="cuda"):
    torch.manual_seed(semilla)
    azar, red = np.random.default_rng(semilla), crear(nombre, vocabulario).to(aparato)
    entrena, valida = np.flatnonzero(d["parte"] == 0), np.flatnonzero(d["parte"] == 1)
    pasos = vueltas * (len(entrena) // tam + 1)
    opt = torch.optim.AdamW(red.parameters(), RITMO[nombre], weight_decay=0.01)
    baja = torch.optim.lr_scheduler.OneCycleLR(opt, RITMO[nombre], total_steps=pasos + 1, pct_start=0.15)
    mejor, guardada = -1, None
    for v in range(vueltas):
        red.train(); t0, suma, k = time.time(), 0.0, 0
        for g in lotes(entrena, d["largos"], tam, azar):
            t = torch.from_numpy(g).to(aparato)
            costo = cross_entropy(red(d["X"][t][:, : d["largos"][g].max()], d["L"][t]), d["Y"][t])
            opt.zero_grad(); costo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
            opt.step(); baja.step(); suma += costo.detach(); k += 1
        m = medir(red, d, valida)
        print(f"{nombre} vuelta {v + 1}/{vueltas} costo {float(suma) / k:.3f} validación {m} {time.time() - t0:.0f} s", flush=True)
        if m["exacta"] > mejor:
            mejor, guardada = m["exacta"], {a: b.detach().clone() for a, b in red.state_dict().items()}
    red.load_state_dict(guardada)
    return red


def cargar(archivo, aparato="cuda"):
    z = np.load(archivo)
    d = {k: z[k] for k in ("largos", "y", "parte")}
    return d | {"X": torch.from_numpy(z["x"]).to(aparato), "L": torch.from_numpy(z["largos"]).long().to(aparato), "Y": torch.from_numpy(z["y"]).to(aparato)}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("datos"); a.add_argument("salida"); a.add_argument("--vueltas", type=int, default=6)
    o = a.parse_args()
    aparato = "cuda" if torch.cuda.is_available() else "cpu"
    d, palabras = cargar(o.datos, aparato), json.loads(Path(o.datos).with_suffix(".palabras.json").read_text(encoding="utf-8"))
    redes, medidas = {}, {}
    for nombre in ("mlp", "rnn", "lstm"):
        redes[nombre] = entrenar(nombre, d, len(palabras), o.vueltas, aparato=aparato)
        medidas[nombre] = medir(redes[nombre], d, np.flatnonzero(d["parte"] == 2))
        print(nombre, "prueba", medidas[nombre], flush=True)
    exportar(redes, palabras, o.salida)
    torch.save({n: r.state_dict() for n, r in redes.items()}, Path(o.salida) / "redes.pt")
    (Path(o.salida) / "medidas.json").write_text(json.dumps(medidas, indent=1), encoding="utf-8")
