"""Entrena las tres redes pequeñas y mide sus aciertos en reseñas que no vieron.

python entrenar.py <datos.npz> <salida> [--vueltas 6] [--cuales rnn]
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from exportar import exportar
from redes import crear
from torch.nn.functional import cross_entropy

RITMO = {"mlp": 1e-3, "rnn": 2e-3, "lstm": 1.5e-3}
VUELTAS = {"mlp": 5, "rnn": 6, "lstm": 5}
RECORTE = {"mlp": 1.0, "rnn": 0.25, "lstm": 1.0}  # la RNN se descontrola con pasos grandes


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


def entrenar(nombre, d, vocabulario, vueltas, tam=128, semilla=7, aparato="cuda"):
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
            torch.nn.utils.clip_grad_norm_(red.parameters(), RECORTE[nombre])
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


def una(nombre, archivo, vocabulario, vueltas, aparato, hilos):
    torch.set_num_threads(hilos)
    d = cargar(archivo, aparato)
    red = entrenar(nombre, d, vocabulario, vueltas, aparato=aparato)
    medida = medir(red, d, np.flatnonzero(d["parte"] == 2))
    print(nombre, "prueba", medida, flush=True)
    return {k: v.cpu() for k, v in red.state_dict().items()}, medida


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("datos"); a.add_argument("salida"); a.add_argument("--vueltas", type=int); a.add_argument("--hilos", type=int, default=5)
    a.add_argument("--cuales", nargs="+", default=list(RITMO), choices=list(RITMO), help="las demás se toman de la salida anterior")
    o = a.parse_args()
    aparato = "cuda" if torch.cuda.is_available() else "cpu"
    palabras = json.loads(Path(o.datos).with_suffix(".palabras.json").read_text(encoding="utf-8"))
    redes, medidas, antes = {}, {}, Path(o.salida) / "redes.pt"
    if antes.exists():
        medidas = json.loads((Path(o.salida) / "medidas.json").read_text(encoding="utf-8"))
        for n, pesos in torch.load(antes, weights_only=True).items():
            redes[n] = crear(n, len(palabras))
            redes[n].load_state_dict(pesos)
    with ProcessPoolExecutor(3) as p:
        tareas = {n: p.submit(una, n, o.datos, len(palabras), o.vueltas or VUELTAS[n], aparato, o.hilos) for n in o.cuales}
        for nombre, tarea in tareas.items():
            pesos, medidas[nombre] = tarea.result()
            redes[nombre] = crear(nombre, len(palabras))
            redes[nombre].load_state_dict(pesos)
    exportar(redes, palabras, o.salida)
    torch.save({n: r.state_dict() for n, r in redes.items()}, Path(o.salida) / "redes.pt")
    (Path(o.salida) / "medidas.json").write_text(json.dumps(medidas, indent=1), encoding="utf-8")
