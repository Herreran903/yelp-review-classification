"""Guarda las redes en redes.json y redes.bin, con un byte por peso, para que las lea web/js/red.js."""
import json
from pathlib import Path

import numpy as np


def tensores(nombre, red):
    d = {k: v.detach().float().cpu().numpy() for k, v in red.state_dict().items()}
    salida = {"palabras": d["palabras.weight"], "salida": d["salida.weight"], "salida_b": d["salida.bias"]}
    if nombre == "mlp":
        return salida | {"W1": d["capa1.weight"], "b1": d["capa1.bias"], "W2": d["capa2.weight"], "b2": d["capa2.bias"]}
    return salida | {"W": d["lee.weight_ih_l0"], "U": d["lee.weight_hh_l0"], "b": d["lee.bias_ih_l0"] + d["lee.bias_hh_l0"],
                     "norma": d["norma.weight"], "norma_b": d["norma.bias"]}


def exportar(redes, palabras, carpeta, completos=False):
    ficha, bytes_ = {"palabras": palabras, "redes": {}}, bytearray()

    def poner(a):
        while len(bytes_) % 4:
            bytes_.append(0)
        desde = len(bytes_)
        bytes_.extend(a.tobytes())
        return desde

    for nombre, red in redes.items():
        ficha["redes"][nombre] = {}
        for clave, t in tensores(nombre, red).items():
            if t.ndim == 1 or completos:
                ficha["redes"][nombre][clave] = {"tipo": "f32", "forma": list(t.shape), "desde": poner(t.astype("<f4"))}
                continue
            escala = np.maximum(np.abs(t).max(1), 1e-8) / 127
            enteros = np.clip(np.round(t / escala[:, None]), -127, 127).astype(np.int8)
            ficha["redes"][nombre][clave] = {"tipo": "i8", "forma": list(t.shape), "desde": poner(enteros), "escalas": poner(escala.astype("<f4"))}
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "redes.json").write_text(json.dumps(ficha, separators=(",", ":")), encoding="utf-8")
    (carpeta / "redes.bin").write_bytes(bytes(bytes_))
