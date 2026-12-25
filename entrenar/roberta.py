"""Ajusta RoBERTa con las mismas reseñas y mide sus aciertos en la misma prueba.

python roberta.py <datos.npz> <carpeta con roberta-base> <salida> [--resenas 60000, todas si no se dice] [--vueltas 2]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def lote(leer, textos, largo, aparato):
    return leer(textos, truncation=True, max_length=largo, padding=True, return_tensors="pt").to(aparato)


@torch.no_grad()
def medir(red, leer, textos, y, largo, aparato, tam=128):
    red.eval()
    orden, bien, buena = np.argsort([len(t) for t in textos]), 0, 0
    for i in range(0, len(orden), tam):
        g = orden[i : i + tam]
        with torch.autocast(aparato, torch.bfloat16, enabled=aparato == "cuda"):
            p = red(**lote(leer, [textos[k] for k in g], largo, aparato)).logits
        p = p.float().softmax(1).cpu().numpy()
        bien += (p.argmax(1) == y[g]).sum()
        buena += ((p[:, 3:].sum(1) > 0.5) == (y[g] >= 3)).sum()
    return {"exacta": round(100 * float(bien) / len(y), 1), "buena": round(100 * float(buena) / len(y), 1)}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("datos"); a.add_argument("base"); a.add_argument("salida")
    a.add_argument("--resenas", type=int); a.add_argument("--vueltas", type=int, default=2); a.add_argument("--largo", type=int, default=192); a.add_argument("--tam", type=int, default=32)
    o = a.parse_args()
    aparato = "cuda" if torch.cuda.is_available() else "cpu"
    z, textos = np.load(o.datos), json.loads(Path(o.datos).with_suffix(".textos.json").read_text(encoding="utf-8"))
    y, parte, azar = z["y"], z["parte"], np.random.default_rng(7)
    torch.manual_seed(7)
    entrena, prueba = azar.permutation(np.flatnonzero(parte == 0))[: o.resenas], np.flatnonzero(parte == 2)
    leer = AutoTokenizer.from_pretrained(o.base, local_files_only=True)
    red = AutoModelForSequenceClassification.from_pretrained(o.base, num_labels=5, local_files_only=True).to(aparato)
    opt = torch.optim.AdamW(red.parameters(), 2e-5, weight_decay=0.01)
    pasos = o.vueltas * (len(entrena) // o.tam + 1)
    baja, hechos, t0 = get_linear_schedule_with_warmup(opt, pasos // 10, pasos), 0, time.time()
    for v in range(o.vueltas):
        red.train()
        orden = azar.permutation(entrena)
        for i in range(0, len(orden), o.tam):
            g = orden[i : i + o.tam]
            with torch.autocast(aparato, torch.bfloat16, enabled=aparato == "cuda"):
                costo = red(**lote(leer, [textos[k] for k in g], o.largo, aparato), labels=torch.from_numpy(y[g]).to(aparato)).loss
            opt.zero_grad(); costo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
            opt.step(); baja.step(); hechos += 1
            if hechos % 200 == 0:
                print(f"paso {hechos}/{pasos} costo {costo.item():.3f} {time.time() - t0:.0f} s", flush=True)
    m = medir(red, leer, [textos[k] for k in prueba], y[prueba], o.largo, aparato)
    print("roberta prueba", m, flush=True)
    red.save_pretrained(o.salida); leer.save_pretrained(o.salida)
    (Path(o.salida) / "medida.json").write_text(json.dumps(m), encoding="utf-8")
