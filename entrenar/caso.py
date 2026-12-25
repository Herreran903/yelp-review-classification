"""Hace web/pruebas/caso.json, redes chiquitas al azar con las respuestas de PyTorch, para comprobar que el navegador calcula lo mismo."""
import base64
import json
import sys
import tempfile
from pathlib import Path

import torch
from exportar import exportar
from palabras import cortar
from redes import MLP, Memoria

torch.manual_seed(3)
TEXTO = "The pasta wasn't cold, but the waiter forgot us 2 times! We'll be back."
palabras = ["", "[?]"] + sorted(set(cortar(TEXTO)) - {"waiter"})
redes = {"mlp": MLP(len(palabras), 6), "rnn": Memoria("rnn", len(palabras), 6, 8), "lstm": Memoria("lstm", len(palabras), 6, 8)}
for r in redes.values():
    r.eval()
    for p in r.parameters():
        torch.nn.init.normal_(p, 0, 0.6)
ids = [palabras.index(w) if w in palabras else 1 for w in cortar(TEXTO)]
with torch.no_grad():
    finales = {n: r(torch.tensor([ids]), torch.tensor([len(ids)])).softmax(1)[0].tolist() for n, r in redes.items()}
    mitad = {n: redes[n](torch.tensor([ids[:5]]), torch.tensor([5])).softmax(1)[0].tolist() for n in ("rnn", "lstm")}
with tempfile.TemporaryDirectory() as t:
    exportar(redes, palabras, t, completos=True)
    ficha, crudo = json.loads(Path(t, "redes.json").read_text(encoding="utf-8")), Path(t, "redes.bin").read_bytes()
    exportar(redes, palabras, t)
    ficha8, crudo8 = json.loads(Path(t, "redes.json").read_text(encoding="utf-8")), Path(t, "redes.bin").read_bytes()
Path(sys.argv[1]).write_text(json.dumps({"texto": TEXTO, "tokens": cortar(TEXTO), "finales": finales, "mitad": mitad, "ficha": ficha, "bin": base64.b64encode(crudo).decode(), "ficha8": ficha8, "bin8": base64.b64encode(crudo8).decode()}), encoding="utf-8")
