"""Junta lo que la página necesita de las reseñas de ejemplo y graba las respuestas de RoBERTa.

python grabar.py <redes/medidas.json> <carpeta de RoBERTa ajustado> <ejemplos elegidos.json> <web/redes/ejemplos.json>

Los ejemplos son una lista de {"texto", "real"}. De RoBERTa queda la nota después de cada palabra, las palabras que
más cambian la respuesta al taparlas y los pares que más se miran entre ellas.
"""
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@torch.no_grad()
def grabar(red, leer, texto, cuantas=6, pares=3):
    tramos = [m.span() for m in re.finditer(r"\S+", texto)]
    pasos = leer([texto[: fin] for _, fin in tramos], padding=True, return_tensors="pt")
    estrellas = (red(**pasos).logits.argmax(1) + 1).tolist()
    una = leer(texto, return_offsets_mapping=True, return_tensors="pt")
    lugares = una.pop("offset_mapping")[0].tolist()
    fichas = [[k for k, (a, b) in enumerate(lugares) if b > a and a < fin and b > ini] for ini, fin in tramos]
    salida = red(**una, output_attentions=True)
    notas = torch.arange(1.0, 6.0)
    base = (salida.logits.softmax(1) @ notas).item()
    tapadas = una["input_ids"].repeat(len(tramos), 1)
    for i, f in enumerate(fichas):
        tapadas[i, f] = leer.mask_token_id
    cambio = ((red(input_ids=tapadas, attention_mask=una["attention_mask"].repeat(len(tramos), 1)).logits.softmax(1) @ notas) - base).abs()
    claves = sorted(cambio.topk(min(cuantas, len(tramos))).indices.tolist())
    mira = torch.stack(salida.attentions).mean((0, 1, 2))
    mira = mira + mira.T
    lazos = sorted(((mira[fichas[i]][:, fichas[j]].mean().item(), i, j) for n, i in enumerate(claves) for j in claves[n + 1 :]), reverse=True)
    return {"estrellas": estrellas, "claves": claves, "lazos": [[i, j] for _, i, j in lazos[:pares]]}


if __name__ == "__main__":
    medidas, carpeta, elegidos, destino = map(Path, sys.argv[1:5])
    m = json.loads(medidas.read_text(encoding="utf-8"))
    leer = AutoTokenizer.from_pretrained(carpeta, local_files_only=True)
    red = AutoModelForSequenceClassification.from_pretrained(carpeta, local_files_only=True, attn_implementation="eager").eval()
    ejemplos = [e | {"RoBERTa": grabar(red, leer, e["texto"])} for e in json.loads(elegidos.read_text(encoding="utf-8"))]
    todas = {"MLP": m["mlp"], "RNN": m["rnn"], "LSTM": m["lstm"], "RoBERTa": json.loads((carpeta / "medida.json").read_text(encoding="utf-8"))}
    destino.write_text(json.dumps({"medidas": todas, "ejemplos": ejemplos}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(ejemplos), "ejemplos", todas)
