"""Corta el texto en palabras igual que web/js/red.js."""
import re

LIMPIA = re.compile(r"[a-z]+|[0-9]+")


def cortar(texto: str) -> list[str]:
    return LIMPIA.findall(re.sub(r"['’]", "", texto.lower()))
