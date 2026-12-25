"""Las tres redes pequeñas. MLP, RNN y LSTM, con la misma idea que las del informe y medidas que caben en el navegador."""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, vocabulario, ancho=32):
        super().__init__()
        self.palabras = nn.Embedding(vocabulario, ancho, padding_idx=0)
        self.capa1, self.capa2, self.salida = nn.Linear(ancho, 64), nn.Linear(64, 32), nn.Linear(32, 5)
        self.apagar = nn.Dropout(0.3)

    def forward(self, x, largos):
        promedio = self.palabras(x).sum(1) / largos[:, None]
        return self.salida(self.apagar(self.capa2(self.apagar(self.capa1(promedio).relu())).relu()))


class Memoria(nn.Module):
    """Lee palabra por palabra y responde con el último estado."""

    def __init__(self, tipo, vocabulario, ancho, estado):
        super().__init__()
        self.tipo = tipo
        self.palabras = nn.Embedding(vocabulario, ancho, padding_idx=0)
        self.lee = (nn.RNN if tipo == "rnn" else nn.LSTM)(ancho, estado, batch_first=True)
        self.norma, self.salida, self.apagar = nn.LayerNorm(estado), nn.Linear(estado, 5), nn.Dropout(0.3)
        # Arranque de Keras, que es el que usaron las redes del informe.
        for nombre, p in self.lee.named_parameters():
            for bloque in p.data.chunk(p.shape[0] // estado):
                if p.ndim == 1:
                    bloque.zero_()
                else:
                    (nn.init.orthogonal_ if "hh" in nombre else nn.init.xavier_uniform_)(bloque)
        if tipo == "lstm":
            self.lee.bias_ih_l0.data[estado : 2 * estado] = 1.0  # al comienzo no olvida

    def forward(self, x, largos):
        estados, _ = self.lee(self.apagar(self.palabras(x)))
        final = estados[torch.arange(len(x), device=x.device), largos - 1]
        return self.salida(self.apagar(self.norma(final)))


def crear(nombre, vocabulario):
    if nombre == "mlp":
        return MLP(vocabulario)
    return Memoria("rnn", vocabulario, 64, 128) if nombre == "rnn" else Memoria("lstm", vocabulario, 96, 160)
