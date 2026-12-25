// Lecturas de mentira para ver la página mientras no hay redes entrenadas. Se quita cuando exista redes/ejemplos.json.
const llena = (pasos, n) => Array.from({ length: n }, (_, p) => pasos.filter((x) => x[0] <= p).at(-1)?.[1] ?? 0);
const apaga = (r, n) => Array.from({ length: n }, (_, p) => Array.from({ length: p + 1 }, (_, i) => r ** (p - i)));
const RESENAS = [
  { texto: "The pasta was cold and the waiter forgot us twice, but the owner came out, said sorry and brought the best tiramisu in town. We will be back.", real: 4,
    MLP: [[0, 3], [9, 2]], RNN: [[3, 2], [8, 1], [13, 3], [21, 5]], LSTM: [[3, 2], [8, 1], [14, 3], [21, 4]], RoBERTa: [[3, 2], [9, 1], [11, 3], [21, 4]], claves: [3, 7, 10, 16, 20, 27], lazos: [[3, 20], [7, 16], [10, 27]] },
  { texto: "I wanted to love this place. Beautiful room, great music, lovely people. Then the chicken arrived raw in the middle.", real: 1,
    MLP: [[0, 4], [8, 5]], RNN: [[3, 4], [8, 5], [16, 3], [17, 1]], LSTM: [[3, 4], [8, 5], [17, 3], [19, 2]], RoBERTa: [[3, 3], [8, 4], [16, 1]], claves: [1, 3, 14, 16], lazos: [[1, 3], [3, 16], [14, 16]] },
  { texto: "Not good, not terrible either. The burger was fine, the fries were fine, and the bill was a little high for fine.", real: 3,
    MLP: [[0, 2], [9, 1]], RNN: [[1, 2], [4, 1], [8, 3], [12, 4]], LSTM: [[1, 2], [8, 3], [12, 4], [20, 3]], RoBERTa: [[1, 2], [3, 3], [20, 2]], claves: [0, 1, 2, 3, 8, 12, 19], lazos: [[0, 1], [2, 3], [12, 19]] },
];
export const MUESTRA = {
  medidas: { RNN: { buena: 89.8, exacta: 45 }, LSTM: { buena: 90, exacta: 61.5 }, RoBERTa: { buena: 91.7, exacta: 52.7 } },
  ejemplos: RESENAS.map(({ texto, real, MLP, RNN, LSTM, RoBERTa, claves, lazos }) => {
    const n = texto.split(" ").length;
    return { texto, real, lectura: { MLP: { estrellas: llena(MLP, n) }, RNN: { estrellas: llena(RNN, n), memoria: apaga(0.83, n) }, LSTM: { estrellas: llena(LSTM, n), memoria: apaga(0.955, n) } }, RoBERTa: { estrellas: llena(RoBERTa, n), claves, lazos } };
  }),
};
