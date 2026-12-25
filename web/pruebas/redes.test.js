import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { crearLector, estrellas, limpiar, partir, revolver } from "../js/red.js";

const caso = JSON.parse(readFileSync(new URL("caso.json", import.meta.url)));
const bytes = (b) => { const a = Buffer.from(b, "base64"); return a.buffer.slice(a.byteOffset, a.byteOffset + a.length); };
const cerca = (a, b, m) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < m, `${v} y ${b[i]}`));
const lectura = crearLector(caso.ficha, bytes(caso.bin))(caso.texto);

test("corta las palabras igual que Python", () => assert.deepEqual(partir(caso.texto).flatMap(limpiar), caso.tokens));

test("las tres redes responden lo mismo que en PyTorch", () => {
  cerca(lectura.MLP.notas.at(-1), caso.finales.mlp, 1e-5);
  cerca(lectura.RNN.notas.at(-1), caso.finales.rnn, 1e-5);
  cerca(lectura.LSTM.notas.at(-1), caso.finales.lstm, 1e-5);
});

test("a mitad de la reseña también", () => { cerca(lectura.RNN.notas[4], caso.mitad.rnn, 1e-5); cerca(lectura.LSTM.notas[4], caso.mitad.lstm, 1e-5); });

test("con un byte por peso la respuesta casi no cambia", () => {
  const corta = crearLector(caso.ficha8, bytes(caso.bin8))(caso.texto);
  for (const [red, clave] of [["MLP", "mlp"], ["RNN", "rnn"], ["LSTM", "lstm"]]) cerca(corta[red].notas.at(-1), caso.finales[clave], 0.03);
});

test("la memoria empieza llena en cada palabra y queda entre 0 y 1", () => {
  for (const red of ["RNN", "LSTM"]) lectura[red].memoria.forEach((fila, p) => { assert.equal(fila.length, p + 1); assert.equal(fila[p], 1); fila.forEach((v) => assert.ok(v >= 0 && v <= 1)); });
});

test("al MLP le da igual el orden", () => {
  const otra = crearLector(caso.ficha, bytes(caso.bin))(partir(caso.texto).reverse().join(" "));
  cerca(otra.MLP.notas.at(-1), lectura.MLP.notas.at(-1), 1e-5);
});

test("cuenta las palabras que no conoce", () => assert.ok(lectura.conoce < 1 && lectura.conoce > 0.8));

test("revuelve sin perder palabras y saca la nota más probable", () => {
  assert.deepEqual([...revolver(27)].sort((a, b) => a - b), [...Array(27).keys()]);
  assert.equal(estrellas([0.1, 0.1, 0.2, 0.5, 0.1]), 4);
});

test("una reseña vacía o de puros signos no rompe nada", () => { const l = crearLector(caso.ficha, bytes(caso.bin)); assert.equal(l("").palabras.length, 0); assert.equal(l("!!! ...").conoce, 0); });
