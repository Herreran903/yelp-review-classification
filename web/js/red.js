// Las tres redes pequeñas, escritas a mano. Leen la reseña palabra por palabra.

export const partir = (texto) => texto.trim().split(/\s+/).filter(Boolean);

// Una palabra escrita puede dar cero o varias del vocabulario. "¡Wow!" da "wow" y "10/10" da "10" y "10".
export const limpiar = (palabra) => palabra.toLowerCase().replace(/['’]/g, "").match(/[a-z]+|[0-9]+/g) ?? [];

export function abrirPesos(ficha, bytes) {
  const redes = {};
  for (const [red, tensores] of Object.entries(ficha.redes)) {
    redes[red] = {};
    for (const [nombre, t] of Object.entries(tensores)) {
      const [filas, columnas = 1] = t.forma, total = filas * columnas;
      if (t.tipo === "f32") { redes[red][nombre] = { filas, columnas, datos: new Float32Array(bytes, t.desde, total) }; continue; }
      const enteros = new Int8Array(bytes, t.desde, total), escalas = new Float32Array(bytes, t.escalas, filas), datos = new Float32Array(total);
      for (let f = 0; f < filas; f++) for (let c = 0; c < columnas; c++) datos[f * columnas + c] = enteros[f * columnas + c] * escalas[f];
      redes[red][nombre] = { filas, columnas, datos };
    }
  }
  return redes;
}

const fila = (m, i) => m.datos.subarray(i * m.columnas, (i + 1) * m.columnas);
function por(m, x, sale = new Float32Array(m.filas)) {
  for (let f = 0, k = 0; f < m.filas; f++) { let s = 0; for (let c = 0; c < m.columnas; c++) s += m.datos[k++] * x[c]; sale[f] += s; }
  return sale;
}
const densa = (W, b, x) => por(W, x, Float32Array.from(b.datos));
const normal = (x, g, b) => {
  let media = 0, var_ = 0;
  for (const v of x) media += v; media /= x.length;
  for (const v of x) var_ += (v - media) ** 2; var_ = Math.sqrt(var_ / x.length + 1e-5);
  return x.map((v, i) => ((v - media) / var_) * g.datos[i] + b.datos[i]);
};
export const suave = (x) => { const m = Math.max(...x), e = Array.from(x, (v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
export const estrellas = (p) => p.indexOf(Math.max(...p)) + 1;
const sigma = (v) => 1 / (1 + Math.exp(-v));

const PASOS = {
  // h = tanh(W·x + U·h + b)
  rnn: { inicio: (r) => ({ h: new Float32Array(r.U.filas) }),
    entrada: (r, i) => densa(r.W, r.b, fila(r.palabras, i)),
    paso: (r, x, e) => ({ h: por(r.U, e.h, Float32Array.from(x)).map(Math.tanh) }) },
  // Cuatro bloques seguidos, en el orden de PyTorch: entrada, olvido, candidato y salida.
  lstm: { inicio: (r) => ({ h: new Float32Array(r.U.filas / 4), c: new Float32Array(r.U.filas / 4) }),
    entrada: (r, i) => densa(r.W, r.b, fila(r.palabras, i)),
    paso: (r, x, e) => {
      const z = por(r.U, e.h, Float32Array.from(x)), n = e.h.length, h = new Float32Array(n), c = new Float32Array(n);
      for (let i = 0; i < n; i++) { c[i] = sigma(z[n + i]) * e.c[i] + sigma(z[i]) * Math.tanh(z[2 * n + i]); h[i] = sigma(z[3 * n + i]) * Math.tanh(c[i]); }
      return { h, c };
    } },
};

const lejos = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s); };
const notar = (r, h) => suave(densa(r.salida, r.salida_b, normal(h, r.norma, r.norma_b)));

/**
 * Lee la reseña con una red que recuerda.
 * notas[p] son las cinco probabilidades después de la palabra p.
 * memoria[p][i] dice cuánto queda de la palabra i al llegar a la p. Se mide leyendo otra vez sin la palabra i
 * y mirando cuánto cambia el estado de la red.
 */
export function leer(tipo, red, grupos) {
  const { inicio, entrada, paso } = PASOS[tipo], xs = grupos.map((g) => g.map((i) => entrada(red, i)));
  const estados = [], notas = [];
  let e = inicio(red);
  for (const grupo of xs) { for (const x of grupo) e = paso(red, x, e); estados.push(e); notas.push(notar(red, e.h)); }
  const memoria = estados.map((_, p) => new Array(p + 1).fill(0));
  xs.forEach((grupo, i) => {
    if (!grupo.length) return;
    let sin = i ? estados[i - 1] : inicio(red);
    const primero = lejos(estados[i].h, sin.h) || 1;
    memoria[i][i] = 1;
    for (let p = i + 1; p < xs.length; p++) { for (const x of xs[p]) sin = paso(red, x, sin); memoria[p][i] = Math.min(1, lejos(estados[p].h, sin.h) / primero); }
  });
  return { notas, memoria };
}

/** El MLP promedia las palabras, por eso le da igual el orden. */
export function promediar(red, grupos) {
  const n = red.palabras.columnas, suma = new Float32Array(n), notas = [];
  let van = 0;
  for (const grupo of grupos) {
    for (const i of grupo) { fila(red.palabras, i).forEach((v, k) => (suma[k] += v)); van++; }
    let x = suma.map((v) => v / Math.max(1, van));
    x = densa(red.W1, red.b1, x).map((v) => Math.max(0, v));
    x = densa(red.W2, red.b2, x).map((v) => Math.max(0, v));
    notas.push(suave(densa(red.salida, red.salida_b, x)));
  }
  return { notas };
}

/** Un orden revuelto que siempre es el mismo para el mismo largo. */
export function revolver(n) {
  const a = [...Array(n).keys()];
  let s = 7;
  for (let i = n - 1; i > 0; i--) { s = (s * 73 + 41) % 997; const j = s % (i + 1); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

// El vocabulario va de la palabra más usada a la menos usada. Si pocas están entre las primeras, el texto no está en inglés.
const USUALES = 5000;

export function crearLector(ficha, bytes) {
  const redes = abrirPesos(ficha, bytes), indice = new Map(ficha.palabras.map((p, i) => [p, i]));
  return (texto) => {
    const palabras = partir(texto), sueltas = palabras.map(limpiar), grupos = sueltas.map((g) => g.map((p) => indice.get(p) ?? 1));
    const todas = sueltas.flat(), usuales = todas.filter((p) => indice.get(p) < USUALES).length;
    const orden = revolver(palabras.length);
    return {
      palabras, orden, conoce: todas.length ? usuales / todas.length : 0,
      MLP: promediar(redes.mlp, orden.map((i) => grupos[i])),
      RNN: leer("rnn", redes.rnn, grupos),
      LSTM: leer("lstm", redes.lstm, grupos),
    };
  };
}
