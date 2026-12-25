import { estrellas, partir, revolver } from "./red.js";
import { MUESTRA } from "./muestra.js";
import { TEXTOS, guardarIdioma, idiomaInicial } from "./textos.js";

const $ = (s, d = document) => d.querySelector(s), $$ = (s, d = document) => [...d.querySelectorAll(s)];
const REDES = ["MLP", "RNN", "LSTM", "RoBERTa"], GIROS = ["-.7deg", ".5deg", "-.4deg", ".7deg"];
const ESTRELLA = '<svg viewBox="0 0 34 34" aria-hidden="true"><path d="M17 2.5l4.5 9.4 10.3 1.4-7.5 7.2 1.8 10.2L17 25.8l-9.1 4.9 1.8-10.2L2.2 13.3l10.3-1.4z"/></svg>';
const quieto = matchMedia("(prefers-reduced-motion: reduce)").matches;
const cuelga = $(".cuelga"), hoja = $("#resena"), dice = $("#dice"), mias = $("#mias"), timbre = $("#timbre");
const espera = (ms) => new Promise((r) => setTimeout(r, quieto ? 0 : ms));

let T = TEXTOS[idiomaInicial()], idioma = idiomaInicial(), cual = 0, propia = false, apuesta = 0, turno = 0, aviso = () => T.pregunta;
let datos = MUESTRA, obrero = null;
const pendientes = new Map();

const pinta = (caja, n) => [...caja.children].forEach((e, i) => e.classList.toggle("si", i < n));
const avisar = (f) => { aviso = f; dice.textContent = f(); };

function comandas() {
  cuelga.innerHTML = REDES.map((red, k) => {
    const m = datos.medidas[red], filas = m ? [[T.buena, m.buena], [T.exacta, m.exacta]].map(([a, b]) => `<dt>${a}</dt><dd>${b}%</dd>`).join("") : `<dt>${T.memoria}</dt>`;
    return `<article class="comanda" style="--giro:${GIROS[k]};--tarda:${k * 0.09}s"><header><h2>${red}</h2><span>${T.notas[red]}</span></header><div class="lee"></div><div class="total"><b>${T.total}</b><div class="estrellas" role="img">${`<span>${ESTRELLA}</span>`.repeat(5)}</div></div><dl>${filas}</dl></article>`;
  }).join("");
}

// La letra más grande con la que la reseña cabe en los cuatro papelitos.
function ajustar() {
  const cajas = $$(".lee").filter((c) => c.querySelector("i"));
  if (!cajas.length) return;
  let a = 11, b = 44;
  while (b - a > 0.5) {
    const m = (a + b) / 2;
    cuelga.style.setProperty("--letra", `${m}px`);
    if (cajas.every((c) => c.scrollHeight <= c.clientHeight + 1 && c.scrollWidth <= c.clientWidth + 1)) a = m; else b = m;
  }
  cuelga.style.setProperty("--letra", `${a}px`);
}

function marcar(caja, { claves, lazos }) {
  const palabra = (i) => caja.querySelector(`[data-i="${i}"]`);
  const lugar = (i) => { const e = palabra(i); return { x: e.offsetLeft - 4, y: e.offsetTop + 1, w: e.offsetWidth + 8, h: e.offsetHeight - 2 }; };
  const vuelta = ({ x, y, w, h }) => `M${x + w * 0.7} ${y - 1}C${x - w * 0.12} ${y - 4} ${x - 5} ${y + h * 0.9} ${x + w * 0.45} ${y + h}S${x + w + 6} ${y + h * 0.25} ${x + w * 0.55} ${y}`;
  const linea = (a, b) => `M${a.x + a.w / 2} ${a.y + a.h / 2}L${b.x + b.w / 2} ${b.y + b.h / 2}`;
  $("svg", caja)?.remove();
  caja.insertAdjacentHTML("beforeend", `<svg aria-hidden="true">${lazos.map(([a, b]) => `<path class="une" pathLength="1" d="${linea(lugar(a), lugar(b))}"/>`).join("")}${claves.map((i) => `<path pathLength="1" d="${vuelta(lugar(i))}"/>`).join("")}</svg>`);
}

function leerEnObrero(texto) {
  return new Promise((sale) => { pendientes.set(turno, sale); obrero.postMessage({ turno, texto }); });
}
async function buscarLectura(texto) {
  const ejemplo = propia ? null : datos.ejemplos[cual];
  if (ejemplo?.lectura) return { ...ejemplo.lectura, RoBERTa: ejemplo.RoBERTa, conoce: 1 };
  if (!obrero) return null;
  const l = await leerEnObrero(texto), pasar = ({ notas, memoria }) => ({ estrellas: notas.map(estrellas), memoria });
  return { MLP: pasar(l.MLP), RNN: pasar(l.RNN), LSTM: pasar(l.LSTM), RoBERTa: ejemplo?.RoBERTa, conoce: l.conoce };
}

let ultima = null; // lo que está escrito en los papelitos, para volver a dibujarlo al cambiar de tamaño
function escribir(palabras, lectura) {
  const orden = revolver(palabras.length);
  $$(".lee").forEach((caja, k) => {
    const red = REDES[k];
    caja.replaceChildren();
    if (!lectura?.[red]) { if (red === "RoBERTa") caja.append(Object.assign(document.createElement("p"), { textContent: T.pesada })); return; }
    (k ? palabras.map((_, i) => i) : orden).forEach((i, lugar) => {
      const e = document.createElement("i");
      e.textContent = palabras[i]; e.dataset.i = i; e.style.opacity = 0;
      if (lectura[red].claves?.includes(i)) e.className = "clave";
      if (lugar) caja.append(" ");
      caja.append(e);
    });
  });
  ajustar();
}
function avanzar(lectura, p) {
  $$(".comanda").forEach((comanda, k) => {
    const una = lectura[REDES[k]];
    if (!una) return;
    const letras = $$("i", comanda);
    for (let i = 0; i <= p; i++) letras[i].style.opacity = una.memoria ? Math.max(0.09, una.memoria[p][i]) : 1;
    const nota = una.estrellas[p], caja = $(".total .estrellas", comanda);
    pinta(caja, nota); caja.ariaLabel = T.estrella(nota || 1);
  });
}

async function pedir({ callado = false } = {}) {
  const texto = hoja.value.trim(), palabras = partir(texto), v = ++turno, puesta = apuesta;
  if (!palabras.length) { hoja.focus(); return; }
  if (!callado) { sonar(); timbre.classList.remove("suena"); void timbre.offsetWidth; timbre.classList.add("suena"); }
  avisar(() => T.pregunta); ultima = null;
  const lectura = await buscarLectura(texto);
  if (v !== turno) return;
  comandas();
  if (!lectura) return;
  escribir(palabras, lectura);
  $$(".comanda").forEach((c) => c.classList.add("sale"));
  await espera(720);
  const ritmo = Math.min(85, 4800 / palabras.length);
  for (let p = 0; p < palabras.length; p++) { if (v !== turno) return; avanzar(lectura, p); await espera(ritmo); }
  if (v !== turno) return;
  ultima = lectura;
  const papel = $$(".lee")[3];
  if (lectura.RoBERTa) { marcar(papel, lectura.RoBERTa); await espera(30); $("svg", papel)?.classList.add("ya"); await espera(500); }
  if (v !== turno) return;
  if (lectura.conoce < 0.5) return avisar(() => T.ingles);
  const real = propia ? 0 : datos.ejemplos[cual].real;
  if (real) { avisar(() => T.cliente(puesta, real)); pinta(mias, real); apuesta = 0; }
}

function sonar() {
  try {
    const a = sonar.audio ??= new AudioContext();
    [2093, 4186].forEach((f, i) => { const o = a.createOscillator(), g = a.createGain(); o.frequency.value = f; g.gain.setValueAtTime(0.07 / (i + 1), a.currentTime); g.gain.exponentialRampToValueAtTime(0.0001, a.currentTime + 1.1); o.connect(g).connect(a.destination); o.start(); o.stop(a.currentTime + 1.1); });
  } catch { /* sin sonido */ }
}

function ponerEjemplo() { propia = false; apuesta = 0; pinta(mias, 0); hoja.value = datos.ejemplos[cual].texto; hoja.scrollTop = 0; }
function traducir() {
  T = TEXTOS[idioma]; document.documentElement.lang = idioma;
  $$("[data-idioma]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.idioma === idioma));
  $(".otra").textContent = T.otra; timbre.ariaLabel = T.timbre; hoja.placeholder = T.vacia; hoja.ariaLabel = T.vacia; dice.textContent = aviso();
  [...mias.children].forEach((b, i) => (b.ariaLabel = T.estrella(i + 1)));
  $$(".comanda").forEach((c, k) => {
    $("header span", c).textContent = T.notas[REDES[k]];
    const dt = $$("dt", c); if (dt.length > 1) [dt[0].textContent, dt[1].textContent] = [T.buena, T.exacta]; else dt[0].textContent = T.memoria;
    const p = $(".lee p", c); if (p) p.textContent = T.pesada;
  });
}

for (let i = 1; i <= 5; i++) {
  const b = document.createElement("button");
  b.innerHTML = ESTRELLA;
  b.onclick = () => { apuesta = i; pinta(mias, i); pedir(); };
  mias.append(b);
}
timbre.onclick = () => { if (!apuesta) pinta(mias, 0); pedir(); };
$(".otra").onclick = () => { cual = (cual + 1) % datos.ejemplos.length; ponerEjemplo(); pedir({ callado: true }); };
hoja.oninput = () => { if (!propia) { propia = true; apuesta = 0; pinta(mias, 0); avisar(() => T.pregunta); } };
hoja.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); timbre.click(); } };
$$("[data-idioma]").forEach((b) => (b.onclick = () => { idioma = b.dataset.idioma; guardarIdioma(idioma); traducir(); }));
new ResizeObserver(() => { ajustar(); if (ultima?.RoBERTa) { const papel = $$(".lee")[3]; marcar(papel, ultima.RoBERTa); $("svg", papel).classList.add("ya"); } }).observe(cuelga);

const ejemplos = await fetch("redes/ejemplos.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
if (ejemplos) {
  datos = ejemplos;
  obrero = new Worker(new URL("obrero.js", import.meta.url), { type: "module" });
  obrero.onmessage = ({ data }) => { pendientes.get(data.turno)?.(data.lectura); pendientes.delete(data.turno); };
}
comandas(); ponerEjemplo(); traducir(); pedir({ callado: true });
