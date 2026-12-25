export const TEXTOS = {
  es: {
    notas: { MLP: "sin orden", RNN: "olvida el comienzo", LSTM: "olvida menos", RoBERTa: "relaciona todo" },
    total: "TOTAL", buena: "Buena o mala", exacta: "Estrella exacta", memoria: "Se aprendió las reseñas de memoria",
    pregunta: "¿Cuántas estrellas merece?", cliente: (apuesta, real) => (apuesta ? `Apuesta ${apuesta}, el cliente puso ${real}` : `El cliente puso ${real}`), otra: "Otra reseña", timbre: "Pasar la reseña a las cuatro redes",
    vacia: "Escribir una reseña en inglés", ingles: "Las redes solo leen inglés", pesada: "Es muy pesada para el navegador. Solo lee las reseñas de ejemplo.",
    estrella: (n) => `${n} ${n > 1 ? "estrellas" : "estrella"}`,
  },
  en: {
    notas: { MLP: "no order", RNN: "forgets the start", LSTM: "forgets less", RoBERTa: "links it all" },
    total: "TOTAL", buena: "Good or bad", exacta: "Exact stars", memoria: "Learned the reviews by heart",
    pregunta: "How many stars does it deserve?", cliente: (guess, real) => (guess ? `Guess ${guess}, the customer gave ${real}` : `The customer gave ${real}`), otra: "Another review", timbre: "Pass the review to the four networks",
    vacia: "Write a review", ingles: "The networks only read English", pesada: "Too heavy for the browser. It only reads the example reviews.",
    estrella: (n) => `${n} ${n > 1 ? "stars" : "star"}`,
  },
};

const guardado = () => { try { return localStorage.getItem("idioma"); } catch { return null; } };
export const idiomaInicial = () => (TEXTOS[guardado()] ? guardado() : navigator.language.startsWith("es") ? "es" : "en");
export const guardarIdioma = (idioma) => { try { localStorage.setItem("idioma", idioma); } catch { /* sin permiso, no pasa nada */ } };
