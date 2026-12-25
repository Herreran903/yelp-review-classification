// Lee las reseñas fuera del hilo principal, para que la página no se trabe.
import { crearLector } from "./red.js";

const lector = (async () => {
  const [ficha, bytes] = await Promise.all([
    fetch("../redes/redes.json").then((r) => (r.ok ? r.json() : Promise.reject(new Error("faltan las redes")))),
    fetch("../redes/redes.bin").then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error("faltan las redes")))),
  ]);
  return crearLector(ficha, bytes);
})();
lector.then(() => postMessage({ listo: true }), (error) => postMessage({ falla: error.message }));

onmessage = async ({ data: { turno, texto } }) => postMessage({ turno, lectura: (await lector)(texto) });
