"""
Clasificación en tiempo real y decisión de acceso.

Para AUTORIZAR deben cumplirse las tres condiciones a lo largo de varios frames:
  1. Identidad: la mayoría de frames reconoce a la MISMA persona registrada
     (probabilidad >= umbral y distancia al registro <= umbral calibrado).
  2. Prueba de vida - parpadeo: la persona parpadea (una foto no puede parpadear).
  3. Prueba de vida - textura: el SVM de textura considera el rostro "real"
     (detecta fotos impresas y pantallas). Solo si ese modelo fue entrenado.
"""
import time
from collections import Counter
from dataclasses import dataclass, field

import joblib
import numpy as np

import config
from sistema.preprocesamiento import caracteristicas_reconocimiento, caracteristicas_textura

DESCONOCIDO = "Desconocido"


class Reconocedor:
    def __init__(self):
        self.paquete = None
        self.textura = None
        self.recargar()

    def recargar(self):
        self.paquete = joblib.load(config.MODELO_RECONOCIMIENTO) if config.MODELO_RECONOCIMIENTO.exists() else None
        self.textura = joblib.load(config.MODELO_TEXTURA) if config.MODELO_TEXTURA.exists() else None

    @property
    def listo(self):
        return self.paquete is not None

    @property
    def tiene_textura(self):
        return self.textura is not None

    def identificar(self, rostro):
        """Devuelve (nombre, probabilidad, distancia). nombre = DESCONOCIDO si no pasa los umbrales."""
        p = self.paquete
        x = caracteristicas_reconocimiento(rostro, p["filtro"]).reshape(1, -1)
        probs = p["modelo"].predict_proba(x)[0]
        i = int(np.argmax(probs))
        nombre, prob = p["modelo"].classes_[i], float(probs[i])

        # Distancia a las fotos registradas de esa persona (rechazo de no registrados)
        z = p["espacio"].transform(x)
        refs = p["referencias"][p["etiquetas_ref"] == nombre]
        dist = float(np.min(np.linalg.norm(refs - z, axis=1)))

        umbral = p["umbral_distancia"] * config.FACTOR_UMBRAL_DISTANCIA
        if prob < config.UMBRAL_PROBABILIDAD or dist > umbral:
            return DESCONOCIDO, prob, dist
        return nombre, prob, dist

    def prob_real(self, rostro):
        """Probabilidad de que el rostro sea real (no foto/pantalla). 1.0 si no hay modelo."""
        if self.textura is None:
            return 1.0
        modelo = self.textura["modelo"]
        probs = modelo.predict_proba(caracteristicas_textura(rostro).reshape(1, -1))[0]
        return float(probs[list(modelo.classes_).index("real")])


@dataclass
class ResultadoSesion:
    terminado: bool = False
    autorizado: bool = False
    persona: str = ""
    motivo: str = ""
    mensaje: str = ""                # texto a mostrar mientras se verifica
    progreso: float = 0.0


@dataclass
class SesionVerificacion:
    """Acumula evidencia de varios frames hasta poder tomar una decisión."""
    inicio: float = field(default_factory=time.time)
    nombres: list = field(default_factory=list)
    reales: list = field(default_factory=list)
    parpadeos: int = 0
    ojo_abierto_visto: bool = False
    ojo_cerrado: bool = False
    ear_min: float = 1.0
    ear_max: float = 0.0

    def actualizar(self, reconocedor: Reconocedor, deteccion) -> ResultadoSesion:
        ear = deteccion.ear
        self.ear_min = min(self.ear_min, ear)
        self.ear_max = max(self.ear_max, ear)

        # --- Parpadeo estricto: debe verse ojo ABIERTO -> CERRADO -> ABIERTO
        if ear > config.UMBRAL_EAR_ABIERTO:
            if self.ojo_cerrado:
                self.ojo_cerrado = False
                if (self.ear_max - self.ear_min) >= config.MIN_VARIACION_EAR:
                    self.parpadeos += 1
            self.ojo_abierto_visto = True
        elif ear < config.UMBRAL_EAR_CERRADO and self.ojo_abierto_visto:
            self.ojo_cerrado = True

        # --- Identidad y textura (no se evalúan con el ojo cerrado: la imagen cambia)
        if not self.ojo_cerrado:
            nombre, _, _ = reconocedor.identificar(deteccion.rostro)
            self.nombres.append(nombre)
            self.reales.append(reconocedor.prob_real(deteccion.rostro) >= 0.5)

        transcurrido = time.time() - self.inicio
        n = len(self.nombres)
        parpadeo_ok = self.parpadeos >= config.PARPADEOS_REQUERIDOS
        progreso = min(1.0, 0.5 * min(n / config.FRAMES_VERIFICACION, 1) + 0.5 * parpadeo_ok)

        if n >= config.FRAMES_VERIFICACION and parpadeo_ok:
            return self._decidir()
        if transcurrido > config.TIEMPO_MAX_VERIFICACION_S:
            if not parpadeo_ok:
                prop_real = float(np.mean(self.reales)) if self.reales else 1.0
                if prop_real < config.UMBRAL_TEXTURA_REAL:
                    return ResultadoSesion(True, False, "", f"Foto o pantalla detectada ({prop_real:.0%} real, sin parpadeo)")
                return ResultadoSesion(True, False, "", "No se detecto parpadeo (posible foto o video)")
            return self._decidir()

        msg = "Verificando..." if parpadeo_ok else "Por favor, parpadee"
        return ResultadoSesion(mensaje=msg, progreso=progreso)

    def _decidir(self) -> ResultadoSesion:
        if not self.nombres:
            return ResultadoSesion(True, False, "", "No se pudo analizar el rostro")
        persona, votos = Counter(self.nombres).most_common(1)[0]
        proporcion = votos / len(self.nombres)
        prop_real = float(np.mean(self.reales))

        if prop_real < config.UMBRAL_TEXTURA_REAL:
            return ResultadoSesion(True, False, persona, f"Foto o pantalla detectada ({prop_real:.0%} real)")
        if persona == DESCONOCIDO or proporcion < config.PROPORCION_MINIMA:
            return ResultadoSesion(True, False, DESCONOCIDO, f"Persona no reconocida ({proporcion:.0%} coincidencia)")
        return ResultadoSesion(True, True, persona, f"Identidad confirmada ({proporcion:.0%}), prueba de vida OK")
