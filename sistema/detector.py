"""
Detección y recorte del rostro.

Es la ÚNICA parte del sistema que usa una red neuronal preentrenada (MediaPipe Face Mesh).
Se utiliza solamente para:
  1) localizar el rostro y recortarlo (alineado horizontalmente con los ojos),
  2) obtener los puntos de los ojos para medir el parpadeo (prueba de vida).
La identificación de la persona la hacen los modelos propios (KNN, SVM, etc.).
"""
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

import config

# Índices de Face Mesh para cada ojo, en el orden p1..p6 de la fórmula EAR
OJO_IZQ = [33, 160, 158, 133, 153, 144]
OJO_DER = [362, 385, 387, 263, 373, 380]


@dataclass
class Deteccion:
    rostro: np.ndarray      # rostro recortado y alineado (BGR, TAM_ROSTRO x TAM_ROSTRO)
    caja: tuple             # (x1, y1, x2, y2) en la imagen original, para dibujar
    ear: float              # Eye Aspect Ratio promedio de ambos ojos


def _ear(puntos: np.ndarray) -> float:
    """Eye Aspect Ratio = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). Baja mucho al cerrar el ojo."""
    p1, p2, p3, p4, p5, p6 = puntos
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    return float(vertical / horizontal) if horizontal > 0 else 0.0


class DetectorRostros:
    def __init__(self):
        self._malla = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def detectar(self, imagen_bgr: np.ndarray) -> Deteccion | None:
        """Devuelve el rostro principal de la imagen o None si no hay ninguno."""
        alto, ancho = imagen_bgr.shape[:2]
        resultado = self._malla.process(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB))
        if not resultado.multi_face_landmarks:
            return None

        lm = resultado.multi_face_landmarks[0].landmark
        pts = np.array([(p.x * ancho, p.y * alto) for p in lm], dtype=np.float32)

        ear = (_ear(pts[OJO_IZQ]) + _ear(pts[OJO_DER])) / 2.0

        # --- Alineación: rotar para que la línea entre los ojos quede horizontal
        centro_izq = pts[OJO_IZQ].mean(axis=0)
        centro_der = pts[OJO_DER].mean(axis=0)
        dx, dy = centro_der - centro_izq
        angulo = np.degrees(np.arctan2(dy, dx))

        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        centro = ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)
        lado = max(x_max - x_min, y_max - y_min) * 1.15  # pequeño margen

        M = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        rotada = cv2.warpAffine(imagen_bgr, M, (ancho, alto), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)

        x1, y1 = int(centro[0] - lado / 2), int(centro[1] - lado / 2)
        x2, y2 = int(centro[0] + lado / 2), int(centro[1] + lado / 2)
        recorte = rotada[max(y1, 0):min(y2, alto), max(x1, 0):min(x2, ancho)]
        if recorte.size == 0 or min(recorte.shape[:2]) < 40:
            return None  # rostro demasiado pequeño o fuera de la imagen

        rostro = cv2.resize(recorte, (config.TAM_ROSTRO, config.TAM_ROSTRO), interpolation=cv2.INTER_AREA)
        caja = (int(x_min), int(y_min), int(x_max), int(y_max))
        return Deteccion(rostro=rostro, caja=caja, ear=ear)

    def cerrar(self):
        self._malla.close()
