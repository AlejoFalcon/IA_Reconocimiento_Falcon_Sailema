"""
Preprocesamiento y extracción de características (técnicas vistas en la materia).

Pipeline para RECONOCIMIENTO:
    rostro BGR -> escala de grises -> resize -> ecualización de histograma
    -> filtro Gaussiano (suavizado, reduce ruido) -> máscaras Sobel o Prewitt (bordes)
    -> magnitud y orientación del gradiente -> histogramas de orientación por celdas
    (descriptor tipo HOG) + miniatura de intensidades.

Pipeline para ANTI-SPOOFING (textura, real vs. foto/pantalla):
    LBP (patrones binarios locales) + Laplaciano (nitidez) + energía de altas
    frecuencias con la Transformada de Fourier + histogramas de color.
"""
import cv2
import numpy as np

import config

# ----------------------------------------------------------------------------
# Máscaras de convolución 3x3 (detección de bordes)
# ----------------------------------------------------------------------------
MASCARAS = {
    "sobel": (
        np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),   # Gx
        np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),   # Gy
    ),
    "prewitt": (
        np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32),
        np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32),
    ),
}


def leer_imagen(ruta):
    """cv2.imread no soporta rutas con tildes/ñ en Windows; se lee como bytes."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None


def guardar_imagen(ruta, imagen):
    ok, buf = cv2.imencode(".png", imagen)
    if ok:
        buf.tofile(str(ruta))


def preprocesar(rostro_bgr: np.ndarray, tam: int = config.TAM_CARACTERISTICAS) -> np.ndarray:
    """Escala de grises, resize, ecualización y suavizado Gaussiano. Devuelve float32 [0,1]."""
    gris = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2GRAY) if rostro_bgr.ndim == 3 else rostro_bgr
    gris = cv2.resize(gris, (tam, tam), interpolation=cv2.INTER_AREA)
    gris = cv2.equalizeHist(gris)                 # normaliza la iluminación
    gris = cv2.GaussianBlur(gris, (3, 3), 0.8)    # filtro pasa-bajos: quita ruido
    return gris.astype(np.float32) / 255.0


def gradientes(img: np.ndarray, filtro: str = "sobel"):
    """Convoluciona con las máscaras Gx, Gy. Devuelve magnitud y orientación (0-180°)."""
    gx_k, gy_k = MASCARAS[filtro]
    gx = cv2.filter2D(img, cv2.CV_32F, gx_k)
    gy = cv2.filter2D(img, cv2.CV_32F, gy_k)
    magnitud = np.sqrt(gx ** 2 + gy ** 2)
    orientacion = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    return magnitud, orientacion


def histograma_gradientes(magnitud, orientacion,
                          celda: int = config.TAM_CELDA, bins: int = config.BINS_ORIENTACION):
    """
    Descriptor tipo HOG: en cada celda de `celda`x`celda` px se suma la magnitud del
    gradiente en `bins` intervalos de orientación. Luego se normaliza por bloques de 2x2
    celdas para que sea robusto a cambios de iluminación.
    """
    h, w = magnitud.shape
    ny, nx = h // celda, w // celda
    mag = magnitud[:ny * celda, :nx * celda]
    idx = (orientacion[:ny * celda, :nx * celda] / (180.0 / bins)).astype(int) % bins

    hist = np.zeros((ny, nx, bins), dtype=np.float32)
    for b in range(bins):
        hist[:, :, b] = (mag * (idx == b)).reshape(ny, celda, nx, celda).sum(axis=(1, 3))

    bloques = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            v = hist[y:y + 2, x:x + 2].ravel()
            bloques.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(bloques)


def caracteristicas_reconocimiento(rostro_bgr: np.ndarray, filtro: str = config.FILTRO_BORDES) -> np.ndarray:
    """Vector de características usado por los clasificadores de identidad."""
    img = preprocesar(rostro_bgr)
    mag, ori = gradientes(img, filtro)
    hog = histograma_gradientes(mag, ori)
    miniatura = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    miniatura = (miniatura - miniatura.mean()) / (miniatura.std() + 1e-6)
    return np.concatenate([hog, 0.5 * miniatura]).astype(np.float32)


# ----------------------------------------------------------------------------
# Características de textura para anti-spoofing
# ----------------------------------------------------------------------------
def lbp(gris: np.ndarray) -> np.ndarray:
    """Local Binary Pattern 3x3: compara cada píxel con sus 8 vecinos -> código de 8 bits."""
    g = gris.astype(np.int16)
    c = g[1:-1, 1:-1]
    vecinos = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
               g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    codigo = np.zeros_like(c, dtype=np.uint8)
    for i, v in enumerate(vecinos):
        codigo |= ((v >= c).astype(np.uint8) << i)
    return codigo


def energia_alta_frecuencia(gris: np.ndarray, radio: float = 0.25) -> float:
    """Proporción de energía fuera de un círculo de baja frecuencia (FFT centrada).
    Las fotos impresas y pantallas suelen perder o alterar las altas frecuencias."""
    F = np.fft.fftshift(np.fft.fft2(gris.astype(np.float32)))
    espectro = np.abs(F) ** 2
    h, w = gris.shape
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    bajas = d <= radio * min(h, w) / 2
    total = espectro.sum() + 1e-6
    return float(espectro[~bajas].sum() / total)


def caracteristicas_textura(rostro_bgr: np.ndarray) -> np.ndarray:
    """Vector de características para distinguir rostro real vs. foto/pantalla."""
    gris = cv2.cvtColor(cv2.resize(rostro_bgr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    # LBP: histograma global + 4 cuadrantes (32 bins cada uno)
    codigos = lbp(gris)
    partes = [codigos] + [codigos[y:y + 31, x:x + 31] for y in (0, 31) for x in (0, 31)]
    hist_lbp = [np.histogram(p, bins=32, range=(0, 256), density=True)[0] for p in partes]

    # Nitidez: varianza del Laplaciano y estadísticos de Sobel
    lap = cv2.Laplacian(gris, cv2.CV_32F)
    mag, _ = gradientes(gris.astype(np.float32) / 255.0, "sobel")
    nitidez = [lap.var() / 1000.0, mag.mean(), mag.std()]

    # Fourier: energía en altas frecuencias
    fft = [energia_alta_frecuencia(gris, 0.25), energia_alta_frecuencia(gris, 0.5)]

    # Color: histogramas en YCrCb y HSV (las pantallas/impresiones alteran el color)
    ycrcb = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2HSV)
    hist_color = []
    for img in (ycrcb, hsv):
        for ch in range(3):
            h = cv2.calcHist([img], [ch], None, [16], [0, 256]).ravel()
            hist_color.append(h / (h.sum() + 1e-6))

    return np.concatenate(hist_lbp + [np.array(nitidez + fft)] + hist_color).astype(np.float32)
