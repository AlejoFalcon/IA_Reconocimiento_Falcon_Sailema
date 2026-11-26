"""
Configuración general del sistema de reconocimiento facial para desbloqueo de puerta.
Todos los parámetros ajustables están aquí para no tener que tocar el resto del código.
"""
import os
from pathlib import Path

# Evita un aviso de joblib en Windows al contar núcleos del procesador
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))

# ----------------------------------------------------------------------------
# Rutas
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DIR_DATOS = RAIZ / "datos"
DIR_ROSTROS = DIR_DATOS / "rostros"          # datos/rostros/<persona>/*.png
DIR_SPOOF = DIR_DATOS / "antispoofing"       # datos/antispoofing/{real,falso}/*.png
DIR_MODELOS = RAIZ / "modelos"
DIR_RESULTADOS = RAIZ / "resultados"
ARCHIVO_HISTORIAL = DIR_DATOS / "historial_accesos.csv"

MODELO_RECONOCIMIENTO = DIR_MODELOS / "reconocedor.joblib"
MODELO_TEXTURA = DIR_MODELOS / "antispoofing_textura.joblib"

# ----------------------------------------------------------------------------
# Fuente de imagen
#   "webcam"   -> cámara de la laptop (índice CAMARA_INDICE)
#   "esp32cam" -> se piden fotos al ESP32-CAM por WiFi (ESP32_URL + "/capture")
# ----------------------------------------------------------------------------
FUENTE_CAMARA = "webcam"
CAMARA_INDICE = 0

# ----------------------------------------------------------------------------
# Comunicación con el ESP32 (actuador: servo + LEDs)
#   "simulado" -> no envía nada, solo imprime (para probar sin placa)
#   "http"     -> peticiones HTTP al ESP32 por WiFi
#   "serial"   -> comando por cable USB
# ----------------------------------------------------------------------------
MODO_ESP32 = "serial"
ESP32_URL = "http://192.168.1.50"     # IP que muestra el ESP32 en el monitor serie
ESP32_PUERTO_SERIAL = "COM7"
ESP32_BAUDIOS = 115200

# ----------------------------------------------------------------------------
# Preprocesamiento
# ----------------------------------------------------------------------------
TAM_ROSTRO = 96            # el rostro recortado se guarda en TAM_ROSTRO x TAM_ROSTRO
TAM_CARACTERISTICAS = 64   # se reescala a este tamaño antes de extraer características
TAM_CELDA = 8              # celdas de 8x8 px para los histogramas de gradiente
BINS_ORIENTACION = 9       # bins de orientación (0-180°)
FILTRO_BORDES = "sobel"    # "sobel" o "prewitt" (el entrenamiento elige el mejor)

# ----------------------------------------------------------------------------
# Registro de personas
# ----------------------------------------------------------------------------
FOTOS_POR_PERSONA = 50
INTERVALO_CAPTURA_S = 0.25  # tiempo mínimo entre fotos al registrar

# ----------------------------------------------------------------------------
# Decisión de acceso
# ----------------------------------------------------------------------------
UMBRAL_PROBABILIDAD = 0.60     # probabilidad mínima del clasificador
FACTOR_UMBRAL_DISTANCIA = 1.0  # multiplica el umbral de distancia calibrado (más alto = más permisivo)
FRAMES_VERIFICACION = 15       # frames que se analizan antes de decidir
PROPORCION_MINIMA = 0.70       # % de frames que deben coincidir con la misma persona
TIEMPO_MAX_VERIFICACION_S = 7  # si no parpadea en este tiempo -> rechazado
TIEMPO_ESPERA_TRAS_DECISION_S = 4

# ----------------------------------------------------------------------------
# Anti-spoofing (prueba de vida)
# ----------------------------------------------------------------------------
UMBRAL_EAR_CERRADO = 0.20      # Eye Aspect Ratio por debajo -> ojo cerrado
UMBRAL_EAR_ABIERTO = 0.24      # por encima -> ojo abierto
PARPADEOS_REQUERIDOS = 1
MIN_VARIACION_EAR = 0.04       # cambio mínimo entre ojo abierto y cerrado (evita fotos estáticas)
UMBRAL_TEXTURA_REAL = 0.65     # % de frames que el SVM de textura debe considerar "real"
FOTOS_ANTISPOOFING = 80        # fotos por clase al capturar datos de antispoofing

# ----------------------------------------------------------------------------
# Entrenamiento
# ----------------------------------------------------------------------------
PROPORCION_PRUEBA = 0.25
SEMILLA = 42
PRIORIZAR_RED_NEURONAL = True  # prioriza ANN (MLP) si iguala o queda dentro de MARGEN_ANN del mejor
MARGEN_ANN = 0.03
SERVIDOR_BLE_PUERTO = 8080     # sirve esp32/iphone_alerta_ble.html en la red local para Bluefy iOS

for d in (DIR_ROSTROS, DIR_SPOOF / "real", DIR_SPOOF / "falso", DIR_MODELOS, DIR_RESULTADOS):
    d.mkdir(parents=True, exist_ok=True)
