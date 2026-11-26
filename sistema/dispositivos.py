"""
Comunicación con el dispositivo IoT (ESP32 / ESP32-CAM) e historial de accesos.

- Fuente de imagen: webcam de la laptop o fotos pedidas al ESP32-CAM (/capture).
- Orden de control: /abrir?nombre=X  o  /denegar  (HTTP), o "ABRIR"/"DENEGAR" por serial.
"""
import csv
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import requests

import config


# ----------------------------------------------------------------------------
# Cámara (hilo en segundo plano para que la interfaz no se congele)
# ----------------------------------------------------------------------------
class Camara:
    def __init__(self, fuente=config.FUENTE_CAMARA):
        self.fuente = fuente
        self._frame = None
        self._lock = threading.Lock()
        self._activo = False
        self.error = ""

    def iniciar(self):
        self._activo = True
        threading.Thread(target=self._bucle, daemon=True).start()

    def detener(self):
        self._activo = False

    def leer(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _bucle(self):
        if self.fuente == "esp32cam":
            self._bucle_esp32cam()
        else:
            self._bucle_webcam()

    def _bucle_webcam(self):
        cap = cv2.VideoCapture(config.CAMARA_INDICE, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            self.error = f"No se pudo abrir la webcam {config.CAMARA_INDICE}"
            return
        while self._activo:
            ok, frame = cap.read()
            if ok:
                with self._lock:
                    self._frame = cv2.flip(frame, 1)  # efecto espejo
                self.error = ""
            else:
                time.sleep(0.05)
        cap.release()

    def _bucle_esp32cam(self):
        url = config.ESP32_URL.rstrip("/") + "/capture"
        while self._activo:
            try:
                r = requests.get(url, timeout=3)
                frame = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    with self._lock:
                        self._frame = frame
                    self.error = ""
            except requests.RequestException as e:
                self.error = f"ESP32-CAM sin respuesta: {e.__class__.__name__}"
                time.sleep(1)


# ----------------------------------------------------------------------------
# Actuador (BLE en el ESP32)
# ----------------------------------------------------------------------------
def _limpiar_campo(texto: str) -> str:
    return (texto or "").replace("|", " ").replace("\n", " ").replace("\r", " ").strip()


class ControladorPuerta:
    def __init__(self, modo=config.MODO_ESP32):
        self.modo = modo
        self._serial = None
        if modo == "serial":
            import serial
            self._serial = serial.Serial(config.ESP32_PUERTO_SERIAL, config.ESP32_BAUDIOS, timeout=1)
            time.sleep(0.2)

    def cerrar(self):
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None

    def enviar(self, autorizado: bool, nombre: str = "", motivo: str = ""):
        """Envía la orden en segundo plano. Devuelve inmediatamente."""
        threading.Thread(target=self._enviar, args=(autorizado, nombre, motivo), daemon=True).start()

    def _enviar(self, autorizado, nombre, motivo):
        nombre_limpio = _limpiar_campo(nombre)
        motivo_limpio = _limpiar_campo(motivo)
        try:
            if self.modo == "http":
                ruta = "/abrir" if autorizado else "/denegar"
                requests.get(config.ESP32_URL.rstrip("/") + ruta,
                             params={"nombre": nombre_limpio, "motivo": motivo_limpio}, timeout=3)
            elif self.modo == "serial" and self._serial is not None:
                if autorizado:
                    trama = f"ABRIR|{nombre_limpio}\n"
                else:
                    trama = f"DENEGAR|{nombre_limpio}|{motivo_limpio}\n"
                self._serial.write(trama.encode("utf-8"))
            else:
                accion = "ABRIR puerta" if autorizado else "DENEGAR acceso"
                print(f"[ESP32 simulado] {accion} | {nombre_limpio} | {motivo_limpio}")
        except Exception as e:  # no detener la app si el ESP32 no responde
            print(f"[ESP32] Error al enviar orden: {e}")


# ----------------------------------------------------------------------------
# Historial
# ----------------------------------------------------------------------------
CAMPOS_HISTORIAL = ["fecha", "resultado", "persona", "motivo"]


def registrar_acceso(autorizado: bool, persona: str, motivo: str):
    nuevo = not config.ARCHIVO_HISTORIAL.exists()
    with open(config.ARCHIVO_HISTORIAL, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_HISTORIAL)
        if nuevo:
            w.writeheader()
        w.writerow({"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "resultado": "AUTORIZADO" if autorizado else "DENEGADO",
                    "persona": persona or "-", "motivo": motivo})


def leer_historial(limite=200):
    if not config.ARCHIVO_HISTORIAL.exists():
        return []
    with open(config.ARCHIVO_HISTORIAL, encoding="utf-8") as f:
        return list(csv.DictReader(f))[-limite:][::-1]
