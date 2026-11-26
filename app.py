"""
Interfaz de escritorio del sistema de control de acceso por reconocimiento facial.

Ejecutar:  .venv\\Scripts\\python app.py
"""
import functools
import http.server
import os
import queue
import re
import shutil
import socket
import threading
import time
import tkinter as tk
import warnings
from tkinter import messagebox

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import customtkinter as ctk
import cv2
from PIL import Image

import config
from sistema.detector import DetectorRostros
from sistema.dispositivos import Camara, ControladorPuerta, leer_historial, registrar_acceso
from sistema.entrenamiento import entrenar_antispoofing, entrenar_reconocedor, personas_registradas
from sistema.preprocesamiento import guardar_imagen
from sistema.reconocedor import Reconocedor, SesionVerificacion

VERDE, ROJO, AMARILLO, GRIS = "#1f9d55", "#d64545", "#d69e2e", "#4a5568"
ANCHO_VIDEO, ALTO_VIDEO = 640, 480


def _ip_local():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _iniciar_servidor_ble():
    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(Handler, directory=str(config.RAIZ / "esp32"))
    try:
        srv = http.server.ThreadingHTTPServer(("0.0.0.0", config.SERVIDOR_BLE_PUERTO), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return f"http://{_ip_local()}:{config.SERVIDOR_BLE_PUERTO}/iphone_alerta_ble.html"
    except Exception:
        return ""


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("system")
        self.title("Control de acceso - Reconocimiento facial")
        self.geometry("1180x640")
        self.minsize(1100, 600)

        self.detector = DetectorRostros()
        self.reconocedor = Reconocedor()
        self.puerta = ControladorPuerta()
        self.camara = Camara()
        self.camara.iniciar()
        self.url_ble_iphone = _iniciar_servidor_ble()

        # Estado
        self.sesion = None
        self.ultimo_rostro_t = 0.0
        self.bloqueado_hasta = 0.0
        self.resultado_visible = None          # (texto, color) mientras dura la espera
        self.captura = None                    # dict con info de captura activa (registro/antispoofing)
        self.cola_log = queue.Queue()
        self.entrenando = False

        self._construir_ui()
        self._actualizar_lista_personas()
        self._actualizar_estado_modelos()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)
        self.after(30, self._bucle)

    # ------------------------------------------------------------------ UI
    def _construir_ui(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        izq = ctk.CTkFrame(self)
        izq.grid(row=0, column=0, padx=12, pady=12, sticky="n")
        self.lbl_video = ctk.CTkLabel(izq, text="Iniciando cámara...", width=ANCHO_VIDEO, height=ALTO_VIDEO)
        self.lbl_video.pack(padx=8, pady=8)
        self.lbl_estado = ctk.CTkLabel(izq, text="", height=48, corner_radius=8,
                                       font=ctk.CTkFont(size=22, weight="bold"), fg_color=GRIS, text_color="white")
        self.lbl_estado.pack(fill="x", padx=8)
        self.barra = ctk.CTkProgressBar(izq)
        self.barra.set(0)
        self.barra.pack(fill="x", padx=8, pady=8)

        self.tabs = ctk.CTkTabview(self)
        self.tabs.grid(row=0, column=1, padx=(0, 12), pady=12, sticky="nsew")
        for nombre in ("Acceso", "Registro", "Entrenamiento", "Anti-spoofing", "Historial", "Configuración"):
            self.tabs.add(nombre)
        self._tab_acceso(self.tabs.tab("Acceso"))
        self._tab_registro(self.tabs.tab("Registro"))
        self._tab_entrenamiento(self.tabs.tab("Entrenamiento"))
        self._tab_spoof(self.tabs.tab("Anti-spoofing"))
        self._tab_historial(self.tabs.tab("Historial"))
        self._tab_config(self.tabs.tab("Configuración"))

    def _tab_acceso(self, t):
        ctk.CTkLabel(t, text="Modo de acceso", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=(4, 8))
        ctk.CTkLabel(t, justify="left", wraplength=380, text=(
            "Párese frente a la cámara y parpadee.\n\n"
            "El sistema verifica:\n"
            "  1. Que sea una persona registrada\n"
            "  2. Que parpadee (una foto no puede)\n"
            "  3. Que la textura sea de piel real (no foto ni pantalla)\n\n"
            "Si todo es correcto se envía la orden de ABRIR al ESP32.")).pack(anchor="w")
        self.lbl_modelos = ctk.CTkLabel(t, text="", justify="left", wraplength=380)
        self.lbl_modelos.pack(anchor="w", pady=16)
        self.var_acceso = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(t, text="Reconocimiento activo", variable=self.var_acceso).pack(anchor="w")

    def _tab_registro(self, t):
        ctk.CTkLabel(t, text="Registrar nueva persona", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=(4, 8))
        fila = ctk.CTkFrame(t, fg_color="transparent")
        fila.pack(fill="x")
        self.entry_nombre = ctk.CTkEntry(fila, placeholder_text="Nombre (ej. Juan Perez)", width=240)
        self.entry_nombre.pack(side="left", padx=(0, 8))
        self.btn_registrar = ctk.CTkButton(fila, text="Capturar rostro", command=self._iniciar_registro)
        self.btn_registrar.pack(side="left")
        ctk.CTkLabel(t, justify="left", wraplength=380, text_color="gray", text=(
            f"Se tomarán {config.FOTOS_POR_PERSONA} fotos. Mueva la cabeza lentamente "
            "(izquierda, derecha, arriba, abajo) y cambie un poco la expresión. "
            "Después vaya a la pestaña Entrenamiento.")).pack(anchor="w", pady=8)
        ctk.CTkLabel(t, text="Personas registradas", font=ctk.CTkFont(weight="bold")).pack(anchor="w", pady=(12, 4))
        self.frame_personas = ctk.CTkScrollableFrame(t, height=260)
        self.frame_personas.pack(fill="both", expand=True)

    def _tab_entrenamiento(self, t):
        ctk.CTkLabel(t, text="Entrenamiento y evaluación", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=(4, 8))
        fila = ctk.CTkFrame(t, fg_color="transparent")
        fila.pack(fill="x")
        self.btn_entrenar = ctk.CTkButton(fila, text="Entrenar reconocedor", command=self._entrenar_reconocedor)
        self.btn_entrenar.pack(side="left", padx=(0, 8))
        ctk.CTkButton(fila, text="Abrir gráficas", fg_color=GRIS,
                      command=lambda: os.startfile(config.DIR_RESULTADOS)).pack(side="left")
        ctk.CTkLabel(t, justify="left", wraplength=400, text_color="gray", text=(
            "Compara KNN, Árbol de decisión, Random Forest, SVM y ANN (MLP) usando "
            "características de bordes Sobel y Prewitt, y guarda el mejor.")).pack(anchor="w", pady=8)
        self.txt_log = ctk.CTkTextbox(t, font=ctk.CTkFont(family="Consolas", size=12))
        self.txt_log.pack(fill="both", expand=True)

    def _tab_spoof(self, t):
        ctk.CTkLabel(t, text="Anti-spoofing por textura", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=(4, 8))
        ctk.CTkLabel(t, justify="left", wraplength=400, text=(
            "Entrena un SVM que distingue un rostro REAL de una FOTO o PANTALLA.\n\n"
            "1. 'Capturar REAL': personas reales frente a la cámara (varias personas).\n"
            "2. 'Capturar FALSO': muestre fotos impresas y fotos/videos en el celular.\n"
            "3. 'Entrenar anti-spoofing'.")).pack(anchor="w")
        fila = ctk.CTkFrame(t, fg_color="transparent")
        fila.pack(fill="x", pady=12)
        self.btn_real = ctk.CTkButton(fila, text="Capturar REAL", fg_color=VERDE,
                                      command=lambda: self._iniciar_spoof("real"))
        self.btn_real.pack(side="left", padx=(0, 8))
        self.btn_falso = ctk.CTkButton(fila, text="Capturar FALSO", fg_color=ROJO,
                                       command=lambda: self._iniciar_spoof("falso"))
        self.btn_falso.pack(side="left")
        self.lbl_spoof = ctk.CTkLabel(t, text="")
        self.lbl_spoof.pack(anchor="w")
        fila2 = ctk.CTkFrame(t, fg_color="transparent")
        fila2.pack(fill="x", pady=12)
        self.btn_ent_spoof = ctk.CTkButton(fila2, text="Entrenar anti-spoofing", command=self._entrenar_spoof)
        self.btn_ent_spoof.pack(side="left", padx=(0, 8))
        ctk.CTkButton(fila2, text="Borrar datos", fg_color=GRIS, command=self._borrar_spoof).pack(side="left")
        self._actualizar_conteo_spoof()

    def _tab_historial(self, t):
        fila = ctk.CTkFrame(t, fg_color="transparent")
        fila.pack(fill="x")
        ctk.CTkLabel(fila, text="Historial de accesos", font=ctk.CTkFont(size=18, weight="bold")).pack(side="left")
        ctk.CTkButton(fila, text="Actualizar", width=90, command=self._actualizar_historial).pack(side="right")
        self.txt_hist = ctk.CTkTextbox(t, font=ctk.CTkFont(family="Consolas", size=12))
        self.txt_hist.pack(fill="both", expand=True, pady=8)
        self._actualizar_historial()

    def _tab_config(self, t):
        ctk.CTkLabel(t, text="Configuración", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w", pady=(4, 8))
        ctk.CTkLabel(t, text="Fuente de imagen").pack(anchor="w")
        self.var_fuente = ctk.StringVar(value=config.FUENTE_CAMARA)
        ctk.CTkSegmentedButton(t, values=["webcam", "esp32cam"], variable=self.var_fuente).pack(anchor="w", pady=(0, 10))
        ctk.CTkLabel(t, text="Envío de la orden al ESP32").pack(anchor="w")
        self.var_modo = ctk.StringVar(value=config.MODO_ESP32)
        ctk.CTkSegmentedButton(t, values=["simulado", "http", "serial"], variable=self.var_modo).pack(anchor="w", pady=(0, 10))
        ctk.CTkLabel(t, text="URL del ESP32 / ESP32-CAM").pack(anchor="w")
        self.entry_url = ctk.CTkEntry(t, width=260)
        self.entry_url.insert(0, config.ESP32_URL)
        self.entry_url.pack(anchor="w", pady=(0, 10))
        ctk.CTkLabel(t, text="Puerto serial (modo serial)").pack(anchor="w")
        self.entry_com = ctk.CTkEntry(t, width=120)
        self.entry_com.insert(0, config.ESP32_PUERTO_SERIAL)
        self.entry_com.pack(anchor="w", pady=(0, 10))
        ctk.CTkLabel(t, text="Tolerancia para desconocidos (más alto = más permisivo)").pack(anchor="w")
        self.slider_tol = ctk.CTkSlider(t, from_=0.6, to=1.6, number_of_steps=20, command=self._cambiar_tolerancia)
        self.slider_tol.set(config.FACTOR_UMBRAL_DISTANCIA)
        self.slider_tol.pack(anchor="w", fill="x", pady=(0, 2))
        self.lbl_tol = ctk.CTkLabel(t, text=f"{config.FACTOR_UMBRAL_DISTANCIA:.2f}")
        self.lbl_tol.pack(anchor="w")
        fila = ctk.CTkFrame(t, fg_color="transparent")
        fila.pack(fill="x", pady=12)
        ctk.CTkButton(fila, text="Aplicar", command=self._aplicar_config).pack(side="left", padx=(0, 8))
        ctk.CTkButton(fila, text="Probar ABRIR", fg_color=VERDE,
                      command=lambda: self.puerta.enviar(True, "Prueba")).pack(side="left", padx=(0, 8))
        ctk.CTkButton(fila, text="Probar DENEGAR", fg_color=ROJO,
                      command=lambda: self.puerta.enviar(False, "Desconocido", "Prueba de acceso denegado")).pack(side="left")
        ctk.CTkLabel(t, text="Los cambios duran hasta cerrar la app. Para dejarlos fijos edite config.py.",
                     text_color="gray", wraplength=400, justify="left").pack(anchor="w")
        if self.url_ble_iphone:
            ctk.CTkLabel(t, text=f"Monitor BLE iPhone (abrir en app Bluefy):\n{self.url_ble_iphone}",
                         text_color="#60a5fa", wraplength=400, justify="left").pack(anchor="w", pady=(8, 0))

    # ------------------------------------------------------------------ Bucle principal
    def _bucle(self):
        frame = self.camara.leer()
        if frame is not None:
            det = self.detector.detectar(frame)
            ahora = time.time()
            if self.captura:
                self._procesar_captura(det, ahora)
            elif self.var_acceso.get() and self.tabs.get() == "Acceso" and not self.entrenando:
                self._procesar_acceso(det, ahora)
            else:
                self._mostrar_estado("", GRIS, 0)
            self._dibujar(frame, det)
        elif self.camara.error:
            self.lbl_video.configure(text=self.camara.error, image=None)

        # Mensajes del hilo de entrenamiento
        while not self.cola_log.empty():
            msg = self.cola_log.get()
            if callable(msg):
                msg()
            else:
                self.txt_log.insert("end", msg + "\n")
                self.txt_log.see("end")
        self.after(15, self._bucle)

    def _procesar_acceso(self, det, ahora):
        if ahora < self.bloqueado_hasta:  # mostrando resultado anterior
            texto, color = self.resultado_visible
            self._mostrar_estado(texto, color, 1)
            return
        if not self.reconocedor.listo:
            self._mostrar_estado("Sin modelo: registre personas y entrene", GRIS, 0)
            return
        if det is None:
            if ahora - self.ultimo_rostro_t > 1.0:
                self.sesion = None
                self._mostrar_estado("Esperando rostro...", GRIS, 0)
            return

        self.ultimo_rostro_t = ahora
        if self.sesion is None:
            self.sesion = SesionVerificacion()
        res = self.sesion.actualizar(self.reconocedor, det)
        if not res.terminado:
            self._mostrar_estado(res.mensaje, AMARILLO, res.progreso)
            return

        # --- Decisión final
        if res.autorizado:
            texto, color = f"✔ AUTORIZADO: {res.persona.replace('_', ' ')}", VERDE
        else:
            texto, color = "✖ ACCESO DENEGADO", ROJO
        self.resultado_visible = (texto, color)
        self.bloqueado_hasta = ahora + config.TIEMPO_ESPERA_TRAS_DECISION_S
        self.sesion = None
        self.puerta.enviar(res.autorizado, res.persona, res.motivo)
        registrar_acceso(res.autorizado, res.persona, res.motivo)
        print(f"[Decisión] {texto} - {res.motivo}")
        self._actualizar_historial()

    def _procesar_captura(self, det, ahora):
        c = self.captura
        self._mostrar_estado(f"Capturando {c['etiqueta']}: {c['n']}/{c['total']}", AMARILLO, c["n"] / c["total"])
        if det is None or ahora - c["ultimo"] < config.INTERVALO_CAPTURA_S:
            return
        c["n"] += 1
        c["ultimo"] = ahora
        guardar_imagen(c["carpeta"] / f"{c['prefijo']}{int(ahora * 1000)}.png", det.rostro)
        if c["n"] >= c["total"]:
            self.captura = None
            self._mostrar_estado("Captura terminada", VERDE, 1)
            self.btn_registrar.configure(state="normal")
            self.btn_real.configure(state="normal")
            self.btn_falso.configure(state="normal")
            self._actualizar_lista_personas()
            self._actualizar_conteo_spoof()
            if c["tipo"] == "registro":
                messagebox.showinfo("Registro", f"Se registraron {c['total']} fotos de {c['etiqueta']}.\n"
                                                "Ahora entrene el modelo en la pestaña Entrenamiento.")

    def _dibujar(self, frame, det):
        if det is not None:
            x1, y1, x2, y2 = det.caja
            color = (0, 200, 0) if self.captura is None else (0, 200, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"EAR {det.ear:.2f}", (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        foto = ctk.CTkImage(light_image=img, dark_image=img, size=(ANCHO_VIDEO, ALTO_VIDEO))
        self.lbl_video.configure(image=foto, text="")
        self.lbl_video.image = foto

    def _mostrar_estado(self, texto, color, progreso):
        self.lbl_estado.configure(text=texto, fg_color=color)
        self.barra.set(progreso)

    # ------------------------------------------------------------------ Registro
    def _iniciar_registro(self):
        nombre = re.sub(r"[^A-Za-z0-9áéíóúÁÉÍÓÚñÑ ]", "", self.entry_nombre.get()).strip()
        if not nombre:
            messagebox.showwarning("Registro", "Escriba un nombre válido.")
            return
        carpeta = config.DIR_ROSTROS / nombre.replace(" ", "_")
        if carpeta.exists() and any(carpeta.glob("*.png")):
            if not messagebox.askyesno("Registro", f"'{nombre}' ya existe. ¿Agregar más fotos?"):
                return
        carpeta.mkdir(parents=True, exist_ok=True)
        self.btn_registrar.configure(state="disabled")
        self.captura = {"tipo": "registro", "etiqueta": nombre, "carpeta": carpeta, "prefijo": "",
                        "n": 0, "total": config.FOTOS_POR_PERSONA, "ultimo": 0.0}

    def _actualizar_lista_personas(self):
        for w in self.frame_personas.winfo_children():
            w.destroy()
        personas = personas_registradas()
        if not personas:
            ctk.CTkLabel(self.frame_personas, text="(ninguna)", text_color="gray").pack(anchor="w")
        for p in personas:
            n = len(list((config.DIR_ROSTROS / p).glob("*.png")))
            fila = ctk.CTkFrame(self.frame_personas, fg_color="transparent")
            fila.pack(fill="x", pady=2)
            ctk.CTkLabel(fila, text=f"{p.replace('_', ' ')}  ({n} fotos)").pack(side="left")
            ctk.CTkButton(fila, text="Eliminar", width=70, fg_color=ROJO,
                          command=lambda p=p: self._eliminar_persona(p)).pack(side="right")

    def _eliminar_persona(self, persona):
        if messagebox.askyesno("Eliminar", f"¿Eliminar a {persona.replace('_', ' ')} y todas sus fotos?\n"
                                           "Luego debe volver a entrenar el modelo."):
            shutil.rmtree(config.DIR_ROSTROS / persona, ignore_errors=True)
            self._actualizar_lista_personas()

    # ------------------------------------------------------------------ Entrenamiento
    def _en_hilo(self, funcion, boton, al_terminar):
        if self.entrenando:
            return
        self.entrenando = True
        boton.configure(state="disabled")
        self.tabs.set("Entrenamiento")
        self.txt_log.delete("1.0", "end")

        def tarea():
            try:
                funcion(callback=self.cola_log.put)
                self.cola_log.put(al_terminar)
            except Exception as e:
                self.cola_log.put(f"ERROR: {e}")
            finally:
                self.cola_log.put(lambda: (boton.configure(state="normal"), setattr(self, "entrenando", False)))
        threading.Thread(target=tarea, daemon=True).start()

    def _entrenar_reconocedor(self):
        def fin():
            self.reconocedor.recargar()
            self._actualizar_estado_modelos()
            self.cola_log.put("\nListo. Vaya a la pestaña Acceso para probar.")
        self._en_hilo(entrenar_reconocedor, self.btn_entrenar, fin)

    def _entrenar_spoof(self):
        def fin():
            self.reconocedor.recargar()
            self._actualizar_estado_modelos()
        self._en_hilo(entrenar_antispoofing, self.btn_ent_spoof, fin)

    def _actualizar_estado_modelos(self):
        r = self.reconocedor
        if r.listo:
            m = r.paquete["metricas"]
            t1 = (f"Reconocedor: {r.paquete['nombre_modelo']} + {r.paquete['filtro'].capitalize()} "
                  f"(acc {m['accuracy']:.2f})\nPersonas: {', '.join(c.replace('_', ' ') for c in r.paquete['clases'])}")
        else:
            t1 = "Reconocedor: NO entrenado"
        t2 = (f"Anti-spoofing textura: SVM (acc {r.textura['accuracy']:.2f})" if r.tiene_textura
              else "Anti-spoofing textura: no entrenado (solo se usa parpadeo)")
        self.lbl_modelos.configure(text=t1 + "\n" + t2)

    # ------------------------------------------------------------------ Anti-spoofing
    def _iniciar_spoof(self, clase):
        self.btn_real.configure(state="disabled")
        self.btn_falso.configure(state="disabled")
        self.captura = {"tipo": "spoof", "etiqueta": clase.upper(), "carpeta": config.DIR_SPOOF / clase,
                        "prefijo": f"{clase}_", "n": 0, "total": config.FOTOS_ANTISPOOFING, "ultimo": 0.0}

    def _actualizar_conteo_spoof(self):
        r = len(list((config.DIR_SPOOF / "real").glob("*.png")))
        f = len(list((config.DIR_SPOOF / "falso").glob("*.png")))
        self.lbl_spoof.configure(text=f"Imágenes guardadas: {r} reales, {f} falsas")

    def _borrar_spoof(self):
        if messagebox.askyesno("Anti-spoofing", "¿Borrar todas las imágenes de anti-spoofing?"):
            for clase in ("real", "falso"):
                for a in (config.DIR_SPOOF / clase).glob("*.png"):
                    a.unlink()
            self._actualizar_conteo_spoof()

    # ------------------------------------------------------------------ Historial / config
    def _actualizar_historial(self):
        self.txt_hist.delete("1.0", "end")
        self.txt_hist.insert("end", f"{'Fecha':<20}{'Resultado':<12}{'Persona':<18}Motivo\n" + "-" * 90 + "\n")
        for r in leer_historial():
            self.txt_hist.insert("end", f"{r['fecha']:<20}{r['resultado']:<12}{r['persona'].replace('_', ' '):<18}{r['motivo']}\n")

    def _cambiar_tolerancia(self, valor):
        config.FACTOR_UMBRAL_DISTANCIA = float(valor)
        self.lbl_tol.configure(text=f"{valor:.2f}")

    def _aplicar_config(self):
        config.ESP32_URL = self.entry_url.get().strip()
        config.ESP32_PUERTO_SERIAL = self.entry_com.get().strip()
        self.puerta.cerrar()
        try:
            self.puerta = ControladorPuerta(self.var_modo.get())
        except Exception as e:
            messagebox.showerror("ESP32", f"No se pudo abrir el puerto serial:\n{e}")
            self.var_modo.set("simulado")
            self.puerta = ControladorPuerta("simulado")
        if self.var_fuente.get() != self.camara.fuente:
            self.camara.detener()
            self.camara = Camara(self.var_fuente.get())
            self.camara.iniciar()
        messagebox.showinfo("Configuración", "Configuración aplicada.")

    def _cerrar(self):
        self.camara.detener()
        self.puerta.cerrar()
        self.detector.cerrar()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
