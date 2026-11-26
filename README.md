# Control de acceso por reconocimiento facial (IA + ESP32)

Sistema que abre una puerta (servo) solo a personas **registradas** y **reales**
(no acepta fotos ni pantallas). La laptop ejecuta la IA y el ESP32 captura y/o actúa.

```
 Persona ─► 1. Captura (webcam o ESP32-CAM) ─► 2. Envío de la imagen a la laptop
                                                      │
          ┌───────────────────────────────────────────┘
          ▼
  Recorte del rostro (MediaPipe, único modelo preentrenado)
          ▼
  3. Preprocesamiento: grises → resize 64x64 → ecualización → Gaussiano → Sobel/Prewitt
          ▼
  4. Clasificación: modelo propio (el mejor entre KNN, Árbol, RF, SVM, ANN)
          ▼
  5. Decisión: identidad + parpadeo + textura real ──► AUTORIZADO / DENEGADO
          ▼
  6. Orden al ESP32 (HTTP o Serial) ─► 7. Servo abre la puerta + LED verde / LED rojo
```

## Estructura

| Archivo | Qué hace |
|---|---|
| `app.py` | Interfaz de escritorio (acceso, registro, entrenamiento, anti-spoofing, historial, configuración) |
| `config.py` | Todos los parámetros (umbrales, IP del ESP32, fuente de cámara) |
| `sistema/detector.py` | Recorte y alineación del rostro + puntos de los ojos (MediaPipe Face Mesh) |
| `sistema/preprocesamiento.py` | Filtros de la materia: ecualización, Gaussiano, Sobel, Prewitt, Laplaciano, Fourier, LBP |
| `sistema/entrenamiento.py` | Entrena y compara los 5 modelos, calibra el umbral de "Desconocido", entrena el anti-spoofing |
| `sistema/reconocedor.py` | Clasificación en vivo y lógica de decisión (varios frames + parpadeo + textura) |
| `sistema/dispositivos.py` | Cámara, comunicación con el ESP32 e historial de accesos |
| `esp32/esp32cam_puerta/` | Firmware ESP32-CAM: sirve fotos en `/capture` y maneja servo + LEDs |
| `esp32/esp32_puerta/` | Firmware ESP32 normal (sin cámara): solo servo + LEDs, por WiFi o USB |
| `datos/` | Fotos registradas, datos anti-spoofing e historial (se crea solo) |
| `resultados/` | Tabla y gráficas de comparación de modelos (para el informe) |

## Instalación (Windows)

Se necesita **Python 3.11** (con 3.15 no hay versiones de MediaPipe/OpenCV).

```powershell
winget install -e --id Python.Python.3.11 --scope user   # si no está instalado
cd ProyectoFinal
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

## Uso

1. **Registro**: escriba el nombre → *Capturar rostro*. Se toman 50 fotos; mueva la cabeza
   lentamente y cambie un poco la expresión. Registre **al menos 2 personas**.
2. **Entrenamiento**: *Entrenar reconocedor*. Se comparan KNN, Árbol de decisión,
   Random Forest, SVM y ANN (MLP) con Sobel y con Prewitt. Se guarda el mejor.
   Las gráficas quedan en `resultados/`:
   - `comparacion_modelos.png` / `.csv` – F1 y accuracy de cada combinación
   - `matriz_confusion.png` – del modelo elegido
   - `umbral_desconocido.png` – cómo se separan "misma persona" y "otra persona"
3. **Anti-spoofing** (recomendado): *Capturar REAL* con personas reales y *Capturar FALSO*
   mostrando fotos impresas y fotos/videos en el celular frente a la cámara. Luego
   *Entrenar anti-spoofing*. Sin este modelo el sistema usa solo el parpadeo.
4. **Acceso**: párese frente a la cámara y parpadee. Se muestra AUTORIZADO / DENEGADO,
   se envía la orden al ESP32 y se guarda en el historial.

Cada vez que se registre o elimine una persona hay que **volver a entrenar**.

## Cómo se evita el acceso con fotos

| Defensa | Técnica | Qué detiene |
|---|---|---|
| Parpadeo | Eye Aspect Ratio con los puntos de los ojos: debe cerrarse y abrirse | Fotos impresas y fotos en pantalla |
| Textura | SVM con LBP + varianza del Laplaciano + energía de altas frecuencias (FFT) + color | Fotos, pantallas y videos (moiré, falta de nitidez, color alterado) |
| Varios frames | 15 frames y ≥70 % deben ser la misma persona | Reconocimientos aislados erróneos |

## Cómo se rechaza a personas no registradas

Los clasificadores siempre eligen *alguna* clase, incluso ante un desconocido. Por eso,
además de la probabilidad, se mide la **distancia** del rostro a las fotos registradas
de esa persona. El umbral se calibra solo al entrenar, comparando distancias
"misma persona" vs. "otra persona". Si el sistema rechaza a personas registradas, suba
la *Tolerancia* en Configuración; si acepta extraños, bájela.

## ESP32

Mientras no tengan la placa, deje `MODO_ESP32 = "simulado"`: la orden se imprime en la consola.

### Opción A – ESP32-CAM (captura + actuador, como el diagrama)
- Firmware: `esp32/esp32cam_puerta/esp32cam_puerta.ino`, placa *AI Thinker ESP32-CAM*.
- Librería: **ESP32Servo**. Edite `WIFI_SSID` y `WIFI_PASS`.
- Conexiones: servo → GPIO 14, LED verde → GPIO 13, LED rojo → GPIO 15
  (con resistencias de 220 Ω). **Alimente el servo con una fuente de 5 V aparte**
  (GND común); si no, el ESP32-CAM se reinicia por caída de voltaje.
- En la app → Configuración: Fuente = `esp32cam`, Envío = `http`,
  URL = la IP que aparece en el monitor serie.

### Opción B – ESP32 normal + webcam de la laptop
- Firmware: `esp32/esp32_puerta/esp32_puerta.ino`, placa *ESP32 Dev Module*.
- Conexiones: servo → GPIO 18, LED verde → GPIO 25, LED rojo → GPIO 26.
- En la app: Fuente = `webcam`, Envío = `http` (WiFi) o `serial` (cable USB, puerto COM).

Para dejar la configuración fija, edite `config.py`.

Para probar el ESP32 sin la IA, abra en el navegador `http://<IP>/abrir` o
`http://<IP>/denegar`, o use los botones *Probar ABRIR / DENEGAR* de la app.
