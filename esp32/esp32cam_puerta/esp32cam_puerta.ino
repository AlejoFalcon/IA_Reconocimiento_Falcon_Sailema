/*
 * ESP32-CAM (AI-Thinker): captura del rostro + actuador de la puerta
 * ------------------------------------------------------------------
 * 1. Captura: la laptop pide fotos en  http://<IP>/capture  (JPEG)
 * 6. Recibe la orden:  http://<IP>/abrir?nombre=Ana   o   http://<IP>/denegar
 * 7. Ejecuta la acción: servo abre la puerta + LED verde, o LED rojo parpadea
 *
 * Librerías (Gestor de librerías del Arduino IDE): "ESP32Servo" de Kevin Harrington
 * Placa: "AI Thinker ESP32-CAM"  (paquete esp32 de Espressif)
 *
 * Conexiones:
 *   Servo señal  -> GPIO 14   (alimentar el servo con 5V EXTERNOS, GND común)
 *   LED verde    -> GPIO 13 -> resistencia 220 ohm -> GND
 *   LED rojo     -> GPIO 15 -> resistencia 220 ohm -> GND
 *   (No usar tarjeta SD: comparte estos pines)
 */
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>
#include "esp_camera.h"

// ====== CAMBIAR POR SU RED WIFI ======
const char* WIFI_SSID = "NOMBRE_RED";
const char* WIFI_PASS = "CLAVE_RED";

// ====== Pines del actuador ======
const int PIN_SERVO = 14;
const int PIN_LED_VERDE = 13;
const int PIN_LED_ROJO = 15;
const int ANGULO_CERRADO = 0;
const int ANGULO_ABIERTO = 90;
const unsigned long TIEMPO_ABIERTO_MS = 4000;

// ====== Pines de la cámara AI-Thinker ======
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

WebServer servidor(80);
Servo cerradura;

// Estado no bloqueante (el servidor sigue respondiendo mientras la puerta está abierta)
unsigned long cerrarEn = 0;
unsigned long rojoHasta = 0;

bool iniciarCamara() {
  camera_config_t c;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;  c.pin_d1 = Y3_GPIO_NUM;  c.pin_d2 = Y4_GPIO_NUM;  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;  c.pin_d5 = Y7_GPIO_NUM;  c.pin_d6 = Y8_GPIO_NUM;  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM;  c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM;  c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;      // 640x480
  c.jpeg_quality = 12;               // 0-63 (menor = mejor calidad)
  c.fb_count = psramFound() ? 2 : 1;
  c.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;  // siempre la foto más reciente
  return esp_camera_init(&c) == ESP_OK;
}

void manejarCaptura() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { servidor.send(500, "text/plain", "Error de camara"); return; }
  servidor.sendHeader("Access-Control-Allow-Origin", "*");
  servidor.setContentLength(fb->len);
  servidor.send(200, "image/jpeg", "");
  servidor.client().write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void manejarAbrir() {
  String nombre = servidor.hasArg("nombre") ? servidor.arg("nombre") : "";
  Serial.println("AUTORIZADO: " + nombre + " -> abriendo puerta");
  digitalWrite(PIN_LED_ROJO, LOW);
  digitalWrite(PIN_LED_VERDE, HIGH);
  cerradura.write(ANGULO_ABIERTO);
  cerrarEn = millis() + TIEMPO_ABIERTO_MS;
  rojoHasta = 0;
  servidor.send(200, "text/plain", "ABIERTO");
}

void manejarDenegar() {
  Serial.println("DENEGADO");
  digitalWrite(PIN_LED_VERDE, LOW);
  rojoHasta = millis() + 3000;
  servidor.send(200, "text/plain", "DENEGADO");
}

void manejarEstado() {
  servidor.send(200, "text/plain", cerrarEn ? "abierta" : "cerrada");
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_ROJO, OUTPUT);

  if (!iniciarCamara()) {
    Serial.println("ERROR: no se pudo iniciar la camara");
  }

  // La cámara usa el timer 0 del LEDC: el servo usa otro timer
  ESP32PWM::allocateTimer(1);
  cerradura.setPeriodHertz(50);
  cerradura.attach(PIN_SERVO, 500, 2400);
  cerradura.write(ANGULO_CERRADO);

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  WiFi.setSleep(false);
  Serial.print("Conectando a WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println();
  Serial.print("Listo. Ponga esta URL en la app: http://");
  Serial.println(WiFi.localIP());

  servidor.on("/capture", manejarCaptura);
  servidor.on("/abrir", manejarAbrir);
  servidor.on("/denegar", manejarDenegar);
  servidor.on("/estado", manejarEstado);
  servidor.begin();
}

void loop() {
  servidor.handleClient();
  unsigned long ahora = millis();

  // Cerrar la puerta automáticamente
  if (cerrarEn && ahora > cerrarEn) {
    cerradura.write(ANGULO_CERRADO);
    digitalWrite(PIN_LED_VERDE, LOW);
    cerrarEn = 0;
    Serial.println("Puerta cerrada");
  }
  // LED rojo parpadeando mientras dure el rechazo
  digitalWrite(PIN_LED_ROJO, (rojoHasta && ahora < rojoHasta) ? ((ahora / 200) % 2) : LOW);
  if (rojoHasta && ahora >= rojoHasta) rojoHasta = 0;
}
