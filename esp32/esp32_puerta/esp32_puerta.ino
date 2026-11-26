/*
 * ESP32 (DevKit, sin cámara): actuador de puerta + LED placa + BLE (iPhone/Android)
 * ---------------------------------------------------------------------------------
 * Compatible con ESP32 Arduino Core 4.0+ (#include <BLE.h>).
 * Se usa cuando la captura la hace la webcam de la laptop.
 *
 * Recibe órdenes por cable USB (Serial 115200) o WiFi (HTTP):
 *   Serial:
 *     ABRIR|<nombre>
 *     DENEGAR|<persona>|<motivo>
 *     PING
 *   HTTP:
 *     http://<IP>/abrir?nombre=Martin
 *     http://<IP>/denegar?nombre=Desconocido&motivo=No+registrado
 *     http://<IP>/estado
 *
 * Notificaciones Bluetooth Low Energy (BLE - compatible con iPhone iOS):
 *   Nombre BLE: "ESP32-Puerta"
 *   Servicio Nordic UART (NUS):
 *     Service UUID: 6E400001-B5A3-F393-E0A9-E50E24DCCA9E
 *     RX (Write):   6E400002-B5A3-F393-E0A9-E50E24DCCA9E
 *     TX (Notify):  6E400003-B5A3-F393-E0A9-E50E24DCCA9E
 *   Envía mensajes:
 *     "AUTORIZADO:<nombre>"
 *     "DENEGADO:<detalle>"
 *
 * Luces:
 *   - LED integrado de la placa (GPIO 2):
 *       * AUTORIZADO -> encendido FIJO durante TIEMPO_ABIERTO_MS (4 s)
 *       * DENEGADO   -> parpadeo rápido durante 2.5 s
 *   - Salidas externas opcionales:
 *       * Servo señal -> GPIO 18
 *       * LED verde   -> GPIO 25
 *       * LED rojo    -> GPIO 26
 */
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>
#include <BLE.h>

// ====== CAMBIAR POR SU RED WIFI (dejar vacío "" para usar solo Serial + BLE) ======
const char* WIFI_SSID = "";
const char* WIFI_PASS = "";

// ====== Pines ======
const int PIN_LED_PLACA = 2;    // LED azul integrado en el ESP32 DevKit
const int PIN_SERVO     = 18;
const int PIN_LED_VERDE = 25;
const int PIN_LED_ROJO  = 26;

const int ANGULO_CERRADO = 0;
const int ANGULO_ABIERTO = 90;
const unsigned long TIEMPO_ABIERTO_MS  = 4000;
const unsigned long TIEMPO_DENEGADO_MS = 2500;

// ====== BLE (Nordic UART Service para iPhone) ======
#define BLE_DEVICE_NAME "ESP32-Puerta"
static const BLEUUID SERVICE_UUID("6E400001-B5A3-F393-E0A9-E50E24DCCA9E");
static const BLEUUID CHAR_UUID_RX("6E400002-B5A3-F393-E0A9-E50E24DCCA9E");
static const BLEUUID CHAR_UUID_TX("6E400003-B5A3-F393-E0A9-E50E24DCCA9E");

WebServer servidor(80);
Servo cerradura;

BLEServer bleServer;
BLECharacteristic txChar;
bool bleConectado = false;

unsigned long cerrarEn = 0;
unsigned long denegadoHasta = 0;

void notificarBLE(const String& mensaje) {
  Serial.println("[BLE TX] " + mensaje);
  if (txChar) {
    txChar.setValue(mensaje);
    if (bleConectado || bleServer.getConnectedCount() > 0) {
      txChar.notify();
    }
  }
}

void abrir(const String& nombre) {
  String quien = nombre;
  quien.trim();
  if (quien.length() == 0) quien = "Usuario";

  Serial.println("AUTORIZADO: " + quien + " -> LED ON / abriendo puerta");
  denegadoHasta = 0;
  digitalWrite(PIN_LED_ROJO, LOW);
  digitalWrite(PIN_LED_VERDE, HIGH);
  digitalWrite(PIN_LED_PLACA, HIGH);
  cerradura.write(ANGULO_ABIERTO);
  cerrarEn = millis() + TIEMPO_ABIERTO_MS;

  notificarBLE("AUTORIZADO:" + quien);
}

void denegar(const String& persona, const String& motivo) {
  String p = persona; p.trim();
  String m = motivo;  m.trim();

  String detalle;
  if (m.length() > 0 && p.length() > 0 && p != "-" && p != "Desconocido") {
    detalle = m + " (" + p + ")";
  } else if (m.length() > 0) {
    detalle = m;
  } else if (p.length() > 0 && p != "-") {
    detalle = "Persona no reconocida (" + p + ")";
  } else {
    detalle = "Persona no reconocida";
  }

  Serial.println("DENEGADO: " + detalle);
  cerrarEn = 0;
  cerradura.write(ANGULO_CERRADO);
  digitalWrite(PIN_LED_VERDE, LOW);
  denegadoHasta = millis() + TIEMPO_DENEGADO_MS;

  notificarBLE("DENEGADO:" + detalle);
}

void iniciarBLE() {
  BTStatus st = BLE.begin(BLE_DEVICE_NAME);
  if (!st) {
    Serial.printf("[BLE] Error al iniciar: %s\n", st.toString());
    return;
  }

  bleServer = BLE.createServer();
  bleServer.onConnect([](BLEServer &s, const BLEConnInfo &conn) {
    bleConectado = true;
    Serial.println("[BLE] Celular conectado");
  });
  bleServer.onDisconnect([](BLEServer &s, const BLEConnInfo &conn, uint8_t reason) {
    bleConectado = false;
    Serial.println("[BLE] Celular desconectado -> reiniciando publicidad");
    BLE.startAdvertising();
  });

  BLEService svc = bleServer.createService(SERVICE_UUID);
  txChar = svc.createCharacteristic(
    CHAR_UUID_TX,
    BLEProperty::Read | BLEProperty::Notify,
    BLEPermission::ReadOpen
  );
  txChar.setValue("LISTO");

  BLECharacteristic rxChar = svc.createCharacteristic(
    CHAR_UUID_RX,
    BLEProperty::Write | BLEProperty::WriteNR,
    BLEPermission::WriteOpen
  );
  rxChar.onWrite([](BLECharacteristic &c, const BLEConnInfo &conn) {
    String val = c.getStringValue();
    val.trim();
    if (val.length() == 0) return;
    Serial.println("[BLE RX] " + val);
    if (val.equalsIgnoreCase("PING") || val.equalsIgnoreCase("ESTADO")) {
      notificarBLE(cerrarEn ? "ESTADO:ABIERTO" : "ESTADO:LISTO");
    } else if (val.equalsIgnoreCase("TEST")) {
      abrir("Prueba_BLE");
    }
  });

  bleServer.start();

  BLEAdvertising adv = BLE.getAdvertising();
  adv.addServiceUUID(SERVICE_UUID);
  adv.setScanResponse(true);
  adv.setMinPreferred(0x06);
  adv.setMaxPreferred(0x12);
  BLE.startAdvertising();
  Serial.println("[BLE] Listo. Nombre visible en iPhone: " BLE_DEVICE_NAME);
}

void procesarComandoSerial(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "PING") {
    Serial.println("PONG");
    notificarBLE("ESTADO:PONG");
    return;
  }

  if (cmd.startsWith("ABRIR|")) {
    abrir(cmd.substring(6));
  } else if (cmd == "ABRIR") {
    abrir("");
  } else if (cmd.startsWith("DENEGAR|")) {
    String resto = cmd.substring(8);
    int sep = resto.indexOf('|');
    if (sep >= 0) {
      denegar(resto.substring(0, sep), resto.substring(sep + 1));
    } else {
      denegar(resto, "");
    }
  } else if (cmd == "DENEGAR") {
    denegar("", "");
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_PLACA, OUTPUT);
  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_ROJO, OUTPUT);
  digitalWrite(PIN_LED_PLACA, LOW);
  digitalWrite(PIN_LED_VERDE, LOW);
  digitalWrite(PIN_LED_ROJO, LOW);

  cerradura.setPeriodHertz(50);
  cerradura.attach(PIN_SERVO, 500, 2400);
  cerradura.write(ANGULO_CERRADO);

  iniciarBLE();

  if (strlen(WIFI_SSID) > 0) {
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.print("Conectando a WiFi");
    unsigned long inicio = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - inicio < 15000) {
      delay(500);
      Serial.print(".");
    }
    Serial.println();
    if (WiFi.status() == WL_CONNECTED) {
      Serial.print("Listo. URL HTTP: http://");
      Serial.println(WiFi.localIP());
      servidor.on("/abrir", []() {
        abrir(servidor.arg("nombre"));
        servidor.send(200, "text/plain", "ABIERTO");
      });
      servidor.on("/denegar", []() {
        denegar(servidor.arg("nombre"), servidor.arg("motivo"));
        servidor.send(200, "text/plain", "DENEGADO");
      });
      servidor.on("/estado", []() {
        servidor.send(200, "text/plain", cerrarEn ? "abierta" : "cerrada");
      });
      servidor.begin();
    } else {
      Serial.println("Sin WiFi: usando Serial + BLE");
    }
  } else {
    Serial.println("Modo Serial USB + Bluetooth BLE activo");
  }
}

void loop() {
  if (WiFi.status() == WL_CONNECTED) servidor.handleClient();

  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    procesarComandoSerial(cmd);
  }

  unsigned long ahora = millis();

  if (cerrarEn && ahora > cerrarEn) {
    cerradura.write(ANGULO_CERRADO);
    digitalWrite(PIN_LED_VERDE, LOW);
    digitalWrite(PIN_LED_PLACA, LOW);
    cerrarEn = 0;
    Serial.println("Puerta cerrada / LED apagado");
  }

  if (denegadoHasta) {
    if (ahora < denegadoHasta) {
      bool pulso = ((ahora / 150) % 2) == 0;
      digitalWrite(PIN_LED_ROJO, pulso ? HIGH : LOW);
      digitalWrite(PIN_LED_PLACA, pulso ? HIGH : LOW);
    } else {
      digitalWrite(PIN_LED_ROJO, LOW);
      digitalWrite(PIN_LED_PLACA, LOW);
      denegadoHasta = 0;
    }
  }
}
