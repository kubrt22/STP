/*
  ESP2 – Robotic Hand Controller
  ================================
  Receives gesture commands from the laptop over WiFi UDP and moves
  5 servos (thumb, index, middle, ring, pinky) to the matching positions.

  Protocol (UDP port 5005):
    "gesture:t,i,m,r,p\n"
    e.g.  "fist:180,180,180,180,180"
          "peace:90,0,0,180,180"

  Wiring (change pins below if needed):
    Servo 0  Thumb   → GPIO 13
    Servo 1  Index   → GPIO 12
    Servo 2  Middle  → GPIO 14
    Servo 3  Ring    → GPIO 27
    Servo 4  Pinky   → GPIO 26

  Libraries required (Arduino IDE / PlatformIO):
    ESP32Servo  (by Kevin Harrington)

  Set your WiFi credentials below before flashing.
*/

#include <WiFi.h>
#include <WiFiUdp.h>
#include <ESP32Servo.h>

// ── WiFi credentials ────────────────────────────────────────────────────────
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// ── UDP ─────────────────────────────────────────────────────────────────────
const uint16_t UDP_PORT = 5005;
WiFiUDP udp;

// ── Servo pins ───────────────────────────────────────────────────────────────
// Order: thumb, index, middle, ring, pinky
const int SERVO_PINS[5] = {13, 12, 14, 27, 26};

Servo servos[5];

// ── Gesture → servo angles table ─────────────────────────────────────────────
// Matches GESTURE_SERVO_POSITIONS in laptop_ai.py
// {thumb, index, middle, ring, pinky}  — 0° = open / extended, 180° = closed
struct GestureAngles {
  const char* name;
  int angles[5];
};

const GestureAngles GESTURES[] = {
  {"rest",      { 90,  90,  90,  90,  90}},
  {"fist",      {180, 180, 180, 180, 180}},
  {"index",     { 90,   0, 180, 180, 180}},
  {"peace",     { 90,   0,   0, 180, 180}},
  {"thumbs_up", {  0, 180, 180, 180, 180}},
  {"ok",        {  0,   0, 180, 180, 180}},
  {"gang_gang", {  0,   0, 180, 180,   0}},
};
const int N_GESTURES = sizeof(GESTURES) / sizeof(GESTURES[0]);

// ── Smooth movement ───────────────────────────────────────────────────────────
int currentAngles[5] = {90, 90, 90, 90, 90};
int targetAngles[5]  = {90, 90, 90, 90, 90};

const int STEP_SIZE_DEG  = 5;   // degrees per tick
const int STEP_DELAY_MS  = 15;  // ms between ticks  (≈ 33 ticks/s)

// ── Helpers ───────────────────────────────────────────────────────────────────

void moveToTarget() {
  bool moving = true;
  while (moving) {
    moving = false;
    for (int i = 0; i < 5; i++) {
      if (currentAngles[i] != targetAngles[i]) {
        int diff = targetAngles[i] - currentAngles[i];
        int step = (diff > 0) ? min(STEP_SIZE_DEG, diff) : max(-STEP_SIZE_DEG, diff);
        currentAngles[i] += step;
        servos[i].write(currentAngles[i]);
        moving = true;
      }
    }
    if (moving) delay(STEP_DELAY_MS);
  }
}

// Parse "gesture:t,i,m,r,p" message and set targetAngles[].
// Returns true if the message was valid.
bool parseMessage(const char* buf, int len) {
  // We need a mutable copy
  char msg[64];
  if (len >= (int)sizeof(msg)) return false;
  memcpy(msg, buf, len);
  msg[len] = '\0';

  // Split at ':'
  char* colon = strchr(msg, ':');
  if (!colon) return false;
  *colon = '\0';

  const char* gestureName = msg;
  char* angleStr  = colon + 1;

  // Parse 5 comma-separated angles
  int angles[5];
  int idx = 0;
  char* token = strtok(angleStr, ",");
  while (token && idx < 5) {
    angles[idx++] = atoi(token);
    token = strtok(nullptr, ",");
  }

  if (idx == 5) {
    // Direct angles from message
    for (int i = 0; i < 5; i++) {
      targetAngles[i] = constrain(angles[i], 0, 180);
    }
    Serial.printf(">> %s  [%d,%d,%d,%d,%d]\n",
      gestureName,
      targetAngles[0], targetAngles[1], targetAngles[2],
      targetAngles[3], targetAngles[4]);
    return true;
  }

  // Fallback: look up gesture name in table
  for (int g = 0; g < N_GESTURES; g++) {
    if (strcmp(gestureName, GESTURES[g].name) == 0) {
      for (int i = 0; i < 5; i++) {
        targetAngles[i] = GESTURES[g].angles[i];
      }
      Serial.printf(">> %s (table lookup)\n", gestureName);
      return true;
    }
  }

  Serial.printf("Unknown gesture: %s\n", gestureName);
  return false;
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(500);

  // Attach servos and move to rest position
  for (int i = 0; i < 5; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(SERVO_PINS[i], 500, 2400);
    servos[i].write(currentAngles[i]);
  }
  Serial.println("Servos initialised at rest position.");

  // Connect to WiFi
  Serial.printf("Connecting to %s", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print('.');
  }
  Serial.println();
  Serial.print("WiFi connected. IP: ");
  Serial.println(WiFi.localIP());

  // Start UDP listener
  udp.begin(UDP_PORT);
  Serial.printf("Listening for UDP on port %d\n", UDP_PORT);
}

// ── Main loop ─────────────────────────────────────────────────────────────────
void loop() {
  int packetSize = udp.parsePacket();
  if (packetSize > 0) {
    char buf[64];
    int len = udp.read(buf, sizeof(buf) - 1);
    buf[len] = '\0';

    if (parseMessage(buf, len)) {
      moveToTarget();   // smooth move to new angles
    }
  }
}
