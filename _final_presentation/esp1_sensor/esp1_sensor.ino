/*
  ESP1 – EMG Sensor Reader
  ========================
  Reads 3x AD8232 EMG sensors and streams data to laptop over USB Serial.

  Wiring:
    AD8232 #1  OUTPUT → GPIO 34
    AD8232 #2  OUTPUT → GPIO 35
    AD8232 #3  OUTPUT → GPIO 32

    Each AD8232:
      3.3V  → 3.3V
      GND   → GND
      LO+   → GPIO 25 / 26 / 27  (leads-off detection, optional but wired here)
      LO-   → GPIO 25 / 26 / 27  (shared with LO+ in simple setups)

  Serial output format (115200 baud):
    emg1,emg2,emg3\n
    e.g.:  2048,1930,2100\n

  Sampling rate: ~200 Hz (5 ms delay)
*/

// ── Pin definitions ────────────────────────────────────────────────────────────
#define EMG1_PIN  34   // ADC1_CH6  (input-only, safe for ADC)
#define EMG2_PIN  35   // ADC1_CH7
#define EMG3_PIN  32   // ADC1_CH4

// Leads-off detection pins (LO+ and LO- from each AD8232).
// If your board has them wired, set USE_LEADS_OFF to 1.
// When a lead is off, the sample is replaced with -1 so the laptop can detect it.
#define USE_LEADS_OFF 0

#if USE_LEADS_OFF
  #define LO1_PIN  25
  #define LO2_PIN  26
  #define LO3_PIN  27
#endif

// ── Timing ─────────────────────────────────────────────────────────────────────
const int SAMPLE_DELAY_MS = 5;   // 5 ms → ~200 Hz

// ── Setup ──────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);

  // ADC configuration
  analogReadResolution(12);         // 12-bit → 0–4095
  analogSetAttenuation(ADC_11db);   // Full 3.3 V range

  // Pins as inputs
  pinMode(EMG1_PIN, INPUT);
  pinMode(EMG2_PIN, INPUT);
  pinMode(EMG3_PIN, INPUT);

#if USE_LEADS_OFF
  pinMode(LO1_PIN, INPUT);
  pinMode(LO2_PIN, INPUT);
  pinMode(LO3_PIN, INPUT);
#endif

  // Give the laptop serial listener time to connect before data starts flowing
  delay(2000);
  Serial.println("ESP32_EMG_READY");
}

// ── Main loop ──────────────────────────────────────────────────────────────────
void loop() {
#if USE_LEADS_OFF
  // If any lead is off, send sentinel -1 values so the Python side can skip
  if (digitalRead(LO1_PIN) == HIGH || digitalRead(LO2_PIN) == HIGH || digitalRead(LO3_PIN) == HIGH) {
    Serial.println("-1,-1,-1");
    delay(SAMPLE_DELAY_MS);
    return;
  }
#endif

  int emg1 = analogRead(EMG1_PIN);
  int emg2 = analogRead(EMG2_PIN);
  int emg3 = analogRead(EMG3_PIN);

  // CSV line: "emg1,emg2,emg3\n"
  Serial.print(emg1);
  Serial.print(',');
  Serial.print(emg2);
  Serial.print(',');
  Serial.println(emg3);

  delay(SAMPLE_DELAY_MS);
}
