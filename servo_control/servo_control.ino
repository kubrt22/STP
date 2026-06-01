#include <ESP32Servo.h>

// ============================================================
//  SERVO ANGLE CONFIGURATION — edit these values (0–180 deg)
// ============================================================
const int ANGLE_SERVO_1 =  0;   // Pin 2 - palec 
const int ANGLE_SERVO_2 =  0;   // Pin 4
const int ANGLE_SERVO_3 =  0;   // Pin 16
const int ANGLE_SERVO_4 =  180;   // Pin 17
const int ANGLE_SERVO_5 =  180;   // Pin 5 - malicek
// ============================================================

// Pin definitions
const int PIN_SERVO_1 = 2;
const int PIN_SERVO_2 = 4;
const int PIN_SERVO_3 = 16;
const int PIN_SERVO_4 = 17;
const int PIN_SERVO_5 = 5;

// Servo objects
Servo servo1;
Servo servo2;
Servo servo3;
Servo servo4;
Servo servo5;

void setup() {
  Serial.begin(115200);

  // Allow allocation of all timers (needed on ESP32)
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  // Attach servos with standard 50 Hz PWM (500–2400 µs pulse range)
  servo1.setPeriodHertz(50);
  servo2.setPeriodHertz(50);
  servo3.setPeriodHertz(50);
  servo4.setPeriodHertz(50);
  servo5.setPeriodHertz(50);

  servo1.attach(PIN_SERVO_1, 500, 2400);
  servo2.attach(PIN_SERVO_2, 500, 2400);
  servo3.attach(PIN_SERVO_3, 500, 2400);
  servo4.attach(PIN_SERVO_4, 500, 2400);
  servo5.attach(PIN_SERVO_5, 500, 2400);

  // Move each servo to its configured angle
  servo1.write(ANGLE_SERVO_1);
  servo2.write(ANGLE_SERVO_2);
  servo3.write(ANGLE_SERVO_3);
  servo4.write(ANGLE_SERVO_4);
  servo5.write(ANGLE_SERVO_5);

  Serial.println("Servos initialised:");
  Serial.printf("  Servo 1 (pin %d) -> %d°\n", PIN_SERVO_1, ANGLE_SERVO_1);
  Serial.printf("  Servo 2 (pin %d) -> %d°\n", PIN_SERVO_2, ANGLE_SERVO_2);
  Serial.printf("  Servo 3 (pin %d) -> %d°\n", PIN_SERVO_3, ANGLE_SERVO_3);
  Serial.printf("  Servo 4 (pin %d) -> %d°\n", PIN_SERVO_4, ANGLE_SERVO_4);
  Serial.printf("  Servo 5 (pin %d) -> %d°\n", PIN_SERVO_5, ANGLE_SERVO_5);
}

void loop() {
  // Nothing to do — servos hold their position set in setup()
}
