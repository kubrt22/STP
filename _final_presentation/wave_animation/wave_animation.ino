/*
 * ESP32 Servo Sequential Control
 *
 * Servos on pins: D2, D4, D16, D17, D5 (activated in this order)
 * Inverted direction: D17 and D5 (they go 180° → 0° instead)
 *
 * Library required: ESP32Servo
 *   Install via Arduino IDE → Library Manager → "ESP32Servo"
 */

#include <ESP32Servo.h>

const int SERVO_PINS[] = { 2, 4, 16, 17, 5 };
const int NUM_SERVOS   = 5;
const bool INVERTED[]  = { false, false, false, true, true };

Servo servos[NUM_SERVOS];

void setup() {
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  for (int i = 0; i < NUM_SERVOS; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(SERVO_PINS[i]);
    
  }

  servos[0].write(0);
  servos[1].write(0);
  servos[2].write(0);
  servos[3].write(180);
  servos[4].write(180);
}

void loop() {

  servos[0].write(180);
  delay(200);
  servos[1].write(180);
  delay(200);
  servos[2].write(180);
  delay(200);
  servos[3].write(0);
  delay(200);
  servos[4].write(0);

  delay(500);

  servos[0].write(0);
  delay(200);
  servos[1].write(0);
  delay(200);
  servos[2].write(0);
  delay(200);
  servos[3].write(180);
  delay(200);
  servos[4].write(180);

  delay(500);

}
