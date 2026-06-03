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

const int MAX_ANGLE = 170;
const int MIN_ANGLE = 0;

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

  servos[0].write(MAX_ANGLE);
  servos[1].write(MIN_ANGLE);
  servos[2].write(MIN_ANGLE);
  servos[3].write(MAX_ANGLE);
  servos[4].write(MAX_ANGLE);
}

void loop() {

  rest();
  delay(1000);
  index();
  delay(1000);
  thumbsup();
  delay(1000);
  fist();
  delay(1000);
  ganggang();
  delay(1000);
  peace();
  delay(1000);
  ok();
  delay(1000);
  rock();
  delay(1000);

}

void fist() {
  servos[0].write(MIN_ANGLE);
  servos[1].write(MAX_ANGLE);
  servos[2].write(MAX_ANGLE);
  servos[3].write(MIN_ANGLE);
  servos[4].write(MIN_ANGLE);
}

void ganggang() {
  servos[0].write(MAX_ANGLE);
  servos[1].write(MAX_ANGLE);
  servos[2].write(MAX_ANGLE);
  servos[3].write(MIN_ANGLE);
  servos[4].write(MAX_ANGLE);
}

void peace() {
  servos[0].write(MIN_ANGLE);
  servos[1].write(MIN_ANGLE);
  servos[2].write(MIN_ANGLE);
  servos[3].write(MIN_ANGLE);
  servos[4].write(MIN_ANGLE);
}

void ok() {
  servos[0].write(MIN_ANGLE);
  servos[1].write(MAX_ANGLE);
  servos[2].write(MIN_ANGLE);
  servos[3].write(MAX_ANGLE);
  servos[4].write(MAX_ANGLE);
}

void rock() {
  servos[0].write(MIN_ANGLE);
  servos[1].write(MIN_ANGLE);
  servos[2].write(MAX_ANGLE);
  servos[3].write(MIN_ANGLE);
  servos[4].write(MAX_ANGLE);
}

void rest() {
  servos[0].write(MAX_ANGLE);
  servos[1].write(MIN_ANGLE);
  servos[2].write(MIN_ANGLE);
  servos[3].write(MAX_ANGLE);
  servos[4].write(MAX_ANGLE);
}

void index() {
  servos[0].write(MIN_ANGLE);
  servos[1].write(MIN_ANGLE);
  servos[2].write(MAX_ANGLE);
  servos[3].write(MIN_ANGLE);
  servos[4].write(MIN_ANGLE);
}

void thumbsup() {
  servos[0].write(MAX_ANGLE);
  servos[1].write(MAX_ANGLE);
  servos[2].write(MAX_ANGLE);
  servos[3].write(MIN_ANGLE);
  servos[4].write(MIN_ANGLE);
}
