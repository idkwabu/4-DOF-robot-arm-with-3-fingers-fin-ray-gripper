/*
 * motor_control.ino - ESP32 bridge for the Dum-E arm.
 *
 * Serial protocol (115200 baud, newline terminated):
 *   base,joint1,joint2,joint3,gripper_roll,gripper
 *
 * The five arm values are signed degrees, matching robot_state.json and the
 * Simscape follower. The gripper value is MG996R degrees 0..180, derived from
 * normalized closure by motor_controller.py.
 *
 * Replies:
 *   OK,<v0>,...,<v5>   accepted; values actually applied
 *   FB,<v0>,...,<v5>   measured CAN positions where available, then targets
 *   ERR:<reason>       rejected command or actuator fault
 *
 * Hardware: ESP32 classic, 1 Mbit/s CAN transceiver on GPIO 5 (TX) / 4 (RX),
 * MG996R signal on GPIO 13. AK actuators must be in CubeMars servo mode.
 */

#include <Arduino.h>
#include <ESP32Servo.h>

#include "AKMotorCAN.h"
#include "MotorConfig.h"

AkMotorCAN canBus;
Servo gripperServo;

char inputLine[96];
uint8_t inputLength = 0;
bool lineTooLong = false;

float targetDeg[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
bool haveTarget = false;
unsigned long lastCommandMs = 0;
unsigned long lastHoldMs = 0;
bool watchdogAnnounced = false;

bool parseCommand(char* line, float values[6]) {
  uint8_t count = 0;
  char* token = strtok(line, ",");
  while (token != nullptr && count < 6) {
    char* end = nullptr;
    double value = strtod(token, &end);
    if (end == token || *end != '\0' || !isfinite(value)) {
      return false;
    }
    values[count++] = static_cast<float>(value);
    token = strtok(nullptr, ",");
  }
  if (count != 6 || token != nullptr) {
    return false;
  }
  for (uint8_t i = 0; i < 6; ++i) {
    if (values[i] < MOTOR_LIMITS[i].min_deg || values[i] > MOTOR_LIMITS[i].max_deg) {
      return false;
    }
  }
  return true;
}

float calibrate(uint8_t index, float raw) {
  return constrain(raw * MOTOR_CALIBRATION[index].sign +
                       MOTOR_CALIBRATION[index].offset_deg,
                   MOTOR_LIMITS[index].min_deg,
                   MOTOR_LIMITS[index].max_deg);
}

bool sendTargets(float values[6]) {
  bool ok = true;
  for (uint8_t i = 0; i < 5; ++i) {
    if (!canBus.sendPositionSpeed(MOTOR_IDS[i], values[i],
                                  MOTOR_SPEED_ERPM, MOTOR_ACCEL_ERPM_S2)) {
      ok = false;
    }
  }
  gripperServo.write(static_cast<int>(lroundf(values[5])));
  return ok;
}

void printCsv(const char* prefix, const float values[6]) {
  Serial.print(prefix);
  for (uint8_t i = 0; i < 6; ++i) {
    Serial.print(',');
    Serial.print(values[i], 3);
  }
  Serial.println();
}

void printFeedback() {
  float measured[6];
  for (uint8_t i = 0; i < 5; ++i) {
    AkFeedback feedback = canBus.feedback(MOTOR_IDS[i]);
    measured[i] = feedback.valid && feedback.fault == 0 && millis() - feedback.updated_ms < 2000
                      ? feedback.position_deg
                      : targetDeg[i];
  }
  measured[5] = targetDeg[5];  // MG996R has no position feedback
  printCsv("FB", measured);
}

bool anyFault(uint8_t& faultyId) {
  for (uint8_t i = 0; i < 5; ++i) {
    AkFeedback feedback = canBus.feedback(MOTOR_IDS[i]);
    if (feedback.valid && feedback.fault != 0) {
      faultyId = MOTOR_IDS[i];
      return true;
    }
  }
  return false;
}

void applyCommand(float values[6]) {
  for (uint8_t i = 0; i < 6; ++i) {
    targetDeg[i] = calibrate(i, values[i]);
  }
  if (!sendTargets(targetDeg)) {
    Serial.println(F("ERR:can transmit"));
    return;
  }
  printCsv("OK", targetDeg);
  printFeedback();

  uint8_t faultyId = 0;
  if (anyFault(faultyId)) {
    Serial.print(F("ERR:actuator fault id "));
    Serial.println(faultyId);
  }
}

void setup() {
  Serial.begin(115200);
  gripperServo.setPeriodHertz(GRIPPER_PWM_HZ);
  gripperServo.attach(GRIPPER_PWM_PIN, GRIPPER_MIN_US, GRIPPER_MAX_US);
  if (!canBus.begin(CAN_TX_PIN, CAN_RX_PIN, CAN_BITRATE)) {
    Serial.print(F("ERR:"));
    Serial.println(canBus.lastError() ? canBus.lastError() : "can init");
  } else {
    Serial.println(F("READY motor_control 1.0"));
  }
}

void loop() {
  canBus.poll(millis());

  while (Serial.available() > 0) {
    char character = static_cast<char>(Serial.read());
    if (character == '\n') {
      if (lineTooLong) {
        Serial.println(F("ERR:line too long"));
      } else {
        inputLine[inputLength] = '\0';
        float values[6];
        if (parseCommand(inputLine, values)) {
          applyCommand(values);
          lastCommandMs = millis();
          haveTarget = true;
          watchdogAnnounced = false;
        } else {
          Serial.println(F("ERR:bad command"));
        }
      }
      inputLength = 0;
      lineTooLong = false;
    } else if (character != '\r') {
      if (inputLength < sizeof(inputLine) - 1) {
        inputLine[inputLength++] = character;
      } else {
        lineTooLong = true;
      }
    }
  }

  const unsigned long now = millis();
  if (haveTarget && now - lastCommandMs > WATCHDOG_HOLD_MS &&
      now - lastHoldMs >= HOLD_RESEND_MS) {
    // No true torque-off frame exists in native servo mode without changing
    // modes, so hold the last commanded pose instead. A physical e-stop or
    // power disconnect is still required for a hard stop.
    sendTargets(targetDeg);
    lastHoldMs = now;
    if (!watchdogAnnounced) {
      Serial.println(F("WD:holding last pose"));
      watchdogAnnounced = true;
    }
  }
}
