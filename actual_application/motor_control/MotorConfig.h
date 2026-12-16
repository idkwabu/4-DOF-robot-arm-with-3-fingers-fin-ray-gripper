#pragma once

// Board-level defaults for the ESP32 motor controller.
// These are starting values; correct them after bench calibration.

#include <Arduino.h>

// ESP32 classic TWAI (CAN) pins. Avoid boot strapping pins.
const gpio_num_t CAN_TX_PIN = GPIO_NUM_5;
const gpio_num_t CAN_RX_PIN = GPIO_NUM_4;
const uint32_t CAN_BITRATE = 1000000UL;  // 1 Mbit/s, CubeMars default

// MG996R PWM output.
const gpio_num_t GRIPPER_PWM_PIN = GPIO_NUM_13;
const int GRIPPER_PWM_HZ = 50;
const int GRIPPER_MIN_US = 500;
const int GRIPPER_MAX_US = 2500;

// CAN IDs: standard 11-bit, one per AK actuator.
const uint8_t MOTOR_ID_BASE = 1;
const uint8_t MOTOR_ID_SHOULDER = 2;
const uint8_t MOTOR_ID_ELBOW = 3;
const uint8_t MOTOR_ID_WRIST_PITCH = 4;
const uint8_t MOTOR_ID_WRIST_ROLL = 5;

// CubeMars servo-mode trapezoidal profile. speed/accel are ERPM and ERPM/s^2
// on the wire; the packet divides both by 10 before packing as int16.
const int32_t MOTOR_SPEED_ERPM = 5000;
const int32_t MOTOR_ACCEL_ERPM_S2 = 30000;

// Watchdog: re-send the held pose at 20 Hz after this long without a command.
const uint32_t WATCHDOG_HOLD_MS = 500;
const uint32_t HOLD_RESEND_MS = 50;

// Logical joint limits, matching core/robot_contract.py.
struct MotorLimits {
  float min_deg;
  float max_deg;
};

const MotorLimits MOTOR_LIMITS[6] = {
    {-180.0f, 180.0f},  // base
    {0.0f, 180.0f},     // joint1 / shoulder
    {-150.0f, 150.0f},  // joint2 / elbow
    {-120.0f, 120.0f},  // joint3 / wrist pitch
    {-180.0f, 180.0f},  // gripper_roll / wrist roll
    {0.0f, 180.0f},     // MG996R gripper degrees
};

// Direction and zero offsets. Identity by default; set to -1 if an actuator
// is mounted reversed, and calibrate offset_deg against the physical home.
struct MotorCalibration {
  float sign;
  float offset_deg;
};

const MotorCalibration MOTOR_CALIBRATION[6] = {
    {1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f},
    {1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f},
};

const uint8_t MOTOR_IDS[5] = {
    MOTOR_ID_BASE,
    MOTOR_ID_SHOULDER,
    MOTOR_ID_ELBOW,
    MOTOR_ID_WRIST_PITCH,
    MOTOR_ID_WRIST_ROLL,
};
