#pragma once

#include <Arduino.h>
#include <driver/twai.h>

#include "MotorConfig.h"

struct AkFeedback {
  bool valid = false;
  float position_deg = 0.0f;
  uint8_t fault = 0;
  unsigned long updated_ms = 0;
};

// Minimal native CubeMars AK servo-mode driver for ESP32 TWAI.
// Servo frames are extended: arbitration_id = (packet_id << 8) | motor_id.
// SET_POS_SPD (packet 6) packs deg*1e4, speed/10 and accel/10.
class AkMotorCAN {
 public:
  bool begin(gpio_num_t tx_pin, gpio_num_t rx_pin, uint32_t bitrate);
  bool sendPositionSpeed(uint8_t motor_id, float degrees,
                         int32_t speed_erpm, int32_t accel_erpm_s2);
  void poll(unsigned long now_ms);
  AkFeedback feedback(uint8_t motor_id) const;
  const char* lastError() const;

 private:
  AkFeedback feedback_[6];  // motor IDs 1..5 are used
  const char* error_ = nullptr;
};
