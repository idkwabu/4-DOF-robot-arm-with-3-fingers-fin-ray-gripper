#include "AKMotorCAN.h"

#include <math.h>

namespace {

constexpr uint8_t PACKET_SET_POS_SPD = 6;
constexpr uint8_t FUNCTION_STATUS = 0x29;

int16_t clampInt16(long value, long low, long high) {
  if (value < low) return static_cast<int16_t>(low);
  if (value > high) return static_cast<int16_t>(high);
  return static_cast<int16_t>(value);
}

int16_t decodeSigned16(uint8_t high, uint8_t low) {
  return static_cast<int16_t>((static_cast<uint16_t>(high) << 8) | low);
}

}  // namespace

bool AkMotorCAN::begin(gpio_num_t tx_pin, gpio_num_t rx_pin, uint32_t bitrate) {
  twai_general_config_t general = TWAI_GENERAL_CONFIG_DEFAULT(tx_pin, rx_pin, TWAI_MODE_NORMAL);
  twai_timing_config_t timing;
  if (bitrate >= 1000000UL) {
    timing = TWAI_TIMING_CONFIG_1MBITS();
  } else {
    timing = TWAI_TIMING_CONFIG_500KBITS();
  }
  twai_filter_config_t filter = TWAI_FILTER_CONFIG_ACCEPT_ALL();

  esp_err_t result = twai_driver_install(&general, &timing, &filter);
  if (result != ESP_OK) {
    error_ = "twai_driver_install failed";
    return false;
  }
  if (twai_start() != ESP_OK) {
    error_ = "twai_start failed";
    return false;
  }
  error_ = nullptr;
  return true;
}

bool AkMotorCAN::sendPositionSpeed(uint8_t motor_id, float degrees,
                                   int32_t speed_erpm, int32_t accel_erpm_s2) {
  if (motor_id == 0 || motor_id > 5) {
    error_ = "motor id outside 1..5";
    return false;
  }

  // Manual v1.0.18: position is deg * 1e4; speed and accel are divided by 10
  // before being packed as int16 (accel is unsigned on the wire).
  const long position = lroundf(degrees * 10000.0f);
  const int16_t speed = clampInt16(lroundf(static_cast<float>(speed_erpm) / 10.0f),
                                   -32767, 32767);
  const int16_t accel = clampInt16(lroundf(static_cast<float>(accel_erpm_s2) / 10.0f),
                                   0, 32767);

  twai_message_t message = {};
  message.flags = TWAI_MSG_FLAG_EXTD;
  message.identifier = (static_cast<uint32_t>(PACKET_SET_POS_SPD) << 8) | motor_id;
  message.data_length_code = 8;
  message.data[0] = static_cast<uint8_t>(position >> 24);
  message.data[1] = static_cast<uint8_t>(position >> 16);
  message.data[2] = static_cast<uint8_t>(position >> 8);
  message.data[3] = static_cast<uint8_t>(position);
  message.data[4] = static_cast<uint8_t>(speed >> 8);
  message.data[5] = static_cast<uint8_t>(speed);
  message.data[6] = static_cast<uint8_t>(accel >> 8);
  message.data[7] = static_cast<uint8_t>(accel);

  if (twai_transmit(&message, pdMS_TO_TICKS(20)) != ESP_OK) {
    error_ = "twai_transmit failed";
    return false;
  }
  error_ = nullptr;
  return true;
}

void AkMotorCAN::poll(unsigned long now_ms) {
  twai_message_t message;
  while (twai_receive(&message, 0) == ESP_OK) {
    if (!(message.flags & TWAI_MSG_FLAG_EXTD) || message.data_length_code < 8) {
      continue;
    }
    const uint8_t function = static_cast<uint8_t>(message.identifier >> 8);
    const uint8_t motor_id = static_cast<uint8_t>(message.identifier & 0xFF);
    if (function != FUNCTION_STATUS || motor_id == 0 || motor_id > 5) {
      continue;  // 0x2C handshake and 0x09 bootloader frames are not state
    }
    // 0x29 state: position int16 at D0..D1, 0.1 deg per LSB; fault at D7.
    AkFeedback& slot = feedback_[motor_id];
    slot.valid = true;
    slot.position_deg = decodeSigned16(message.data[0], message.data[1]) * 0.1f;
    slot.fault = message.data[7];
    slot.updated_ms = now_ms;
  }
}

AkFeedback AkMotorCAN::feedback(uint8_t motor_id) const {
  if (motor_id == 0 || motor_id > 5) {
    return {};
  }
  return feedback_[motor_id];
}

const char* AkMotorCAN::lastError() const {
  return error_;
}
