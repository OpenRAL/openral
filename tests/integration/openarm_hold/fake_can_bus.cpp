// openarm::canbus::CANSocket over an in-memory bus. Like SocketCAN, every open
// socket gets every frame sent after it opened. The motors speak the vendor's
// own encoding (openarm_can dm_motor_control.cpp at the pinned commit): enable
// FF..FC, disable FF..FD, refresh 7FF [id lo, id hi, CC], MIT otherwise. A
// disabled motor ignores MIT but reports. A reply starts with ID | ERR << 4,
// ERR 1 enabled and 0 disabled
// (https://damiao.enactic.ai/en/products/hardware/dm-j4340p-2ec-v1.0/, feedback
// frame).
#include "fake_can_bus.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <openarm/canbus/can_socket.hpp>
#include <openarm/damiao_motor/dm_motor_constants.hpp>

namespace {
std::map<const void *, std::deque<canfd_frame>> queues;

double q_from(const uint8_t *d) {
  return ((d[0] << 8) | d[1]) / 65535.0 * 25.0 -
         12.5; // pMax is 12.5 for every arm motor
}

void reply(uint32_t id, FakeMotor &m) {
  if (m.enabled && m.silent_after_enable &&
      ++m.frames_enabled > m.silent_after_enable) {
    m.silent = true;
  }
  if (m.silent)
    return;
  const auto raw =
      static_cast<uint16_t>(std::lround((m.q + 12.5) / 25.0 * 65535.0));
  canfd_frame f{};
  f.can_id = id + 0x10;
  f.len = 8;
  const uint8_t data[8] = {
      static_cast<uint8_t>(id | (m.fault ? m.fault : m.enabled) << 4),
      static_cast<uint8_t>(raw >> 8),
      static_cast<uint8_t>(raw),
      0x7F,
      0xF7,
      0xFF,
      30,
      30};
  std::copy(data, data + 8, f.data);
  for (auto &[socket, queue] : queues)
    queue.push_back(f);
}

void on_frame(uint32_t id, const uint8_t *d) {
  if (id == 0x7FF) {
    const uint32_t target = d[0] | (d[1] << 8);
    auto it = bus().motors.find(target);
    if (it != bus().motors.end() && d[2] == 0xCC)
      reply(target, it->second);
    return;
  }
  auto it = bus().motors.find(id);
  if (it == bus().motors.end())
    return;
  FakeMotor &m = it->second;
  const bool command =
      std::all_of(d, d + 7, [](uint8_t b) { return b == 0xFF; });
  if (command && d[7] == 0xFC) {
    m.enabled = !m.ignores_enable;
    bus().log.push_back("enable " + std::to_string(id));
  } else if (command && d[7] == 0xFD) {
    m.enabled = false;
    bus().log.push_back("disable " + std::to_string(id));
  } else {
    const double target = q_from(d);
    bus().log.push_back("mit " + std::to_string(id) + " " +
                        std::to_string(target));
    if (m.enabled) {
      m.q += 0.5 * (target - m.q);
      m.max_travel = std::max(m.max_travel, std::abs(m.q - m.placed));
    }
  }
  reply(id, m);
}
} // namespace

FakeBus &bus() {
  static FakeBus instance;
  return instance;
}

void FakeBus::place(const std::vector<double> &pose) {
  for (size_t i = 0; i < pose.size(); ++i) {
    FakeMotor &m = motors[static_cast<uint32_t>(i + 1)];
    m.q = m.placed = pose[i];
    m.max_travel = 0.0;
  }
}

int FakeBus::count(const std::string &prefix) const {
  return static_cast<int>(
      std::count_if(log.begin(), log.end(), [&](const std::string &s) {
        return s.rfind(prefix, 0) == 0;
      }));
}

namespace openarm::canbus {
CANSocket::CANSocket(const std::string &interface, bool enable_fd)
    : socket_fd_(0), interface_(interface), fd_enabled_(enable_fd) {
  queues[this];
}
CANSocket::~CANSocket() { queues.erase(this); }
bool CANSocket::initialize_socket(const std::string &) { return true; }
void CANSocket::cleanup() {}
ssize_t CANSocket::read_raw_frame(void *, size_t) { return -1; }
ssize_t CANSocket::write_raw_frame(const void *, size_t) { return -1; }
bool CANSocket::write_can_frame(const can_frame &f) {
  on_frame(f.can_id, f.data);
  return true;
}
bool CANSocket::write_canfd_frame(const canfd_frame &f) {
  on_frame(f.can_id, f.data);
  return true;
}
bool CANSocket::read_canfd_frame(canfd_frame &f) {
  auto &q = queues[this];
  if (q.empty())
    return false;
  f = q.front();
  q.pop_front();
  return true;
}
bool CANSocket::read_can_frame(can_frame &f) {
  canfd_frame fd;
  if (!read_canfd_frame(fd))
    return false;
  f = {};
  f.can_id = fd.can_id;
  f.can_dlc = fd.len;
  std::copy(fd.data, fd.data + 8, f.data);
  return true;
}
bool CANSocket::is_data_available(int timeout_us) {
  if (queues[this].empty() && timeout_us > 0)
    usleep(timeout_us);
  return !queues[this].empty();
}
} // namespace openarm::canbus
