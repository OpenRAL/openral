// SPDX-License-Identifier: Apache-2.0
#include "openral_safety_kernel/stop_record.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <system_error>

#include <fcntl.h>
#include <unistd.h>

#include <sys/file.h>
#include <sys/stat.h>

namespace openral_safety_kernel {

namespace {

constexpr std::size_t kRecordSize = 64;  // one write inside one disk sector
constexpr const char* kPrefix = "openral-stop-record 1 ";
constexpr const char* kClear = "clear";
constexpr const char* kStopped = "stopped ";  // then the reason
constexpr const char* kRunning = "running ";  // then the stop it started with, if any

/// The one byte sequence that means `state`: fixed size, space-padded, newline last.
std::string record_for(const std::string& state) {
  std::string text = (kPrefix + state).substr(0, kRecordSize - 1);
  text.resize(kRecordSize - 1, ' ');
  text += '\n';
  return text;
}

/// Is `text` a record that says `state` and a reason (put in `reason`, maybe empty)? Only
/// printable ASCII counts: the reason goes out as a ROS string.
bool reads_as(const std::string& text, const char* state, std::string& reason) {
  const std::string head = std::string(kPrefix) + state;
  if (text.size() != kRecordSize || text.back() != '\n' ||
      text.compare(0, head.size(), head) != 0 ||
      !std::all_of(text.begin(), text.end() - 1, [](char c) { return c >= ' ' && c <= '~'; })) {
    return false;
  }
  reason = text.substr(head.size(), text.find_last_not_of(" \n") + 1 - head.size());
  return true;
}

}  // namespace

StopRecord::~StopRecord() {
  if (fd_ >= 0) {
    ::close(fd_);  // releases the lock
  }
}

bool StopRecord::open(const std::string& path, std::string& error) {
  const auto fail = [&](const std::string& what) {
    error = what + " '" + path + "': " + std::strerror(errno);
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    return false;
  };
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      error = "cannot create the directory of '" + path + "': " + ec.message();
      return false;
    }
  }
  is_busy_ = false;
  constexpr int kFlags = O_RDWR | O_CLOEXEC | O_NOFOLLOW;
  fd_ = ::open(path.c_str(), kFlags);
  was_missing_ = fd_ < 0 && errno == ENOENT;
  if (was_missing_) {
    fd_ = ::open(path.c_str(), kFlags | O_CREAT, S_IRUSR | S_IWUSR);
  }
  if (fd_ < 0) {
    return fail("cannot open");
  }
  struct stat st {};
  if (::fstat(fd_, &st) != 0) {
    return fail("cannot stat");
  }
  if (!S_ISREG(st.st_mode)) {
    errno = EINVAL;
    return fail("not a regular file:");
  }
  if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
    is_busy_ = errno == EWOULDBLOCK;
    return fail("cannot lock");
  }
  std::array<char, kRecordSize + 1> buf{};
  const ssize_t n = ::pread(fd_, buf.data(), buf.size(), 0);
  if (n < 0) {
    return fail("cannot read");
  }
  const std::string text(buf.data(), static_cast<std::size_t>(n));
  was_stopped_ = text != record_for(kClear);
  was_running_ = reads_as(text, kRunning, reason_);
  const bool exited_stopped = !was_running_ && reads_as(text, kStopped, reason_);
  was_damaged_ = !was_missing_ && was_stopped_ && !was_running_ && !exited_stopped;
  return true;
}

bool StopRecord::mark_running(const std::string& reason) noexcept {
  return write(kRunning + reason);
}
bool StopRecord::mark_clear() noexcept { return write(kClear); }
bool StopRecord::mark_stopped(const std::string& reason) noexcept {
  return write(kStopped + reason);
}

bool StopRecord::write(const std::string& state) noexcept {
  if (fd_ < 0) {
    return false;
  }
  const std::string text = record_for(state);
  return ::pwrite(fd_, text.data(), text.size(), 0) == static_cast<ssize_t>(text.size()) &&
         ::ftruncate(fd_, static_cast<off_t>(text.size())) == 0 && ::fsync(fd_) == 0;
}

}  // namespace openral_safety_kernel
