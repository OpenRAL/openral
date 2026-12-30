// SPDX-License-Identifier: Apache-2.0
#include "openral_safety_kernel/stop_record.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <fnmatch.h>
#include <unistd.h>

#include <sys/file.h>
#include <sys/stat.h>

namespace openral_safety_kernel {

namespace {

constexpr std::size_t kRecordSize = 64;  // one write inside one disk sector
constexpr const char* kPrefix = "openral-stop-record 1 ";
constexpr const char* kClear = "clear";
constexpr const char* kStopped = "stopped ";        // then the reason
constexpr const char* kRunning = "running ";        // then the stop it started with, if any
constexpr std::size_t kTextSize = kRecordSize - 2;  // then a space and the state's initial
constexpr int kOpenTries = 3;                       // each one lost to a reset that deletes it

/// The one byte sequence that means `state`: fixed size, space-padded, and as the last byte the
/// state's initial again. A write that the disk cut short leaves the old one there, so it reads
/// as damaged and never as "clear".
std::string record_for(const std::string& state) {
  std::string text = (kPrefix + state).substr(0, kTextSize);
  text.resize(kTextSize + 1, ' ');
  text += state.front();
  return text;
}

/// Is `text` a record that says `state` and a reason (put in `reason`, maybe empty)? Only
/// printable ASCII counts: the reason goes out as a ROS string.
bool reads_as(const std::string& text, const char* state, std::string& reason) {
  const std::string head = std::string(kPrefix) + state;
  if (text.compare(0, head.size(), head) != 0 || text.size() != kRecordSize) {
    return false;
  }
  const std::string noted = text.substr(head.size(), kTextSize - head.size());
  if (text != record_for(state + noted) ||
      !std::all_of(noted.begin(), noted.end(), [](char c) { return c >= ' ' && c <= '~'; })) {
    return false;
  }
  reason = noted.substr(0, noted.find_last_not_of(' ') + 1);  // all spaces: npos + 1, empty
  return true;
}

/// What the record at `fd` holds, one byte more than a record at most. False: cannot be read.
bool read_record(int fd, std::string& text) {
  std::array<char, kRecordSize + 1> buf{};
  const ssize_t n = ::pread(fd, buf.data(), buf.size(), 0);
  text.assign(buf.data(), n < 0 ? 0 : static_cast<std::size_t>(n));
  return n >= 0;
}

/// Lock the record at `fd`, and make sure that it still is the file called `path`: a reset under
/// this robot's other name may delete it between the open and the lock. False with errno, ESTALE
/// when it is not that file any more.
bool lock_named(int fd, const std::string& path) {
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    return false;
  }
  struct stat opened {};
  struct stat named {};
  if (::fstat(fd, &opened) != 0) {
    return false;
  }
  if (::lstat(path.c_str(), &named) != 0 || opened.st_dev != named.st_dev ||
      opened.st_ino != named.st_ino) {
    errno = ESTALE;
    return false;
  }
  return true;
}

/// A file descriptor that closes itself.
class Fd {
public:
  Fd(const std::string& path, int flags) : fd_(::open(path.c_str(), flags | O_CLOEXEC)) {}
  ~Fd() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  Fd(Fd&&) = delete;
  Fd& operator=(Fd&&) = delete;
  int get() const noexcept { return fd_; }

private:
  int fd_;
};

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
  for (int tries_left = kOpenTries;;) {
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
    if (lock_named(fd_, path)) {
      break;
    }
    is_busy_ = errno == EWOULDBLOCK;
    if (errno != ESTALE || --tries_left == 0) {
      return fail("cannot lock");
    }
    ::close(fd_);  // deleted or replaced meanwhile: open what has the name now
  }
  std::string text;
  if (!read_record(fd_, text)) {
    return fail("cannot read");
  }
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

std::vector<std::string> records_not_clear(const std::string& pattern) {
  const std::filesystem::path wanted(pattern);
  const std::string name = wanted.filename().string();
  std::vector<std::string> found;
  std::error_code ec;
  std::filesystem::directory_iterator it(wanted.has_parent_path() ? wanted.parent_path() : ".", ec);
  for (; !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
    if (::fnmatch(name.c_str(), it->path().filename().c_str(), 0) != 0) {
      continue;
    }
    const Fd record(it->path().string(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    std::string text;
    if (record.get() < 0 || !read_record(record.get(), text) || text != record_for(kClear)) {
      found.push_back(it->path().string());
    }
  }
  if (ec && ec != std::errc::no_such_file_or_directory) {
    found.push_back(pattern);
  }
  return found;
}

bool note_exists(const std::string& path, std::string& text) {
  constexpr std::size_t kMaxNote = 200;
  text.clear();
  const Fd note(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  if (note.get() < 0) {
    return errno != ENOENT;
  }
  std::array<char, kMaxNote> buf{};
  const ssize_t n = ::pread(note.get(), buf.data(), buf.size(), 0);
  text.assign(buf.data(), n < 0 ? 0 : static_cast<std::size_t>(n));
  text.resize(std::min(text.find('\n'), text.size()));
  std::replace_if(text.begin(), text.end(), [](char c) { return c < ' ' || c > '~'; }, '?');
  return true;
}

std::string unit_that_noted(const std::string& path) {
  constexpr std::string_view kEnd = ".unplanned";
  constexpr std::string_view kRecord = ".stop";
  if (path.size() < kEnd.size() ||
      path.compare(path.size() - kEnd.size(), kEnd.size(), kEnd) != 0) {
    return "";
  }
  const std::size_t at = path.rfind(std::string(kRecord) + ".");
  return at == std::string::npos ? "" : path.substr(0, at + kRecord.size());
}

bool forget_record(const std::string& path) {
  const Fd record(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  if (record.get() < 0 || !lock_named(record.get(), path)) {
    return errno == ENOENT;
  }
  return ::unlink(path.c_str()) == 0;
}

}  // namespace openral_safety_kernel
