// SPDX-License-Identifier: Apache-2.0

#include "openral_safety_kernel/output.hpp"

#include <array>
#include <csignal>
#include <cstddef>
#include <cstdio>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <sys/stat.h>

namespace openral_safety_kernel {

namespace {
constexpr std::array<int, 2> kOutputs{STDOUT_FILENO, STDERR_FILENO};
}  // namespace

bool never_block_on_output() noexcept {
  bool ok = std::signal(SIGPIPE, SIG_IGN) != SIG_ERR;
  for (const int fd : kOutputs) {
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      const int null = ::open("/dev/null", O_WRONLY | O_CLOEXEC);  // takes a free number: maybe 0
      if (null >= 0 && null != fd) {
        ok = ::dup2(null, fd) == fd && ok;
        ::close(null);
      }
      ok = null >= 0 && ok;
      continue;
    }
    const bool terminal = ::isatty(fd) == 1;
    if (!terminal && !S_ISFIFO(st.st_mode) && !S_ISSOCK(st.st_mode)) {
      continue;
    }
    std::array<char, 32> path{};
    std::snprintf(path.data(), path.size(), "/proc/self/fd/%d", fd);
    // Opening it again gives a file description of our own: the flag would else be shared
    // with everybody who holds this pipe or terminal.
    const int own = ::open(path.data(), O_WRONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC);
    if (own >= 0) {
      ok = ::dup2(own, fd) == fd && ok;
      ::close(own);
      continue;
    }
    const int flags = ::fcntl(fd, F_GETFL);
    ok = !terminal && flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 && ok;
  }
  return ok;
}

OutputReaders::OutputReaders() noexcept {
  for (std::size_t i = 0; i < watched_.size(); ++i) {
    const int fd = kOutputs[i];
    struct stat st {};
    watched_[i] = ::fstat(fd, &st) == 0 && (S_ISFIFO(st.st_mode) || ::isatty(fd) == 1);
  }
}

bool OutputReaders::reader_gone() const noexcept {
  for (std::size_t i = 0; i < watched_.size(); ++i) {
    pollfd output{kOutputs[i], 0, 0};  // a pipe says POLLERR, a terminal POLLHUP
    if (watched_[i] && ::poll(&output, 1, 0) == 1 && (output.revents & (POLLERR | POLLHUP)) != 0) {
      return true;
    }
  }
  return false;
}

}  // namespace openral_safety_kernel
