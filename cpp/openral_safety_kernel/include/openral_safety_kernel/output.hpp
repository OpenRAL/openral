// SPDX-License-Identifier: Apache-2.0
// The kernel's stdout and stderr must never hold it up.

#pragma once

#include <array>

namespace openral_safety_kernel {

/// Make writing to stdout and stderr lose what does not fit instead of waiting for a reader.
///
/// They are normally a pipe that `ros2 launch` reads. A launch that hangs (Ctrl+S in its
/// terminal, a stalled ssh session) stops reading. After 64 KB the next log line then blocks
/// the kernel's only thread: no check, no heartbeat and no latch until somebody reads again.
///
/// Pipes and terminals get a non-blocking descriptor of their own, opened through
/// `/proc/self/fd`, so nobody who shares them is affected. A socket, or a pipe whose reader is
/// gone, cannot be opened again and is itself made non-blocking. Regular files stay as they
/// are. A gone reader no longer ends the process either (`SIGPIPE` is ignored). `/rosout` and
/// the ROS log files still get every line. A descriptor that is closed is opened on
/// `/dev/null`: else the next file or socket of the process would get its number, and the
/// console lines. Call before the first thread starts.
///
/// @return false if a descriptor can still block; it is then left as it was.
bool never_block_on_output() noexcept;

/// The pipes and terminals that stdout and stderr were when this was made.
///
/// Their reader is whoever started the process (`ros2 launch`, a terminal). It goes away only
/// when that one dies. A file, `/dev/null` and a socket (systemd's journal) say nothing about
/// it and are not watched.
class OutputReaders {
public:
  OutputReaders() noexcept;
  /// Whether the reader of one of them is gone. Never waits.
  bool reader_gone() const noexcept;

private:
  std::array<bool, 2> watched_{};
};

}  // namespace openral_safety_kernel
