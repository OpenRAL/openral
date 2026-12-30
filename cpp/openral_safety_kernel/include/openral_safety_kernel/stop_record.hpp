// SPDX-License-Identifier: Apache-2.0
// Whether the last kernel on this robot ended stopped, kept in one small file.
//
// A restart is not a reset, so a new kernel must come up latched if the last one was.
// The record is marked "running" when a kernel configures and "clear" only when it exits
// cleanly and unlatched. A crash, a SIGKILL or a power cut therefore leaves "running",
// and a kernel that finds anything but an intact "clear" (nothing at all included)
// starts latched. Nothing is written when a stop latches: the file already says so, and
// the chunk path never touches it.

#pragma once

#include <string>
#include <vector>

namespace openral_safety_kernel {

class StopRecord {
public:
  StopRecord() = default;
  ~StopRecord();
  StopRecord(const StopRecord&) = delete;
  StopRecord& operator=(const StopRecord&) = delete;
  StopRecord(StopRecord&&) = delete;
  StopRecord& operator=(StopRecord&&) = delete;

  /// Open (creating it and its directory) and lock `path`, then read what the last kernel
  /// left. False with `error` when the file cannot be created, locked or read, or is deleted or
  /// replaced between open and lock three times in a row; may be tried again. The lock lasts until
  /// destruction.
  bool open(const std::string& path, std::string& error);
  bool is_open() const noexcept { return fd_ >= 0; }
  /// The last `open` failed because another running kernel holds the record.
  bool is_busy() const noexcept { return is_busy_; }

  /// Did the last kernel end stopped? True unless `open` read an intact "clear" record.
  bool was_stopped() const noexcept { return was_stopped_; }
  /// The stop it noted: at its exit, or, when it never exited (crash, power cut), at its start.
  /// "" when it noted none or left no record.
  const std::string& reason() const noexcept { return reason_; }
  /// It never exited: a crash, a SIGKILL or a power cut.
  bool was_running() const noexcept { return was_running_; }
  /// No record existed: a first start, or a lost file. The two cannot be told apart.
  bool was_missing() const noexcept { return was_missing_; }
  /// The record is none that a kernel writes: a torn write, or a file changed by hand.
  bool was_damaged() const noexcept { return was_damaged_; }

  /// Each writes the whole record and waits for the disk. False when it could not: the
  /// caller must stay stopped after a failed `mark_running` (an old "clear" may survive);
  /// a write of "clear" cut short reads as damaged, which starts the next kernel latched. `reason`:
  /// what stopped the robot, cut to the record's fixed size; `mark_running` takes the stop
  /// this kernel starts with, so that a crash before the reset does not lose it.
  bool mark_running(const std::string& reason) noexcept;
  bool mark_clear() noexcept;
  bool mark_stopped(const std::string& reason) noexcept;

private:
  bool write(const std::string& state) noexcept;

  int fd_{-1};
  bool was_stopped_{true};
  bool was_running_{false};
  bool was_missing_{false};
  bool was_damaged_{false};
  bool is_busy_{false};
  std::string reason_;
};

/// The records that match `pattern` (`*` only in the file name) and do not say "clear": this
/// robot's under its other name. One that cannot be read is among them; a missing one is not.
std::vector<std::string> records_not_clear(const std::string& pattern);

/// Is there a note at `path` of a deploy that did not end as planned? Its first line goes to
/// `text`, printable ASCII only; empty when there is a note that cannot be read.
bool note_exists(const std::string& path, std::string& text);

/// The stop record of the unit whose deploy left the note at `path`: `<record>` for
/// `<record>.<when>.unplanned`. Empty for any other file.
std::string unit_that_noted(const std::string& path);

/// Delete the record at `path`, for a person who reset the robot. Its own next kernel then finds
/// no record and starts latched, so this never hides a stop from it. False when that failed, when
/// a running kernel holds the record, or when another file has taken its name.
bool forget_record(const std::string& path);

}  // namespace openral_safety_kernel
