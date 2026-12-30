// SPDX-License-Identifier: Apache-2.0
// never_block_on_output() and OutputReaders on real pipes, terminals, sockets and files.

#include "openral_safety_kernel/output.hpp"

#include <array>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <fcntl.h>
#include <unistd.h>

#include <gtest/gtest.h>
#include <sys/socket.h>
#include <sys/stat.h>

namespace osk = openral_safety_kernel;

namespace {

// stderr is `fd` while this lives. A write that blocks ends the test by SIGALRM.
class StderrIs {
public:
  explicit StderrIs(int fd) : before_(::dup(STDERR_FILENO)) {
    ::dup2(fd, STDERR_FILENO);
    ::alarm(5);
  }
  ~StderrIs() {
    ::alarm(0);
    ::dup2(before_, STDERR_FILENO);
    ::close(before_);
    std::signal(SIGPIPE, SIG_DFL);
  }
  StderrIs(const StderrIs&) = delete;
  StderrIs& operator=(const StderrIs&) = delete;
  StderrIs(StderrIs&&) = delete;
  StderrIs& operator=(StderrIs&&) = delete;

private:
  int before_;
};

// Write until nothing more fits; the errno that ended it.
int write_until_refused() {
  const std::array<char, 4096> line{};
  for (int i = 0; i < 10000; ++i) {
    if (::write(STDERR_FILENO, line.data(), line.size()) < 0) {
      return errno;
    }
  }
  return 0;
}

bool blocks(int fd) { return (::fcntl(fd, F_GETFL) & O_NONBLOCK) == 0; }

TEST(NeverBlockOnOutput, AFullPipeLosesTheLineAndNobodyElseIsAffected) {
  std::array<int, 2> pipe{};
  ASSERT_EQ(::pipe(pipe.data()), 0);
  int refused = 0;
  {
    const StderrIs stderr_is(pipe[1]);
    ASSERT_TRUE(osk::never_block_on_output());
    refused = write_until_refused();
  }
  EXPECT_EQ(refused, EAGAIN);
  EXPECT_TRUE(blocks(pipe[1])) << "the other holders of the pipe keep their flags";
  ::close(pipe[0]);
  ::close(pipe[1]);
}

TEST(NeverBlockOnOutput, ATerminalNobodyReadsLosesTheLine) {
  const int master = ::posix_openpt(O_RDWR | O_NOCTTY);
  ASSERT_GE(master, 0);
  ASSERT_EQ(::grantpt(master), 0);
  ASSERT_EQ(::unlockpt(master), 0);
  const int terminal = ::open(::ptsname(master), O_RDWR | O_NOCTTY);
  ASSERT_GE(terminal, 0);
  int refused = 0;
  {
    const StderrIs stderr_is(terminal);
    ASSERT_TRUE(osk::never_block_on_output());
    refused = write_until_refused();
  }
  EXPECT_EQ(refused, EAGAIN);
  EXPECT_TRUE(blocks(terminal));
  ::close(terminal);
  ::close(master);
}

TEST(NeverBlockOnOutput, ASocketAsUnderSystemdLosesTheLine) {
  std::array<int, 2> pair{};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair.data()), 0);
  int refused = 0;
  {
    const StderrIs stderr_is(pair[1]);
    ASSERT_TRUE(osk::never_block_on_output());
    refused = write_until_refused();
  }
  EXPECT_EQ(refused, EAGAIN);
  ::close(pair[0]);
  ::close(pair[1]);
}

TEST(NeverBlockOnOutput, AReaderThatIsGoneDoesNotEndTheProcess) {
  std::array<int, 2> pipe{};
  ASSERT_EQ(::pipe(pipe.data()), 0);
  int refused = 0;
  {
    const StderrIs stderr_is(pipe[1]);
    ::close(pipe[0]);
    ASSERT_TRUE(osk::never_block_on_output());
    refused = write_until_refused();
  }
  EXPECT_EQ(refused, EPIPE);
  ::close(pipe[1]);
}

TEST(NeverBlockOnOutput, AFileStaysAsItIs) {
  std::FILE* const file = std::tmpfile();
  ASSERT_NE(file, nullptr);
  {
    const StderrIs stderr_is(::fileno(file));
    EXPECT_TRUE(osk::never_block_on_output());
    EXPECT_TRUE(blocks(STDERR_FILENO));
    EXPECT_EQ(::write(STDERR_FILENO, "x", 1), 1);
  }
  EXPECT_EQ(::lseek(::fileno(file), 0, SEEK_END), 1);
  std::fclose(file);
}

TEST(NeverBlockOnOutput, AClosedDescriptorIsNotTakenByTheNextFile) {
  const StderrIs stderr_is(STDOUT_FILENO);
  ASSERT_EQ(::close(STDERR_FILENO), 0);
  ASSERT_TRUE(osk::never_block_on_output());
  struct stat output {};
  struct stat null {};
  ASSERT_EQ(::fstat(STDERR_FILENO, &output), 0) << "the next open() would get the number";
  ASSERT_EQ(::stat("/dev/null", &null), 0);
  EXPECT_EQ(output.st_rdev, null.st_rdev);
  EXPECT_EQ(::write(STDERR_FILENO, "x", 1), 1);
}

TEST(OutputReaders, APipeWhoseReaderDiedIsSeen) {
  std::array<int, 2> pipe{};
  ASSERT_EQ(::pipe(pipe.data()), 0);
  bool before = true;
  bool full = true;
  bool after = false;
  {
    const StderrIs stderr_is(pipe[1]);
    ASSERT_TRUE(osk::never_block_on_output());
    const osk::OutputReaders readers;
    before = readers.reader_gone();
    write_until_refused();
    full = readers.reader_gone();
    ::close(pipe[0]);
    after = readers.reader_gone();
  }
  EXPECT_FALSE(before);
  EXPECT_FALSE(full) << "a reader that hangs is not gone";
  EXPECT_TRUE(after);
  ::close(pipe[1]);
}

TEST(OutputReaders, ATerminalThatWasClosedIsSeen) {
  const int master = ::posix_openpt(O_RDWR | O_NOCTTY);
  ASSERT_GE(master, 0);
  ASSERT_EQ(::grantpt(master), 0);
  ASSERT_EQ(::unlockpt(master), 0);
  const int terminal = ::open(::ptsname(master), O_RDWR | O_NOCTTY);
  ASSERT_GE(terminal, 0);
  bool before = true;
  bool after = false;
  {
    const StderrIs stderr_is(terminal);
    ASSERT_TRUE(osk::never_block_on_output());
    const osk::OutputReaders readers;
    before = readers.reader_gone();
    ::close(master);
    after = readers.reader_gone();
  }
  EXPECT_FALSE(before);
  EXPECT_TRUE(after);
  ::close(terminal);
}

TEST(OutputReaders, AFileDevNullAndASocketAreNotWatched) {
  std::array<int, 2> pair{};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair.data()), 0);
  std::FILE* const file = std::tmpfile();
  ASSERT_NE(file, nullptr);
  const int null = ::open("/dev/null", O_WRONLY);
  for (const int fd : {pair[1], ::fileno(file), null}) {
    bool gone = true;
    {
      const StderrIs stderr_is(fd);
      const osk::OutputReaders readers;
      if (fd == pair[1]) {
        ::close(pair[0]);
      }
      gone = readers.reader_gone();
    }
    EXPECT_FALSE(gone);
  }
  std::fclose(file);
  ::close(null);
  ::close(pair[1]);
}

}  // namespace
