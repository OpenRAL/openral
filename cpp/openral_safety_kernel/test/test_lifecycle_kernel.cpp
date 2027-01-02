// SPDX-License-Identifier: Apache-2.0
// gtest unit coverage for SafetyKernelLifecycleNode.
// Exercises lifecycle transitions, fault-latch behaviour, and the
// /openral/estop_reset cooldown semantics WITHOUT requiring a running
// ROS graph — we just drive the lifecycle callbacks directly.

#include "openral_safety_kernel/lifecycle_kernel.hpp"
#include "openral_safety_kernel/stop_record.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <rcutils/logging.h>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/syscall.h>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <lifecycle_msgs/msg/state.hpp>
#include <openral_msgs/msg/action_chunk.hpp>
#include <openral_msgs/msg/attached_collision_object.hpp>
#include <openral_msgs/msg/attached_collision_primitive.hpp>
#include <openral_msgs/msg/failure_trigger.hpp>
#include <openral_msgs/msg/occupancy_voxels.hpp>
#include <openral_msgs/msg/safety_status.hpp>
#include <openral_msgs/msg/tracked_object.hpp>
#include <openral_msgs/msg/world_state_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "own_graph.hpp"
#include "provider_test_prefix.hpp"
#include "recorder_log.hpp"

// #349 review F: the workspace brake's decision must not allocate. Allocations are
// counted on the calling thread only, and only while the kernel's
// `workspace_brake_probe` has armed the count around that decision (DDS threads
// allocate concurrently and are not the kernel's). Routed to malloc/free.
namespace {
thread_local bool t_count_allocs = false;
std::atomic<std::uint64_t> g_brake_allocs{0};
std::atomic<std::uint64_t> g_brake_decisions{0};
void* counted_alloc(std::size_t size) {
  if (t_count_allocs) {
    g_brake_allocs.fetch_add(1, std::memory_order_relaxed);
  }
  void* p = std::malloc(size == 0 ? 1 : size);
  if (p == nullptr) {
    throw std::bad_alloc{};
  }
  return p;
}
void brake_probe(bool arm) {
  t_count_allocs = arm;
  if (arm) {
    g_brake_decisions.fetch_add(1, std::memory_order_relaxed);
  }
}
}  // namespace

void* operator new(std::size_t size) { return counted_alloc(size); }
void* operator new[](std::size_t size) { return counted_alloc(size); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace osk = openral_safety_kernel;

namespace {

class LifecycleKernelTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Isolate this process from every other DDS participant on the host
    // (#222). The kernel subscribes to /openral/estop (global); nothing else
    // pins a domain, and a concurrent `openral deploy sim` on the default
    // domain once asserted an E-stop and latched the node under test.
    // Measured 19/20 pass on the shared domain with that sim live, 20/20
    // with discovery off.
    //
    // OFF is stronger than a per-process ROS_DOMAIN_ID: every node these
    // tests need lives in this process, so OFF removes the domain-uniqueness
    // gamble entirely. Overwrites a caller's value on purpose — a test that
    // can be contaminated by the environment is the defect, not the
    // environment.
    init_own_graph();
  }
  void TearDown() override { rclcpp::shutdown(); }

  /// Minimal envelope parameter overrides for a 3-DoF toy robot. Mirrors
  /// what `openral_safety.envelope_loader.kernel_params_from_envelope`
  /// would emit for a robot.yaml describing the same envelope.
  std::vector<rclcpp::Parameter> minimal_envelope_params() {
    return {
        rclcpp::Parameter("n_dof", std::int64_t{3}),
        rclcpp::Parameter("robot_name", std::string{"toy"}),
        rclcpp::Parameter("joint_position_min", std::vector<double>{-1.0, -1.0, -1.0}),
        rclcpp::Parameter("joint_position_max", std::vector<double>{1.0, 1.0, 1.0}),
        rclcpp::Parameter("joint_velocity_max", std::vector<double>{3.15, 3.15, 3.15}),
        rclcpp::Parameter("joint_torque_max", std::vector<double>{5.0, 5.0, 5.0}),
        rclcpp::Parameter("max_ee_speed_m_s", 0.5),
        rclcpp::Parameter("max_ee_accel_m_s2", 2.0),
        rclcpp::Parameter("max_force_n", 10.0),
        rclcpp::Parameter("max_torque_nm", 3.0),
        rclcpp::Parameter("contact_force_threshold_n", 5.0),
        rclcpp::Parameter("deadman_required", false),
    };
  }
};

/// While one exists, it runs `what` between each open of the file `path` and its lock.
struct BeforeLock {
  BeforeLock(std::string path_, std::function<void()> what_)
      : path(std::move(path_)), what(std::move(what_)) {
    active = this;
  }
  ~BeforeLock() { active = nullptr; }
  BeforeLock(const BeforeLock&) = delete;
  BeforeLock& operator=(const BeforeLock&) = delete;
  std::string path;
  std::function<void()> what;
  static inline std::atomic<BeforeLock*> active{nullptr};
};

}  // namespace

/// The kernel's calls end here, not in the C library: the real lock, after `BeforeLock`.
extern "C" int flock(int fd, int operation) noexcept {
  if (const BeforeLock* before = BeforeLock::active; before != nullptr) {
    std::error_code ec;
    if (std::filesystem::read_symlink("/proc/self/fd/" + std::to_string(fd), ec) == before->path) {
      before->what();
    }
  }
  return static_cast<int>(::syscall(SYS_flock, fd, operation));
}

// ── A stop outlives the kernel that latched it ──────────────────────────────
// A restart is not a reset: the latch is kept across cleanup, and across processes in
// `stop_record_file`. The record says "clear" only after a clean, unlatched exit, so a
// crash, a power cut, a lost file and a damaged file all come up latched.
namespace {

using KernelNode = osk::SafetyKernelLifecycleNode;
constexpr auto kOk = KernelNode::CallbackReturn::SUCCESS;

rclcpp_lifecycle::State lifecycle_state(std::uint8_t id) { return {id, "s"}; }

// ROS never activates a kernel whose configure was refused; a test that calls the transitions
// itself does, and must read the refusal instead of ending in a crash.
TEST_F(LifecycleKernelTest, AKernelThatWasNotConfiguredRefusesToActivateAndDeactivate) {
  using State = lifecycle_msgs::msg::State;
  constexpr auto kFailure = KernelNode::CallbackReturn::FAILURE;
  auto params = minimal_envelope_params();
  params.emplace_back("estop_reset_cooldown_s", 0.0);  // refused
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(params);
  KernelNode node("kernel_not_configured", opts);
  EXPECT_EQ(node.on_activate(lifecycle_state(State::PRIMARY_STATE_INACTIVE)), kFailure);
  EXPECT_EQ(node.on_deactivate(lifecycle_state(State::PRIMARY_STATE_ACTIVE)), kFailure);

  ASSERT_EQ(node.on_configure(lifecycle_state(State::PRIMARY_STATE_UNCONFIGURED)), kFailure);
  EXPECT_EQ(node.on_activate(lifecycle_state(State::PRIMARY_STATE_INACTIVE)), kFailure);
  EXPECT_EQ(node.on_deactivate(lifecycle_state(State::PRIMARY_STATE_ACTIVE)), kFailure);
}

class StopRecordTest : public LifecycleKernelTest {
protected:
  void SetUp() override {
    LifecycleKernelTest::SetUp();
    dir_ = std::filesystem::path(::testing::TempDir()) /
           ("stop_record_" + std::to_string(::getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::remove_all(dir_);
    path_ = (dir_ / "robot.stop").string();
  }
  void TearDown() override {
    std::filesystem::remove_all(dir_);
    LifecycleKernelTest::TearDown();
  }

  std::shared_ptr<KernelNode> kernel(double cooldown_s = 0.2, const std::string& others = "",
                                     const std::vector<std::string>& unplanned = {}) {
    auto params = minimal_envelope_params();
    params.emplace_back("unplanned_end_records", unplanned);
    params.emplace_back("other_stop_records", others);
    params.emplace_back("estop_reset_cooldown_s", cooldown_s);
    params.emplace_back("stop_record_file", path_);
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(params);
    return std::make_shared<KernelNode>("kernel_stop_record_" + std::to_string(n_++), opts);
  }
  static bool up(KernelNode& node) {
    using State = lifecycle_msgs::msg::State;
    return node.on_configure(lifecycle_state(State::PRIMARY_STATE_UNCONFIGURED)) == kOk &&
           node.on_activate(lifecycle_state(State::PRIMARY_STATE_INACTIVE)) == kOk;
  }
  static void down(KernelNode& node) {  // what main() runs on SIGINT, from active
    node.on_shutdown(lifecycle_state(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE));
  }
  void write_record(const std::string& text) {
    std::filesystem::create_directories(dir_);
    std::ofstream(path_, std::ios::binary | std::ios::trunc) << text;
  }

  /// The record that says `state`, as it is on disk: 64 bytes, the last one its initial again.
  static std::string record_text(const std::string& state) {
    std::string text = "openral-stop-record 1 " + state;
    text.resize(63, ' ');
    return text + state.front();
  }
  static std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  }

  /// Publish one foreign /openral/estop and spin until the kernel has latched.
  static void stop(const std::shared_ptr<KernelNode>& node) {
    rclcpp::Node helper("stop_record_estop_helper");
    auto pub = helper.create_publisher<std_msgs::msg::Empty>(
        "/openral/estop", rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node->get_node_base_interface());
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!node->fault_latched() && std::chrono::steady_clock::now() < until) {
      pub->publish(std_msgs::msg::Empty());
      exec.spin_some(std::chrono::milliseconds(20));
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    exec.remove_node(node->get_node_base_interface());
  }
  /// Publish candidate chunks until the latched kernel has dropped one.
  static void drop_a_chunk(const std::shared_ptr<KernelNode>& node) {
    rclcpp::Node helper("stop_record_chunk_helper");
    auto pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
        "/openral/candidate_action", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node->get_node_base_interface());
    const auto before = node->chunks_dropped();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (node->chunks_dropped() == before && std::chrono::steady_clock::now() < until) {
      pub->publish(openral_msgs::msg::ActionChunk());
      exec.spin_some(std::chrono::milliseconds(20));
    }
    exec.remove_node(node->get_node_base_interface());
    EXPECT_GT(node->chunks_dropped(), before);
  }
  /// From now on a write past `bytes` of a file fails, as on a full disk; until destruction.
  class DiskLimit {
  public:
    explicit DiskLimit(rlim_t bytes) : handler_(std::signal(SIGXFSZ, SIG_IGN)) {
      EXPECT_EQ(::getrlimit(RLIMIT_FSIZE, &before_), 0);
      const rlimit now{bytes, before_.rlim_max};
      EXPECT_EQ(::setrlimit(RLIMIT_FSIZE, &now), 0);
    }
    ~DiskLimit() {
      EXPECT_EQ(::setrlimit(RLIMIT_FSIZE, &before_), 0);
      std::signal(SIGXFSZ, handler_);
    }
    DiskLimit(const DiskLimit&) = delete;
    DiskLimit& operator=(const DiskLimit&) = delete;

  private:
    rlimit before_{};
    void (*handler_)(int);
  };

  static std_srvs::srv::Trigger::Response reset(const std::shared_ptr<KernelNode>& node,
                                                bool disk_is_full = false) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the default cooldown
    rclcpp::Node helper("stop_record_reset_helper");
    auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node->get_node_base_interface());
    exec.add_node(helper.get_node_base_interface());
    EXPECT_TRUE(client->wait_for_service(std::chrono::seconds(3)));
    std::optional<DiskLimit> full;
    if (disk_is_full) {
      full.emplace(0);
    }
    auto future = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    EXPECT_EQ(exec.spin_until_future_complete(future, std::chrono::seconds(3)),
              rclcpp::FutureReturnCode::SUCCESS);
    exec.remove_node(node->get_node_base_interface());
    return *future.get();
  }

  /// The latched status a node that starts now reads.
  static openral_msgs::msg::SafetyStatus status_of(const std::shared_ptr<KernelNode>& node) {
    rclcpp::Node helper("stop_record_status_helper");
    std::optional<openral_msgs::msg::SafetyStatus> got;
    auto sub = helper.create_subscription<openral_msgs::msg::SafetyStatus>(
        "/openral/safety_status", rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(),
        [&got](const openral_msgs::msg::SafetyStatus& msg) { got = msg; });
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node->get_node_base_interface());
    exec.add_node(helper.get_node_base_interface());
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!got && std::chrono::steady_clock::now() < until) {
      exec.spin_some(std::chrono::milliseconds(20));
    }
    exec.remove_node(node->get_node_base_interface());
    EXPECT_TRUE(got.has_value()) << "no safety status";
    return got.value_or(openral_msgs::msg::SafetyStatus{});
  }

  std::filesystem::path dir_;
  std::string path_;
  int n_{0};
};

}  // namespace

TEST_F(StopRecordTest, ALatchedStopSurvivesACleanupWithItsCooldown) {
  using State = lifecycle_msgs::msg::State;
  auto params = minimal_envelope_params();  // no record file: the process itself remembers
  params.emplace_back("estop_reset_cooldown_s", 60.0);
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(params);
  auto node = std::make_shared<KernelNode>("kernel_latch_kept", opts);
  ASSERT_TRUE(up(*node));
  stop(node);
  ASSERT_TRUE(node->fault_latched());
  node->on_deactivate(lifecycle_state(State::PRIMARY_STATE_ACTIVE));
  node->on_cleanup(lifecycle_state(State::PRIMARY_STATE_INACTIVE));
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(node->fault_latched()) << "a lifecycle restart is not a reset";
  const auto answer = reset(node);
  EXPECT_FALSE(answer.success) << "the cooldown still runs: " << answer.message;
  EXPECT_TRUE(node->fault_latched());
  down(*node);
}

// The kernel ended cleanly each time; only the deploy's own note says that a part of it crashed.
TEST_F(StopRecordTest, ADeployThatDidNotEndAsPlannedStartsTheNextKernelStoppedUntilTheReset) {
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  down(*node);
  const std::string clear = record_text("clear");
  const auto other = [&](const char* name) { return (dir_ / name).string(); };
  std::ofstream(other("robot@A2.stop")) << clear;
  struct Case {
    std::string note, text, shown;
  };
  const std::vector<Case> cases = {
      {path_ + ".17.unplanned", "the skill runner exited -11\n", "the skill runner exited -11"},
      {path_ + ".18.unplanned", "", "nothing readable"},
      {path_ + ".19.unplanned", "a \x07 bell\nmore", "a ? bell"},
      {other("robot@A2.stop.20.unplanned"), "the launch was killed\n", "the launch was killed"},
  };
  for (const auto& [note, text, shown] : cases) {
    ASSERT_EQ(read_text(path_), clear);
    std::ofstream(note) << text;
    for (int start = 0; start < 2; ++start) {  // it holds until the reset, not for one start
      node = kernel(0.2, "", {note});
      ASSERT_TRUE(up(*node));
      ASSERT_TRUE(node->fault_latched()) << shown;
      EXPECT_FALSE(status_of(node).never_stopped);
      const auto detail = status_of(node).detail;
      EXPECT_NE(detail.find("did not end as planned: "), std::string::npos) << detail;
      EXPECT_NE(detail.find(shown), std::string::npos) << detail;
      EXPECT_TRUE(std::filesystem::exists(note));
      if (start == 1) {
        ASSERT_TRUE(reset(node).success);
      }
      down(*node);
    }
    EXPECT_FALSE(std::filesystem::exists(note)) << "the person has looked";
    node = kernel(0.2, "", {note});
    ASSERT_TRUE(up(*node));
    EXPECT_FALSE(node->fault_latched());
    down(*node);
  }
  EXPECT_FALSE(std::filesystem::exists(other("robot@A2.stop")))
      << "that robot may be another one: its own next start is a first one, stopped";
}

TEST_F(StopRecordTest, TheFirstOfSeveralUnplannedEndsIsShownAndAllAreReset) {
  write_record(record_text("clear"));
  std::vector<std::string> notes;
  for (const char* text : {"the deadman exited -11", "it was killed", ""}) {
    notes.push_back(path_ + "." + std::to_string(17 + notes.size()) + ".unplanned");
    std::ofstream(notes.back()) << text;
  }
  auto node = kernel(0.2, "", notes);
  ASSERT_TRUE(up(*node));
  const auto detail = status_of(node).detail;
  EXPECT_NE(detail.find("a deploy did not end as planned: the deadman exited -11 (and 2 later)"),
            std::string::npos)
      << detail;
  ASSERT_TRUE(reset(node).success);
  for (const std::string& note : notes) {
    EXPECT_FALSE(std::filesystem::exists(note));
  }
  down(*node);
}

// Two kernels may run under two names; the reset of one must not take the other's note away.
TEST_F(StopRecordTest, TheNoteOfADeployThatStillRunsIsNotDeleted) {
  const std::string note = path_ + ".17.unplanned";
  write_record(record_text("clear"));
  std::ofstream(note) << "it runs\n";
  const int fd = ::open(note.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_EQ(::flock(fd, LOCK_EX | LOCK_NB), 0);
  auto node = kernel(0.2, "", {note});
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(reset(node).success);
  EXPECT_FALSE(node->fault_latched());
  EXPECT_TRUE(std::filesystem::exists(note));
  ::close(fd);
  down(*node);
}

TEST_F(StopRecordTest, OnlyACleanUnlatchedExitComesUpUnlatched) {
  // First start on this machine: no record, so nothing says the robot was not stopped.
  auto first = kernel();
  ASSERT_TRUE(up(*first));
  EXPECT_TRUE(first->fault_latched()) << "no record";
  EXPECT_FALSE(status_of(first).never_stopped);
  EXPECT_TRUE(reset(first).success);
  EXPECT_FALSE(first->fault_latched());
  down(*first);
  first.reset();

  auto clean = kernel();
  ASSERT_TRUE(up(*clean));
  EXPECT_FALSE(clean->fault_latched()) << "the last kernel exited cleanly, unlatched";
  EXPECT_TRUE(status_of(clean).never_stopped);
  clean.reset();  // no shutdown callback: what a crash or a SIGKILL leaves behind

  auto crashed = kernel();
  ASSERT_TRUE(up(*crashed));
  EXPECT_TRUE(crashed->fault_latched()) << "the last kernel never exited cleanly";
  EXPECT_EQ(status_of(crashed).detail.find("started stopped"), std::string::npos)
      << status_of(crashed).detail;
  EXPECT_TRUE(reset(crashed).success);
  stop(crashed);
  ASSERT_TRUE(crashed->fault_latched());
  down(*crashed);
  crashed.reset();

  auto stopped = kernel();
  ASSERT_TRUE(up(*stopped));
  EXPECT_TRUE(stopped->fault_latched()) << "the last kernel exited latched";
  EXPECT_FALSE(status_of(stopped).never_stopped);
  EXPECT_NE(status_of(stopped).detail.find("external_estop"), std::string::npos);
  down(*stopped);
}

// The operator reads why the robot was stopped, not that the last kernel was a restart too:
// after any number of restarts, chunks dropped in between, and a crash before the reset.
TEST_F(StopRecordTest, AStopThatWaitsUnreadWhenTheKernelEndsIsRecorded) {
  write_record(record_text("clear"));
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_FALSE(node->fault_latched());
  auto button = std::make_shared<rclcpp::Node>("button");
  auto pub = button->create_publisher<std_msgs::msg::Empty>(
      "/openral/estop", rclcpp::QoS(rclcpp::KeepLast(10)).reliable());
  for (int i = 0; i < 500 && pub->get_subscription_count() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  pub->publish(std_msgs::msg::Empty());
  ASSERT_TRUE(pub->wait_for_all_acked(std::chrono::seconds(5)));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  rclcpp::shutdown();  // the Ctrl-C that ends spin(): nothing reads the stop any more
  down(*node);
  EXPECT_TRUE(node->fault_latched());
  EXPECT_EQ(read_text(path_).rfind("openral-stop-record 1 stopped", 0), 0U) << read_text(path_);
}

TEST_F(StopRecordTest, TheFirstReasonSurvivesEveryRestartUntilTheReset) {
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  stop(node);
  drop_a_chunk(node);  // "estop_latched" is not what stopped it
  down(*node);
  for (int restart = 0; restart < 4; ++restart) {
    node = kernel();
    ASSERT_TRUE(up(*node));
    const auto detail = status_of(node).detail;
    EXPECT_NE(detail.find("external_estop"), std::string::npos) << restart << ": " << detail;
    EXPECT_EQ(std::filesystem::file_size(path_), 64U);
    if (restart != 1) {  // the second one crashes
      down(*node);
    }
  }
  node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  node = kernel();  // a crash after the reset: the old stop is over
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(node->fault_latched());
  EXPECT_EQ(status_of(node).detail.find("external_estop"), std::string::npos)
      << status_of(node).detail;
  down(*node);
}

// The same arm, stopped when it ran with its serial and then started without it. Which record is
// newer says nothing: the clock may have been set back in between.
TEST_F(StopRecordTest, AStopUnderAnotherNameCountsUntilTheReset) {
  const std::string own = path_;
  const std::string other = (dir_ / "robot@A1.stop").string();
  const std::string others = (dir_ / "robot@*.stop").string();
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  down(*node);
  path_ = other;
  node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  stop(node);
  down(*node);
  node.reset();
  std::filesystem::last_write_time(own,
                                   std::filesystem::last_write_time(other) + std::chrono::hours(1));

  path_ = own;
  for (int start = 0; start < 2; ++start) {
    node = kernel(0.2, others);
    ASSERT_TRUE(up(*node));
    EXPECT_TRUE(node->fault_latched()) << "not reset since, start " << start;
    EXPECT_FALSE(status_of(node).never_stopped);
    if (start == 0) {
      EXPECT_NE(status_of(node).detail.find("robot@A1.stop"), std::string::npos)
          << status_of(node).detail;
      down(*node);
    }
  }
  EXPECT_TRUE(reset(node).success);
  down(*node);
  node = kernel(0.2, others);
  ASSERT_TRUE(up(*node));
  EXPECT_FALSE(node->fault_latched()) << "one reset is enough";
  down(*node);

  path_ = other;  // a reset under one name never frees the other
  node = kernel();
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(node->fault_latched());
  down(*node);
}

// The kernel of the other name is still there when this one starts, and stops only later.
TEST_F(StopRecordTest, AKernelStillRunningUnderAnotherNameCountsToo) {
  const std::string own = path_;
  const std::string others = (dir_ / "robot@*.stop").string();
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  down(*node);
  path_ = (dir_ / "robot@A1.stop").string();
  auto other = kernel();
  ASSERT_TRUE(up(*other));
  ASSERT_TRUE(reset(other).success);

  path_ = own;
  node = kernel(0.2, others);
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(node->fault_latched());
  stop(other);
  down(*other);
  other.reset();
  down(*node);
  node = kernel(0.2, others);
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(node->fault_latched());
  down(*node);
}

// A reset leaves the record of a running kernel alone, or that one's stop would go unrecorded.
TEST_F(StopRecordTest, AResetKeepsTheRecordOfARunningKernel) {
  const std::string own = path_;
  path_ = (dir_ / "robot@A1.stop").string();
  const std::string others = path_;
  {
    osk::StopRecord running;
    std::string error;
    ASSERT_TRUE(running.open(others, error)) << error;
    ASSERT_TRUE(running.mark_running(""));
    path_ = own;
    auto node = kernel(0.2, others);
    ASSERT_TRUE(up(*node));
    EXPECT_TRUE(reset(node).success) << "never a robot that cannot be reset";
    EXPECT_FALSE(node->fault_latched());
    down(*node);
    ASSERT_TRUE(running.mark_stopped("external_estop"));
  }
  auto next = kernel(0.2, others);
  ASSERT_TRUE(up(*next));
  EXPECT_TRUE(next->fault_latched());
  down(*next);
}

// A disk that takes only the first bytes of a record must never leave a valid "clear".
TEST_F(StopRecordTest, AClearCutShortIsNotClear) {
  for (const std::string state : {"", "external_estop", "stopped"}) {
    for (rlim_t bytes = 0; bytes < 64; ++bytes) {
      std::string error;
      {
        osk::StopRecord record;
        ASSERT_TRUE(record.open(path_, error)) << error;
        ASSERT_TRUE(state == "stopped" ? record.mark_stopped(state) : record.mark_running(state));
        bool is_written = true;
        {
          const DiskLimit full(bytes);
          is_written = record.mark_clear();
        }
        ASSERT_FALSE(is_written) << bytes;
      }
      osk::StopRecord next;
      ASSERT_TRUE(next.open(path_, error)) << error;
      EXPECT_TRUE(next.was_stopped()) << bytes << " bytes over '" << state << "'";
    }
  }
}

TEST_F(StopRecordTest, EveryResetNeedsAWritableRecord) {
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(reset(node).success);
  stop(node);
  const auto answer = reset(node, true);
  EXPECT_FALSE(answer.success) << "the disk failed after the first reset";
  EXPECT_NE(answer.message.find(path_), std::string::npos) << answer.message;
  EXPECT_TRUE(node->fault_latched());
  EXPECT_TRUE(reset(node).success) << "the disk takes writes again";
  down(*node);
}

TEST_F(StopRecordTest, ADamagedRecordComesUpLatched) {
  auto donor = kernel();
  ASSERT_TRUE(up(*donor));
  ASSERT_TRUE(reset(donor).success);
  down(*donor);
  donor.reset();
  std::ifstream in(path_, std::ios::binary);
  const std::string clear{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  ASSERT_FALSE(clear.empty());
  std::string flipped = clear;
  flipped[clear.size() / 2] = '#';
  const std::vector<std::string> damaged{
      "",
      "clear",
      clear.substr(0, clear.size() - 1),
      clear + clear,
      flipped,
      "openral-stop-record 1 stopped \xff" + std::string(32, ' ') + "s",
      "openral-stop-record 1 running " + std::string(32, '\0') + " r",
      "openral-stop-record 1 running" + std::string(34, ' ') + "c",
      std::string(clear.size(), '\0')};
  for (const auto& text : damaged) {
    write_record(text);
    auto node = kernel();
    ASSERT_TRUE(up(*node));
    EXPECT_TRUE(node->fault_latched()) << "record: '" << text << "'";
    EXPECT_NE(status_of(node).detail.find("damaged"), std::string::npos) << status_of(node).detail;
    down(*node);
  }
  write_record(clear);
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  EXPECT_FALSE(node->fault_latched()) << "the undamaged record still reads clear";
  down(*node);
}

TEST_F(StopRecordTest, ARestoredLatchWaitsForTheCooldown) {
  auto node = kernel(60.0);
  ASSERT_TRUE(up(*node));
  ASSERT_TRUE(node->fault_latched());
  EXPECT_FALSE(reset(node).success);
  EXPECT_TRUE(node->fault_latched());
  down(*node);
}

// A kernel started by hand on a real robot (`hal_mode` unset counts as real) without a record
// file cannot know how the last one ended, so it does not claim to. A sim starts a new world.
TEST_F(StopRecordTest, WithoutARecordOnlyASimSaysNeverStopped) {
  for (const char* mode : {"", "real", "sim"}) {
    auto params = minimal_envelope_params();
    if (*mode != '\0') {
      params.emplace_back("hal_mode", std::string(mode));
    }
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(params);
    auto node = std::make_shared<KernelNode>("kernel_no_record_" + std::to_string(n_++), opts);
    ASSERT_TRUE(up(*node));
    EXPECT_FALSE(node->fault_latched());
    EXPECT_EQ(status_of(node).never_stopped, std::string(mode) == "sim") << "mode '" << mode << "'";
    down(*node);
  }
}

// A full or read-only disk: the kernel is up, so the operator reads why it is stopped, but
// nothing releases it while a stop could not be remembered. No restart once it is repaired.
TEST_F(StopRecordTest, ARecordTheKernelCannotKeepStaysStoppedUntilItCan) {
  write_record("");
  const auto folder = path_;  // a file where the record's folder should be: root cannot either
  path_ += "/robot.stop";
  auto node = kernel();
  ASSERT_TRUE(up(*node));
  EXPECT_TRUE(node->fault_latched());
  const auto status = status_of(node);
  EXPECT_TRUE(status.latched);
  EXPECT_FALSE(status.never_stopped);
  EXPECT_NE(status.detail.find(path_), std::string::npos) << status.detail;
  auto answer = reset(node);
  EXPECT_FALSE(answer.success) << "a stop after this reset would be forgotten";
  EXPECT_NE(answer.message.find(path_), std::string::npos) << answer.message;
  EXPECT_TRUE(node->fault_latched());

  std::filesystem::remove(folder);  // the operator repairs the disk
  answer = reset(node);
  EXPECT_TRUE(answer.success) << answer.message;
  EXPECT_FALSE(node->fault_latched());
  node.reset();  // a crash: the reset put "running" on disk
  auto next = kernel();
  ASSERT_TRUE(up(*next));
  EXPECT_TRUE(next->fault_latched());
  down(*next);
}

// The disk fills between two runs: the old "clear" is still there and cannot be replaced.
TEST_F(StopRecordTest, AnOldClearThatCannotBeReplacedIsNotBelieved) {
  auto donor = kernel();
  ASSERT_TRUE(up(*donor));
  ASSERT_TRUE(reset(donor).success);
  down(*donor);
  donor.reset();

  auto node = kernel();
  bool is_up = false;
  {
    const DiskLimit full(0);
    is_up = up(*node);
  }
  ASSERT_TRUE(is_up);
  EXPECT_TRUE(node->fault_latched());
  EXPECT_NE(status_of(node).detail.find("cannot be written"), std::string::npos)
      << status_of(node).detail;
  EXPECT_TRUE(reset(node).success) << "the disk takes writes again";
  down(*node);
}

TEST_F(StopRecordTest, TwoKernelsNeverShareARecord) {
  using State = lifecycle_msgs::msg::State;
  auto one = kernel();
  ASSERT_TRUE(up(*one));
  auto two = kernel();
  EXPECT_NE(two->on_configure(lifecycle_state(State::PRIMARY_STATE_UNCONFIGURED)), kOk)
      << "the second one's clean exit would erase the first one's stop";
  down(*one);
}

// The reset of a kernel under this robot's other name deletes this record between the open and
// the lock: the stops written after that would be in a file that nobody finds.
TEST_F(StopRecordTest, ARecordDeletedWhileItIsOpenedIsOpenedAgain) {
  write_record(record_text("clear"));
  auto node = kernel();
  int deleted = 0;
  {
    const BeforeLock reset_elsewhere(path_, [&] {
      if (deleted++ == 0) {
        std::filesystem::remove(path_);
      }
    });
    ASSERT_TRUE(up(*node));
  }
  EXPECT_EQ(deleted, 2);
  EXPECT_TRUE(node->fault_latched()) << "the record that said clear is gone";
  EXPECT_TRUE(reset(node).success);
  EXPECT_EQ(read_text(path_), record_text("running")) << "this kernel's record has its name";
  down(*node);
}

TEST_F(StopRecordTest, ARecordThatIsDeletedEveryTimeStaysStoppedUntilTheReset) {
  auto node = kernel();
  int deleted = 0;
  {
    const BeforeLock reset_elsewhere(path_, [&] {
      ++deleted;
      std::filesystem::remove(path_);
    });
    ASSERT_TRUE(up(*node));
    EXPECT_FALSE(reset(node).success) << "a stop after this reset would be forgotten";
  }
  EXPECT_EQ(deleted, 6);
  EXPECT_TRUE(node->fault_latched());
  EXPECT_TRUE(reset(node).success);
  EXPECT_EQ(read_text(path_), record_text("running"));
  down(*node);
}

// Two resets at once: the slower one opened the old record, and a new kernel has made its own.
TEST_F(StopRecordTest, AResetDeletesOnlyTheRecordItHasOpened) {
  write_record(record_text("clear"));
  {
    const BeforeLock new_kernel(path_, [&] {
      std::filesystem::rename(path_, path_ + ".old");  // so that its inode is not used again
      write_record(record_text("running"));
    });
    EXPECT_FALSE(osk::forget_record(path_));
  }
  EXPECT_EQ(read_text(path_), record_text("running"));
}

// ── Joint-position steps are measured, never refused ────────────────────────
// `step_row_period_s` compares every published row with the previous one, and a chunk's
// first row with the measured joints, against `joint_velocity_max`. It is evidence for
// deciding a limit later: what reaches the robot must stay byte for byte the same.
namespace {

class StepMeasurementTest : public LifecycleKernelTest {
protected:
  using State = lifecycle_msgs::msg::State;
  using Chunk = openral_msgs::msg::ActionChunk;

  // 3.15 rad/s over 0.1 s: one row may move 0.315 rad.
  void start(double period_s, const std::vector<rclcpp::Parameter>& extra = {}) {
    auto params = minimal_envelope_params();
    params.emplace_back("collision_joint_names", std::vector<std::string>{"a", "b", "c"});
    params.emplace_back("step_row_period_s", period_s);
    params.insert(params.end(), extra.begin(), extra.end());
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(params);
    node_ = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_steps", opts);
    ASSERT_EQ(node_->on_configure(rclcpp_lifecycle::State(State::PRIMARY_STATE_UNCONFIGURED, "u")),
              osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
    ASSERT_EQ(node_->on_activate(rclcpp_lifecycle::State(State::PRIMARY_STATE_INACTIVE, "i")),
              osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
    helper_ = std::make_shared<rclcpp::Node>("kernel_steps_helper");
    const auto control = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
    cand_pub_ = helper_->create_publisher<Chunk>("/openral/candidate_action", control);
    js_pub_ = helper_->create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
    safe_sub_ = helper_->create_subscription<Chunk>(
        "/openral/safe_action", control, [this](Chunk::SharedPtr m) { sent_.push_back(*m); });
    diag_sub_ = helper_->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
        "/diagnostics", rclcpp::QoS(10),
        [this](diagnostic_msgs::msg::DiagnosticArray::SharedPtr m) {
          diag_.clear();
          for (const auto& kv : m->status.at(0).values) {
            diag_[kv.key] = kv.value;
          }
          ++diags_;
        });
    exec_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
    exec_->add_node(node_->get_node_base_interface());
    exec_->add_node(helper_);
    spin_until([&] { return cand_pub_->get_subscription_count() > 0; });
  }
  void TearDown() override {
    if (node_ != nullptr) {
      exec_->remove_node(node_->get_node_base_interface());
      exec_->remove_node(helper_);
      node_->on_shutdown(rclcpp_lifecycle::State(State::PRIMARY_STATE_ACTIVE, "a"));
    }
    cand_pub_.reset();
    js_pub_.reset();
    safe_sub_.reset();
    diag_sub_.reset();
    exec_.reset();
    helper_.reset();
    node_.reset();
    LifecycleKernelTest::TearDown();
  }
  template <typename Pred>
  bool spin_until(Pred pred) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!pred() && std::chrono::steady_clock::now() < end) {
      exec_->spin_some(std::chrono::milliseconds(5));
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return pred();
  }
  /// Send one candidate; the published chunk must be the same message.
  void send(const std::vector<double>& flat, const std::vector<std::string>& names = {},
            osk::ControlMode mode = osk::ControlMode::kJointPosition) {
    Chunk c;
    c.control_mode = static_cast<std::uint8_t>(mode);
    c.n_dof = 3;
    c.horizon = static_cast<std::uint16_t>(flat.size() / 3);
    c.flat = flat;
    c.joint_names = names;
    const std::size_t before = sent_.size();
    cand_pub_->publish(c);
    ASSERT_TRUE(spin_until([&] { return sent_.size() > before; }));
    EXPECT_EQ(sent_.back(), c) << "measuring must not change what the robot gets";
    EXPECT_FALSE(node_->fault_latched());
  }
  void measured(double a, double b, double c) {
    sensor_msgs::msg::JointState js;
    js.name = {"a", "b", "c"};
    js.position = {a, b, c};
    for (int i = 0; i < 20; ++i) {
      js_pub_->publish(js);
      exec_->spin_some(std::chrono::milliseconds(5));
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  /// The next heartbeat's key-values.
  const std::map<std::string, std::string>& diag() {
    const int seen = diags_;
    EXPECT_TRUE(spin_until([&] { return diags_ > seen; }));
    return diag_;
  }

  std::shared_ptr<osk::SafetyKernelLifecycleNode> node_;
  std::shared_ptr<rclcpp::Node> helper_;
  rclcpp::Publisher<Chunk>::SharedPtr cand_pub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub_;
  rclcpp::Subscription<Chunk>::SharedPtr safe_sub_;
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_sub_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> exec_;  // after rclcpp::init
  std::vector<Chunk> sent_;
  std::map<std::string, std::string> diag_;
  int diags_{0};
};

}  // namespace

TEST_F(StepMeasurementTest, RowToRowStepsAreCountedAcrossChunksAndStillSent) {
  start(0.1);
  send({0.0, 0.0, 0.0, 0.063, 0.0, 0.0});  // 0.2 of the limit
  auto d = diag();
  EXPECT_NEAR(std::stod(d["step_ratio_max"]), 0.2, 1e-6);
  EXPECT_EQ(d["steps_over_limit"], "0");
  send({0.693, 0.0, 0.0}, {}, osk::ControlMode::kJointTrajectory);  // 2x, from the last row
  d = diag();
  EXPECT_NEAR(std::stod(d["step_ratio_max"]), 2.0, 1e-6);
  EXPECT_EQ(d["steps_over_limit"], "1");
  EXPECT_EQ(d["step_ratio_by_joint"], "a=2.00 b=0.00 c=0.00");
  EXPECT_EQ(d["step_start_ratio_max"], "0.000000") << "nothing measured: no start to compare";
}

TEST_F(StepMeasurementTest, TheFirstRowIsComparedWithTheMeasuredJoints) {
  // The kernel reads /joint_states only for a check that needs it; here the operator jog.
  start(0.1, {{"jog_enabled", true}, {"jog_control_period_s", 0.1}});
  measured(-0.945, 0.0, 0.0);
  send({0.0, 0.0, 0.0});
  auto d = diag();
  EXPECT_NEAR(std::stod(d["step_start_ratio_max"]), 3.0, 1e-6);
  EXPECT_EQ(d["step_starts_over_limit"], "1");
  EXPECT_EQ(d["step_start_ratio_by_joint"], "a=3.00 b=0.00 c=0.00");
  EXPECT_EQ(d["steps_over_limit"], "0") << "one row has no previous row";
}

TEST_F(StepMeasurementTest, ASlotIsMeasuredOnItsOwnJointsOnly) {
  start(0.1);
  send({0.9, 0.0, 0.0});
  send({0.0, 0.063, 0.0}, {"b"});  // `a` is zero padding here, not a target
  auto d = diag();
  EXPECT_EQ(d["step_ratio_by_joint"], "a=0.00 b=0.20 c=0.00");
  send({0.9, 0.0, 0.0, 0.9, 0.0, 0.0}, {"a"});
  d = diag();
  EXPECT_EQ(d["step_ratio_by_joint"], "a=0.00 b=0.20 c=0.00") << "`a` never left 0.9";
}

TEST_F(StepMeasurementTest, AnotherControlModeForgetsThePreviousRow) {
  start(0.1);
  send({0.0, 0.0, 0.0});
  send({0.1, 0.0, 0.0}, {}, osk::ControlMode::kJointVelocity);  // the arm moves on
  send({0.9, 0.0, 0.0});
  EXPECT_EQ(diag().at("steps_over_limit"), "0");
}

TEST_F(StepMeasurementTest, AGripperChunkBetweenTwoRowsKeepsThePreviousRow) {
  // A policy that sends its arm row and its gripper as two chunks per tick.
  start(0.1, {{"gripper_ee_names", std::vector<std::string>{"hand"}},
              {"gripper_command_min", std::vector<double>{0.0}},
              {"gripper_command_max", std::vector<double>{1.0}}});
  send({0.0, 0.0, 0.0});
  Chunk grip;
  grip.control_mode = static_cast<std::uint8_t>(osk::ControlMode::kGripperPosition);
  grip.n_dof = 1;
  grip.horizon = 1;
  grip.flat = {0.5};
  grip.ee_name = "hand";
  const std::size_t before = sent_.size();
  cand_pub_->publish(grip);
  ASSERT_TRUE(spin_until([&] { return sent_.size() > before; }));
  send({0.63, 0.0, 0.0});
  auto d = diag();
  EXPECT_NEAR(std::stod(d["step_ratio_max"]), 2.0, 1e-6);
  EXPECT_EQ(d["steps_over_limit"], "1");
}

TEST_F(StepMeasurementTest, WithoutARowPeriodNothingIsReported) {
  start(0.0);
  send({0.0, 0.0, 0.0, 0.9, 0.0, 0.0});
  EXPECT_EQ(diag().count("step_ratio_max"), 0U);
}

TEST_F(LifecycleKernelTest, ConfigureFailsWhenNoEnvelopeProvided) {
  // CLAUDE.md §1.4 — explicit failure, no fallback. With no ROS
  // parameters set the kernel must refuse to leave UNCONFIGURED so a
  // misboot never lets unvalidated chunks reach the HAL.
  rclcpp::NodeOptions opts;
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_under_test_none", opts);
  rclcpp_lifecycle::State state(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                "unconfigured");
  EXPECT_EQ(node->on_configure(state), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE);
}

TEST_F(LifecycleKernelTest, FullLifecycleSuccess) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(minimal_envelope_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_under_test_full", opts);

  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");

  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->envelope().n_dof, 3U);
  EXPECT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_deactivate(active), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_cleanup(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_shutdown(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
}

TEST_F(LifecycleKernelTest, ConfiguresFromRosParametersWhenNDofSet) {
  // Parameter-based envelope path. The Python launch
  // unpacks robot.yaml and forwards each field as a ROS parameter; this
  // test confirms the kernel loads from those params and reaches ACTIVE.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{3}},
      {"robot_name", std::string{"toy"}},
      {"joint_position_min", std::vector<double>{-1.0, -1.0, -1.0}},
      {"joint_position_max", std::vector<double>{1.0, 1.0, 1.0}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0, 5.0}},
      {"max_ee_speed_m_s", 0.5},
      {"max_ee_accel_m_s2", 2.0},
      {"max_force_n", 10.0},
      {"max_torque_nm", 3.0},
      {"contact_force_threshold_n", 5.0},
      {"deadman_required", false},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_under_test_params", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                 "unconfigured");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "inactive");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_deactivate(rclcpp_lifecycle::State(
                lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "active")),
            osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_cleanup(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
}

TEST_F(LifecycleKernelTest, SelfCollisionModelLoadsAndConfigures) {
  // A well-formed collision model loads and the node reaches
  // configured with self-collision active.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", true},
      {"self_collision_margin_m", 0.0},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1}},  // revolute, revolute
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 1, 0}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.15, 0.15}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"link0", "link1"}},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_collision_ok", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                 "unconfigured");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_TRUE(node->self_collision_active());
  EXPECT_EQ(node->collision_link_count(), 2U);
}

TEST_F(LifecycleKernelTest, SelfCollisionMalformedModelFailsClosed) {
  // CLAUDE.md §1.4 / §3 — a malformed collision model when the feature is
  // enabled must fail configure, never silently run a broken safety check.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", true},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0}},  // wrong length (want 12)
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 1, 0}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.15, 0.15}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"link0", "link1"}},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_collision_bad", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                 "unconfigured");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE);
}

TEST_F(LifecycleKernelTest, ParameterPathFailsOnJointArrayLengthMismatch) {
  // CLAUDE.md §3 — at least as conservative. A mismatched joint array
  // length must fail closed, not be silently truncated or padded.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{3}},
      {"joint_position_min", std::vector<double>{-1.0, -1.0, -1.0}},
      {"joint_position_max", std::vector<double>{1.0, 1.0}},  // wrong length
      {"joint_velocity_max", std::vector<double>{3.15, 3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0, 5.0}},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_under_test_mismatch", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                 "unconfigured");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE);
}

TEST_F(LifecycleKernelTest, AnOpenKernelRefusesUnboundedReleaseWindowParameters) {
  // #481 review: the open kernel opens a release window on a producer-declared release, so its
  // bounds are checked at configure, not only at a provider's load. A NaN timeout would never
  // close the window.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::pair<const char*, double>> bad = {
      {"tracked_release_timeout_s", nan},  {"tracked_release_timeout_s", 0.0},
      {"tracked_release_timeout_s", 11.0}, {"tracked_release_clear_m", nan},
      {"tracked_release_clear_m", 0.0},    {"tracked_release_clear_m", 0.2}};
  for (const auto& [name, value] : bad) {
    rclcpp::NodeOptions opts;
    auto params = minimal_envelope_params();
    params.emplace_back(name, value);
    opts.parameter_overrides(params);
    auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_bad_release", opts);
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                   "unconfigured");
    EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
        << name << "=" << value;
  }
}

TEST_F(LifecycleKernelTest, ParameterPathFailsOnANaNOrNegativePerModeBound) {
  // A NaN bound would pass every chunk (`x > NaN` is false); a negative one
  // would refuse every chunk. Both must fail configure; +inf stays legal.
  for (const char* name :
       {"max_ee_angular_speed_rad_s", "max_base_linear_speed_m_s", "max_base_angular_speed_rad_s",
        "max_cartesian_step_m", "max_cartesian_step_rad", "contact_force_threshold_n"}) {
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), -0.1}) {
      rclcpp::NodeOptions opts;
      auto params = minimal_envelope_params();
      params.emplace_back(name, bad);
      opts.parameter_overrides(params);
      auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_bad_bound", opts);
      rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                     "unconfigured");
      EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
          << name << "=" << bad;
    }
  }
  rclcpp::NodeOptions opts;
  auto params = minimal_envelope_params();
  params.emplace_back("max_base_linear_speed_m_s", std::numeric_limits<double>::infinity());
  opts.parameter_overrides(params);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_inf_bound", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                 "unconfigured");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
}

TEST_F(LifecycleKernelTest, ResetServiceRespectsCooldown) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("estop_reset_cooldown_s", 0.2);
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_under_test_reset", opts);

  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  // Drive a violation via the public on_candidate_action handler with an
  // out-of-range chunk — the fault latch should set.
  auto bad = std::make_shared<openral_msgs::msg::ActionChunk>();
  bad->control_mode = 0;  // joint position
  bad->horizon = 1;
  bad->n_dof = 3;
  bad->flat = {5.0, 0.0, 0.0};  // joint 0 violates pos_max=1.0
  // Activate the publishers so we can publish even though we're not
  // spinning — direct callback invocation is OK here.
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  // Inject manually — using a Subscription would require an executor.
  // The lifecycle node exposes the subscription only; we test the validator
  // path via direct chunk handling via the loop's friend trick. Instead, we
  // can rely on the kernel's public state — fault_latched() — once we
  // call validate ourselves and assert behaviour. Skip the direct path
  // and exercise reset semantics with an externally-triggered estop.
  rclcpp::Node helper("kernel_helper");
  auto estop_pub = helper.create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(node->fault_latched());

  // Reset before cooldown elapses → success=false.
  auto request = std::make_shared<std_srvs::srv::Trigger::Request>();
  auto response = std::make_shared<std_srvs::srv::Trigger::Response>();
  // Direct service-callback invocation — bypasses the rpc machinery.
  // The lifecycle node exposes on_estop_reset as private; we instead
  // call it via the service client to keep the contract end-to-end.
  auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  auto fut_early = client->async_send_request(request);
  while (std::chrono::steady_clock::now() < deadline &&
         fut_early.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
    exec.spin_some(std::chrono::milliseconds(10));
  }

  // Wait through the cooldown then retry.
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  auto fut_late = client->async_send_request(request);
  const auto late_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < late_deadline &&
         fut_late.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_EQ(fut_late.wait_for(std::chrono::milliseconds(0)), std::future_status::ready);
  auto late_resp = fut_late.get();
  EXPECT_TRUE(late_resp->success) << late_resp->message;
  EXPECT_FALSE(node->fault_latched());
}

// The ViolationKind enum must stay 1:1 with the IDL KIND_*
// constants so the lifecycle node can publish a FailureTrigger without
// translation (validator.hpp documents this contract). kCollision carries the
// geometric-safety check's number, and the node does emit it:
// `publish_collision_failure` stamps `FailureTrigger::KIND_COLLISION` and the
// collision report path publishes `SafetyStatus::KIND_COLLISION` with the
// E-stop. This test pins the number, not the emission — the emission itself is
// covered by the collision tests below and in test_collision.cpp.
namespace {

// Pull a "key":"value" / "key":number field out of the kernel's evidence_json
// (a flat FailureEvidence object — no nesting, so no JSON parser needed;
// nlohmann_json is an optional dependency of this package).
std::string evidence_field(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\":";
  const std::size_t at = json.find(needle);
  if (at == std::string::npos) {
    return {};
  }
  std::size_t begin = at + needle.size();
  const bool quoted = begin < json.size() && json[begin] == '"';
  if (quoted) {
    ++begin;
  }
  const std::size_t end = quoted ? json.find('"', begin) : json.find_first_of(",}", begin);
  if (end == std::string::npos) {
    return {};
  }
  return json.substr(begin, end - begin);
}

}  // namespace

TEST(ViolationKindMapping, EnumValuesMatchFailureTriggerConstants) {
  using openral_msgs::msg::FailureTrigger;
  EXPECT_EQ(static_cast<std::uint8_t>(osk::ViolationKind::kForce), FailureTrigger::KIND_FORCE);
  EXPECT_EQ(static_cast<std::uint8_t>(osk::ViolationKind::kWorkspace),
            FailureTrigger::KIND_WORKSPACE);
  EXPECT_EQ(static_cast<std::uint8_t>(osk::ViolationKind::kController),
            FailureTrigger::KIND_CONTROLLER);
  EXPECT_EQ(static_cast<std::uint8_t>(osk::ViolationKind::kPerception),
            FailureTrigger::KIND_PERCEPTION);
  EXPECT_EQ(static_cast<std::uint8_t>(osk::ViolationKind::kCollision),
            FailureTrigger::KIND_COLLISION);
}

namespace {

// A 2-link self-collision model whose only pair is allowed (so the
// geometry is always clear), with the joint-name map + velocity seed params
// plumbed. Lets the velocity-mode tests exercise the new seed gate + routing
// without depending on a specific colliding configuration (geometric detection
// itself is covered by test_collision.cpp, which check_config() reuses).
std::vector<rclcpp::Parameter> velocity_capable_params() {
  return {
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", true},
      {"self_collision_margin_m", 0.0},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 1, 0}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.15, 0.15}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"link0", "link1"}},
      // Geometric-check plumbing for non-position control modes
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_seed_dt_s", 0.05},
      {"collision_state_deadline_ms", 500.0},
  };
}

}  // namespace

// A JOINT_VELOCITY chunk arriving with the geometric check enabled
// but NO measured joint-state seed must be dropped fail-closed, never silently
// passed (previously this bypassed the geometric block entirely). This is the
// core safety property: a missing state feed cannot disable collision checking.
TEST_F(LifecycleKernelTest, VelocityChunkFailsClosedWithoutMeasuredSeed) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(velocity_capable_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_vel_failclosed", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("vel_helper_a");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  const std::uint64_t dropped_before = node->chunks_dropped();
  auto vel = std::make_shared<openral_msgs::msg::ActionChunk>();
  vel->control_mode = 1;  // JOINT_VELOCITY
  vel->horizon = 1;
  vel->n_dof = 2;
  vel->flat = {0.1, 0.1};  // within joint_velocity_max → passes the envelope
  cand_pub->publish(*vel);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (node->chunks_dropped() == dropped_before && std::chrono::steady_clock::now() < deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_GT(node->chunks_dropped(), dropped_before)
      << "velocity chunk must be dropped fail-closed when no measured seed is available";
  EXPECT_EQ(safe_count.load(), 0)
      << "a seed-less velocity chunk must not reach /openral/safe_action";
}

// Only an active kernel forwards: a chunk it accepts reaches /openral/safe_action while it is
// active, not while it is configured or deactivated, and does again once it is active.
TEST_F(LifecycleKernelTest, OnlyAnActiveKernelForwardsACandidate) {
  using State = lifecycle_msgs::msg::State;
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(minimal_envelope_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_inactive_forward", opts);
  ASSERT_EQ(node->on_configure(lifecycle_state(State::PRIMARY_STATE_UNCONFIGURED)), kOk);

  rclcpp::Node helper("inactive_forward_helper");
  const rclcpp::QoS chunk_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  int forwarded = 0;
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&forwarded](const openral_msgs::msg::ActionChunk::SharedPtr) { ++forwarded; });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());
  const auto matched = [&]() {
    return cand_pub->get_subscription_count() > 0 && safe_sub->get_publisher_count() > 0;
  };
  const auto match_by = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!matched() && std::chrono::steady_clock::now() < match_by) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(matched()) << "a chunk published before the match would be lost";

  openral_msgs::msg::ActionChunk chunk;
  chunk.horizon = 1;
  chunk.n_dof = 3;
  chunk.flat = {0.1, 0.1, 0.1};
  // The kernel accepts the chunk in every state; only an active one's publisher sends it.
  const auto forwards = [&]() {
    const int before = forwarded;
    const auto passed = node->chunks_passed();
    cand_pub->publish(chunk);
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (node->chunks_passed() == passed && std::chrono::steady_clock::now() < until) {
      exec.spin_some(std::chrono::milliseconds(10));
    }
    EXPECT_GT(node->chunks_passed(), passed) << "the kernel never took the chunk";
    until = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (forwarded == before && std::chrono::steady_clock::now() < until) {
      exec.spin_some(std::chrono::milliseconds(10));
    }
    return forwarded > before;
  };

  EXPECT_FALSE(forwards()) << "configured, never activated";
  ASSERT_EQ(node->on_activate(lifecycle_state(State::PRIMARY_STATE_INACTIVE)), kOk);
  EXPECT_TRUE(forwards()) << "active";
  ASSERT_EQ(node->on_deactivate(lifecycle_state(State::PRIMARY_STATE_ACTIVE)), kOk);
  EXPECT_FALSE(forwards()) << "deactivated";
  ASSERT_EQ(node->on_activate(lifecycle_state(State::PRIMARY_STATE_INACTIVE)), kOk);
  EXPECT_TRUE(forwards()) << "active again";

  // Cleaned up before destruction: on_cleanup drains the tracing.
  ASSERT_EQ(node->on_deactivate(lifecycle_state(State::PRIMARY_STATE_ACTIVE)), kOk);
  EXPECT_EQ(node->on_cleanup(lifecycle_state(State::PRIMARY_STATE_INACTIVE)), kOk);
}

// Once a fresh, complete measured seed is available, a clear velocity
// chunk passes geometry and is forwarded to /openral/safe_action (the model's
// only link pair is allowed, so the configuration is always collision-free).
TEST_F(LifecycleKernelTest, VelocityChunkPassesWithFreshSeedWhenClear) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(velocity_capable_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_vel_pass", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("vel_helper_b");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  std::atomic<int> safe_count{0};
  std::atomic<std::uint64_t> safe_session{0};
  std::atomic<std::uint32_t> safe_tick{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos, [&](const openral_msgs::msg::ActionChunk::SharedPtr m) {
        safe_session = m->runner_session_id;
        safe_tick = m->tick_index;
        ++safe_count;
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // Seed the measured state (both FK dofs present + clear) and let it land.
  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 0.0};
  auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  auto vel = std::make_shared<openral_msgs::msg::ActionChunk>();
  vel->control_mode = 1;  // JOINT_VELOCITY
  vel->horizon = 1;
  vel->n_dof = 2;
  vel->flat = {0.05, 0.05};
  vel->tick_index = 42;
  vel->runner_session_id = 0xFEEDFACECAFEBEEFull;  // uses the top bit of the uint64
  cand_pub->publish(*vel);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);  // keep the seed fresh
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_GT(safe_count.load(), 0)
      << "a clear velocity chunk with a fresh measured seed must pass to /openral/safe_action";
  // The HAL keys its replay watermark on (runner_session_id, tick_index), so
  // the kernel must forward both unchanged.
  EXPECT_EQ(safe_session.load(), 0xFEEDFACECAFEBEEFull);
  EXPECT_EQ(safe_tick.load(), 42u);
  EXPECT_FALSE(node->fault_latched());
}

// Phase 3 — a CARTESIAN_DELTA chunk (the arm mode for LIBERO/SIMPLER/
// DROID + the robocasa arm) carries a 6-D EE delta, NOT joint configs. It must
// be routed through the REACTIVE measured-config check (not skipped for n_dof !=
// robot dof, and not silently passed). Here the geometry is clear, so it passes;
// the fail-closed-without-seed property is shared with the velocity gate above.
TEST_F(LifecycleKernelTest, CartesianDeltaChunkReactiveCheckPassesWhenClear) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(velocity_capable_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_cart_pass", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("cart_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 0.0};
  auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  auto cart = std::make_shared<openral_msgs::msg::ActionChunk>();
  cart->control_mode = 5;  // CARTESIAN_DELTA
  cart->horizon = 1;
  cart->n_dof = 6;  // 6-D EE delta — NOT the 2-dof robot config
  cart->flat = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  cand_pub->publish(*cart);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_GT(safe_count.load(), 0)
      << "a clear Cartesian-delta chunk with a fresh seed must pass to /openral/safe_action";
  EXPECT_FALSE(node->fault_latched());
}

// Phase 2 — DETERMINISTIC proof that a velocity chunk's REACTIVE check
// catches a collision (not just passes clear ones). The 2-link model's capsules
// overlap at the measured configuration and the pair is NOT in the allowed set,
// so reconstructing the config from the seed and running the (well-tested)
// self-collision check must reject + estop. This is the velocity analogue of the
// position-mode collision path, exercising the seed → FK → check → estop chain.
TEST_F(LifecycleKernelTest, VelocityChunkReactiveCheckCatchesCollision) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", true},
      {"self_collision_margin_m", 0.0},
      // Two links, both carrying a capsule at the SAME place (origin), and the
      // pair is NOT allowed → they always interpenetrate → self-collision hit.
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1}},  // revolute, revolute
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.1, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.1, 0.1}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},  // NOT allowed → checked
      {"collision_link_names", std::vector<std::string>{"l0", "l1"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_vel_catch", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("vel_catch_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 0.0};

  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(vel);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(node->fault_latched())
      << "a velocity chunk whose reconstructed config self-collides must be rejected + estopped; "
         "chunks_dropped="
      << node->chunks_dropped() << " chunks_passed=" << node->chunks_passed();
}

namespace {

// A configured + active kernel, a helper node with the candidate / joint-state /
// voxel / world-state publishers, and a safe_action counter. `offer` keeps the
// inputs `feed` publishes fresh while it offers `chunk`, until the chunk passes,
// the kernel latches, or `ms` elapses; it returns whether the chunk passed.
struct OfferRig {
  std::shared_ptr<osk::SafetyKernelLifecycleNode> node;
  std::shared_ptr<rclcpp::Node> helper;
  rclcpp::Publisher<openral_msgs::msg::ActionChunk>::SharedPtr cand_pub;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub;
  rclcpp::Publisher<openral_msgs::msg::OccupancyVoxels>::SharedPtr voxel_pub;
  rclcpp::Publisher<openral_msgs::msg::WorldStateStamped>::SharedPtr ws_pub;
  rclcpp::Subscription<openral_msgs::msg::ActionChunk>::SharedPtr safe_sub;
  std::atomic<int> safe_count{0};
  rclcpp::executors::SingleThreadedExecutor exec;

  OfferRig(const std::string& name, const std::vector<rclcpp::Parameter>& params) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(params);
    node = std::make_shared<osk::SafetyKernelLifecycleNode>(name, opts);
    helper = std::make_shared<rclcpp::Node>(name + "_helper");
    rclcpp::QoS reliable(rclcpp::KeepLast(1));
    reliable.reliable();
    rclcpp::QoS best_effort(rclcpp::KeepLast(1));
    best_effort.best_effort();
    cand_pub = helper->create_publisher<openral_msgs::msg::ActionChunk>("/openral/candidate_action",
                                                                        reliable);
    js_pub = helper->create_publisher<sensor_msgs::msg::JointState>("/joint_states", best_effort);
    voxel_pub = helper->create_publisher<openral_msgs::msg::OccupancyVoxels>(
        "/openral/world_voxels", reliable);
    ws_pub = helper->create_publisher<openral_msgs::msg::WorldStateStamped>(
        "/openral/world_state_fast", reliable);
    safe_sub = helper->create_subscription<openral_msgs::msg::ActionChunk>(
        "/openral/safe_action", reliable,
        [this](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
    exec.add_node(node->get_node_base_interface());
    exec.add_node(helper);
  }

  // Same teardown as GraspRig/SlotRig: dropping an active node leaves its span
  // processor racing process teardown (a segfault after the last test's OK).
  ~OfferRig() {
    exec.remove_node(node->get_node_base_interface());
    exec.remove_node(helper);
    if (active_) {
      rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
      node->on_deactivate(active);
    }
    if (configured_) {
      rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
      node->on_cleanup(inactive);
    }
  }
  OfferRig(const OfferRig&) = delete;
  OfferRig& operator=(const OfferRig&) = delete;

  bool configure() {
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
    configured_ =
        node->on_configure(unconf) == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
    return configured_;
  }

  bool activate() {
    rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
    if (!configured_) {
      configure();
    }
    active_ = configured_ && node->on_activate(inactive) ==
                                 osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
    return active_;
  }

  void feed_for(const std::function<void()>& feed, int ms) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < until) {
      feed();
      exec.spin_some(std::chrono::milliseconds(10));
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  bool offer(const openral_msgs::msg::ActionChunk& chunk, const std::function<void()>& feed,
             int ms = 800) {
    const int before = safe_count.load();
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (safe_count.load() == before && !node->fault_latched() &&
           std::chrono::steady_clock::now() < until) {
      feed();
      exec.spin_some(std::chrono::milliseconds(10));
      cand_pub->publish(chunk);
      exec.spin_some(std::chrono::milliseconds(10));
    }
    return safe_count.load() != before;
  }

  /// What on_shutdown does from active: on_cleanup with no on_deactivate first.
  void cleanup_without_deactivate() {
    node->on_cleanup(
        rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "active"));
    active_ = configured_ = false;
  }

private:
  bool configured_{false};
  bool active_{false};
};

openral_msgs::msg::ActionChunk zero_velocity_chunk() {
  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY: reactive check at the measured seed
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};
  return vel;
}

sensor_msgs::msg::JointState two_joint_state(double q0, double q1) {
  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {q0, q1};
  return js;
}

// velocity_capable_params plus the world-voxel check.
std::vector<rclcpp::Parameter> velocity_voxel_params() {
  auto p = velocity_capable_params();
  p.emplace_back("world_voxel_enabled", true);
  p.emplace_back("world_voxel_margin_m", 0.0);
  p.emplace_back("world_voxel_deadline_ms", 2000.0);
  p.emplace_back("world_voxel_max_cells", std::int64_t{4096});
  return p;
}

// A valid, empty 8x8x8 grid at 0.1 m whose origin sits +10 m in y and z: every
// link index clamps to (ix, 0, 0), so only the first row of cells is ever read.
openral_msgs::msg::OccupancyVoxels empty_far_grid() {
  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 8;
  vox.size_y = 8;
  vox.size_z = 8;
  vox.origin.x = -0.4;
  vox.origin.y = 10.0;
  vox.origin.z = 10.0;
  vox.occupancy.assign(512, 0);
  return vox;
}

}  // namespace

// A non-finite measured position is no measurement: it must not become the
// seed the reactive check runs FK on (a NaN pose reads as clear everywhere).
TEST_F(LifecycleKernelTest, ANonFiniteMeasuredPositionIsNoSeed) {
  OfferRig rig("kernel_nan_seed", velocity_capable_params());
  ASSERT_TRUE(rig.activate());
  const auto js = two_joint_state(std::numeric_limits<double>::quiet_NaN(), 0.0);
  const auto feed = [&] { rig.js_pub->publish(js); };
  rig.feed_for(feed, 200);
  const std::uint64_t dropped_before = rig.node->chunks_dropped();
  EXPECT_FALSE(rig.offer(zero_velocity_chunk(), feed))
      << "a chunk checked at a NaN seed must not reach /openral/safe_action";
  EXPECT_GT(rig.node->chunks_dropped(), dropped_before);
  // A finite reading of the same joint restores the seed.
  const auto good = two_joint_state(0.0, 0.0);
  const auto feed_good = [&] { rig.js_pub->publish(good); };
  rig.feed_for(feed_good, 200);
  EXPECT_TRUE(rig.offer(zero_velocity_chunk(), feed_good));
}

// Each FK joint's position must itself be fresh: a stream that keeps naming
// only j0 must not keep a j1 reading from long ago alive.
TEST_F(LifecycleKernelTest, APartialJointStateDoesNotRefreshTheJointsItOmits) {
  OfferRig rig("kernel_partial_js", velocity_capable_params());  // 500 ms state deadline
  ASSERT_TRUE(rig.activate());
  const auto full = two_joint_state(0.0, 0.0);
  rig.feed_for([&] { rig.js_pub->publish(full); }, 200);
  sensor_msgs::msg::JointState only_j0;
  only_j0.name = {"j0"};
  only_j0.position = {0.0};
  const auto feed_partial = [&] { rig.js_pub->publish(only_j0); };
  rig.feed_for(feed_partial, 800);  // j1 is now older than the deadline
  const std::uint64_t dropped_before = rig.node->chunks_dropped();
  EXPECT_FALSE(rig.offer(zero_velocity_chunk(), feed_partial))
      << "j1's position is stale; the reactive check must not run on it";
  EXPECT_GT(rig.node->chunks_dropped(), dropped_before);
}

// rclcpp::Time throws on negative seconds. A sensor message stamped before the
// epoch must not throw out of the callback (and the executor, and the kernel):
// the joint state reads as unstamped, and a grid with an unrepresentable source
// stamp has an unknown data age, which is refused.
TEST_F(LifecycleKernelTest, ANegativeSensorStampNeitherKillsTheKernelNorPassesAGrid) {
  OfferRig rig("kernel_negative_stamp", velocity_voxel_params());
  ASSERT_TRUE(rig.activate());
  auto js = two_joint_state(0.0, 0.0);
  js.header.stamp.sec = -1;
  auto vox = empty_far_grid();
  vox.source_stamp.sec = -5;
  const auto feed = [&] {
    rig.js_pub->publish(js);
    rig.voxel_pub->publish(vox);
  };
  bool passed = true;
  EXPECT_NO_THROW({
    rig.feed_for(feed, 200);
    passed = rig.offer(zero_velocity_chunk(), feed);
  });
  EXPECT_FALSE(passed) << "a grid whose world age cannot be known must not certify motion";
  // The same grid with a real source stamp does pass: the refusal was the stamp.
  const auto feed_good = [&] {
    rig.js_pub->publish(js);
    vox.source_stamp = rig.helper->now();
    rig.voxel_pub->publish(vox);
  };
  EXPECT_NO_THROW(rig.feed_for(feed_good, 200));
  EXPECT_TRUE(rig.offer(zero_velocity_chunk(), feed_good));
}

// size_x * size_y * size_z must not wrap: 2^22 * 2^21 * 2^21 is 2^64, which is 0
// in size_t, so an empty occupancy once "matched" a grid of 2^64 cells. And a
// NaN resolution is not a lattice.
TEST_F(LifecycleKernelTest, AVoxelGridWhoseShapeCannotBeRepresentedIsRefused) {
  auto overflow = empty_far_grid();
  overflow.size_x = 1U << 22;
  overflow.size_y = 1U << 21;
  overflow.size_z = 1U << 21;
  overflow.occupancy.clear();
  auto nan_res = empty_far_grid();
  nan_res.resolution = std::numeric_limits<double>::quiet_NaN();
  auto inf_origin = empty_far_grid();
  inf_origin.origin.x = std::numeric_limits<double>::infinity();
  int i = 0;
  for (auto* bad : {&overflow, &nan_res, &inf_origin}) {
    OfferRig rig("kernel_bad_grid_" + std::to_string(i++), velocity_voxel_params());
    ASSERT_TRUE(rig.activate());
    const auto js = two_joint_state(0.0, 0.0);
    const auto feed = [&] {
      rig.js_pub->publish(js);
      bad->source_stamp = rig.helper->now();
      rig.voxel_pub->publish(*bad);
    };
    rig.feed_for(feed, 200);
    const std::uint64_t dropped_before = rig.node->chunks_dropped();
    EXPECT_FALSE(rig.offer(zero_velocity_chunk(), feed)) << "grid " << i;
    EXPECT_GT(rig.node->chunks_dropped(), dropped_before) << "grid " << i;
  }
}

namespace {

// Two prismatic-x links in a chain: link1 sits at x = q0 + q1. Both carry a
// 0.1 m-radius capsule and the pair is checked, so the configuration collides
// exactly when |q1| < 0.2.
std::vector<rclcpp::Parameter> prismatic_pair_params() {
  return {
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.0, -3.0}},
      {"joint_position_max", std::vector<double>{3.0, 3.0}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", true},
      {"self_collision_margin_m", 0.0},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 2}},  // prismatic, prismatic
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 1, 0, 0}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.1, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.0, 0.0}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0", "l1"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
  };
}

// `params` with `name` set to `value`, added when absent.
std::vector<rclcpp::Parameter> with_param(std::vector<rclcpp::Parameter> params,
                                          const std::string& name,
                                          const rclcpp::ParameterValue& value) {
  for (auto& p : params) {
    if (p.get_name() == name) {
      p = rclcpp::Parameter(name, value);
      return params;
    }
  }
  params.emplace_back(name, value);
  return params;
}

}  // namespace

// JOINT_TRAJECTORY waypoints are joint configurations exactly as JOINT_POSITION
// rows are (same wire shape, same HAL decoding); they get the same geometric
// check instead of passing it by mode.
TEST_F(LifecycleKernelTest, AJointTrajectoryChunkIsCollisionChecked) {
  OfferRig rig("kernel_trajectory_geom", prismatic_pair_params());
  ASSERT_TRUE(rig.activate());
  const auto js = two_joint_state(0.0, 0.5);  // measured: clear
  const auto feed = [&] { rig.js_pub->publish(js); };
  rig.feed_for(feed, 100);
  openral_msgs::msg::ActionChunk traj;
  traj.control_mode = 3;  // JOINT_TRAJECTORY
  traj.horizon = 2;
  traj.n_dof = 2;
  traj.flat = {0.0, 0.5, 0.0, 0.05};  // second waypoint: the links 0.05 m apart
  EXPECT_FALSE(rig.offer(traj, feed)) << "a colliding trajectory waypoint must not pass";
  EXPECT_TRUE(rig.node->fault_latched());
}

// ADR-0102 slot rows are checked with the joints they do not command at the
// measured pose, because a HAL composing the tick by name leaves those joints
// where they are. An UNGROUPED chunk (tick_group_size <= 1) is composed by no
// HAL: RosControlHAL and OpenArmRealHAL execute its full vector, zero padding
// included. So it is also checked as published, which can only refuse more.
TEST_F(LifecycleKernelTest, AnUngroupedSlotRowIsAlsoCheckedAsPublished) {
  OfferRig rig("kernel_ungrouped_slot", prismatic_pair_params());
  ASSERT_TRUE(rig.activate());
  const auto js = two_joint_state(0.0, 0.5);  // measured: clear
  const auto feed = [&] { rig.js_pub->publish(js); };
  rig.feed_for(feed, 100);
  openral_msgs::msg::ActionChunk slot;
  slot.control_mode = 0;  // JOINT_POSITION
  slot.horizon = 1;
  slot.n_dof = 2;
  slot.flat = {0.1, 0.0};  // commands j0; j1 is zero padding
  slot.joint_names = {"j0"};
  // Grouped: composed by name, j1 stays at 0.5 -> clear, as before.
  slot.tick_group_size = 2;
  EXPECT_TRUE(rig.offer(slot, feed)) << "a grouped slot row is still checked at the measured j1";
  rig.feed_for(feed, 100);  // drain the grouped phase's in-flight safe_actions
  // Ungrouped: executed as published, j1 at 0.0 -> the links overlap.
  slot.tick_group_size = 1;
  EXPECT_FALSE(rig.offer(slot, feed));
  EXPECT_TRUE(rig.node->fault_latched());
}

// A limit compared as `value > bound` never trips when the bound is NaN, so a NaN joint limit,
// workspace corner, margin or primitive size switches its check off. Configure refuses each.
TEST_F(LifecycleKernelTest, AnUnusableLimitRefusesConfigure) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  using Vec = std::vector<double>;
  const std::vector<std::vector<rclcpp::Parameter>> bad = {
      {{"joint_position_min", Vec{nan, -3.14}}},
      {{"joint_position_max", Vec{3.14, nan}}},
      {{"joint_position_min", Vec{4.0, -3.14}}},  // above joint_position_max
      {{"joint_velocity_max", Vec{nan, 3.15}}},
      {{"joint_velocity_max", Vec{3.15, -1.0}}},
      {{"joint_torque_max", Vec{nan, 5.0}}},
      {{"joint_torque_max", Vec{5.0, -1.0}}},
      {{"workspace_box_min_xyz", Vec{0.0, 0.0, 0.0}}},  // one corner: no box at all
      {{"workspace_box_max_xyz", Vec{1.0, 1.0, 1.0}}},
      {{"workspace_box_min_xyz", Vec{0.0, 0.0}}, {"workspace_box_max_xyz", Vec{1.0, 1.0}}},
      {{"workspace_box_min_xyz", Vec{0.0, 0.0, nan}},
       {"workspace_box_max_xyz", Vec{1.0, 1.0, 1.0}}},
      {{"workspace_box_min_xyz", Vec{0.0, 0.0, 2.0}},
       {"workspace_box_max_xyz", Vec{1.0, 1.0, 1.0}}},
      {{"max_ee_speed_m_s", nan}},
      {{"max_ee_speed_m_s", -0.1}},
      {{"max_ee_accel_m_s2", nan}},
      {{"max_force_n", nan}},
      {{"max_torque_nm", nan}},
      {{"max_torque_nm", -1.0}},
      {{"estop_reset_cooldown_s", nan}},
      {{"estop_reset_cooldown_s", -1.0}},
      {{"estop_reset_cooldown_s", 0.0}},
      {{"estop_reset_cooldown_s", 0.19}},  // a stop still being repeated could latch after it
      {{"estop_reset_cooldown_s", inf}},
      {{"estop_reset_cooldown_s", 1e12}},  // overflows the clock's nanoseconds
      {{"collision_state_deadline_ms", nan}},
      {{"collision_state_deadline_ms", inf}},
      {{"collision_state_deadline_ms", 0.0}},
      {{"collision_seed_dt_s", nan}},
      {{"collision_seed_dt_s", -0.05}},
      {{"collision_predict_lambda", nan}},
      {{"collision_predict_margin_growth_m", nan}},
      {{"collision_predict_margin_growth_m", -0.01}},
      {{"world_voxel_margin_m", nan}},
      {{"world_voxel_margin_m", -1.0}},
      {{"attached_collision_margin_m", nan}},
      {{"attached_collision_margin_m", -1.0}},
      {{"attached_collision_deadline_ms", nan}},
      {{"attached_collision_deadline_ms", inf}},
      {{"attached_collision_deadline_ms", 0.0}},
      {{"attached_contact_tolerance_m", nan}},
      {{"attached_contact_tolerance_m", inf}},
      {{"support_witness_max_patch_radius_m", nan}},
      {{"support_witness_max_penetration_m", inf}},
      {{"collision_origin_xyzrpy", Vec{0, 0, 0, 0, 0, 0, 0, 0, nan, 0, 0, 0}}},
      {{"collision_axis", Vec{0, 0, 1, 0, nan, 0}}},
      {{"collision_capsule_radius", Vec{0.05, nan}}},
      {{"collision_capsule_radius", Vec{0.05, -0.05}}},
      {{"collision_capsule_half_length", Vec{0.15, nan}}},
      {{"collision_capsule_origin_xyzrpy", Vec{0, 0, 0, 0, 0, 0, inf, 0, 0, 0, 0, 0}}},
      {{"collision_box_link", std::vector<std::int64_t>{0}},
       {"collision_box_half_extents", Vec{0.1, nan, 0.1}},
       {"collision_box_origin_xyzrpy", Vec{0, 0, 0, 0, 0, 0}}},
      {{"collision_box_link", std::vector<std::int64_t>{0}},
       {"collision_box_half_extents", Vec{0.1, 0.1, 0.1}},
       {"collision_box_origin_xyzrpy", Vec{0, 0, 0, nan, 0, 0}}},
  };
  for (std::size_t i = 0; i < bad.size(); ++i) {
    std::string what;
    auto params = velocity_capable_params();
    for (const auto& p : bad[i]) {
      params = with_param(params, p.get_name(), p.get_parameter_value());
      what += p.get_name() + "=" + p.value_to_string() + " ";
    }
    OfferRig rig("kernel_unusable_limit_" + std::to_string(i), params);
    EXPECT_FALSE(rig.configure()) << what;
  }
}

// A link driven by a column no row has was not checked at all: the geometric check runs only on
// rows wide enough for the model, and a position row is always `n_dof` wide. A parent that does
// not come before its child is read before it is placed. Both are a model the kernel cannot pose.
TEST_F(LifecycleKernelTest, ACollisionModelItCannotPoseRefusesConfigure) {
  using Ints = std::vector<std::int64_t>;
  const std::vector<rclcpp::Parameter> bad = {
      {"collision_dof_index", Ints{0, 2}},                      // n_dof is 2: columns 0 and 1
      {"collision_dof_index", Ints{0, std::int64_t{1} << 32}},  // narrows to column 0
      {"collision_parent", Ints{-1, 1}},                        // its own parent
      {"collision_parent", Ints{1, -1}},                        // parent after the child
      {"collision_parent", Ints{-1, -2}},
  };
  for (std::size_t i = 0; i < bad.size(); ++i) {
    OfferRig rig(
        "kernel_unposable_model_" + std::to_string(i),
        with_param(prismatic_pair_params(), bad[i].get_name(), bad[i].get_parameter_value()));
    EXPECT_FALSE(rig.configure()) << bad[i].get_name() << "=" << bad[i].value_to_string();
  }
}

// Infinity is the "no bound declared" value the envelope loader writes for a joint without a
// limit: it must keep loading.
TEST_F(LifecycleKernelTest, AnUnboundedJointStillConfigures) {
  const double inf = std::numeric_limits<double>::infinity();
  auto params = velocity_capable_params();
  for (const char* name : {"joint_position_max", "joint_velocity_max", "joint_torque_max"}) {
    params = with_param(params, name, rclcpp::ParameterValue(std::vector<double>{inf, inf}));
  }
  params = with_param(params, "joint_position_min",
                      rclcpp::ParameterValue(std::vector<double>{-inf, -inf}));
  OfferRig rig("kernel_unbounded_joint", params);
  EXPECT_TRUE(rig.configure());
}

// A NaN self-collision margin reads every `d <= margin` false, so the self
// check would never trip: configure refuses a non-finite margin outright.
TEST_F(LifecycleKernelTest, ANonFiniteSelfCollisionMarginRefusesConfigure) {
  int i = 0;
  for (const double bad :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    auto params = prismatic_pair_params();
    for (auto& p : params) {
      if (p.get_name() == "self_collision_margin_m") {
        p = rclcpp::Parameter("self_collision_margin_m", bad);
      }
    }
    OfferRig rig("kernel_nonfinite_self_margin_" + std::to_string(i++), params);
    EXPECT_FALSE(rig.activate()) << "margin " << bad;
  }
}

// An attachment whose pose is not finite is not a payload model the kernel can
// check: the whole snapshot is refused, like any other malformed attachment.
TEST_F(LifecycleKernelTest, ANonFiniteAttachmentPoseRefusesTheSnapshot) {
  auto params = velocity_voxel_params();
  params.emplace_back("attached_collision_enabled", true);
  params.emplace_back("attached_collision_margin_m", 0.01);
  params.emplace_back("attached_collision_deadline_ms", 2000.0);
  params.emplace_back("attached_max_objects", std::int64_t{1});
  params.emplace_back("attached_max_primitives", std::int64_t{1});
  params.emplace_back("attached_max_touch_links", std::int64_t{1});
  for (const char* field : {"pose_in_link", "pose_in_object"}) {
    OfferRig rig(std::string("kernel_nan_attach_") + field, params);
    ASSERT_TRUE(rig.activate());
    const auto js = two_joint_state(0.0, 0.0);
    auto vox = empty_far_grid();
    openral_msgs::msg::WorldStateStamped ws;
    openral_msgs::msg::AttachedCollisionObject obj;
    obj.object_id = "sim:obj_main";
    obj.attach_link = "link1";
    obj.pose_in_link.position.z = 1.0;  // well clear of both links
    obj.pose_in_link.orientation.w = 1.0;
    openral_msgs::msg::AttachedCollisionPrimitive prim;
    prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    prim.shape_dimensions = {0.02, 0.02, 0.02};
    prim.pose_in_object.orientation.w = 1.0;
    obj.primitives.push_back(prim);
    ws.attached_objects.push_back(obj);
    const auto feed = [&] {
      rig.js_pub->publish(js);
      vox.source_stamp = rig.helper->now();
      rig.voxel_pub->publish(vox);
      ws.attachment_stamp_ns = rig.node->now().nanoseconds();
      rig.ws_pub->publish(ws);
    };
    // The well-formed payload passes ...
    rig.feed_for(feed, 200);
    EXPECT_TRUE(rig.offer(zero_velocity_chunk(), feed)) << field;
    // ... the same payload posed by a NaN does not.
    if (std::string(field) == "pose_in_link") {
      ws.attached_objects[0].pose_in_link.position.y = std::numeric_limits<double>::quiet_NaN();
    } else {
      ws.attached_objects[0].primitives[0].pose_in_object.orientation.z =
          std::numeric_limits<double>::quiet_NaN();
    }
    rig.feed_for(feed, 200);
    const std::uint64_t dropped_before = rig.node->chunks_dropped();
    EXPECT_FALSE(rig.offer(zero_velocity_chunk(), feed)) << field;
    EXPECT_GT(rig.node->chunks_dropped(), dropped_before) << field;
    // Refused as malformed input, not by whatever the NaN arithmetic happened
    // to produce in a distance (here a spurious -0.05 m hit and an E-stop).
    EXPECT_FALSE(rig.node->fault_latched()) << field;
  }
}

// DETERMINISTIC proof of the mobile-base world (voxel) path: panda_mobile
// "arm hits the table". Model: planar base (prismatic-x, dof 0) carrying a
// one-link arm (revolute-z, dof 1), capsule 0.3 m ahead of base_link. Seed
// places BASE at x=5 m world; collision_base_dofs=[0] zeroes the base dof
// before FK so the arm is evaluated in base_link frame, where a base-relative
// occupancy grid has an occupied wall at x>=0.2 m. With the fix the capsule
// lands in the occupied voxel and estops; without it the arm would sit at
// x~5.3 m, outside the local grid, and nothing would be caught. Geometry
// hand-verified: capsule centre (0.3,0,0), grid x in [0,0.8].
TEST_F(LifecycleKernelTest, MobileBaseArmCaughtAgainstVoxelWall) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-10.0, -3.14}},
      {"joint_position_max", std::vector<double>{10.0, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      // Isolate the voxel path: self/analytic-world checks off, voxel on.
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{4096}},
      // Link 0: planar base, prismatic along +x (dof 0), at the model root.
      // Link 1: arm, revolute about +z (dof 1), offset 0.3 m ahead of base_link;
      // its capsule (r=0.1, hl=0.1) is centred on the link origin.
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 1}},  // prismatic, revolute
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 0, 0, 1}},  // base +x, arm +z
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"base", "arm"}},
      {"collision_joint_names", std::vector<std::string>{"j_base", "j_arm"}},
      {"collision_base_dofs", std::vector<std::int64_t>{0}},  // THE FIX under test
      {"collision_state_deadline_ms", 2000.0},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_mobile_voxel", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("mobile_voxel_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // Base-relative occupancy wall: every cell with centre x>=0.2 m is occupied.
  // Grid spans x in [0,0.8], y/z in [-0.2,0.2] at 0.1 m resolution. The arm
  // capsule at (0.3,0,0) lands inside; the base capsule at the origin (x<0.2)
  // does not, so only the base-frame-corrected arm pose can trigger a hit.
  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 8;
  vox.size_y = 4;
  vox.size_z = 4;
  vox.origin.x = 0.0;
  vox.origin.y = -0.2;
  vox.origin.z = -0.2;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
        const double cx = vox.origin.x + (ix + 0.5) * vox.resolution;
        if (cx >= 0.2) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }

  // Seed the BASE far out in the world (x=5 m); the arm joint at 0. The kernel
  // must zero the base dof before FK, evaluating the arm in base_link frame.
  sensor_msgs::msg::JointState js;
  js.name = {"j_base", "j_arm"};
  js.position = {5.0, 0.0};

  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY (reactive check uses the measured seed)
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(vel);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(node->fault_latched())
      << "the mobile-base arm capsule, evaluated in base_link frame (base dof zeroed), must land "
         "in "
         "the occupied voxel wall and estop; chunks_dropped="
      << node->chunks_dropped() << " chunks_passed=" << node->chunks_passed();
}

// A grid whose WORLD is older than `world_voxel_data_age_budget_ms` is dropped
// (fail-closed, no latch) even though the grid itself just arrived; the same
// wall with a fresh `source_stamp` trips the collision. The receipt deadline
// alone cannot tell the two apart: both grids are milliseconds old on arrival.
// The candidate subscription exists from on_configure. A chunk that arrives
// before on_activate with a required input missing is dropped and aged; the
// age used to subtract a default system-time stamp from the ROS clock, which
// throws and would take the kernel down.
TEST_F(LifecycleKernelTest, ACandidateBeforeActivationWithAMissingInputIsDroppedNotFatal) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-10.0, -3.14}},
      {"joint_position_max", std::vector<double>{10.0, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{4096}},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 1}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"base", "arm"}},
      {"collision_joint_names", std::vector<std::string>{"j_base", "j_arm"}},
      {"collision_base_dofs", std::vector<std::int64_t>{0}},
      {"collision_state_deadline_ms", 2000.0},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_pre_activate", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("pre_activate_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // No /joint_states and no grid ever: a velocity chunk needs the measured seed.
  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (node->chunks_dropped() == 0U && std::chrono::steady_clock::now() < deadline) {
    cand_pub->publish(vel);
    EXPECT_NO_THROW(exec.spin_some(std::chrono::milliseconds(10)));
  }
  EXPECT_GT(node->chunks_dropped(), 0U) << "the chunk must reach the freshness check and drop";
  EXPECT_EQ(node->chunks_passed(), 0U);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  node->on_cleanup(inactive);
}

// Before the first /openral/world_state_fast message the attachment stamp was
// a default (system-time) rclcpp::Time, and every age check subtracted it from
// the ROS clock before looking at attached_received_: a candidate in that
// window threw out of the subscriber (and out of a noexcept freshness check).
TEST_F(LifecycleKernelTest, ACandidateBeforeTheFirstWorldStateIsDroppedNotFatal) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-10.0, -3.14}},
      {"joint_position_max", std::vector<double>{10.0, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", false},
      {"attached_collision_enabled", true},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 1}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"base", "arm"}},
      {"collision_joint_names", std::vector<std::string>{"j_base", "j_arm"}},
      {"collision_base_dofs", std::vector<std::int64_t>{0}},
      {"collision_state_deadline_ms", 2000.0},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_no_world_state", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("no_world_state_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  sensor_msgs::msg::JointState js;
  js.name = {"j_base", "j_arm"};
  js.position = {0.0, 0.0};
  js.velocity = {0.0, 0.0};
  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);
  while (node->chunks_dropped() == 0U && std::chrono::steady_clock::now() < deadline) {
    js.header.stamp = helper.now();
    js_pub->publish(js);
    EXPECT_NO_THROW(exec.spin_some(std::chrono::milliseconds(10)));
    cand_pub->publish(vel);
    EXPECT_NO_THROW(exec.spin_some(std::chrono::milliseconds(10)));
  }
  EXPECT_GT(node->chunks_dropped(), 0U) << "no world state yet: the chunk must drop";
  EXPECT_EQ(node->chunks_passed(), 0U);
  EXPECT_FALSE(node->fault_latched());
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
}

TEST_F(LifecycleKernelTest, AGridDescribingAStaleWorldIsDroppedNotTrusted) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-10.0, -3.14}},
      {"joint_position_max", std::vector<double>{10.0, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_data_age_budget_ms", 300.0},
      {"world_voxel_max_cells", std::int64_t{4096}},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 1}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"base", "arm"}},
      {"collision_joint_names", std::vector<std::string>{"j_base", "j_arm"}},
      {"collision_base_dofs", std::vector<std::int64_t>{0}},
      {"collision_state_deadline_ms", 2000.0},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_stale_world", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("stale_world_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  std::vector<std::string> failure_evidence;
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", rclcpp::QoS(10).reliable(),
      [&failure_evidence](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        failure_evidence.push_back(msg->evidence_json);
      });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // The same occupied wall as MobileBaseArmCaughtAgainstVoxelWall: the arm
  // capsule at (0.3,0,0) lands inside it.
  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 8;
  vox.size_y = 4;
  vox.size_z = 4;
  vox.origin.y = -0.2;
  vox.origin.z = -0.2;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
        if (vox.origin.x + (ix + 0.5) * vox.resolution >= 0.2) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }
  sensor_msgs::msg::JointState js;
  js.name = {"j_base", "j_arm"};
  js.position = {0.0, 0.0};
  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY: reactive check against the measured seed
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};

  // Phase 1: the grid arrives now but describes the world of one second ago.
  const auto stale_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);
  while (std::chrono::steady_clock::now() < stale_deadline) {
    vox.source_stamp = helper.now() - rclcpp::Duration::from_seconds(1.0);
    js_pub->publish(js);
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(vel);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_FALSE(node->fault_latched()) << "a stale world must not be trusted enough to latch";
  EXPECT_GT(node->chunks_dropped(), 0U) << "chunks against a stale world must be dropped";
  EXPECT_EQ(node->chunks_passed(), 0U) << "no chunk may pass on a world older than the budget";

  // The drop is reported as stale perception (PerceptionStaleEvidence): which
  // input, how old the world in it was, and the budget it crossed.
  ASSERT_FALSE(failure_evidence.empty());
  const std::string& stale = failure_evidence.back();
  EXPECT_EQ(evidence_field(stale, "kind"), "perception") << stale;
  EXPECT_EQ(evidence_field(stale, "sensor_id"), "/openral/world_voxels") << stale;
  EXPECT_DOUBLE_EQ(std::stod(evidence_field(stale, "threshold_ms")), 300.0) << stale;
  EXPECT_GT(std::stod(evidence_field(stale, "staleness_ms")), 300.0) << stale;

  // Phase 2: the same wall, captured just now: the collision is adjudicated.
  const auto fresh_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < fresh_deadline) {
    vox.source_stamp = helper.now();
    js_pub->publish(js);
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(vel);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(node->fault_latched()) << "a fresh world with the arm inside a wall must E-stop";
  // Flush the tracing worker before process teardown, as other active-node tests do.
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
}

// E-stop evidence must describe ONE cell: `link_b_or_object` names the voxel
// `min_distance_m` measures — never a shallow-graze identity paired with a
// deeper cell's distance.
//
// Geometry (hand-computed, single occupied row on the capsule's own axis):
// arm capsule at (0.3, 0, 0), r=0.1, half-length 0.1 along +z. Grid 4x1x1 at
// 0.1 m from origin (0.02, -0.05, -0.05); cell centres x = 0.07/0.17/0.27/0.37
// at y=z=0. Two cells occupied:
//   cell 1 (x=0.17): surface distance (0.13 - 0.05) - 0.1 = -0.02  ← trips first
//   cell 2 (x=0.27): the capsule axis is inside it        = -0.10  ← deepest
// Both trip; the evidence must name cell 2 and quote -0.10 for it.
TEST_F(LifecycleKernelTest, CollisionEvidenceNamesTheVoxelItsDistanceDescribes) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-10.0, -3.14}},
      {"joint_position_max", std::vector<double>{10.0, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{4096}},
      // Link 0: base at the root. Link 1: arm, 0.3 m ahead, capsule r=0.1 hl=0.1.
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 1}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.1}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
      {"collision_link_names", std::vector<std::string>{"base", "arm"}},
      {"collision_joint_names", std::vector<std::string>{"j_base", "j_arm"}},
      {"collision_base_dofs", std::vector<std::int64_t>{0}},
      {"collision_state_deadline_ms", 2000.0},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_evidence_cell", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("evidence_cell_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        if (evidence_json.empty()) {
          evidence_json = msg->evidence_json;
        }
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 4;
  vox.size_y = 1;
  vox.size_z = 1;
  vox.origin.x = 0.02;
  vox.origin.y = -0.05;
  vox.origin.z = -0.05;
  vox.occupancy.assign(4, 0);
  vox.occupancy[1] = 1;  // grazing cell, scanned first
  vox.occupancy[2] = 1;  // deepest cell

  sensor_msgs::msg::JointState js;
  js.name = {"j_base", "j_arm"};
  js.position = {0.0, 0.0};

  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY — the reactive check uses the measured seed
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.0, 0.0};

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (evidence_json.empty() && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(vel);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(node->fault_latched()) << "the arm capsule overlaps two occupied cells — must estop";
  ASSERT_FALSE(evidence_json.empty()) << "a collision stop must publish CollisionEvidence";
  EXPECT_EQ(evidence_field(evidence_json, "link_b_or_object"), "voxel_2")
      << "evidence must name the cell that its distance describes: " << evidence_json;
  EXPECT_NEAR(std::stod(evidence_field(evidence_json, "min_distance_m")), -0.1, 1e-6)
      << evidence_json;
}

// Phase 3 — DETERMINISTIC proof of PREDICTIVE Cartesian look-ahead: a
// CARTESIAN_DELTA chunk whose MEASURED start config is clear (so the reactive
// check passes) but whose proposed EE deltas drive the arm into an obstacle must
// be rejected + estopped via the Jacobian reconstruction. This is exactly the
// "all actions in the chunk must be verified safe before they execute" contract.
// Model: planar 2R arm (revolute-Z, dof 0/1) + a fixed EE link (index 2) at the
// tip. At q=[0, +90°] the EE is at (1,1,0); a +y chunk drives it toward a voxel
// wall at y>=1.3 — clear at the start, colliding a few steps in.
TEST_F(LifecycleKernelTest, CartesianDeltaPredictiveCatchesChunkDrivingEeIntoWall) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      // Isolate the world-voxel path (no self-collision noise).
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{8192}},
      // 2R arm + fixed EE link. Link lengths 1 m; capsule r=0.05 on each link.
      {"collision_n_links", std::int64_t{3}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0, 1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1, 0}},  // rev, rev, fixed
      {"collision_dof_index", std::vector<std::int64_t>{0, 1, -1}},
      {"collision_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0", "l1", "ee"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
      // Phase 3 — predictive Cartesian: EE is link index 2.
      {"collision_ee_link_index", std::int64_t{2}},
      {"collision_predict_lambda", 0.02},
      {"collision_predict_margin_growth_m", 0.02},
      {"collision_predict_max_steps", std::int64_t{0}},  // check all steps
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_cart_predict", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("cart_predict_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // Voxel wall: every cell with centre y>=1.3 occupied. Grid x,y in [0,2],
  // z in [-0.15,0.15] @ 0.1 m. The EE starts at (1,1,0) — clear (y=1 < 1.3); a
  // +y chunk drives it into the wall.
  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 20;
  vox.size_y = 20;
  vox.size_z = 3;
  vox.origin.x = 0.0;
  vox.origin.y = 0.0;
  vox.origin.z = -0.15;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      const double cy = vox.origin.y + (iy + 0.5) * vox.resolution;
      if (cy >= 1.3) {
        for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }

  // Seed the arm bent at q=[0, +90°] → EE at (1,1,0), clear of the wall.
  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 1.57079632679};

  // CARTESIAN_DELTA chunk: 10 steps of +0.05 m along +y (no rotation). Reactive
  // (start) is clear; the predicted trajectory enters the wall.
  openral_msgs::msg::ActionChunk cart;
  cart.control_mode = 5;  // CARTESIAN_DELTA
  cart.horizon = 10;
  cart.n_dof = 6;  // [vx,vy,vz, wx,wy,wz] per step
  cart.flat.clear();
  for (int s = 0; s < 10; ++s) {
    cart.flat.insert(cart.flat.end(), {0.0, 0.05, 0.0, 0.0, 0.0, 0.0});
  }

  // Establish a fresh seed + voxel grid first, and confirm the reactive check
  // does NOT latch on the (clear) start config.
  auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_FALSE(node->fault_latched()) << "start config must be clear (reactive should not fire)";

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(cart);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(node->fault_latched())
      << "a CARTESIAN_DELTA chunk whose predicted EE trajectory enters the wall must be rejected + "
         "estopped by the Jacobian look-ahead even though the start config is clear; "
         "chunks_dropped="
      << node->chunks_dropped() << " chunks_passed=" << node->chunks_passed();
  EXPECT_EQ(safe_count.load(), 0)
      << "the colliding Cartesian chunk must never reach /openral/safe_action";
}

namespace {

// Pull a JSON number array (`"key":[a,b,c]`) out of the kernel's evidence_json.
// `evidence_field` above stops at the first comma, which is inside the array.
std::vector<double> evidence_doubles(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\":[";
  const std::size_t at = json.find(needle);
  if (at == std::string::npos) {
    return {};
  }
  const std::size_t begin = at + needle.size();
  const std::size_t end = json.find(']', begin);
  if (end == std::string::npos) {
    return {};
  }
  std::vector<double> out;
  std::istringstream in(json.substr(begin, end - begin));
  std::string token;
  while (std::getline(in, token, ',')) {
    out.push_back(std::stod(token));
  }
  return out;
}

// The planar 2R arm + fixed EE link of the predictive test above, with the
// voxel wall at y>=1.3. Shared by the stop and its replay so the replay is
// adjudicating against the same geometry the stop did — the point of the test.
std::vector<rclcpp::Parameter> planar_2r_predictive_params() {
  return {
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{8192}},
      {"collision_n_links", std::int64_t{3}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0, 1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1, 0}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1, -1}},
      {"collision_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0", "l1", "ee"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
      {"collision_ee_link_index", std::int64_t{2}},
      {"collision_predict_lambda", 0.02},
      {"collision_predict_margin_growth_m", 0.0},  // isolate the config, not the margin
      {"collision_predict_max_steps", std::int64_t{0}},
  };
}

// The voxel wall of the predictive test: every cell with centre y>=1.3.
openral_msgs::msg::OccupancyVoxels wall_voxels() {
  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 20;
  vox.size_y = 20;
  vox.size_z = 3;
  vox.origin.x = 0.0;
  vox.origin.y = 0.0;
  vox.origin.z = -0.15;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      const double cy = vox.origin.y + (iy + 0.5) * vox.resolution;
      if (cy >= 1.3) {
        for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }
  return vox;
}

}  // namespace

// A PREDICTIVE stop's verdict is about a configuration in no other artifact:
// the kernel's own damped-least-squares integration of the chunk, at the
// kernel's lambda and seed dt. Adjudicating against measured joints instead
// reads geometry the kernel never checked (the drawer-opening run: two links
// -5.34 mm apart in the report vs +53 mm clear at the *recorded* joints under
// offline mesh adjudication — an artifact disagreement, not a kernel one).
//
// So evidence must carry the exact configuration it was measured at. Proof
// runs in the kernel's own arithmetic: replay the captured configuration
// through a second, identically configured kernel as a JOINT_POSITION row,
// require the same pair and distance to 1e-8.
TEST_F(LifecycleKernelTest, CollisionEvidenceReplaysThePredictedConfigurationItAdjudicated) {
  auto vox = wall_voxels();

  rclcpp::Node helper("evidence_config_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  // KIND_COLLISION only. The fail-closed `unavailable()` paths publish their
  // own FailureTrigger (KIND_CONTROLLER) on this same topic, and a seed or a
  // grid that loses the discovery race produces one — latching that instead
  // would leave `horizon_step` empty and `std::stoi` throwing.
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        if (evidence_json.empty() &&
            msg->kind == openral_msgs::msg::FailureTrigger::KIND_COLLISION) {
          evidence_json = msg->evidence_json;
        }
      });

  // ── The stop: a CARTESIAN_DELTA chunk driving the EE into the wall. ────────
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(planar_2r_predictive_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_evidence_config", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  const std::vector<double> seed{0.0, 1.57079632679};
  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = seed;

  openral_msgs::msg::ActionChunk cart;
  cart.control_mode = 5;  // CARTESIAN_DELTA
  cart.horizon = 10;
  cart.n_dof = 6;
  for (int s = 0; s < 10; ++s) {
    cart.flat.insert(cart.flat.end(), {0.0, 0.05, 0.0, 0.0, 0.0, 0.0});
  }

  // Establish the seed + grid BEFORE any candidate arrives. A Cartesian chunk
  // reaching the kernel without a fresh measured state is refused
  // `state_unavailable` (fail-closed, `lifecycle_kernel.cpp`), which is the
  // right behaviour and the wrong event for this test to race against.
  auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_FALSE(node->fault_latched()) << "start config must be clear (reactive must not fire)";

  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (evidence_json.empty() && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(cart);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_FALSE(evidence_json.empty()) << "the predicted trajectory enters the wall — must estop";
  const std::string stop_evidence = evidence_json;
  // Published as a gtest property so `tests/unit/fixtures/` can hold a REAL
  // predictive payload rather than a hand-written one (same convention as
  // `kernel_reactive_collision_evidence.json`).
  RecordProperty("predictive_collision_evidence_json", stop_evidence);
  EXPECT_NE(stop_evidence.find(R"("joint_names":["j0","j1"])"), std::string::npos) << stop_evidence;
  EXPECT_NE(stop_evidence.find(R"("sweep_min_distance_m":)"), std::string::npos) << stop_evidence;
  EXPECT_NE(stop_evidence.find(R"("workspace_denial_reason":"not_applicable_or_exempt")"),
            std::string::npos)
      << stop_evidence;
  EXPECT_NE(stop_evidence.find(R"("workspace_declaration_live":false)"), std::string::npos)
      << stop_evidence;
  EXPECT_NE(stop_evidence.find(R"("workspace_contact_active":false)"), std::string::npos)
      << stop_evidence;
  EXPECT_NE(stop_evidence.find(R"("grasp_exemption_active":false)"), std::string::npos)
      << stop_evidence;
  EXPECT_NE(stop_evidence.find(R"("depth_is_box_bound":false)"), std::string::npos)
      << stop_evidence;
  // No place declaration: the allowance is disclosed as off, with no target.
  EXPECT_NE(stop_evidence.find(R"("place_allowance_active":false)"), std::string::npos)
      << stop_evidence;
  EXPECT_EQ(stop_evidence.find(R"("place_target")"), std::string::npos) << stop_evidence;
  const int step = std::stoi(evidence_field(stop_evidence, "horizon_step"));
  ASSERT_GE(step, 0) << "this must be a predicted step, not the reactive floor: " << stop_evidence;

  const std::vector<double> q = evidence_doubles(stop_evidence, "joint_positions_rad");
  ASSERT_EQ(q.size(), seed.size()) << stop_evidence;
  // The recorded configuration is the PREDICTED one. If it were the measured
  // seed the record would be describing a pose the kernel found clear, which
  // is the whole defect: the start config passes the reactive check.
  EXPECT_GT(std::hypot(q[0] - seed[0], q[1] - seed[1]), 1e-6)
      << "the evidence recorded the measured seed, not the configuration it "
         "adjudicated: "
      << stop_evidence;

  exec.remove_node(node->get_node_base_interface());
  node.reset();

  // ── The replay: the captured configuration, as a position row. ────────────
  rclcpp::NodeOptions replay_opts;
  replay_opts.parameter_overrides(planar_2r_predictive_params());
  auto replay =
      std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_evidence_replay", replay_opts);
  ASSERT_EQ(replay->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(replay->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  exec.add_node(replay->get_node_base_interface());

  openral_msgs::msg::ActionChunk pos;
  pos.control_mode = 0;  // JOINT_POSITION — FK'd directly, no reconstruction
  pos.horizon = 1;
  pos.n_dof = 2;
  pos.flat = {q[0], q[1]};

  // Same discipline for the replay kernel: it is brand new, so give its voxel
  // subscription time to match before a candidate can trip `voxel_unavailable`.
  seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  evidence_json.clear();
  deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (evidence_json.empty() && std::chrono::steady_clock::now() < deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(pos);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_FALSE(evidence_json.empty())
      << "the recorded configuration must reproduce the stop it was recorded for";
  EXPECT_EQ(evidence_field(evidence_json, "link_a"), evidence_field(stop_evidence, "link_a"))
      << evidence_json << " vs " << stop_evidence;
  EXPECT_EQ(evidence_field(evidence_json, "link_b_or_object"),
            evidence_field(stop_evidence, "link_b_or_object"))
      << evidence_json << " vs " << stop_evidence;
  EXPECT_NEAR(std::stod(evidence_field(evidence_json, "min_distance_m")),
              std::stod(evidence_field(stop_evidence, "min_distance_m")), 1e-8)
      << "the verdict must be re-derivable from the recorded configuration alone: " << evidence_json
      << " vs " << stop_evidence;

  exec.remove_node(replay->get_node_base_interface());
}

// The first predicted step uses the configured collision margin. Margin growth
// applies only to additional look-ahead depth: a horizon-1 command must not gain
// a full extra uncertainty margin and false-stop.
TEST_F(LifecycleKernelTest, CartesianDeltaFirstStepUsesConfiguredMargin) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{8192}},
      {"collision_n_links", std::int64_t{3}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0, 1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1, 0}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1, -1}},
      {"collision_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0", "l1", "ee"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
      {"collision_ee_link_index", std::int64_t{2}},
      {"collision_predict_lambda", 0.02},
      // Deliberately huge: the old `(step + 1)` formula inflated this one-step
      // check by 2 m and rejected an otherwise clear command.
      {"collision_predict_margin_growth_m", 2.0},
      {"collision_predict_max_steps", std::int64_t{0}},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_cart_predict_clear", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("cart_predict_clear_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // Wall far away (y>=2.3). The native controller clips raw +5 to +1,
  // then applies scale 0.1, so the chunk stays clear. Ignoring either
  // clipping or scale drives the prediction into the wall.
  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 20;
  vox.size_y = 25;
  vox.size_z = 3;
  vox.origin.x = 0.0;
  vox.origin.y = 0.0;
  vox.origin.z = -0.15;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      const double cy = vox.origin.y + (iy + 0.5) * vox.resolution;
      if (cy >= 2.3) {
        for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }

  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 1.57079632679};

  openral_msgs::msg::ActionChunk cart;
  cart.control_mode = 5;
  cart.horizon = 1;
  cart.n_dof = 6;
  cart.cartesian_delta_scale = {0.1, 0.1, 0.1, 1.0, 1.0, 1.0};
  cart.flat.clear();
  cart.flat = {0.0, 5.0, 0.0, 0.0, 0.0, 0.0};

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(cart);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_GT(safe_count.load(), 0)
      << "a one-step Cartesian command must use the configured collision margin, "
         "not one full increment of predictive margin growth";
  EXPECT_FALSE(node->fault_latched());
}

namespace {

/// What one run of `run_multistep_cartesian_predict` observed.
struct MultiStepPredictiveRun {
  int safe_count{0};       ///< chunks that reached /openral/safe_action
  bool latched{false};     ///< the kernel fault-latched (collision stop)
  std::string evidence{};  ///< first CollisionEvidence JSON, if any
};

/// Drives a MULTI-STEP CARTESIAN_DELTA chunk at the planar 2R arm the
/// predictive tests above use, against a voxel wall at `wall_face_y`. The two
/// call sites below differ only in that face, isolating one variable: how far
/// the predicted trajectory stays from the obstacle.
///
/// Geometry, hand-computed (metres, base frame; arm 1 m + 1 m, EE = fixed tip
/// link):
///   start EE      y = 1.00        (q = [0, +90°])
///   EE capsule    r = 0.05
///   per step      Δy = +0.05      (no cartesian_delta_scale → raw = physical)
///   horizon       6 steps         → predicted y_s = 1.00 + 0.05·(s+1)
///   voxel margin  0.00
///   growth        0.05 per look-ahead step → step-s check at
///                 margin + growth·s = 0.05·s (step 0: no inflation, per the
///                 horizon-1 test above).
/// d_s = wall_face_y − y_s − 0.05; kernel stops when d_s ≤ 0.05·s, i.e. when
/// wall_face_y ≤ 1.10 + 0.10·s.
void run_multistep_cartesian_predict(const std::string& node_name, double wall_face_y,
                                     MultiStepPredictiveRun* out) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{8192}},
      {"collision_n_links", std::int64_t{3}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0, 1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1, 0}},  // rev, rev, fixed
      {"collision_dof_index", std::vector<std::int64_t>{0, 1, -1}},
      {"collision_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0", "l1", "ee"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
      {"collision_ee_link_index", std::int64_t{2}},
      {"collision_predict_lambda", 0.02},
      // 0.05 m/step keeps the per-step arithmetic in the comments exact and
      // leaves a whole voxel of separation between the two cases' verdicts.
      {"collision_predict_margin_growth_m", 0.05},
      {"collision_predict_max_steps", std::int64_t{0}},  // check every step
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(node_name, opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper(node_name + "_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        if (evidence_json.empty()) {
          evidence_json = msg->evidence_json;
        }
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // Voxel wall at 0.05 m resolution: every cell whose centre is at or beyond
  // `wall_face_y` is occupied, so the wall's near face lands exactly on
  // `wall_face_y` (origin 0.9 + k·0.05 hits both faces the tests ask for). The
  // grid spans x∈[0.5,1.5], y∈[0.9,2.0], z∈[-0.15,0.15] = 2640 cells: the whole
  // predicted EE path is inside it.
  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.resolution = 0.05;
  vox.size_x = 20;
  vox.size_y = 22;
  vox.size_z = 6;
  vox.origin.x = 0.5;
  vox.origin.y = 0.9;
  vox.origin.z = -0.15;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      const double cy = vox.origin.y + (iy + 0.5) * vox.resolution;
      if (cy >= wall_face_y) {
        for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }

  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 1.57079632679};  // EE at (1, 1, 0)

  openral_msgs::msg::ActionChunk cart;
  cart.control_mode = 5;  // CARTESIAN_DELTA
  cart.horizon = 6;
  cart.n_dof = 6;  // [vx,vy,vz, wx,wy,wz] per step
  cart.flat.clear();
  for (int s = 0; s < 6; ++s) {
    cart.flat.insert(cart.flat.end(), {0.0, 0.05, 0.0, 0.0, 0.0, 0.0});
  }

  // Seed a fresh joint state + grid before any chunk, and confirm the MEASURED
  // config is clear — otherwise the reactive floor, not the look-ahead, decides.
  auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_FALSE(node->fault_latched()) << "start config must be clear (reactive must not fire)";

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (!node->fault_latched() && safe_count.load() == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(cart);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  // The latch flips inside the kernel's own callback, so on a stop the
  // FailureTrigger carrying the evidence only lands a spin or two later.
  const auto drain = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (node->fault_latched() && evidence_json.empty() &&
         std::chrono::steady_clock::now() < drain) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  out->safe_count = safe_count.load();
  out->latched = node->fault_latched();
  out->evidence = evidence_json;
}

}  // namespace

// Predictive Cartesian look-ahead must NOT reject a MULTI-STEP chunk whose
// whole predicted horizon stays clear (false-positive direction; restores
// multi-step-accept coverage dropped when 0884101 repurposed this test into
// the horizon-1 margin test above).
//
// Wall face at y = 1.75, tightest step is s=5:
//   d_5 = 1.75 − (1.00 + 0.05·6) − 0.05 = 0.40  vs threshold 0.05·5 = 0.25
// → clear by 0.15 m; slack d_s − 0.05·s = 0.65 − 0.10·s only shrinks with s,
// so every earlier step is clearer. 0.15 m exceeds the DLS reconstruction's
// residual over six steps of a well-conditioned 2R arm (elbow at 90°, far
// from singular), so an accept here means the trajectory is really clear.
TEST_F(LifecycleKernelTest, CartesianDeltaMultiStepPredictivePassesWhenTrajectoryStaysClear) {
  MultiStepPredictiveRun run;
  run_multistep_cartesian_predict("kernel_cart_predict_multistep_clear", 1.75, &run);
  EXPECT_GT(run.safe_count, 0)
      << "a multi-step CARTESIAN_DELTA chunk whose whole predicted trajectory clears every "
         "occupied cell by more than margin + growth·step must reach /openral/safe_action";
  EXPECT_FALSE(run.latched) << "no step of a clear trajectory may estop: " << run.evidence;
}

// The guard for the accept above: the SAME six-step trajectory, with the wall
// moved 0.40 m nearer (face at y = 1.35), must stop — and at the step the
// arithmetic predicts, not merely somewhere. Threshold 0.05·s vs
// d_s = 1.35 − (1.00 + 0.05·(s+1)) − 0.05:
//   s=2 → d = 0.15 vs 0.10 → still clear (by 0.05)
//   s=3 → d = 0.10 vs 0.15 → STOP
// The ±0.05 m either side of step 3 is what makes the step number, and not just
// the verdict, worth asserting.
TEST_F(LifecycleKernelTest, CartesianDeltaMultiStepPredictiveStopsAtThePredictedStep) {
  MultiStepPredictiveRun run;
  run_multistep_cartesian_predict("kernel_cart_predict_multistep_stop", 1.35, &run);
  EXPECT_TRUE(run.latched) << "the same trajectory 0.40 m nearer the wall must estop";
  EXPECT_EQ(run.safe_count, 0) << "the colliding chunk must never reach /openral/safe_action";
  ASSERT_FALSE(run.evidence.empty()) << "a collision stop must publish CollisionEvidence";
  EXPECT_EQ(evidence_field(run.evidence, "horizon_step"), "3")
      << "the look-ahead must trip on the first step whose clearance falls inside "
         "margin + growth·step, which is step 3: "
      << run.evidence;
  // The reported clearance is the d_3 = 0.10 above. The tolerance is the DLS
  // reconstruction's residual after four integrated steps — measured at 1.5 mm
  // on this arm, so 5 mm bounds it with room to spare while still failing loudly
  // if the reconstruction ever drifts by a voxel.
  EXPECT_NEAR(std::stod(evidence_field(run.evidence, "min_distance_m")), 0.10, 5e-3)
      << run.evidence;
}

// The REACTIVE (measured-state) collision check reports `horizon_step: -1` —
// the sentinel that says "this is the configuration the robot is in RIGHT NOW,
// not a predicted look-ahead step". This test pins the WIRE FORMAT of that
// evidence payload, because `openral_core.CollisionEvidence` has to accept it:
// a Cartesian chunk (CARTESIAN_POSE/TWIST/DELTA — every attached-payload stop)
// hits the reactive check first, so -1 is the common case on that path, and a
// schema that rejects it silently downgrades the reasoner to raw-JSON
// truncation. Same 2R arm + EE link as the predictive tests above, but the
// voxel wall is placed so the MEASURED start config already collides.
TEST_F(LifecycleKernelTest, ReactiveCollisionEvidenceReportsHorizonStepMinusOne) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14}},
      {"joint_position_max", std::vector<double>{3.14, 3.14}},
      {"joint_velocity_max", std::vector<double>{5.0, 5.0}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{8192}},
      {"collision_n_links", std::int64_t{3}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0, 1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1, 0}},  // rev, rev, fixed
      {"collision_dof_index", std::vector<std::int64_t>{0, 1, -1}},
      {"collision_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1, 0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.05, 0.05}},
      {"collision_capsule_origin_xyzrpy",
       std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0", "l1", "ee"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "j1"}},
      {"collision_state_deadline_ms", 2000.0},
      {"collision_ee_link_index", std::int64_t{2}},
      {"collision_predict_lambda", 0.02},
      {"collision_predict_margin_growth_m", 0.02},
      {"collision_predict_max_steps", std::int64_t{0}},
  });
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_reactive_evidence", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("reactive_evidence_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS fail_qos(rclcpp::KeepLast(50));
  fail_qos.reliable();
  fail_qos.durability_volatile();
  std::string evidence;
  auto fail_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", fail_qos,
      [&evidence](const openral_msgs::msg::FailureTrigger::SharedPtr m) {
        if (m->kind == openral_msgs::msg::FailureTrigger::KIND_COLLISION && evidence.empty()) {
          evidence = m->evidence_json;
        }
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  // Voxel wall: every cell with centre y>=0.95 occupied. Grid x,y in [0,2],
  // z in [-0.15,0.15] @ 0.1 m. The EE capsule (centre (1,1,0), r=0.05,
  // half-length 0.05) sits INSIDE the wall at the measured configuration, so
  // the reactive check fires before any look-ahead step is evaluated.
  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 20;
  vox.size_y = 20;
  vox.size_z = 3;
  vox.origin.x = 0.0;
  vox.origin.y = 0.0;
  vox.origin.z = -0.15;
  vox.occupancy.assign(static_cast<std::size_t>(vox.size_x) * vox.size_y * vox.size_z, 0);
  for (std::uint32_t iz = 0; iz < vox.size_z; ++iz) {
    for (std::uint32_t iy = 0; iy < vox.size_y; ++iy) {
      const double cy = vox.origin.y + (iy + 0.5) * vox.resolution;
      if (cy >= 0.95) {
        for (std::uint32_t ix = 0; ix < vox.size_x; ++ix) {
          vox.occupancy[ix + vox.size_x * (iy + vox.size_y * iz)] = 1;
        }
      }
    }
  }

  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 1.57079632679};  // EE at (1,1,0) — already in the wall

  openral_msgs::msg::ActionChunk cart;
  cart.rskill_id = "reactive_evidence_skill";
  cart.trace_id = "0af7651916cd43dd8448eb211c80319c";
  cart.control_mode = 5;  // CARTESIAN_DELTA
  cart.horizon = 4;
  cart.n_dof = 6;
  cart.flat.clear();
  for (int s = 0; s < 4; ++s) {
    cart.flat.insert(cart.flat.end(), {0.0, 0.01, 0.0, 0.0, 0.0, 0.0});
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (evidence.empty() && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(cart);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_FALSE(evidence.empty())
      << "the reactive check must publish a KIND_COLLISION FailureTrigger; chunks_dropped="
      << node->chunks_dropped() << " chunks_passed=" << node->chunks_passed();
  // The exact wire shape consumed by openral_core.CollisionEvidence. The
  // Python-side counterpart is tests/unit/test_collision_geometry_contracts.py
  // ::test_kernel_reactive_collision_evidence_validates.
  EXPECT_NE(evidence.find(R"("kind":"collision")"), std::string::npos) << evidence;
  EXPECT_NE(evidence.find(R"("collision_kind":"world")"), std::string::npos) << evidence;
  EXPECT_NE(evidence.find(R"("link_a":"ee")"), std::string::npos) << evidence;
  // #275: WHICH grid this cell index addresses. The kernel names the cell only
  // as `voxel_<n>`, an index into a grid it does not republish, and the
  // published window is snapped to the source lattice -- so a consumer pairing
  // that index with a grid of its own decodes against the wrong cell as soon as
  // a base drift shifts the window. Stamps cannot separate two grids inside one
  // `/clock` tick; this origin is exact, and it is the grid THIS check ran
  // against. Matches `vox.origin` published above.
  EXPECT_NE(evidence.find(R"("world_grid_origin_m":[0,0,-0.14999999999999999])"), std::string::npos)
      << "a world-voxel stop must disclose the grid its index addresses: " << evidence;
  // ...and where the named cell is: the index decoded on this grid (20 x 20, 0.1 m).
  {
    long idx = -1;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    const auto at_voxel = evidence.find(R"("link_b_or_object":"voxel_)");
    const auto at_centre = evidence.find(R"("world_cell_center_m":[)");
    ASSERT_NE(at_voxel, std::string::npos) << evidence;
    ASSERT_NE(at_centre, std::string::npos) << "a world-voxel stop must say where: " << evidence;
    ASSERT_EQ(std::sscanf(evidence.c_str() + at_voxel, R"("link_b_or_object":"voxel_%ld")", &idx),
              1);
    ASSERT_EQ(std::sscanf(evidence.c_str() + at_centre, R"("world_cell_center_m":[%lf,%lf,%lf])",
                          &cx, &cy, &cz),
              3);
    EXPECT_NEAR(cx, (static_cast<double>(idx % 20) + 0.5) * 0.1, 1e-9) << evidence;
    EXPECT_NEAR(cy, (static_cast<double>(idx / 20 % 20) + 0.5) * 0.1, 1e-9) << evidence;
    EXPECT_NEAR(cz, -0.15 + (static_cast<double>(idx / 400) + 0.5) * 0.1, 1e-9) << evidence;
    EXPECT_GE(cy, 0.95) << "the named cell must be one of the wall's: " << evidence;
  }
  EXPECT_NE(evidence.find(R"("horizon_step":-1)"), std::string::npos)
      << "the reactive (measured-state) check must report the -1 sentinel, not a "
         "predicted-horizon index: "
      << evidence;
  // Print the captured payload so the Python-side fixture can be refreshed
  // verbatim from a real kernel run rather than hand-written.
  RecordProperty("reactive_collision_evidence_json", evidence);

  // ADR-0096 — the same collision latch must also reach the latched status
  // topic, with the FailureTrigger's KIND_COLLISION number. Subscribed only
  // now, AFTER the latch: TRANSIENT_LOCAL still delivers the current value.
  rclcpp::QoS status_qos(rclcpp::KeepLast(1));
  status_qos.reliable();
  status_qos.transient_local();
  rclcpp::Node late("reactive_evidence_status_late");
  openral_msgs::msg::SafetyStatus status;
  bool got_status = false;
  auto status_sub = late.create_subscription<openral_msgs::msg::SafetyStatus>(
      "/openral/safety_status", status_qos,
      [&status, &got_status](const openral_msgs::msg::SafetyStatus::SharedPtr m) {
        status = *m;
        got_status = true;
      });
  exec.add_node(late.get_node_base_interface());
  const auto status_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
  while (!got_status && std::chrono::steady_clock::now() < status_deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(got_status) << "the collision latch must be visible to a late subscriber";
  EXPECT_TRUE(status.latched);
  EXPECT_EQ(status.drop_reason, openral_msgs::msg::SafetyStatus::KIND_COLLISION);
  EXPECT_EQ(status.rskill_id, "reactive_evidence_skill");
}

// ── ADR-0096: /openral/safety_status per-transition coverage ────────────────
//
// One test per transition CLASS the ADR names: activation, the (previously
// end-to-end silent) envelope_unconfigured drop, a non-latching upstream
// unavailability drop and its recovery, an envelope-violation latch, an
// external e-stop latch and the operator's reset clear. Plus the property
// the whole topic exists for: a subscriber that connects AFTER a transition
// still receives the current value, which VOLATILE cannot deliver.

namespace {

/// Collects every SafetyStatus published on the latched topic. Subscribes
/// with the publisher's QoS (RELIABLE + TRANSIENT_LOCAL + KEEP_LAST=1) — a
/// mismatched durability would silently never match the publisher.
class StatusSpy {
public:
  explicit StatusSpy(rclcpp::Node& node) {
    rclcpp::QoS qos(rclcpp::KeepLast(1));
    qos.reliable();
    qos.transient_local();
    sub_ = node.create_subscription<openral_msgs::msg::SafetyStatus>(
        "/openral/safety_status", qos,
        [this](const openral_msgs::msg::SafetyStatus::SharedPtr m) { received_.push_back(*m); });
  }

  const std::vector<openral_msgs::msg::SafetyStatus>& all() const { return received_; }
  bool empty() const { return received_.empty(); }
  std::size_t size() const { return received_.size(); }
  const openral_msgs::msg::SafetyStatus& latest() const { return received_.back(); }

  /// True once a status matching (latched, drop_reason) has arrived.
  bool saw(bool latched, std::uint8_t drop_reason) const {
    for (const auto& m : received_) {
      if (m.latched == latched && m.drop_reason == drop_reason) {
        return true;
      }
    }
    return false;
  }

private:
  rclcpp::Subscription<openral_msgs::msg::SafetyStatus>::SharedPtr sub_;
  std::vector<openral_msgs::msg::SafetyStatus> received_;
};

/// Spin the executor until `done()` returns true or the timeout expires.
template <typename Fn>
void spin_until(rclcpp::executors::SingleThreadedExecutor& exec, Fn done,
                std::chrono::milliseconds timeout = std::chrono::milliseconds(1500)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!done() && std::chrono::steady_clock::now() < deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
}

}  // namespace

// HZ-0096-1 mitigation 1: every lifecycle activation publishes a fresh
// SafetyStatus, so a restarted publisher overwrites any stale durable value
// within one activation cycle rather than waiting for the next real fault.
TEST_F(LifecycleKernelTest, ActivationPublishesClearSafetyStatus) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(minimal_envelope_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_status_activate", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("status_activate_helper");
  StatusSpy spy(helper);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  spin_until(exec, [&] { return !spy.empty(); });

  ASSERT_FALSE(spy.empty()) << "activation must publish a SafetyStatus";
  EXPECT_FALSE(spy.latest().latched);
  EXPECT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_NONE)
      << "DROP_NONE must be explicit; a default-initialised 0 would read as KIND_TIMEOUT";
  EXPECT_GT(rclcpp::Time(spy.latest().header.stamp).nanoseconds(), 0)
      << "header.stamp is load-bearing for the HZ-0096-1 liveness rule";

  // A deactivate→activate cycle must put a fresh value back on the wire. The
  // transition gate must never suppress that (it is the whole mitigation).
  // Either the activation publish or the 1 Hz liveness refresh satisfies
  // this — both are the mitigation; a gate that swallowed the activation
  // publish AND a heartbeat that never republished would fail here.
  ASSERT_EQ(node->on_deactivate(
                rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac")),
            osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  const std::size_t after_deactivate = spy.size();
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  spin_until(exec, [&] { return spy.size() > after_deactivate; }, std::chrono::milliseconds(2000));
  EXPECT_GT(spy.size(), after_deactivate) << "re-activation must put the value back on the wire";
}

// The envelope_unconfigured drop was the one path that was silent END TO END
// before ADR-0096: no /openral/safe_action, no /openral/estop, no
// FailureTrigger — only a span attribute and a /diagnostics key-value.
TEST_F(LifecycleKernelTest, EnvelopeUnconfiguredDropPublishesSafetyStatus) {
  // Reaching the branch the honest way: configure + activate with a real
  // envelope, then re-configure with n_dof=0. The envelope load fails
  // (kUnconfigured) and on_configure returns FAILURE having already cleared
  // envelope_loaded_, while the topic surface from the first configure is
  // still up and activated. That is precisely the misboot state the drop
  // path exists to fail closed on.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(minimal_envelope_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_status_unconf", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("status_unconf_helper");
  StatusSpy spy(helper);
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  node->set_parameter(rclcpp::Parameter("n_dof", std::int64_t{0}));
  ASSERT_EQ(node->on_configure(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE);

  openral_msgs::msg::ActionChunk chunk;
  chunk.rskill_id = "rskills/rskill-smolvla-so100";
  chunk.control_mode = 0;
  chunk.horizon = 1;
  chunk.n_dof = 3;
  chunk.flat = {0.0, 0.0, 0.0};
  const std::uint64_t dropped_before = node->chunks_dropped();
  spin_until(exec, [&] {
    cand_pub->publish(chunk);
    return spy.saw(false, openral_msgs::msg::SafetyStatus::DROP_ENVELOPE_UNCONFIGURED);
  });

  EXPECT_GT(node->chunks_dropped(), dropped_before);
  EXPECT_EQ(safe_count.load(), 0) << "an un-armed kernel must forward nothing";
  ASSERT_TRUE(spy.saw(false, openral_msgs::msg::SafetyStatus::DROP_ENVELOPE_UNCONFIGURED))
      << "the previously-silent drop must now be observable";
  EXPECT_FALSE(spy.latest().latched) << "an unconfigured envelope drops; it does not latch";
  EXPECT_FALSE(spy.latest().detail.empty());
  EXPECT_EQ(spy.latest().rskill_id, "rskills/rskill-smolvla-so100");
}

// An envelope VIOLATION latches, and the latched status carries the same
// numeric kind the FailureTrigger on /openral/failure/safety carries.
TEST_F(LifecycleKernelTest, EnvelopeViolationPublishesLatchedSafetyStatus) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("collision_joint_names",
                         std::vector<std::string>{"shoulder_pan", "shoulder_lift", "elbow_flex"});
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_status_violation", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("status_violation_helper");
  StatusSpy spy(helper);
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS fail_qos(rclcpp::KeepLast(50));
  fail_qos.reliable();
  fail_qos.durability_volatile();
  std::vector<std::uint8_t> trigger_kinds;
  std::string failure_evidence;
  auto fail_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", fail_qos,
      [&trigger_kinds, &failure_evidence](const openral_msgs::msg::FailureTrigger::SharedPtr m) {
        trigger_kinds.push_back(m->kind);
        failure_evidence = m->evidence_json;
      });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  openral_msgs::msg::ActionChunk bad;
  bad.rskill_id = "rskills/rskill-smolvla-so100";
  bad.control_mode = 0;  // JOINT_POSITION
  bad.horizon = 1;
  bad.n_dof = 3;
  bad.flat = {5.0, 0.0, 0.0};  // joint 0 well past joint_position_max=1.0
  spin_until(exec, [&] {
    cand_pub->publish(bad);
    return node->fault_latched() && !trigger_kinds.empty() &&
           spy.saw(true, openral_msgs::msg::SafetyStatus::KIND_WORKSPACE);
  });

  EXPECT_NE(failure_evidence.find("\"ee_name\":\"shoulder_pan\""), std::string::npos);
  ASSERT_TRUE(node->fault_latched());
  ASSERT_FALSE(trigger_kinds.empty());
  ASSERT_TRUE(spy.saw(true, openral_msgs::msg::SafetyStatus::KIND_WORKSPACE))
      << "a joint-position violation must latch with the WORKSPACE kind";
  // The two topics must agree on the number, or "one number, one meaning"
  // is not true and a consumer switching on drop_reason switches wrong.
  EXPECT_EQ(spy.latest().drop_reason, trigger_kinds.front());
  EXPECT_TRUE(spy.latest().latched);
  EXPECT_EQ(spy.latest().rskill_id, "rskills/rskill-smolvla-so100");
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
}

// An external /openral/estop latches the kernel; the status names the topic
// that latched it (the Empty carries no reason and no publisher identity).
// The operator's reset then clears the durable value.
TEST_F(LifecycleKernelTest, ExternalEstopLatchesStatusAndResetClearsIt) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("estop_reset_cooldown_s", 0.2);
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_status_estop", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("status_estop_helper");
  StatusSpy spy(helper);
  auto estop_pub = helper.create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  estop_pub->publish(std_msgs::msg::Empty{});
  spin_until(exec, [&] {
    return node->fault_latched() &&
           spy.saw(true, openral_msgs::msg::SafetyStatus::DROP_EXTERNAL_ESTOP);
  });
  ASSERT_TRUE(node->fault_latched());
  ASSERT_TRUE(spy.saw(true, openral_msgs::msg::SafetyStatus::DROP_EXTERNAL_ESTOP));
  EXPECT_TRUE(spy.latest().latched);

  // Recovery: the reset service's clear must move the durable value too, or a
  // late-joining consumer reads a cleared kernel as latched forever.
  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
  auto fut = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  spin_until(
      exec, [&] { return fut.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready; },
      std::chrono::milliseconds(2000));
  ASSERT_EQ(fut.wait_for(std::chrono::milliseconds(0)), std::future_status::ready);
  ASSERT_TRUE(fut.get()->success);
  spin_until(exec, [&] { return !spy.latest().latched; });
  EXPECT_FALSE(node->fault_latched());
  EXPECT_FALSE(spy.latest().latched) << "the clear transition must reach the latched topic";
  EXPECT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_NONE);
}

// A HAL or runner that heard copies of a stop this kernel missed reports its count: the kernel
// takes it and latches, so the next reset covers what that node holds. An older report is nothing.
TEST_F(LifecycleKernelTest, AHeldStopTheKernelMissedLatchesItAndRaisesTheCount) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("estop_reset_cooldown_s", 0.2);
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_stop_held", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("stop_held_helper");
  StatusSpy spy(helper);
  auto held_pub = helper.create_publisher<std_msgs::msg::UInt64>("/openral/stop_held", 10);
  auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());
  spin_until(exec, [&] { return spy.size() > 0 && held_pub->get_subscription_count() > 0; });
  ASSERT_GT(spy.size(), 0U);
  const auto seed = spy.latest().stop_epoch;
  const auto report = [&](std::uint64_t count) {
    std_msgs::msg::UInt64 msg;
    msg.data = count;
    held_pub->publish(msg);
  };

  report(seed);
  const auto seen = spy.size();
  spin_until(exec, [&] { return spy.size() > seen; });
  EXPECT_FALSE(node->fault_latched()) << "a count the kernel already has is no stop";

  report(seed + 3);
  spin_until(exec, [&] { return node->fault_latched() && spy.latest().stop_epoch == seed + 3; });
  EXPECT_TRUE(node->fault_latched());
  EXPECT_EQ(spy.latest().stop_epoch, seed + 3);

  report(seed + 5);  // latched already: the count still moves, and shows at once
  spin_until(exec, [&] { return spy.latest().stop_epoch == seed + 5; });
  EXPECT_EQ(spy.latest().stop_epoch, seed + 5);

  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
  auto fut = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  spin_until(exec, [&] { return !spy.latest().latched; });
  EXPECT_FALSE(spy.latest().latched);
  report(seed + 5);  // a report that was on its way at the reset
  const auto after = spy.size();
  spin_until(exec, [&] { return spy.size() > after; });
  EXPECT_FALSE(node->fault_latched()) << "an old report must not undo a reset";

  // A count that would let a later stop wrap only latches.
  report(std::numeric_limits<std::uint64_t>::max());
  spin_until(exec, [&] { return node->fault_latched(); });
  EXPECT_TRUE(node->fault_latched());
  spin_until(exec, [&] { return spy.latest().latched; });
  EXPECT_EQ(spy.latest().stop_epoch, seed + 5);

  // A count that high may still be taken: a HAL one stop ahead of it must not stay stuck.
  const auto half = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  for (const std::uint64_t count : {half, half + 2}) {
    report(count);
    spin_until(exec, [&] { return spy.latest().stop_epoch == count; });
    EXPECT_EQ(spy.latest().stop_epoch, count);
  }
}

// A node that starts late learns from the status alone that the robot was stopped before it
// could listen: a reset, a deactivation and a reconfigure all leave never_stopped false.
TEST_F(LifecycleKernelTest, AStopIsRememberedOnTheStatusUntilTheProcessEnds) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("estop_reset_cooldown_s", 0.2);
  overrides.emplace_back("hal_mode", std::string("sim"));  // a real robot needs a stop record
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_never_stopped", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  const auto ok = osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
  ASSERT_EQ(node->on_configure(unconf), ok);

  rclcpp::Node helper("never_stopped_helper");
  StatusSpy spy(helper);
  auto estop_pub = helper.create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  ASSERT_EQ(node->on_activate(inactive), ok);
  spin_until(exec, [&] { return spy.size() > 0; });
  ASSERT_GT(spy.size(), 0U);
  EXPECT_TRUE(spy.latest().never_stopped);

  spin_until(exec, [&] { return estop_pub->get_subscription_count() > 0; });
  estop_pub->publish(std_msgs::msg::Empty{});
  spin_until(exec, [&] { return spy.latest().latched; });
  ASSERT_TRUE(spy.latest().latched);
  EXPECT_FALSE(spy.latest().never_stopped);

  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
  client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  spin_until(exec, [&] { return !spy.latest().latched; });
  ASSERT_FALSE(spy.latest().latched);
  EXPECT_FALSE(spy.latest().never_stopped) << "a reset does not undo that it was stopped";

  ASSERT_EQ(node->on_deactivate(active), ok);
  ASSERT_EQ(node->on_cleanup(inactive), ok);
  ASSERT_EQ(node->on_configure(unconf), ok);
  const auto before = spy.size();
  ASSERT_EQ(node->on_activate(inactive), ok);
  spin_until(exec, [&] { return spy.size() > before; });
  ASSERT_GT(spy.size(), before);
  EXPECT_FALSE(spy.latest().never_stopped) << "nor does a reconfigure";
}

// A stop heard before activation is remembered although nothing was published then.
TEST_F(LifecycleKernelTest, AStopResetBeforeActivationIsStillReported) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("estop_reset_cooldown_s", 0.2);
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_stopped_inactive", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  const auto ok = osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
  ASSERT_EQ(node->on_configure(unconf), ok);

  rclcpp::Node helper("stopped_inactive_helper");
  StatusSpy spy(helper);
  auto estop_pub = helper.create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());
  spin_until(exec, [&] { return estop_pub->get_subscription_count() > 0; });
  estop_pub->publish(std_msgs::msg::Empty{});
  spin_until(exec, [&] { return node->fault_latched(); });
  ASSERT_TRUE(node->fault_latched());
  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
  client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  spin_until(exec, [&] { return !node->fault_latched(); });
  ASSERT_FALSE(node->fault_latched());

  ASSERT_EQ(node->on_activate(inactive), ok);
  spin_until(exec, [&] { return spy.size() > 0; });
  ASSERT_GT(spy.size(), 0U);
  EXPECT_FALSE(spy.latest().latched);
  EXPECT_FALSE(spy.latest().never_stopped);
}

// ADR-0140: every foreign /openral/estop advances SafetyStatus.stop_epoch by one, and an
// accepted reset publishes /openral/estop_cleared naming the newest stop it covers. Only
// the kernel publishes the release; a HAL or runner holding a newer stop refuses it.
TEST_F(LifecycleKernelTest, AnAcceptedResetPublishesAReleaseNamingTheStopsItCovers) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("estop_reset_cooldown_s", 0.2);
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_stop_epoch", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("stop_epoch_helper");
  StatusSpy spy(helper);
  std::vector<openral_msgs::msg::EstopCleared> releases;
  auto release_sub = helper.create_subscription<openral_msgs::msg::EstopCleared>(
      "/openral/estop_cleared", rclcpp::QoS(10).reliable(),
      [&releases](const openral_msgs::msg::EstopCleared::SharedPtr m) { releases.push_back(*m); });
  auto estop_pub = helper.create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  auto client = helper.create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());
  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  spin_until(exec, [&] { return estop_pub->get_subscription_count() > 0; });

  auto reset = [&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
    auto fut = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    spin_until(
        exec,
        [&] { return fut.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready; },
        std::chrono::milliseconds(2000));
    EXPECT_EQ(fut.wait_for(std::chrono::milliseconds(0)), std::future_status::ready);
    return fut.get()->success;
  };

  // Seeded from the wall clock: a restarted kernel never counts below its predecessor.
  ASSERT_TRUE(reset());  // nothing latched: a release of what the kernel has seen
  spin_until(exec, [&] { return !releases.empty(); });
  ASSERT_EQ(releases.size(), 1U);
  EXPECT_EQ(releases.back().reason, "not_latched");
  const std::uint64_t base = releases.back().stop_epoch;
  EXPECT_GT(base, 1'000'000'000'000'000ULL) << "seeded from wall-clock microseconds";

  // Two foreign stops (a dashboard publishes several copies): two counts.
  estop_pub->publish(std_msgs::msg::Empty{});
  estop_pub->publish(std_msgs::msg::Empty{});
  spin_until(exec, [&] { return spy.latest().latched && spy.latest().stop_epoch == base + 2; });
  EXPECT_TRUE(spy.latest().latched);
  EXPECT_EQ(spy.latest().stop_epoch, base + 2) << "one count per /openral/estop message";

  ASSERT_TRUE(reset());
  spin_until(exec, [&] { return releases.size() == 2; });
  ASSERT_EQ(releases.size(), 2U);
  EXPECT_EQ(releases.back().reason, "estop_reset");
  EXPECT_EQ(releases.back().stop_epoch, base + 2) << "the release covers both stops";
  spin_until(exec, [&] { return !spy.latest().latched; });
  EXPECT_EQ(spy.latest().stop_epoch, base + 2) << "a release never changes the count";

  // A refused reset (inside the cooldown) publishes no release.
  estop_pub->publish(std_msgs::msg::Empty{});
  spin_until(exec, [&] { return node->fault_latched(); });
  auto early = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  spin_until(exec, [&] {
    return early.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
  });
  ASSERT_FALSE(early.get()->success);
  spin_until(exec, [] { return false; }, std::chrono::milliseconds(100));
  EXPECT_EQ(releases.size(), 2U) << "no release without an accepted reset";
}

// A non-latching upstream-unavailability drop reports a DROP_* code (NOT a
// latch), and the recovery back to accepting chunks clears it.
TEST_F(LifecycleKernelTest, StateUnavailableDropAndRecoveryPublishSafetyStatus) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(velocity_capable_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_status_unavail", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("status_unavail_helper");
  StatusSpy spy(helper);
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  std::string evidence_json;
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", rclcpp::QoS(10).reliable(),
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr m) {
        evidence_json = m->evidence_json;
      });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  openral_msgs::msg::ActionChunk vel;
  vel.control_mode = 1;  // JOINT_VELOCITY — needs the measured seed
  vel.horizon = 1;
  vel.n_dof = 2;
  vel.flat = {0.05, 0.05};
  // No /joint_states yet → the seed gate drops fail-closed, without latching.
  spin_until(exec, [&] {
    cand_pub->publish(vel);
    return spy.saw(false, openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE);
  });
  ASSERT_TRUE(spy.saw(false, openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE));
  EXPECT_FALSE(spy.latest().latched)
      << "an unavailable upstream input drops the chunk; it must not read as a latch";
  EXPECT_FALSE(node->fault_latched());
  // Never received: reported as stale perception on /joint_states, aged from
  // the kernel's activation, against the measured-state deadline (500 ms).
  spin_until(exec, [&] { return !evidence_json.empty(); });
  EXPECT_EQ(evidence_field(evidence_json, "kind"), "perception") << evidence_json;
  EXPECT_EQ(evidence_field(evidence_json, "sensor_id"), "/joint_states") << evidence_json;
  EXPECT_DOUBLE_EQ(std::stod(evidence_field(evidence_json, "threshold_ms")), 500.0)
      << evidence_json;
  EXPECT_GE(std::stod(evidence_field(evidence_json, "staleness_ms")), 0.0) << evidence_json;

  // Seed the state and re-send: the chunk now passes, and the recovery
  // transition must clear the drop reason on the latched topic.
  sensor_msgs::msg::JointState js;
  js.name = {"j0", "j1"};
  js.position = {0.0, 0.0};
  spin_until(
      exec,
      [&] {
        js_pub->publish(js);
        cand_pub->publish(vel);
        return spy.latest().drop_reason == openral_msgs::msg::SafetyStatus::DROP_NONE;
      },
      std::chrono::milliseconds(3000));
  EXPECT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_NONE)
      << "recovery must clear the drop reason, not leave it stuck on the last drop";
  EXPECT_FALSE(spy.latest().latched);
  EXPECT_GT(node->chunks_passed(), 0U);
}

// The property the whole topic exists for (ADR-0096, Decision): a subscriber
// that connects AFTER the transition still receives the current value. This
// is what TRANSIENT_LOCAL buys and what /openral/estop and
// /openral/failure/safety (both VOLATILE) cannot deliver by construction.
TEST_F(LifecycleKernelTest, LateSubscriberReceivesTheLatchedSafetyStatus) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(minimal_envelope_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_status_late", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node early("status_late_early");
  auto estop_pub = early.create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(early.get_node_base_interface());

  estop_pub->publish(std_msgs::msg::Empty{});
  spin_until(exec, [&] { return node->fault_latched(); });
  ASSERT_TRUE(node->fault_latched()) << "precondition: the kernel is latched";

  // Only NOW does the consumer show up — a dashboard tab opened mid-mission,
  // or a runner reconnecting after a crash.
  rclcpp::Node late("status_late_joiner");
  StatusSpy spy(late);
  exec.add_node(late.get_node_base_interface());
  spin_until(exec, [&] { return !spy.empty(); }, std::chrono::milliseconds(3000));

  ASSERT_FALSE(spy.empty())
      << "a late subscriber must receive the durable latched value it never witnessed";
  EXPECT_TRUE(spy.all().front().latched)
      << "the FIRST sample a late joiner gets must already say the kernel is latched";
  EXPECT_EQ(spy.all().front().drop_reason, openral_msgs::msg::SafetyStatus::DROP_EXTERNAL_ESTOP);
}

// ── declaration liveness in the kernel's own clock domain ───────────────────
// 2026-08-14 clock-domain fix moved declaration-expiry-on-a-dead-stream off
// World State onto two existing kernel-side gates: the attachment freshness
// deadline (attached_collision_deadline_s — refuses candidates while the
// payload model is stale) and the per-candidate place_declaration_live()
// backstop (drops the allowance once the declaration's own timeout passes
// without a retraction). Neither was tested; these two tests are that test.
//
// Fixture geometry, hand-computed so the amendment's two margins land on
// either side of one true clearance (making "is the allowance in force?"
// observable on /openral/safe_action):
//   link0        revolute about +z at origin, capsule r = 10 mm (130 mm
//                clearance to the wall in every tested configuration)
//   payload      box, half-extents 20 mm, attached to link0 at (0.10,0,0),
//                +x face at x = 0.120 m
//   occupancy    one 25 mm cell, cube x in [0.140, 0.165], y/z in +/-12.5 mm
//   true surface distance payload -> cell               = 0.020 m
//   attached margin                            0.030 m  -> STOP
//   attached margin - min(1.5 x resolution, 40 mm)  -0.0075 m  -> CLEAR
// Reduced margin was 0.005 m until ADR-0097's Second Amendment (2026-08-15)
// raised the allowance from min(one voxel, 2.5 cm) to min(1.5 x voxel, 4 cm);
// both values sit CLEAR of the same 0.020 m clearance, so what these tests
// observe (allowance in force or withdrawn) is unchanged by the calibration.
namespace {

std::vector<rclcpp::Parameter> place_declaration_params() {
  return {
      {"n_dof", std::int64_t{1}},
      {"joint_position_min", std::vector<double>{-3.14}},
      {"joint_position_max", std::vector<double>{3.14}},
      {"joint_velocity_max", std::vector<double>{3.15}},
      {"joint_torque_max", std::vector<double>{5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{64}},
      {"attached_collision_enabled", true},
      {"attached_collision_margin_m", 0.03},
      {"attached_collision_deadline_ms", 200.0},
      {"attached_max_objects", std::int64_t{1}},
      {"attached_max_primitives", std::int64_t{1}},
      {"attached_max_touch_links", std::int64_t{1}},
      {"attached_contact_tolerance_m", 0.001},
      {"collision_n_links", std::int64_t{1}},
      {"collision_parent", std::vector<std::int64_t>{-1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1}},  // revolute
      {"collision_dof_index", std::vector<std::int64_t>{0}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0}},
      {"collision_capsule_radius", std::vector<double>{0.01}},
      {"collision_capsule_half_length", std::vector<double>{0.0}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"link0"}},
      {"collision_joint_names", std::vector<std::string>{"j0"}},
      {"collision_state_deadline_ms", 5000.0},
  };
}

// The single 25 mm occupied cell the declared payload approaches, published in
// the base frame the region is declared in.
openral_msgs::msg::OccupancyVoxels declared_target_voxels() {
  openral_msgs::msg::OccupancyVoxels vox;
  // Identity: a base-aligned synthetic lattice. `OccupancyVoxels` is oriented,
  // and an unset orientation is the all-zero quaternion, which the ingest
  // refuses -- leaving this test asserting a fault it never meant to cause.
  vox.orientation.w = 1.0;
  vox.header.frame_id = "base_link";
  vox.resolution = 0.025;
  vox.size_x = 1;
  vox.size_y = 1;
  vox.size_z = 1;
  vox.origin.x = 0.140;
  vox.origin.y = -0.0125;
  vox.origin.z = -0.0125;
  vox.occupancy.assign(1, 1);
  return vox;
}

// One carried payload plus the live place declaration scoped to it.
// attachment_stamp_ns is the *stream's* stamp (freshness deadline);
// declaration_stamp_ns is the *declaration's* (backstop) — separate clocks
// is the whole fix. carrying == false is the pre-grasp/post-release beat:
// the declaration rides every heartbeat for the whole goal, attached or not.
//
// target_face_x is ADR-0098's half: 0.0 publishes a region with no geometry
// (pre-ADR-0098 tests); anything else publishes the declared target as a
// 100 mm box whose -x face (the one approached) sits there. Cell spans x in
// [0.140, 0.165], so a face at 0.155 is a shelf the 25 mm lattice over-states
// by 15 mm — the quantisation error the blanket allowance was guessing at.
openral_msgs::msg::WorldStateStamped
declared_carry_state(std::int64_t attachment_stamp_ns, std::int64_t declaration_stamp_ns,
                     double timeout_s, bool carrying = true, std::uint64_t revision = 1,
                     double payload_x = 0.10, double target_face_x = 0.0,
                     std::string evidence_kind = {}, std::string evidence_ref = {},
                     std::string target_id = "sim:cab_1_left_group_main") {
  openral_msgs::msg::WorldStateStamped msg;
  msg.attachment_stamp_ns = attachment_stamp_ns;
  msg.attachment_revision = revision;

  if (carrying) {
    openral_msgs::msg::AttachedCollisionObject obj;
    obj.object_id = "sim:obj_main";
    obj.attach_link = "link0";
    obj.evidence_kind = std::move(evidence_kind);
    obj.evidence_ref = std::move(evidence_ref);
    // `payload_x` 0.10 is the approach pose these tests were built around (the
    // payload's +x face at 0.120, 20 mm clear of the cell). The advisory-band
    // tests push it in to 0.130 so the face lands 10 mm INSIDE the cell —
    // arrived, not approaching.
    obj.pose_in_link.position.x = payload_x;
    obj.pose_in_link.orientation.w = 1.0;
    openral_msgs::msg::AttachedCollisionPrimitive prim;
    prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    prim.shape_dimensions = {0.02, 0.02, 0.02};
    prim.pose_in_object.orientation.w = 1.0;
    obj.primitives.push_back(prim);
    msg.attached_objects.push_back(obj);
  }

  msg.place_declaration_valid = true;
  msg.place_declaration.target_id = std::move(target_id);
  msg.place_declaration.object_id = "sim:obj_main";
  msg.place_declaration.rskill_id = "place_in_cabinet";
  msg.place_declaration.trace_id = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
  msg.place_declaration.active = true;
  msg.place_declaration.stamp_ns = declaration_stamp_ns;
  msg.place_declaration.timeout_s = timeout_s;
  msg.place_declaration.region_valid = true;
  msg.place_declaration.region.frame_id = "base_link";
  msg.place_declaration.region.pose.position.x = 0.15;
  msg.place_declaration.region.pose.orientation.w = 1.0;
  msg.place_declaration.region.half_extents.x = 0.05;
  msg.place_declaration.region.half_extents.y = 0.05;
  msg.place_declaration.region.half_extents.z = 0.05;
  msg.place_declaration.region.evidence_ref = "mujoco_body_subtree:cab_1_left_group_main";
  msg.place_declaration.region.stamp_ns = declaration_stamp_ns;
  if (target_face_x != 0.0) {
    openral_msgs::msg::AttachedCollisionPrimitive shelf;
    shelf.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    shelf.shape_dimensions = {0.05, 0.05, 0.05};
    // Posed in the region's own frame — the robot base frame — not relative to
    // the region box.
    shelf.pose_in_object.position.x = target_face_x + 0.05;
    shelf.pose_in_object.orientation.w = 1.0;
    msg.place_declaration.region.geometry.push_back(shelf);
  }
  return msg;
}

// The reactive JOINT_POSITION candidate the tests replay: one row at the
// measured configuration, so the geometry never moves and the only thing that
// can change the verdict is which margin the payload is gated against.
openral_msgs::msg::ActionChunk declared_carry_chunk() {
  openral_msgs::msg::ActionChunk chunk;
  chunk.control_mode = 0;  // JOINT_POSITION
  chunk.horizon = 1;
  chunk.n_dof = 1;
  chunk.flat = {0.0};
  chunk.rskill_id = "place_in_cabinet";
  return chunk;
}

// ── Log capture ─────────────────────────────────────────────────────────────
//
// The kernel's own rcutils sink, redirected — not a logging double. What is
// under test here IS the emitted line: which reason it names, at what severity,
// and how many times a standing state produces it.
std::mutex g_log_mutex;
std::vector<std::pair<int, std::string>> g_log_lines;

void capture_log_handler(const rcutils_log_location_t* /*location*/, int severity,
                         const char* /*name*/, rcutils_time_point_value_t /*timestamp*/,
                         const char* format, va_list* args) {
  char buffer[1024];
  va_list copy;
  va_copy(copy, *args);
  const int written = std::vsnprintf(buffer, sizeof(buffer), format, copy);
  va_end(copy);
  if (written < 0) {
    return;
  }
  const std::lock_guard<std::mutex> lock(g_log_mutex);
  g_log_lines.emplace_back(severity, std::string(buffer));
}

// Installs the capture sink for one test and always puts the previous one back
// (an ASSERT_* returns early, and a leaked sink would follow into the next
// test).
class LogCapture {
public:
  LogCapture() : previous_(rcutils_logging_get_output_handler()) {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_lines.clear();
    rcutils_logging_set_output_handler(capture_log_handler);
  }
  ~LogCapture() { rcutils_logging_set_output_handler(previous_); }
  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;
  LogCapture(LogCapture&&) = delete;
  LogCapture& operator=(LogCapture&&) = delete;

  /// Index of the first line holding `needle`; past the end when there is none.
  std::size_t first(const std::string& needle) const {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    const auto it =
        std::find_if(g_log_lines.begin(), g_log_lines.end(), [&needle](const auto& line) {
          return line.second.find(needle) != std::string::npos;
        });
    return static_cast<std::size_t>(std::distance(g_log_lines.begin(), it));
  }

  std::size_t count(const std::string& needle) const {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    std::size_t n = 0;
    for (const auto& line : g_log_lines) {
      if (line.second.find(needle) != std::string::npos) {
        ++n;
      }
    }
    return n;
  }

  // Highest severity any captured line mentioning `needle` was emitted at.
  int max_severity(const std::string& needle) const {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    int worst = 0;
    for (const auto& line : g_log_lines) {
      if (line.second.find(needle) != std::string::npos) {
        worst = std::max(worst, line.first);
      }
    }
    return worst;
  }

  std::string joined() const {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    std::string out;
    for (const auto& line : g_log_lines) {
      out += line.second;
      out += "\n";
    }
    return out;
  }

private:
  rcutils_logging_output_handler_t previous_;
};

}  // namespace

// A stalled attachment stream refuses EVERY candidate action, and an armed place
// region does not survive that gate.
//
// The clock-domain fix made this deadline the backstop for a producer that stops
// publishing: World State cannot expire a declaration it is no longer being told
// about, because a stream that has stopped cannot advance the stream clock. The
// property that has to hold is stronger than "the allowance stops" — while the
// payload model is stale the kernel does not know what it is carrying, so it
// must refuse the whole action (`attached_unavailable`), region or no region.
TEST_F(LifecycleKernelTest, StalledAttachmentStreamRefusesEveryCandidateEvenWithAnArmedRegion) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_stalled", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_stalled_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        evidence_json = msg->evidence_json;
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto chunk = declared_carry_chunk();

  // Warm-up, before any candidate action is offered. The grid frame has to land
  // before the declaration that names it (a region declared against a frame the
  // kernel has not seen is refused, correctly, as a frame mismatch), and the
  // region has to be armed before the first chunk — otherwise the payload is
  // stopped for the right reason at the wrong time and the fault latches.
  const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < warm_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0));
    exec.spin_some(std::chrono::milliseconds(5));
  }

  // Phase 1 — a live stream with a live declaration. The chunk passes ONLY
  // because the declared allowance is in force (0.020 m of true clearance
  // against a 0.030 m margin reduced to 0.005 m), which is what makes this an
  // observation of the armed region and not just of a clear scene.
  const auto pass_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < pass_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0));
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_GT(safe_count.load(), 0)
      << "the declared approach must pass while the stream and the declaration are both live; "
         "chunks_dropped="
      << node->chunks_dropped();
  ASSERT_FALSE(node->fault_latched());

  // Phase 2 — the attachment stream dies. Everything else stays alive: voxels,
  // measured state, and the region the kernel already ingested and armed. Spin
  // the settling window rather than sleeping through it, so phase 1's in-flight
  // approvals are delivered and counted BEFORE the baseline is taken; anything
  // that arrives after it really is a chunk the stale gate let through.
  const auto settle_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  while (std::chrono::steady_clock::now() < settle_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  const int passed_before = safe_count.load();
  const std::uint64_t dropped_before = node->chunks_dropped();
  for (std::uint64_t i = 0; i < 3; ++i) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(chunk);
    const auto drop_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (node->chunks_dropped() == dropped_before + i &&
           std::chrono::steady_clock::now() < drop_deadline) {
      exec.spin_some(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(node->chunks_dropped(), dropped_before + i + 1)
        << "candidate " << i << " must be refused while the payload model is stale";
  }
  EXPECT_EQ(safe_count.load(), passed_before)
      << "not one candidate may reach /openral/safe_action on a stalled attachment stream — an "
         "armed place region must not outlive the freshness gate that vouches for the payload";
  ASSERT_FALSE(evidence_json.empty()) << "a fail-closed drop must publish a FailureTrigger";
  EXPECT_EQ(evidence_field(evidence_json, "kind"), "perception") << evidence_json;
  EXPECT_EQ(evidence_field(evidence_json, "sensor_id"), "/openral/world_state_fast")
      << "the refusal must name the stale attachment stream, not something downstream of it: "
      << evidence_json;
  EXPECT_GT(std::stod(evidence_field(evidence_json, "staleness_ms")),
            std::stod(evidence_field(evidence_json, "threshold_ms")))
      << evidence_json;
  EXPECT_FALSE(node->fault_latched())
      << "a stale input is fail-closed, not a latched fault: motion resumes when the stream does";
}

// The declaration's own backstop expires the allowance per candidate action, in
// the kernel's clock, while the attachment stream stays perfectly fresh.
//
// This is the other half of the clock-domain fix: liveness is judged where the
// stamp is read. The stream heartbeats at a fresh stamp on every beat (so the
// freshness gate above never fires) while the declaration keeps its original
// stamp, and the ingested region stays valid — only `place_declaration_live()`
// changes its answer. The same chunk that passed under the allowance must stop
// once the backstop lapses, which is the allowance being withdrawn and nothing
// else.
TEST_F(LifecycleKernelTest, PlaceDeclarationBackstopExpiresTheAllowancePerCandidate) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_expiry", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_expiry_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        if (evidence_json.empty()) {
          evidence_json = msg->evidence_json;
        }
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto chunk = declared_carry_chunk();
  // Stamped once, in the kernel's clock, and never re-stamped: the declaration
  // belongs to the dispatching runner, and a heartbeat republishing it does not
  // make it younger.
  const std::int64_t declaration_stamp_ns = node->now().nanoseconds();
  const double timeout_s = 1.5;

  // Warm-up (see the stalled-stream test): grid frame first, then the
  // declaration, and no candidate action until the region is armed.
  const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < warm_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), declaration_stamp_ns, timeout_s,
                                         true, 1, 0.10, 0.0, "pinch_fallback",
                                         "ambiguous:trk3,trk4"));
    exec.spin_some(std::chrono::milliseconds(5));
  }

  const auto pass_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(600);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < pass_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), declaration_stamp_ns, timeout_s,
                                         true, 1, 0.10, 0.0, "pinch_fallback",
                                         "ambiguous:trk3,trk4"));
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_GT(safe_count.load(), 0)
      << "while the declaration is live the payload must be allowed to approach the declared "
         "target; chunks_dropped="
      << node->chunks_dropped();
  ASSERT_FALSE(node->fault_latched());

  // Past the backstop. The stream keeps heartbeating at a fresh stamp — so the
  // attachment gate stays satisfied and the region is re-ingested on every beat
  // — but the declaration is now older than its own timeout, so the allowance is
  // gone and the identical chunk stops on the identical cell. The window is
  // spun, not slept, so the stream stays fresh across it (this test is about the
  // declaration's clock, not the stream's) and phase 1's in-flight approvals are
  // delivered before the baseline is taken.
  const auto expiry_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(1600);  // > the 1.5 s backstop
  while (std::chrono::steady_clock::now() < expiry_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), declaration_stamp_ns, timeout_s,
                                         true, 1, 0.10, 0.0, "pinch_fallback",
                                         "ambiguous:trk3,trk4"));
    exec.spin_some(std::chrono::milliseconds(5));
  }
  const int passed_before = safe_count.load();
  const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < stop_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), declaration_stamp_ns, timeout_s,
                                         true, 1, 0.10, 0.0, "pinch_fallback",
                                         "ambiguous:trk3,trk4"));
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  // Let the stop's evidence arrive: the latch flips inside the kernel before the
  // FailureTrigger reaches this process.
  const auto evidence_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (evidence_json.empty() && std::chrono::steady_clock::now() < evidence_deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(node->fault_latched())
      << "an expired declaration must stop granting the allowance on the very next candidate "
         "action, not at the next world-state message; passes since expiry="
      << (safe_count.load() - passed_before);
  EXPECT_EQ(safe_count.load(), passed_before) << "no candidate may pass on an expired declaration";
  ASSERT_FALSE(evidence_json.empty());
  RecordProperty("attached_collision_evidence_json", evidence_json);
  EXPECT_EQ(evidence_field(evidence_json, "link_a"), "attached:sim:obj_main")
      << "the stop must name the payload the withdrawn allowance belonged to: " << evidence_json;
  EXPECT_NEAR(std::stod(evidence_field(evidence_json, "min_distance_m")), 0.02, 1e-6)
      << "the reported distance is the pair's true one — only the margin it was gated against "
         "moved: "
      << evidence_json;
  EXPECT_NE(evidence_json.find(R"("payload_evidence_kind":"pinch_fallback")"), std::string::npos)
      << evidence_json;
  EXPECT_NE(evidence_json.find(R"("payload_evidence_ref":"ambiguous:trk3,trk4")"),
            std::string::npos)
      << evidence_json;
}

// The ADR-0100 contact-force gate stops with no geometric pair, so the hit it
// reports carries no distance (+infinity inside the kernel). The evidence is JSON
// decoded as `openral_core.CollisionEvidence` (`allow_inf_nan=False`): a bare `inf`
// token is not JSON, so the whole stop lost its detail downstream. The distance is
// written as the kernel's not-evaluated sentinel instead (`fold_pair`,
// collision.cpp), which every consumer already reads as "no distance evaluated".
TEST_F(LifecycleKernelTest, AContactForceGateStopPublishesParseableEvidence) {
  const LogCapture logs;
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_force_gate_evidence", opts);
  // `on_cleanup` is where `shutdown_tracing()` flushes the BatchSpanProcessor; an early
  // `ASSERT_*` return must still deactivate and clean up (as `GraspRig` does), or the
  // processor races process teardown. Each step runs only if its transition succeeded.
  bool configured = false;
  bool active = false;
  struct Teardown {
    osk::SafetyKernelLifecycleNode& kernel;
    const bool& configured;
    const bool& active;
    ~Teardown() {
      if (active) {
        kernel.on_deactivate(
            rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac"));
      }
      if (configured) {
        kernel.on_cleanup(
            rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in"));
      }
    }
  } const teardown{*node, configured, active};
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  configured =
      node->on_configure(unconf) == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
  ASSERT_TRUE(configured);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  active = node->on_activate(inactive) == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
  ASSERT_TRUE(active);

  rclcpp::Node helper("force_gate_evidence_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        if (evidence_json.empty() &&
            msg->kind == openral_msgs::msg::FailureTrigger::KIND_COLLISION) {
          evidence_json = msg->evidence_json;
        }
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto chunk = declared_carry_chunk();
  const std::int64_t declaration_stamp_ns = node->now().nanoseconds();
  // The approach pose every geometric check passes under the live declaration (the
  // expiry test above proves that), so the force gate is the only thing that can stop
  // it: a calibrated 50 N against the declared target, past the declared 30 N.
  const auto carry_with_force = [&]() {
    auto state = declared_carry_state(node->now().nanoseconds(), declaration_stamp_ns, 5.0);
    state.place_declaration.contact_force_threshold_n = 30.0;
    auto& obj = state.attached_objects.front();
    obj.contact_force_valid = true;
    obj.contact_force.target_id = state.place_declaration.target_id;
    obj.contact_force.magnitude_n = 50.0;
    obj.contact_force.magnitude_calibrated = true;
    obj.contact_force.calibration_ref = "test:load_cell";
    obj.contact_force.stamp_ns = node->now().nanoseconds();
    return state;
  };

  const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!node->fault_latched() && std::chrono::steady_clock::now() < stop_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(carry_with_force());
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  const auto evidence_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (evidence_json.empty() && std::chrono::steady_clock::now() < evidence_deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(node->fault_latched()) << "a calibrated force past the declared bound must stop";
  ASSERT_FALSE(evidence_json.empty()) << "the force-gate stop must publish CollisionEvidence";
  RecordProperty("force_gate_evidence_json", evidence_json);
  EXPECT_EQ(evidence_field(evidence_json, "link_a"), "attached:sim:obj_main") << evidence_json;
  EXPECT_EQ(evidence_field(evidence_json, "link_b_or_object"), "force:sim:cab_1_left_group_main")
      << "this must be the force gate's stop, not a geometric one: " << evidence_json;
  // JSON has no token for a non-finite number. The stream prints them as a bare `inf` /
  // `nan` (with a sign) where a value starts; a quoted identifier never matches this.
  EXPECT_FALSE(std::regex_search(evidence_json, std::regex(R"([:,\[]-?(inf|nan))")))
      << evidence_json;
  EXPECT_EQ(evidence_field(evidence_json, "min_distance_m"), "-1.7976931348623157e+308")
      << "no pair was measured: the distance is the not-evaluated sentinel, which round-trips "
         "to Python's -sys.float_info.max: "
      << evidence_json;
  EXPECT_EQ(evidence_field(evidence_json, "sweep_min_distance_m"), "") << evidence_json;
  // The log line offline tools read says "not evaluated" (`nan`), never `inf`: a parser would
  // take `inf` for an unbounded clearance, a stop with nothing near it.
  EXPECT_GE(logs.count("safety.collision kind="), 1U);
  EXPECT_LT(logs.first("safety.collision kind="), logs.first("safety.contact_force_gate"))
      << "the stop is out before any line about it";
  EXPECT_GE(logs.count("min_distance_m=nan"), 1U);
  EXPECT_EQ(logs.count("min_distance_m=inf"), 0U);
  EXPECT_EQ(logs.count("min_distance_m=-inf"), 0U);
}

// ── What the place-region refusals say, and how often they say it ────────────

// A declaration published before the grasp lands is the NORMAL state, and the
// kernel says so once.
//
// Round-8 (`spark:~/openral-runs/2026-08-15-round8/`) logged this as
// `safety.place_region_rejected reason=bounds`, at WARN, on every attachment
// heartbeat — 672-811 lines per run. Three things were wrong with that and all
// three are pinned here: the reason was not a bound (the object mask was empty
// because no payload was attached yet), the severity claimed a fault where there
// is none, and a standing state was re-announced at the heartbeat rate instead
// of on its transition.
// payload_world_contact_refuses: the carried payload's world contact (the stop above, with
// the declaration long expired) refuses each chunk and never latches; the e-stop stays for
// the robot's own links.
// A sim slower than real time republishes a stale position, then the whole step at once
// (aisle m47-m49): over the previous message alone that step read 10x its real rate.
TEST(JointRateWindow, ReadsABurstAtTheRateItMovedOverTheWindow) {
  osk::JointRateWindow w;
  const std::int64_t window_ns = 100'000'000;  // 0.1 s
  EXPECT_LT(w.rate(), 0.0) << "no rate before two samples";
  std::int64_t t = 1'000'000'000;
  for (int k = 0; k < 9; ++k, t += 10'000'000) {
    w.push(t, 0.0, window_ns);  // stale: the same position, new stamps
  }
  w.push(t, 0.05, window_ns);  // the step that accrued over ~0.1 s arrives at once
  EXPECT_NEAR(w.rate(), 0.05 / 0.09, 1e-6) << "0.05 rad over the 90 ms window, not over 10 ms";
  // A back-and-forth inside the window counts in full: its path, not its net displacement.
  osk::JointRateWindow b;
  b.push(1'000'000'000, 0.0, window_ns);
  b.push(1'050'000'000, 0.1, window_ns);
  b.push(1'100'000'000, 0.0, window_ns);
  EXPECT_NEAR(b.rate(), 0.2 / 0.1, 1e-6);
  // Old samples leave the window, keeping the one that spans its start.
  b.push(1'150'000'000, 0.0, window_ns);
  b.push(1'200'000'000, 0.0, window_ns);
  b.push(1'250'000'000, 0.0, window_ns);
  EXPECT_NEAR(b.rate(), 0.0, 1e-9);
  // A repeated stamp is ignored.
  b.push(1'250'000'000, 5.0, window_ns);
  EXPECT_NEAR(b.rate(), 0.0, 1e-9);
  // A stamp that goes back starts over: no rate until two new samples, never the old one.
  b.push(1'200'000'000, 5.0, window_ns);
  EXPECT_LT(b.rate(), 0.0);
  b.push(1'210'000'000, 5.01, window_ns);
  EXPECT_NEAR(b.rate(), 0.01 / 0.01, 1e-6);
  // So does a gap longer than the window: the motion across it is not averaged over it.
  b.push(2'210'000'000, 6.0, window_ns);
  EXPECT_LT(b.rate(), 0.0);
}

// An unstamped or repeated joint state is not capped by the window's older rate (a still
// window would read its 10 rad/s as 0 and grant the contact allowance).
TEST(JointRateWindow, CorroboratesOnlyAMessageStampedPastTheLast) {
  static_assert(osk::rate_window_corroborates(1'050'000'000, 1'000'000'000));
  static_assert(!osk::rate_window_corroborates(0, 1'000'000'000));
  static_assert(!osk::rate_window_corroborates(1'000'000'000, 1'000'000'000));
  static_assert(!osk::rate_window_corroborates(900'000'000, 1'000'000'000));
}

// The refusal takes a payload's voxel contact only: the contact-force gate, a declared place
// target, an advisory hit, the robot's own links and every non-world kind still latch (or
// keep their own cap).
TEST(PayloadWorldRefusal, AppliesOnlyToAPayloadsVoxelContact) {
  using osk::payload_world_refusal_applies;
  EXPECT_TRUE(payload_world_refusal_applies(true, 'a', 'v', false, true));
  EXPECT_FALSE(payload_world_refusal_applies(false, 'a', 'v', false, true)) << "flag off";
  EXPECT_FALSE(payload_world_refusal_applies(true, 'a', 'f', false, true)) << "force gate";
  EXPECT_FALSE(payload_world_refusal_applies(true, 'a', 'p', false, true)) << "place target";
  EXPECT_FALSE(payload_world_refusal_applies(true, 'a', 'v', true, true)) << "advisory band";
  EXPECT_FALSE(payload_world_refusal_applies(true, 'l', 'v', false, true)) << "a robot link";
  EXPECT_FALSE(payload_world_refusal_applies(true, 'a', 'v', false, false)) << "self or peer";
}

// The flag is sim-only: a kernel on real hardware refuses to configure with it, whoever
// launched it.
TEST_F(LifecycleKernelTest, PayloadWorldContactRefusesIsRefusedOffSim) {
  rclcpp::NodeOptions opts;
  auto params = place_declaration_params();
  params.emplace_back("payload_world_contact_refuses", true);
  params.emplace_back("hal_mode", std::string("real"));
  opts.parameter_overrides(params);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_payload_world_real", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE);
}

TEST_F(LifecycleKernelTest, PayloadWorldContactRefusesWithoutLatchingWhenEnabled) {
  rclcpp::NodeOptions opts;
  auto params = place_declaration_params();
  params.emplace_back("payload_world_contact_refuses", true);
  params.emplace_back("hal_mode", std::string("sim"));  // the flag is sim-only
  opts.parameter_overrides(params);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_payload_world", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("payload_world_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  std::string evidence_json;
  rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
  failure_qos.reliable();
  auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos,
      [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
        if (evidence_json.empty()) {
          evidence_json = msg->evidence_json;
        }
      });

  openral_msgs::msg::SafetyStatus status;
  std::size_t statuses = 0;
  rclcpp::QoS status_qos(rclcpp::KeepLast(100));
  status_qos.reliable().transient_local();
  auto status_sub = helper.create_subscription<openral_msgs::msg::SafetyStatus>(
      "/openral/safety_status", status_qos,
      [&](const openral_msgs::msg::SafetyStatus::SharedPtr msg) {
        status = *msg;
        ++statuses;
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  auto chunk = declared_carry_chunk();
  chunk.runner_session_id = 0xABCDEF0123456789ULL;
  // Stamped well in the past: the declaration has lapsed, so nothing allows the payload's
  // contact with the declared cell.
  const std::int64_t declaration_stamp_ns = node->now().nanoseconds() - 10'000'000'000LL;
  const double timeout_s = 1.5;
  const auto beat = [&] {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), declaration_stamp_ns, timeout_s,
                                         true, 1, 0.10, 0.0, "pinch_fallback",
                                         "ambiguous:trk3,trk4"));
    exec.spin_some(std::chrono::milliseconds(5));
  };
  const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < warm_deadline) {
    beat();
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);
  while (std::chrono::steady_clock::now() < deadline) {
    beat();
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  const auto evidence_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (evidence_json.empty() && std::chrono::steady_clock::now() < evidence_deadline) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_FALSE(node->fault_latched()) << "a payload's world contact must not latch when enabled";
  EXPECT_EQ(safe_count.load(), 0) << "every chunk carrying the payload into the cell is refused";
  EXPECT_GT(node->chunks_dropped(), 1U);
  EXPECT_FALSE(evidence_json.empty());
  // openral-pro#131: drop_reason stays DROP_PAYLOAD_WORLD from here on, and still every refused
  // tick is named, well inside the 1 Hz refresh.
  EXPECT_EQ(status.drop_reason, openral_msgs::msg::SafetyStatus::DROP_PAYLOAD_WORLD);
  EXPECT_EQ(status.refused_tick_index, 0U) << "a chunk with no tick is not named";
  const auto named_from = std::chrono::steady_clock::now();
  for (std::uint32_t tick = 1; tick <= 5; ++tick) {
    beat();
    chunk.tick_index = tick;
    cand_pub->publish(chunk);
    const auto named_by = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (status.refused_tick_index != tick && std::chrono::steady_clock::now() < named_by) {
      exec.spin_some(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(status.refused_tick_index, tick);
    EXPECT_EQ(status.refused_runner_session_id, chunk.runner_session_id);
    EXPECT_EQ(status.refused_reason, openral_msgs::msg::SafetyStatus::DROP_PAYLOAD_WORLD);
    EXPECT_FALSE(status.latched);
  }
  EXPECT_LT(std::chrono::steady_clock::now() - named_from, std::chrono::seconds(3))
      << "named by the refusal, not by the 1 Hz refresh";
  // The other slots of a tick already named, and a chunk with no tick, add no status (the 1 Hz
  // refresh may).
  const std::size_t before = statuses;
  const std::uint64_t dropped_before = node->chunks_dropped();
  for (int i = 0; i < 10; ++i) {
    beat();
    auto slot = chunk;
    slot.tick_index = i < 5 ? chunk.tick_index : 0;
    cand_pub->publish(slot);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  EXPECT_GT(node->chunks_dropped(), dropped_before + 5);
  EXPECT_LE(statuses, before + 2);
  EXPECT_EQ(evidence_field(evidence_json, "link_a"), "attached:sim:obj_main") << evidence_json;
  // Drain the node's spans before it goes away (`on_cleanup` flushes the span processor).
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  EXPECT_EQ(node->on_deactivate(active), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(node->on_cleanup(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
}

TEST_F(LifecycleKernelTest, PreGraspDeclarationIsAnnouncedOnceAndNotAsARejection) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_pregrasp", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_pregrasp_helper");
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  // The grid frame first, so the region is judged against a frame the kernel
  // knows (a frame mismatch is a different refusal with its own reason).
  for (int i = 0; i < 5; ++i) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
  }

  const LogCapture logs;
  // 40 heartbeats of the pre-grasp state: an active declaration with a valid
  // region, and no payload attached yet.
  for (int i = 0; i < 40; ++i) {
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0, /*carrying=*/false));
    exec.spin_some(std::chrono::milliseconds(5));
  }

  EXPECT_EQ(logs.count("safety.place_region_rejected"), 0U)
      << "a declaration whose payload is not attached yet is not a refused region:\n"
      << logs.joined();
  EXPECT_EQ(logs.count("safety.place_region_not_armed reason=no_object"), 1U)
      << "the pre-grasp state is announced once, on its transition, not once per heartbeat:\n"
      << logs.joined();
  EXPECT_EQ(logs.max_severity("safety.place_region_not_armed"),
            static_cast<int>(RCUTILS_LOG_SEVERITY_INFO))
      << "no fault occurred: the margins in force are exactly the undeclared ones";
}

// A clean release logs the disarm once, as a drop.
//
// The declaration outlives the payload by design — it is retracted when the GOAL
// ends, not when the gripper opens — so the first heartbeat after a release
// carries a live declaration with nothing to scope it to. Ingesting that before
// the detach edge is handled turned every release into
// `place_region_rejected`, which is a producer-error report for something the
// kernel did on purpose.
TEST_F(LifecycleKernelTest, CleanDetachDropsTheRegionOnceInsteadOfRejectingIt) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_detach", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_detach_helper");
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  for (int i = 0; i < 5; ++i) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  // Carry, with the region armed.
  for (int i = 0; i < 10; ++i) {
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0));
    exec.spin_some(std::chrono::milliseconds(5));
  }

  const LogCapture logs;
  // Release: a new attachment revision carrying no objects, with the goal's
  // declaration still live, heartbeated 30 times.
  for (int i = 0; i < 30; ++i) {
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0, /*carrying=*/false,
                                         /*revision=*/2));
    exec.spin_some(std::chrono::milliseconds(5));
  }

  EXPECT_EQ(logs.count("safety.place_region_rejected"), 0U)
      << "a clean detach is not a refused region:\n"
      << logs.joined();
  EXPECT_EQ(logs.count("safety.place_region_dropped reason=detached"), 1U)
      << "the disarm is announced exactly once, naming the payload that took the region with "
         "it:\n"
      << logs.joined();
  EXPECT_EQ(logs.count("target=sim:cab_1_left_group_main"),
            logs.count("safety.place_region_dropped reason=detached") +
                logs.count("safety.place_region_not_armed reason=no_object"))
      << "every announced line stays attributable to the declaration (HZ-0097-2):\n"
      << logs.joined();
  EXPECT_LE(logs.count("safety.place_region_not_armed reason=no_object"), 1U)
      << "the standing post-release state is a transition, not a heartbeat:\n"
      << logs.joined();
}

// ── advisory band, end to end (#176) ──────────────────────────────────────────
// Difference the geometry tests can't see: what the NODE does with an
// advisory hit. A latched stop asserts /openral/estop and needs an operator
// /openral/estop_reset; an advisory refusal drops the chunk and leaves the
// kernel able to accept the next one.
//
// Both tests share the declared-carry fixture, moving the payload from
// approach (payload_x 0.10, face 20 mm clear of the cell) to arrived (0.130,
// face 10 mm inside it). At the fixture's 30 mm attached margin and 37.5 mm
// allowance the gate sits at -7.5 mm and the band floor at -12.5 mm, so
// 10 mm of penetration is inside the band — the 2026-08-26 baguette case.
namespace {

/// Drive one candidate action through and settle, so each chunk produces
/// exactly one verdict. Returns the safe-action count afterwards.
void offer_one_chunk(rclcpp::executors::SingleThreadedExecutor& exec,
                     const std::function<void()>& publish_inputs,
                     const std::function<void()>& publish_chunk) {
  publish_inputs();
  exec.spin_some(std::chrono::milliseconds(10));
  publish_chunk();
  for (int i = 0; i < 6; ++i) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
}

}  // namespace

TEST_F(LifecycleKernelTest, AnArrivedPlaceRefusesTheChunkWithoutLatching) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_advisory", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_advisory_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  std::atomic<int> estop_count{0};
  rclcpp::QoS estop_q(rclcpp::KeepLast(10));
  estop_q.reliable();
  auto estop_sub = helper.create_subscription<std_msgs::msg::Empty>(
      "/openral/estop", estop_q,
      [&estop_count](const std_msgs::msg::Empty::SharedPtr) { ++estop_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto chunk = declared_carry_chunk();

  // Warm-up at the APPROACH pose: the grid frame lands, the region arms, and
  // the chunk passes — so anything observed afterwards is caused by the payload
  // having arrived, not by the region never being armed.
  const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < warm_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0));
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_GT(safe_count.load(), 0) << "the approach must pass before the arrival is meaningful";
  ASSERT_FALSE(node->fault_latched());

  // Settle before baselining: the warm-up's last in-flight approvals have to be
  // delivered and counted BEFORE the baseline, or one of them lands afterwards
  // and reads as "the arrived pose was passed through".
  const auto settle_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  while (std::chrono::steady_clock::now() < settle_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
  }

  const LogCapture logs;
  StatusSpy status(helper);
  const int passed_before = safe_count.load();
  const std::uint64_t dropped_before = node->chunks_dropped();
  const int estops_before = estop_count.load();

  // Arrived: the payload's face 10 mm inside the declared receptacle's cell.
  offer_one_chunk(
      exec,
      [&] {
        vox.source_stamp = helper.now();
        voxel_pub->publish(vox);
        js_pub->publish(js);
        ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                             /*timeout_s=*/60.0, /*carrying=*/true,
                                             /*revision=*/1, /*payload_x=*/0.130));
      },
      [&] { cand_pub->publish(chunk); });

  EXPECT_GT(node->chunks_dropped(), dropped_before) << "the action is still refused";
  EXPECT_EQ(safe_count.load(), passed_before) << "and it is NOT passed through";
  EXPECT_FALSE(node->fault_latched())
      << "an arrived place inside its own declared region must not latch:\n"
      << logs.joined();
  EXPECT_EQ(estop_count.load(), estops_before) << "and must not assert /openral/estop:\n"
                                               << logs.joined();
  EXPECT_GE(logs.count("safety.collision_advisory"), 1U)
      << "the refusal is announced as advisory, with its own reason:\n"
      << logs.joined();
  EXPECT_EQ(logs.count("safety.collision kind="), 0U)
      << "and never as an ordinary collision stop:\n"
      << logs.joined();
  // Spark bkB_on_rs_08 (2026-11-02): the refusal published no status, so the runner waited its
  // whole 8 s apply timeout for a tick the kernel had already dropped. It is a typed,
  // non-latching drop on the status topic like every other one.
  spin_until(exec, [&] {
    return status.saw(false, openral_msgs::msg::SafetyStatus::DROP_PLACE_ADVISORY);
  });
  EXPECT_TRUE(status.saw(false, openral_msgs::msg::SafetyStatus::DROP_PLACE_ADVISORY))
      << logs.joined();

  // Drain this node's spans before it goes away. `on_cleanup` is where
  // `shutdown_tracing()` flushes the BatchSpanProcessor, and a test that emits
  // safety spans and then drops the node leaves that processor racing the
  // process teardown against a collector that is not there.
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
}

// The advisory refusal's collision evidence discloses the place allowance it ran
// under and names the declared target, but omits a target longer than the evidence
// string bound (256) rather than truncating it into a different name.
TEST_F(LifecycleKernelTest, ThePlaceAllowanceEvidenceNamesABoundedTarget) {
  const std::string overlong(257, 't');
  for (const std::string& target : {std::string("sim:cab_1_left_group_main"), overlong}) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(place_declaration_params());
    auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_evidence", opts);
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
    ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
    rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
    ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

    rclcpp::Node helper("place_evidence_helper");
    rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
    chunk_qos.reliable();
    auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
        "/openral/candidate_action", chunk_qos);
    rclcpp::QoS js_qos(rclcpp::KeepLast(1));
    js_qos.best_effort();
    auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
    rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
    voxel_qos.reliable();
    auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
        "/openral/world_voxels", voxel_qos);
    rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
    ws_qos.reliable();
    auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
        "/openral/world_state_fast", ws_qos);
    std::atomic<int> safe_count{0};
    auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
        "/openral/safe_action", chunk_qos,
        [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
    std::string evidence_json;
    rclcpp::QoS failure_qos(rclcpp::KeepLast(10));
    failure_qos.reliable();
    auto failure_sub = helper.create_subscription<openral_msgs::msg::FailureTrigger>(
        "/openral/failure/safety", failure_qos,
        [&evidence_json](const openral_msgs::msg::FailureTrigger::SharedPtr msg) {
          if (evidence_json.empty() &&
              msg->kind == openral_msgs::msg::FailureTrigger::KIND_COLLISION) {
            evidence_json = msg->evidence_json;
          }
        });

    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node->get_node_base_interface());
    exec.add_node(helper.get_node_base_interface());

    auto vox = declared_target_voxels();
    sensor_msgs::msg::JointState js;
    js.name = {"j0"};
    js.position = {0.0};
    const auto chunk = declared_carry_chunk();
    const auto state = [&](double payload_x) {
      return declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                  /*timeout_s=*/60.0, /*carrying=*/true, /*revision=*/1, payload_x,
                                  /*target_face_x=*/0.0, {}, {}, target);
    };

    // Approach first, so the region is armed before the payload arrives.
    const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (safe_count.load() == 0 && std::chrono::steady_clock::now() < warm_deadline) {
      vox.source_stamp = helper.now();
      voxel_pub->publish(vox);
      js_pub->publish(js);
      exec.spin_some(std::chrono::milliseconds(5));
      ws_pub->publish(state(0.10));
      exec.spin_some(std::chrono::milliseconds(5));
      cand_pub->publish(chunk);
      exec.spin_some(std::chrono::milliseconds(10));
    }
    ASSERT_GT(safe_count.load(), 0) << "the approach must pass: " << target.size();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (evidence_json.empty() && std::chrono::steady_clock::now() < deadline) {
      offer_one_chunk(
          exec,
          [&] {
            vox.source_stamp = helper.now();
            voxel_pub->publish(vox);
            js_pub->publish(js);
            ws_pub->publish(state(0.130));
          },
          [&] { cand_pub->publish(chunk); });
    }
    ASSERT_FALSE(evidence_json.empty()) << "the arrived place is refused with evidence";
    EXPECT_NE(evidence_json.find(R"("place_allowance_active":true)"), std::string::npos)
        << evidence_json;
    if (target.size() <= 256) {
      EXPECT_NE(evidence_json.find(R"("place_target":")" + target + '"'), std::string::npos)
          << evidence_json;
    } else {
      EXPECT_EQ(evidence_json.find(R"("place_target")"), std::string::npos) << evidence_json;
    }

    rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
    node->on_deactivate(active);
    node->on_cleanup(inactive);
  }
}

TEST_F(LifecycleKernelTest, ADeclaredTargetsGeometryAdjudicatesAndNamesTheBody) {
  // ADR-0098 end to end, through the real node: the declared target's own
  // geometry rides the same WorldStateStamped the region does, arms with it,
  // and changes both halves of the verdict.
  //
  // Lattice cell spans x in [0.140, 0.165]; shelf face at 0.155 (cube
  // over-states surface by 15 mm). Payload +x face at payload_x + 0.02,
  // standoff 30 mm, blanket allowance 37.5 mm:
  //   * payload_x 0.130 -> face 0.150, 5 mm CLEAR of the shelf. Blanket
  //     allowance refuses this (measures the cube: 10 mm inside) — pinned by
  //     AnArrivedPlaceRefusesTheChunkWithoutLatching at the same pose. With
  //     geometry it passes: 5 mm of measured clearance is not a collision.
  //   * payload_x 0.145 -> face 0.165, 10 mm INTO the shelf. Past the
  //     advisory band: the latched stop it always was, evidence naming the
  //     body it was measured against, not the cell.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_geometry", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_geometry_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });
  std::atomic<int> estop_count{0};
  rclcpp::QoS estop_q(rclcpp::KeepLast(10));
  estop_q.reliable();
  auto estop_sub = helper.create_subscription<std_msgs::msg::Empty>(
      "/openral/estop", estop_q,
      [&estop_count](const std_msgs::msg::Empty::SharedPtr) { ++estop_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto chunk = declared_carry_chunk();
  constexpr double kShelfFaceX = 0.155;

  const LogCapture arming_logs;
  const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < warm_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0, /*carrying=*/true, /*revision=*/1,
                                         /*payload_x=*/0.10, kShelfFaceX));
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_GT(safe_count.load(), 0) << "the approach must pass before anything else is meaningful";
  EXPECT_GE(arming_logs.count("safety.place_region_armed"), 1U) << arming_logs.joined();
  EXPECT_GE(arming_logs.count("geometry=1"), 1U)
      << "the armed line must say the region carried the target's geometry:\n"
      << arming_logs.joined();

  const auto settle_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  while (std::chrono::steady_clock::now() < settle_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(10));
  }

  // 5 mm clear of the modelled shelf: the pose the blanket allowance refuses.
  const int passed_before = safe_count.load();
  offer_one_chunk(
      exec,
      [&] {
        vox.source_stamp = helper.now();
        voxel_pub->publish(vox);
        js_pub->publish(js);
        ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                             /*timeout_s=*/60.0, /*carrying=*/true, /*revision=*/1,
                                             /*payload_x=*/0.130, kShelfFaceX));
      },
      [&] { cand_pub->publish(chunk); });
  EXPECT_GT(safe_count.load(), passed_before)
      << "5 mm of measured clearance from the declared shelf must not be a refusal";
  ASSERT_FALSE(node->fault_latched());

  // 10 mm into the modelled shelf: past the band, so the stop and its E-stop are
  // unchanged — and the evidence names the body.
  const LogCapture stop_logs;
  const int estops_before = estop_count.load();
  offer_one_chunk(
      exec,
      [&] {
        vox.source_stamp = helper.now();
        voxel_pub->publish(vox);
        js_pub->publish(js);
        ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                             /*timeout_s=*/60.0, /*carrying=*/true, /*revision=*/1,
                                             /*payload_x=*/0.145, kShelfFaceX));
      },
      [&] { cand_pub->publish(chunk); });

  EXPECT_TRUE(node->fault_latched()) << "10 mm into the declared shelf is a stop:\n"
                                     << stop_logs.joined();
  EXPECT_GT(estop_count.load(), estops_before);
  EXPECT_GE(stop_logs.count("b=place:sim:cab_1_left_group_main"), 1U)
      << "a pair adjudicated against the declared body must be reported as that body, never as "
         "the cell whose distance it does not quote:\n"
      << stop_logs.joined();
  EXPECT_EQ(stop_logs.count("b=voxel_"), 0U)
      << "and never under the cell's identity at the same time:\n"
      << stop_logs.joined();

  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
}

TEST_F(LifecycleKernelTest, AnUnbrokenAdvisoryRunLatchesAtItsCap) {
  // The band must not become a way to push indefinitely. `place_advisory_max_
  // consecutive` (3 by default) bounds the run; the next refusal is an ordinary
  // latched stop with its E-stop, exactly as before #176.
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(place_declaration_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_place_advisory_cap", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper("place_advisory_cap_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  rclcpp::QoS ws_qos(rclcpp::KeepLast(1));
  ws_qos.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", ws_qos);
  std::atomic<int> safe_count{0};
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&safe_count](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_count; });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = declared_target_voxels();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto chunk = declared_carry_chunk();

  const auto warm_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (safe_count.load() == 0 && std::chrono::steady_clock::now() < warm_deadline) {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    exec.spin_some(std::chrono::milliseconds(5));
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0));
    exec.spin_some(std::chrono::milliseconds(5));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_GT(safe_count.load(), 0);
  ASSERT_FALSE(node->fault_latched());

  const LogCapture logs;
  const auto arrived_inputs = [&] {
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    js_pub->publish(js);
    ws_pub->publish(declared_carry_state(node->now().nanoseconds(), node->now().nanoseconds(),
                                         /*timeout_s=*/60.0, /*carrying=*/true,
                                         /*revision=*/1, /*payload_x=*/0.130));
  };
  const auto publish_chunk = [&] { cand_pub->publish(chunk); };

  // Three refusals inside the cap: still no latch.
  for (int i = 0; i < 3; ++i) {
    offer_one_chunk(exec, arrived_inputs, publish_chunk);
    EXPECT_FALSE(node->fault_latched()) << "refusal " << (i + 1) << " of 3 is inside the cap:\n"
                                        << logs.joined();
  }

  // The fourth is over it, and is an ordinary stop.
  offer_one_chunk(exec, arrived_inputs, publish_chunk);
  EXPECT_TRUE(node->fault_latched())
      << "an unbroken advisory run must latch once it passes the cap:\n"
      << logs.joined();
  EXPECT_EQ(logs.count("safety.collision_advisory"), 3U)
      << "exactly the capped number of advisories precede it:\n"
      << logs.joined();
  EXPECT_GE(logs.count("safety.collision kind="), 1U)
      << "and the one past the cap is announced as an ordinary collision:\n"
      << logs.joined();

  // Drain this node's spans before it goes away (see the test above).
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
}

// ── #188: distance-graded velocity scaling on the accepted chunk ─────────────

namespace {

// A one-link arm — a sphere at the origin, r=0.05 — and a single occupied
// voxel whose near face sits 0.25 m away, so the checked clearance is a
// constant that no joint value can change (the link is revolute about the
// sphere's own centre). That makes the band arithmetic, not the geometry, the
// thing under test. `collision_seed_dt_s: 0` keeps it to the reactive check,
// so exactly one distance is folded per chunk.
std::vector<rclcpp::Parameter> scale_band_params(double proximity_m) {
  return {
      {"n_dof", std::int64_t{1}},
      {"joint_position_min", std::vector<double>{-3.14}},
      {"joint_position_max", std::vector<double>{3.14}},
      {"joint_velocity_max", std::vector<double>{5.0}},
      {"joint_torque_max", std::vector<double>{5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{64}},
      {"collision_n_links", std::int64_t{1}},
      {"collision_parent", std::vector<std::int64_t>{-1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1}},
      {"collision_dof_index", std::vector<std::int64_t>{0}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0}},
      {"collision_capsule_radius", std::vector<double>{0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.0}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"l0"}},
      {"collision_joint_names", std::vector<std::string>{"j0"}},
      {"collision_state_deadline_ms", 2000.0},
      {"collision_seed_dt_s", 0.0},  // reactive only — one distance per chunk
      {"collision_scale_proximity_m", proximity_m},
      {"collision_scale_k", 20.0},
      {"collision_scale_min", 0.1},
  };
}

// A TEN-cell row along x with exactly one occupied cell, near face at x = 0.25.
// Width is load-bearing: the broad-phase cell window is sized by the gate
// margin, and rng() CLAMPS indices into the grid, so a one-cell grid forces
// every query onto that cell regardless of distance — a one-cell version of
// this test passed for that reason while on a real map the band was dead
// (cell 20 mm clear never visited, never folded into sweep_min_distance,
// scale jumped 1.0 -> E-stop with nothing between; caught by a panda_mobile
// scene run, tests/sim/safety/test_kernel_graded_scaling_approach.py). With
// ten cells the occupied one is reached only if the window is genuinely
// widened by the band, so this fails if that regresses.
openral_msgs::msg::OccupancyVoxels one_cell_at_x_025() {
  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.resolution = 0.1;
  vox.size_x = 10;
  vox.size_y = 1;
  vox.size_z = 1;
  vox.origin.x = 0.0;
  vox.origin.y = -0.05;
  vox.origin.z = -0.05;
  vox.occupancy.assign(10, 0);
  vox.occupancy[2] = 1;  // centre x = 0.25, near face 0.20 → 0.15 m of clearance
  return vox;
}

struct ScaleOutcome {
  std::vector<double> flat;
  bool published{false};
  bool latched{false};
  std::uint64_t scaled{0};
};

// Drive one chunk through a kernel configured with `params` and report what
// reached /openral/safe_action.
ScaleOutcome run_one_chunk(const std::string& node_name, std::vector<rclcpp::Parameter> params,
                           const openral_msgs::msg::ActionChunk& chunk) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(std::move(params));
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(node_name, opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  EXPECT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper(node_name + "_helper");
  rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
  chunk_qos.reliable();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos);
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
  voxel_qos.reliable();
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", voxel_qos);
  ScaleOutcome out;
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", chunk_qos,
      [&out](const openral_msgs::msg::ActionChunk::SharedPtr msg) {
        if (!out.published) {
          out.published = true;
          out.flat = msg->flat;
        }
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  auto vox = one_cell_at_x_025();
  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};

  // Seed + grid first: a velocity chunk without a fresh measured state is
  // refused fail-closed, which is correct and not what this test is about.
  auto seed_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < seed_deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (!out.published && std::chrono::steady_clock::now() < deadline) {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    exec.spin_some(std::chrono::milliseconds(10));
    cand_pub->publish(chunk);
    exec.spin_some(std::chrono::milliseconds(10));
  }
  out.latched = node->fault_latched();
  out.scaled = node->chunks_scaled();
  exec.remove_node(node->get_node_base_interface());
  // Drain this node's spans before it goes away. `on_cleanup` is where
  // `shutdown_tracing()` flushes the BatchSpanProcessor, and a test that emits
  // safety spans and then drops the node leaves that processor racing the
  // process teardown against a collector that is not there — a segfault after
  // the last test reports OK, which is exactly what this helper produced.
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
  return out;
}

openral_msgs::msg::ActionChunk velocity_chunk(double v) {
  openral_msgs::msg::ActionChunk c;
  c.control_mode = 1;  // JOINT_VELOCITY
  c.horizon = 1;
  c.n_dof = 1;
  c.flat = {v};
  return c;
}

// The clearance the geometry above presents to the voxel check at margin 0 —
// sphere surface (r = 0.05, centred at the origin) to the occupied cell's near
// face at x = 0.20. Read back from the kernel's own `safety.collision_scaled
// slack_m=` line rather than assumed, then pinned here.
constexpr double kBandTestSlackM = 0.15;

// The same one-sphere-one-cell rig plus a SECOND link whose sphere sits a fixed
// 50 mm from the first — a self-clearance well inside any band under test, and
// one no command can change, because the joint that would move it is the root's
// own rotation about the sphere's centre. It stands in for `panda_link5` <->
// `panda_link7`, which is never further apart than 22.72 mm at any of the 14641
// poses of the subspace that moves it (issue #191).
std::vector<rclcpp::Parameter> scale_band_with_self_pair_params(double proximity_m) {
  auto params = scale_band_params(proximity_m);
  const auto set = [&params](const std::string& name, const rclcpp::ParameterValue& value) {
    for (auto& p : params) {
      if (p.get_name() == name) {
        p = rclcpp::Parameter(name, value);
        return;
      }
    }
    params.emplace_back(name, value);
  };
  set("self_collision_enabled", rclcpp::ParameterValue(true));
  set("self_collision_margin_m", rclcpp::ParameterValue(0.0));
  set("collision_n_links", rclcpp::ParameterValue(std::int64_t{2}));
  set("collision_parent", rclcpp::ParameterValue(std::vector<std::int64_t>{-1, 0}));
  set("collision_joint_kind", rclcpp::ParameterValue(std::vector<std::int64_t>{1, 0}));
  set("collision_dof_index", rclcpp::ParameterValue(std::vector<std::int64_t>{0, -1}));
  set("collision_origin_xyzrpy",
      rclcpp::ParameterValue(std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0.15, 0, 0, 0}));
  set("collision_axis", rclcpp::ParameterValue(std::vector<double>{0, 0, 1, 0, 0, 1}));
  set("collision_capsule_link", rclcpp::ParameterValue(std::vector<std::int64_t>{0, 1}));
  set("collision_capsule_radius", rclcpp::ParameterValue(std::vector<double>{0.05, 0.05}));
  set("collision_capsule_half_length", rclcpp::ParameterValue(std::vector<double>{0.0, 0.0}));
  set("collision_capsule_origin_xyzrpy",
      rclcpp::ParameterValue(std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
  set("collision_link_names", rclcpp::ParameterValue(std::vector<std::string>{"l0", "l1"}));
  return params;
}

// Centre-to-centre 0.15 m less both 0.05 m radii.
constexpr double kSelfPairSlackM = 0.05;

}  // namespace

// The band's whole point: a chunk that is ACCEPTED, near an obstacle, is
// republished slower rather than at full rate. The exponential is pinned
// exactly — `exp(k·(slack − proximity))` with k = 20, slack = 0.20 m and a
// 0.25 m band is `exp(-1)` — because a scale that is merely "less than 1"
// would pass just as happily if the formula were wrong.
TEST_F(LifecycleKernelTest, GradedScalingSlowsAnAcceptedChunkInsideTheBand) {
  const auto out = run_one_chunk("kernel_scale_band", scale_band_params(0.25), velocity_chunk(1.0));
  ASSERT_TRUE(out.published) << "the chunk is clear of the margin — it must still be ACCEPTED";
  EXPECT_FALSE(out.latched) << "slowing is not stopping: the band must never latch";
  // The publish loop runs until a chunk comes back, so more than one candidate
  // can land first; what matters is that the counter moved at all. The
  // must-not-scale tests below assert the exact 0, which is the load-bearing
  // direction.
  EXPECT_GE(out.scaled, 1U);
  ASSERT_EQ(out.flat.size(), 1U);
  const double expected = std::exp(20.0 * (kBandTestSlackM - 0.25));
  EXPECT_NEAR(out.flat[0], expected, 1e-9) << "scale must follow exp(k·(slack − proximity))";
  EXPECT_GT(out.flat[0], 0.0) << "a scale of zero is a stop that calls itself a slowdown";
}

// Issue #191: the robot's own self-clearance must not drive the band.
//
// A self-pair's tightest clearance is a property of how the robot is BUILT, not
// of where it is going, and on `panda_mobile` the pair `panda_link5` <->
// `panda_link7` — checked for real since #191 — never opens past 22.72 mm. Fold
// that into the band and the scale sticks at a constant (0.21 at a 100 mm band,
// k = 20, measured on the live kernel) forever, and the world term the chunk
// CAN act on only matters below 22 mm. That is a permanent speed limit, not a
// slowdown. The self-collision LATCH is untouched — only its contribution to the
// velocity band is dropped.
TEST_F(LifecycleKernelTest, GradedScalingIgnoresTheRobotsOwnSelfClearance) {
  // 0.10 m band: the self pair's 0.05 m clearance is well inside it, the voxel
  // cell's 0.15 m is outside. If the self term counted, the scale would be
  // exp(20·(0.05 − 0.10)) = 0.368.
  const auto out = run_one_chunk("kernel_scale_selfpair", scale_band_with_self_pair_params(0.10),
                                 velocity_chunk(1.0));
  ASSERT_TRUE(out.published) << "a 50 mm self clearance is not a collision — it must be ACCEPTED";
  EXPECT_FALSE(out.latched);
  ASSERT_EQ(out.flat.size(), 1U);
  EXPECT_EQ(out.flat[0], 1.0) << "only the voxel slack may drive the band, and 0.15 m is outside "
                                 "a 0.10 m band — the chunk must be republished untouched";
  EXPECT_EQ(out.scaled, 0U);
  EXPECT_GT(kBandTestSlackM, 0.10) << "the world term must be OUTSIDE the band for this to prove "
                                      "anything about the self term";
  EXPECT_LT(kSelfPairSlackM, 0.10) << "and the self term inside it";
}

// The other half: the self-collision check is still a hard gate. Dropping its
// band contribution must not have dropped the check.
TEST_F(LifecycleKernelTest, TheSelfCollisionLatchSurvivesTheBandExclusion) {
  auto params = scale_band_with_self_pair_params(0.10);
  // Raise the self margin past the pair's 50 mm clearance: the same geometry
  // now trips.
  for (auto& p : params) {
    if (p.get_name() == "self_collision_margin_m") {
      p = rclcpp::Parameter("self_collision_margin_m", 0.08);
    }
  }
  const auto out = run_one_chunk("kernel_selfpair_latch", params, velocity_chunk(1.0));
  EXPECT_FALSE(out.published) << "a self-collision inside the margin must NOT be republished";
  EXPECT_TRUE(out.latched) << "and it must latch";
}

// Outside the band the chunk is republished untouched. Not "approximately
// untouched": the pass-through path must not copy, scale or round anything,
// because every accepted chunk in normal operation takes it.
TEST_F(LifecycleKernelTest, GradedScalingLeavesAChunkOutsideTheBandExactlyAlone) {
  const auto out = run_one_chunk("kernel_scale_far", scale_band_params(0.1), velocity_chunk(1.0));
  ASSERT_TRUE(out.published);
  ASSERT_EQ(out.flat.size(), 1U);
  EXPECT_EQ(out.flat[0], 1.0) << "slack 0.20 m is outside a 0.10 m band — scale must be exactly 1";
  EXPECT_EQ(out.scaled, 0U);
}

// The rollback contract: `collision_scale_proximity_m: 0` is not "a very small
// band", it is the mechanism switched off, reproducing the pre-#188 republish
// exactly. This is the value that ships, and the one an operator sets to back
// the feature out without a rebuild.
TEST_F(LifecycleKernelTest, GradedScalingIsOffAtZeroProximityAndRepublishesVerbatim) {
  const auto out = run_one_chunk("kernel_scale_off", scale_band_params(0.0), velocity_chunk(1.0));
  ASSERT_TRUE(out.published);
  ASSERT_EQ(out.flat.size(), 1U);
  EXPECT_EQ(out.flat[0], 1.0);
  EXPECT_EQ(out.scaled, 0U);
}

// An ABSOLUTE target must never be scaled, however close the obstacle is.
// Multiplying a JOINT_POSITION row by 0.37 does not slow the arm down — it
// commands a pose a third of the way to the origin, which is a large
// unrequested motion in an arbitrary direction issued in the name of safety.
// The band is a rate limiter or it is nothing.
TEST_F(LifecycleKernelTest, GradedScalingNeverTouchesAnAbsolutePositionTarget) {
  openral_msgs::msg::ActionChunk pos;
  pos.control_mode = 0;  // JOINT_POSITION
  pos.horizon = 1;
  pos.n_dof = 1;
  pos.flat = {1.25};
  const auto out = run_one_chunk("kernel_scale_pos", scale_band_params(0.25), pos);
  ASSERT_TRUE(out.published);
  ASSERT_EQ(out.flat.size(), 1U);
  EXPECT_EQ(out.flat[0], 1.25) << "a position target was scaled — that commands a motion nobody "
                                  "asked for, toward the origin";
  EXPECT_EQ(out.scaled, 0U);
}

// CARTESIAN_DELTA is the mode every real VLA arm policy here uses. A NORMALIZED
// chunk must be clamped before scaling. Native OSC controllers apply
// clamp(raw, -1, 1) * range, and the validator puts no per-axis bound on
// CARTESIAN_DELTA, so |raw| > 1 is admissible: scaling without the clamp can
// leave a value that still clips to 1.0 downstream — identical motion reported
// as a slowdown that never happened. (A row wider than the 6-vector twist is
// refused: Validator.TwistAndDeltaRowsWiderThanSixAreRefused.)
TEST_F(LifecycleKernelTest, GradedScalingClampsANormalizedTwistBeforeItScales) {
  openral_msgs::msg::ActionChunk cart;
  cart.control_mode = 5;  // CARTESIAN_DELTA
  cart.horizon = 1;
  cart.n_dof = 6;
  //            vx    vy   vz   wx   wy   wz
  cart.flat = {2.5, -0.4, 0.0, 0.0, 0.0, 0.0};
  // Non-empty ⇒ the chunk is normalized, so the kernel must clamp before it
  // scales (mirrors what the HAL's OSC controller will do to these numbers).
  cart.cartesian_delta_scale = {0.05, 0.05, 0.05, 0.5, 0.5, 0.5};

  auto params = scale_band_params(0.25);
  params.emplace_back("collision_ee_link_index", std::int64_t{-1});  // reactive only
  const auto out = run_one_chunk("kernel_scale_cart", std::move(params), cart);

  ASSERT_TRUE(out.published);
  ASSERT_EQ(out.flat.size(), 6U);
  const double scale = std::exp(20.0 * (kBandTestSlackM - 0.25));
  // vx was 2.5 — out of range. Clamped to 1.0 first, THEN scaled, so the
  // number the controller receives is genuinely reduced.
  EXPECT_NEAR(out.flat[0], 1.0 * scale, 1e-9)
      << "a saturated normalized axis must be clamped before scaling, or the "
         "slowdown is only reported, not performed";
  EXPECT_NEAR(out.flat[1], -0.4 * scale, 1e-9) << "an in-range axis scales normally";
  EXPECT_GE(out.scaled, 1U);
  EXPECT_FALSE(out.latched);
}

// ── Node-side perception caps (hazard log Entries 033/034) ───────────────────
// DeployRuntime caps these, but a kernel launched outside `openral deploy`
// never sees that schema; configure must refuse the same values itself.
namespace {

osk::SafetyKernelLifecycleNode::CallbackReturn
configure_world_voxel(const std::string& name, const std::vector<rclcpp::Parameter>& overrides) {
  auto params = planar_2r_predictive_params();
  for (const auto& o : overrides) {
    auto it = std::find_if(params.begin(), params.end(), [&o](const rclcpp::Parameter& p) {
      return p.get_name() == o.get_name();
    });
    if (it != params.end()) {
      *it = o;
    } else {
      params.push_back(o);
    }
  }
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(params);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(name, opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  return node->on_configure(unconf);
}

using CR = osk::SafetyKernelLifecycleNode::CallbackReturn;

}  // namespace

TEST_F(LifecycleKernelTest, WorldVoxelDeadlineAboveTheCapRefusesToConfigure) {
  EXPECT_DOUBLE_EQ(osk::kMaxWorldVoxelDeadlineMs, 2000.0);
  EXPECT_EQ(
      configure_world_voxel("kernel_cap_deadline_over",
                            {{"world_voxel_deadline_ms", osk::kMaxWorldVoxelDeadlineMs + 1.0}}),
      CR::FAILURE);
  EXPECT_EQ(
      configure_world_voxel("kernel_cap_deadline_huge", {{"world_voxel_deadline_ms", 30000.0}}),
      CR::FAILURE);
}

TEST_F(LifecycleKernelTest, WorldVoxelDeadlineNotPositiveRefusesToConfigure) {
  for (const double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_EQ(configure_world_voxel("kernel_cap_deadline_bad", {{"world_voxel_deadline_ms", bad}}),
              CR::FAILURE)
        << bad;
  }
}

TEST_F(LifecycleKernelTest, WorldVoxelDataAgeBudgetAboveTheCapRefusesToConfigure) {
  EXPECT_DOUBLE_EQ(osk::kMaxWorldVoxelDataAgeBudgetMs, 3000.0);
  EXPECT_EQ(configure_world_voxel(
                "kernel_cap_age_over",
                {{"world_voxel_data_age_budget_ms", osk::kMaxWorldVoxelDataAgeBudgetMs + 1.0}}),
            CR::FAILURE);
}

TEST_F(LifecycleKernelTest, AZeroDataAgeBudgetNoLongerDisablesTheCheck) {
  // 0 used to mean "not enforced"; with the world check on it is refused.
  for (const double bad : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
    EXPECT_EQ(
        configure_world_voxel("kernel_cap_age_bad", {{"world_voxel_data_age_budget_ms", bad}}),
        CR::FAILURE)
        << bad;
  }
}

TEST_F(LifecycleKernelTest, WorldVoxelLimitsAtTheCapsConfigure) {
  EXPECT_EQ(configure_world_voxel(
                "kernel_cap_at",
                {{"world_voxel_deadline_ms", osk::kMaxWorldVoxelDeadlineMs},
                 {"world_voxel_data_age_budget_ms", osk::kMaxWorldVoxelDataAgeBudgetMs}}),
            CR::SUCCESS);
}

TEST_F(LifecycleKernelTest, TheDataAgeBudgetDefaultIsEnforcedNotOff) {
  EXPECT_DOUBLE_EQ(osk::kDefaultWorldVoxelDataAgeBudgetMs, 1500.0);
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(planar_2r_predictive_params());
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_cap_default", opts);
  EXPECT_DOUBLE_EQ(node->get_parameter("world_voxel_data_age_budget_ms").as_double(),
                   osk::kDefaultWorldVoxelDataAgeBudgetMs);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  EXPECT_EQ(node->on_configure(unconf), CR::SUCCESS);
}

TEST_F(LifecycleKernelTest, UncappedVoxelLimitsAreIgnoredWhileTheWorldCheckIsOff) {
  // No world check, nothing to cap: an envelope-only config is untouched.
  EXPECT_EQ(configure_world_voxel("kernel_cap_off", {{"world_voxel_enabled", false},
                                                     {"world_voxel_deadline_ms", 30000.0},
                                                     {"world_voxel_data_age_budget_ms", 0.0}}),
            CR::SUCCESS);
}

// ── Grasp-target exemption (ADR-0115 draft, hazard HZ-0115) ─────────────────
//
// One "finger" capsule on link0, offset 50 mm along x, swept about z by j0. At
// j0 = 0 it sits inside the single occupied 25 mm cell centred on (0.05, 0, 0):
// the grasp target. Without a live exemption that chunk stops and latches; with
// one it passes. At j0 = pi/2 the capsule is 50 mm clear of the cell, so a
// chunk there passes whatever the exemption does. Attached checking is OFF
// unless a test says otherwise, which is exactly the configuration where a
// stale world state must mean "no exemption" and never a drop.

namespace {

constexpr double kGraspClearQ = 1.5707963267948966;

std::vector<rclcpp::Parameter> grasp_params(bool enabled = true,
                                            std::vector<std::string> allowlist = {"link0"}) {
  return {
      {"n_dof", std::int64_t{1}},
      {"joint_position_min", std::vector<double>{-3.14}},
      {"joint_position_max", std::vector<double>{3.14}},
      {"joint_velocity_max", std::vector<double>{3.15}},
      {"joint_torque_max", std::vector<double>{5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{64}},
      {"attached_collision_enabled", false},
      {"attached_collision_deadline_ms", 200.0},
      {"attached_max_objects", std::int64_t{1}},
      {"attached_max_primitives", std::int64_t{1}},
      {"attached_max_touch_links", std::int64_t{1}},
      {"collision_n_links", std::int64_t{1}},
      {"collision_parent", std::vector<std::int64_t>{-1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1}},  // revolute
      {"collision_dof_index", std::vector<std::int64_t>{0}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{0, 0, 1}},
      {"collision_capsule_link", std::vector<std::int64_t>{0}},
      {"collision_capsule_radius", std::vector<double>{0.01}},
      {"collision_capsule_half_length", std::vector<double>{0.0}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0.05, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"link0"}},
      {"collision_joint_names", std::vector<std::string>{"j0"}},
      {"collision_state_deadline_ms", 5000.0},
      {"grasp_allowance_enabled", enabled},
      {"grasp_contact_links", allowlist},
  };
}

openral_msgs::msg::OccupancyVoxels grasp_target_voxels() {
  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.header.frame_id = "base_link";
  vox.resolution = 0.025;
  vox.size_x = 1;
  vox.size_y = 1;
  vox.size_z = 1;
  vox.origin.x = 0.0375;
  vox.origin.y = -0.0125;
  vox.origin.z = -0.0125;
  vox.occupancy.assign(1, 1);
  return vox;
}

struct GraspBeat {
  std::int64_t declaration_stamp_ns{0};
  double timeout_s{60.0};
  bool active{true};
  std::string region_frame{"base_link"};
  std::vector<std::string> contact_links{"link0"};
  std::uint64_t revision{0};
  bool carrying{false};
  double payload_x{0.05};  ///< payload origin along link0's x (the region spans 0.03..0.07)
  double region_x{0.05};   ///< producer-measured region centre along x
  std::string attach_link{"link0"};          ///< the carried payload's attach link
  std::string object_label{"cell:cube"};     ///< the carried payload's object_id
  std::string declared_object{"cell:cube"};  ///< the declaration's object_id
  std::int64_t region_stamp_ns{0};     ///< the region's measurement stamp; 0 = declaration_stamp_ns
  std::string target_id{"cell:cube"};  ///< the declaration's identity (with its stamp)
  /// A second payload, `cell:other` at the region centre, attached on this link
  /// ("" = none): the other hand still holding, or a released payload frozen on the base.
  std::string second_attach_link{};
  double second_x{0.05};     ///< the second payload's origin along its attach link's x
  bool second_first{false};  ///< publish the second payload ahead of the first
  bool first_present{true};  ///< publish the first payload at all (with `carrying`)
  double region_qx{0.0};     ///< the region's orientation x
  double region_qw{1.0};     ///< the region's orientation w
  bool region{true};         ///< the producer measured a target region (region_valid)
  /// #349: the producer-confirmed manipulation workspace (workspace_region_valid),
  /// a box centred on the target cell, `workspace_half` on every side.
  bool workspace{false};
  double workspace_half{0.05};
  double workspace_x{0.05};            ///< the workspace box centre along x
  std::int64_t workspace_stamp_ns{0};  ///< its confirmation stamp; 0 = declaration_stamp_ns
  std::string workspace_frame{"base_link"};
  /// Issue #418: the carried payload's evidence kind and epoch ("" = a legacy
  /// producer), and the tracker's set riding the same snapshot (one object).
  std::string evidence_kind{};
  std::uint32_t epoch{0};
  bool tracked_set{false};
  std::string tracked_id{"trk:1"};
  std::uint32_t tracked_epoch{0};
  std::string tracked_status{"bound"};
  std::string tracked_frame{"base_link"};
  double tracked_x{0.05};  ///< the tracked box centre along x (link0's finger is at 0.05)
  double tracked_half{0.02};
  std::uint64_t tracked_revision{1};
  std::int64_t tracked_stamp_ns{0};      ///< 0 = the stream stamp
  std::size_t tracked_hull_vertices{0};  ///< one tight hull with this many vertices (0 = none)
  bool tracked_provisional{false};       ///< TrackedObject.provisional
  /// Issue #418 K2 eligibility fields of the tracked object.
  std::string tracked_role{"target"};
  std::string tracked_key{};             ///< "" = "<target_id>@<declaration_stamp_ns>"
  std::uint32_t tracked_visible{0};      ///< visible_cells
  std::int64_t tracked_confirmed_ns{0};  ///< last_confirmed_stamp_ns; 0 = the stream stamp
  /// Issue #418 K7: the measured support under it (grid z); far below the rig's cells.
  double tracked_support_z{-1.0};
  /// Issue #418 OT-10 amendment: the carried payload's primitive evidence (wire
  /// `geometry_source`: 0 fallback, 1 measured, 2 grown, anything else unknown), its half
  /// extent, the attachment's evidence_ref, and the track's clearing floor (grid z).
  std::uint8_t payload_source{0};
  double payload_half{0.01};
  double payload_z{0.0};  ///< payload origin along link0's z
  /// `own_payload_passes`: the payload's z once carried onto the cell (NaN = unchanged).
  double carry_z{std::numeric_limits<double>::quiet_NaN()};
  std::string payload_evidence_ref{};
  double tracked_floor_z{-1.0};
  /// A second settled track in the same set (`trk:2`, a neighbour), centred at `other_x`.
  bool other_track{false};
  double other_x{0.0};
  double other_half{0.02};
};

// The producer-measured grasp declaration on the world-state envelope, stamped
// fresh (the stream) at `stream_ns`.
openral_msgs::msg::WorldStateStamped grasp_state(std::int64_t stream_ns, const GraspBeat& b) {
  openral_msgs::msg::WorldStateStamped msg;
  msg.attachment_stamp_ns = stream_ns;
  msg.attachment_revision = b.revision;
  if (b.carrying && b.first_present) {
    openral_msgs::msg::AttachedCollisionObject obj;
    obj.object_id = b.object_label;
    obj.attach_link = b.attach_link;
    obj.pose_in_link.position.x = b.payload_x;
    obj.pose_in_link.position.z = b.payload_z;
    obj.pose_in_link.orientation.w = 1.0;
    openral_msgs::msg::AttachedCollisionPrimitive prim;
    prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    prim.shape_dimensions = {b.payload_half, b.payload_half, b.payload_half};
    prim.pose_in_object.orientation.w = 1.0;
    prim.geometry_source = b.payload_source;
    obj.primitives.push_back(prim);
    obj.evidence_kind = b.evidence_kind;
    obj.evidence_ref = b.payload_evidence_ref;
    obj.epoch = b.epoch;
    msg.attached_objects.push_back(obj);
  }
  if (b.tracked_set) {
    msg.tracked_objects_valid = true;
    auto& set = msg.tracked_objects;
    set.schema_version = "1";
    set.frame_id = b.tracked_frame;
    set.stamp_ns = b.tracked_stamp_ns != 0 ? b.tracked_stamp_ns : stream_ns;
    set.revision = b.tracked_revision;
    openral_msgs::msg::TrackedObject o;
    o.object_id = b.tracked_id;
    o.epoch = b.tracked_epoch;
    o.label = "cube";
    o.role = b.tracked_role;
    o.declaration_key = !b.tracked_key.empty()
                            ? b.tracked_key
                            : b.target_id + "@" + std::to_string(b.declaration_stamp_ns);
    o.visible_cells = b.tracked_visible;
    o.last_confirmed_stamp_ns = b.tracked_confirmed_ns != 0 ? b.tracked_confirmed_ns : stream_ns;
    o.status = b.tracked_status;
    o.provisional = b.tracked_provisional;
    o.support_z = b.tracked_support_z;
    o.floor_z = b.tracked_floor_z;
    o.box.frame_id = b.tracked_frame;
    o.box.pose.position.x = b.tracked_x;
    o.box.pose.orientation.w = 1.0;
    o.box.half_extents.x = b.tracked_half;
    o.box.half_extents.y = b.tracked_half;
    o.box.half_extents.z = b.tracked_half;
    if (b.tracked_hull_vertices > 0) {
      openral_msgs::msg::AttachedCollisionPrimitive hull;
      hull.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
      hull.shape_dimensions = {0.01, 0.01, 0.01};
      hull.pose_in_object.orientation.w = 1.0;
      hull.tight_hull_vertices.assign(3 * b.tracked_hull_vertices, 0.0);
      o.tight.push_back(hull);
    }
    set.objects.push_back(o);
    if (b.other_track) {
      openral_msgs::msg::TrackedObject n = o;
      n.object_id = "trk:2";
      n.role = "context";
      n.status = "confirmed";
      n.provisional = false;
      n.box.pose.position.x = b.other_x;
      n.box.half_extents.x = n.box.half_extents.y = n.box.half_extents.z = b.other_half;
      n.tight.clear();
      set.objects.push_back(n);
    }
  }
  if (!b.second_attach_link.empty()) {
    openral_msgs::msg::AttachedCollisionObject obj;
    obj.object_id = "cell:other";
    obj.attach_link = b.second_attach_link;
    obj.pose_in_link.position.x = b.second_x;
    obj.pose_in_link.orientation.w = 1.0;
    openral_msgs::msg::AttachedCollisionPrimitive prim;
    prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    prim.shape_dimensions = {0.01, 0.01, 0.01};
    prim.pose_in_object.orientation.w = 1.0;
    obj.primitives.push_back(prim);
    if (b.second_first) {
      msg.attached_objects.insert(msg.attached_objects.begin(), obj);
    } else {
      msg.attached_objects.push_back(obj);
    }
  }
  msg.grasp_declaration_valid = true;
  auto& d = msg.grasp_declaration;
  d.target_id = b.target_id;
  d.object_id = b.declared_object;
  d.contact_links = b.contact_links;
  d.rskill_id = "pick_cube";
  d.trace_id = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
  d.timeout_s = b.timeout_s;
  d.stamp_ns = b.declaration_stamp_ns;
  d.active = b.active;
  d.region_valid = b.region;
  d.workspace_region_valid = b.workspace;
  d.workspace_region.frame_id = b.workspace_frame;
  d.workspace_region.pose.position.x = b.workspace_x;
  d.workspace_region.pose.orientation.w = 1.0;
  d.workspace_region.half_extents.x = b.workspace_half;
  d.workspace_region.half_extents.y = b.workspace_half;
  d.workspace_region.half_extents.z = b.workspace_half;
  d.workspace_region.evidence_ref = "voxels:tote@grid7";
  d.workspace_region.stamp_ns =
      b.workspace_stamp_ns != 0 ? b.workspace_stamp_ns : b.declaration_stamp_ns;
  d.region.frame_id = b.region_frame;
  d.region.pose.position.x = b.region_x;
  d.region.pose.orientation.x = b.region_qx;
  d.region.pose.orientation.w = b.region_qw;
  d.region.half_extents.x = 0.02;
  d.region.half_extents.y = 0.02;
  d.region.half_extents.z = 0.02;
  d.region.evidence_ref = "sam2:cube@frame42";
  d.region.stamp_ns = b.region_stamp_ns != 0 ? b.region_stamp_ns : b.declaration_stamp_ns;
  return msg;
}

openral_msgs::msg::ActionChunk grasp_chunk(double q) {
  openral_msgs::msg::ActionChunk chunk;
  chunk.control_mode = 0;  // JOINT_POSITION
  chunk.horizon = 1;
  chunk.n_dof = 1;
  chunk.flat = {q};
  chunk.rskill_id = "pick_cube";
  return chunk;
}

// A configured, active kernel plus the publishers a run needs. Real node, real
// IDL, one in-process executor (discovery off, see the fixture).
class GraspRig {
public:
  rclcpp::Node& helper() { return *helper_; }  // for a StatusSpy on the rig's executor
  explicit GraspRig(const std::string& name, std::vector<rclcpp::Parameter> params = grasp_params())
      : helper_(make_helper(name, params)) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(std::move(params));
    node = std::make_shared<osk::SafetyKernelLifecycleNode>(name, opts);
    rclcpp::QoS chunk_qos(rclcpp::KeepLast(1));
    chunk_qos.reliable();
    cand_pub_ = helper_->create_publisher<openral_msgs::msg::ActionChunk>(
        "/openral/candidate_action", chunk_qos);
    rclcpp::QoS js_qos(rclcpp::KeepLast(1));
    js_qos.best_effort();
    js_pub_ = helper_->create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
    rclcpp::QoS reliable(rclcpp::KeepLast(1));
    reliable.reliable();
    voxel_pub_ = helper_->create_publisher<openral_msgs::msg::OccupancyVoxels>(
        "/openral/world_voxels", reliable);
    ws_pub_ = helper_->create_publisher<openral_msgs::msg::WorldStateStamped>(
        "/openral/world_state_fast", reliable);
    peer_pub_ = helper_->create_publisher<openral_msgs::msg::OccupancyVoxels>(
        "/openral/peer_voxels", reliable);
    safe_sub_ = helper_->create_subscription<openral_msgs::msg::ActionChunk>(
        "/openral/safe_action", chunk_qos,
        [this](const openral_msgs::msg::ActionChunk::SharedPtr msg) {
          last_flat = msg->flat;
          ++passed;
        });
    rclcpp::QoS fail_qos(rclcpp::KeepLast(50));
    fail_qos.reliable();
    fail_sub_ = helper_->create_subscription<openral_msgs::msg::FailureTrigger>(
        "/openral/failure/safety", fail_qos,
        [this](const openral_msgs::msg::FailureTrigger::SharedPtr m) {
          if (m->kind == openral_msgs::msg::FailureTrigger::KIND_COLLISION &&
              collision_evidence.empty()) {
            collision_evidence = m->evidence_json;
          }
        });
    diag_sub_ = helper_->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
        "/diagnostics", rclcpp::QoS(10),
        [this](const diagnostic_msgs::msg::DiagnosticArray::SharedPtr msg) {
          for (const auto& st : msg->status) {
            for (const auto& kv : st.values) {
              if (kv.key == "grasp_region") {
                grasp_diag = kv.value;
              }
            }
          }
        });
  }

  // Drain the node's spans before it goes away: `on_cleanup` is where
  // `shutdown_tracing()` flushes the BatchSpanProcessor. Dropping an active
  // node leaves that processor racing process teardown, a segfault after the
  // last test reports OK (same guard as the ADR-0098 tests above).
  ~GraspRig() {
    if (active_) {
      exec_.remove_node(node->get_node_base_interface());
      exec_.remove_node(helper_);
      rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
      node->on_deactivate(active);
    }
    if (configured_) {
      rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
      node->on_cleanup(inactive);
    }
  }
  GraspRig(const GraspRig&) = delete;
  GraspRig& operator=(const GraspRig&) = delete;

  bool configure() {
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
    configured_ =
        node->on_configure(unconf) == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
    return configured_;
  }
  void start() {
    ASSERT_TRUE(configure());
    rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
    ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
    active_ = true;
    exec_.add_node(node->get_node_base_interface());
    exec_.add_node(helper_);
  }

  std::int64_t now_ns() { return node->now().nanoseconds(); }

  // One beat: grid + measured state, and the world state when `beat` is set.
  void beat(const GraspBeat* b, double q) {
    auto vox = voxels;
    vox.source_stamp = helper_->now();
    voxel_pub_->publish(vox);
    if (peer_voxels) {
      auto peer = *peer_voxels;
      peer.source_stamp = helper_->now() - rclcpp::Duration::from_seconds(peer_age_s);
      peer_pub_->publish(peer);
    }
    sensor_msgs::msg::JointState js;
    js.name = js_names;
    js.position = {q};
    js.position.insert(js.position.end(), js_tail.begin(), js_tail.end());
    js.velocity = js_velocity;
    if (js_stamped) {
      js.header.stamp = helper_->now();
    }
    js_pub_->publish(js);
    exec_.spin_some(std::chrono::milliseconds(5));
    if (state_fn) {
      ws_pub_->publish(state_fn(now_ns()));
      exec_.spin_some(std::chrono::milliseconds(5));
    } else if (b != nullptr) {
      ws_pub_->publish(grasp_state(now_ns(), *b));
      exec_.spin_some(std::chrono::milliseconds(5));
    }
  }

  // Beat for `ms` without offering anything.
  void warm(const GraspBeat* b, double q, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) {
      beat(b, q);
    }
  }

  // Offer the chunk at `q`, one at a time, each awaited to its verdict, until
  // one passes or the node latches. Returns true on a pass. Awaiting each
  // verdict keeps a late approval of an earlier chunk from being counted here.
  bool offer(const GraspBeat* b, double q, int ms = 1500) {
    return offer_chunk(b, q, grasp_chunk(q), ms);
  }
  // As `offer`, with the measured state at `q` and an arbitrary candidate.
  bool offer_chunk(const GraspBeat* b, double q, const openral_msgs::msg::ActionChunk& chunk,
                   int ms = 1500) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end && !node->fault_latched()) {
      if (send_once(b, q, chunk)) {
        return true;
      }
    }
    return false;
  }
  // One beat, then `chunk` exactly once, awaited to its verdict. True on a pass.
  bool send_once(const GraspBeat* b, double q, const openral_msgs::msg::ActionChunk& chunk) {
    beat(b, q);
    return publish_once(chunk);
  }
  // `chunk` exactly once with no beat (the inputs age), awaited to its verdict.
  bool publish_once(const openral_msgs::msg::ActionChunk& chunk) {
    const int passed_before = passed.load();
    const std::uint64_t dropped_before = node->chunks_dropped();
    cand_pub_->publish(chunk);
    const auto verdict_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (passed.load() == passed_before && node->chunks_dropped() == dropped_before &&
           std::chrono::steady_clock::now() < verdict_end) {
      exec_.spin_some(std::chrono::milliseconds(5));
    }
    return passed.load() > passed_before;
  }
  // Latch the kernel through /openral/estop (the external path, no chunk).
  void estop() {
    if (!estop_pub_) {
      estop_pub_ = helper_->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
    }
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    while (!node->fault_latched() && std::chrono::steady_clock::now() < end) {
      estop_pub_->publish(std_msgs::msg::Empty{});
      exec_.spin_some(std::chrono::milliseconds(10));
    }
  }
  // The operator's /openral/estop_reset; true when it cleared the latch.
  bool reset() {
    auto client = helper_->create_client<std_srvs::srv::Trigger>("/openral/estop_reset");
    if (!client->wait_for_service(std::chrono::seconds(2))) {
      return false;
    }
    auto fut = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (fut.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready &&
           std::chrono::steady_clock::now() < end) {
      exec_.spin_some(std::chrono::milliseconds(10));
    }
    return fut.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready &&
           fut.get()->success;
  }

  void spin_for(int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) {
      exec_.spin_some(std::chrono::milliseconds(10));
    }
  }

  std::shared_ptr<osk::SafetyKernelLifecycleNode> node;
  std::atomic<int> passed{0};
  std::vector<double> last_flat;  ///< the last chunk republished on /openral/safe_action
  std::string grasp_diag;
  std::string collision_evidence;  ///< the first KIND_COLLISION report's evidence_json
  openral_msgs::msg::OccupancyVoxels voxels = grasp_target_voxels();  ///< published every beat
  /// The measured state every beat: `js_names` = {q} + `js_tail` (a 2-dof rig
  /// adds its second joint here).
  std::vector<std::string> js_names{"j0"};
  std::vector<double> js_tail{};
  /// The measured joint velocities every beat, aligned with `js_names` (empty =
  /// the message carries no velocity field, as every rig published before #349's
  /// measured hand speed).
  std::vector<double> js_velocity{};
  bool js_stamped{false};  ///< header-stamp the joint states (the velocity corroboration)
  /// When set, the world state published every beat (stream stamp in, message
  /// out) in place of the `GraspBeat` one — the place-region tests drive the
  /// same rig with the declared-carry fixture.
  std::function<openral_msgs::msg::WorldStateStamped(std::int64_t)> state_fn;
  /// ADR-0137: the peer grid published every beat (unset = none), its world this old.
  std::optional<openral_msgs::msg::OccupancyVoxels> peer_voxels;
  double peer_age_s{0.0};

private:
  // The helper stamps the grid and the joint states on the kernel's clock: a `use_sim_time` rig
  // runs both on /clock.
  static std::shared_ptr<rclcpp::Node> make_helper(const std::string& name,
                                                   const std::vector<rclcpp::Parameter>& params) {
    rclcpp::NodeOptions opts;
    for (const auto& p : params) {
      if (p.get_name() == "use_sim_time") {
        opts.parameter_overrides({p});
      }
    }
    return std::make_shared<rclcpp::Node>(name + "_helper", opts);
  }
  std::shared_ptr<rclcpp::Node> helper_;
  rclcpp::Publisher<openral_msgs::msg::ActionChunk>::SharedPtr cand_pub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub_;
  rclcpp::Publisher<openral_msgs::msg::OccupancyVoxels>::SharedPtr voxel_pub_;
  rclcpp::Publisher<openral_msgs::msg::WorldStateStamped>::SharedPtr ws_pub_;
  rclcpp::Publisher<openral_msgs::msg::OccupancyVoxels>::SharedPtr peer_pub_;
  rclcpp::Subscription<openral_msgs::msg::ActionChunk>::SharedPtr safe_sub_;
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_sub_;
  rclcpp::Subscription<openral_msgs::msg::FailureTrigger>::SharedPtr fail_sub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr estop_pub_;
  rclcpp::executors::SingleThreadedExecutor exec_;
  bool configured_ = false;
  bool active_ = false;
};

}  // namespace

TEST_F(LifecycleKernelTest, GraspAllowlistNamingAnUnknownLinkFailsConfigure) {
  GraspRig unknown("kernel_grasp_unknown", grasp_params(true, {"link0", "openarm_left_finger"}));
  EXPECT_FALSE(unknown.configure()) << "an allowlist entry the model does not know";
  GraspRig empty("kernel_grasp_empty", grasp_params(true, {}));
  EXPECT_FALSE(empty.configure()) << "enabled with nothing allowlisted is a misconfiguration";
  GraspRig off("kernel_grasp_off_unknown", grasp_params(false, {"not_a_link"}));
  EXPECT_TRUE(off.configure()) << "with the feature off the allowlist is not read at all";
}

TEST_F(LifecycleKernelTest, GraspAllowanceIsOffByDefaultAndADeclarationExemptsNothing) {
  auto params = grasp_params();
  params.erase(std::remove_if(params.begin(), params.end(),
                              [](const rclcpp::Parameter& p) {
                                return p.get_name() == "grasp_allowance_enabled" ||
                                       p.get_name() == "grasp_contact_links";
                              }),
               params.end());
  GraspRig rig("kernel_grasp_default_off", params);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "the finger on the target stops exactly as today";
}

TEST_F(LifecycleKernelTest, GraspBackstopExpiresTheExemptionPerCandidate) {
  // Mirrors the place backstop test: the stream stays fresh on every beat while
  // the declaration keeps its original stamp; the same chunk that passed under
  // the exemption stops once timeout_s lapses.
  LogCapture logs;
  GraspRig rig("kernel_grasp_expiry");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.timeout_s = 1.2;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << "a live, measured declaration exempts the declared finger; "
                                  << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_armed target=cell:cube"), 1U);
  rig.warm(&b, 0.0, 1300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "the lapsed backstop withdraws the exemption";
  EXPECT_EQ(logs.count("grasp_exemption_active=0"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, GraspRetractionDropsTheExemption) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_retract");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0));
  b.active = false;
  rig.warm(&b, kGraspClearQ, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=retracted"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AGraspDeclarationStampedInTheFutureIsDead) {
  GraspRig rig("kernel_grasp_future");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns() + std::int64_t{30'000'000'000};
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "a clock that jumped is not evidence of anything";
}

TEST_F(LifecycleKernelTest, AGraspRegionInAnotherFrameIsRefused) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_frame");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.region_frame = "map";
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=frame_mismatch"), 1U)
      << "refused once, on the transition, not on every heartbeat: " << logs.joined();
}

TEST_F(LifecycleKernelTest, AGraspDeclarationNamingANonAllowlistedLinkIsRefused) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_link");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.contact_links = {"link0", "openarm_right_finger_pair"};
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "one name off the allowlist refuses the whole declaration";
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=link_not_allowed"), 1U)
      << logs.joined();
}

TEST_F(LifecycleKernelTest, AStaleGraspStreamGrantsNoExemptionAndDropsNothing) {
  // Attached checking off: a stale world state is not a reason to refuse a
  // chunk (nothing checked depends on it), and it is not a reason to keep an
  // exemption either.
  GraspRig rig("kernel_grasp_stale");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0));
  rig.warm(nullptr, kGraspClearQ, 400);  // > the 200 ms stream deadline
  const std::uint64_t dropped = rig.node->chunks_dropped();
  EXPECT_TRUE(rig.offer(nullptr, kGraspClearQ)) << "a clear chunk is not dropped on staleness";
  EXPECT_EQ(rig.node->chunks_dropped(), dropped);
  EXPECT_FALSE(rig.offer(nullptr, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "but the stale stream's exemption is gone";
}

TEST_F(LifecycleKernelTest, GraspHandoverSurvivesTheAttachInsideAndRetiresOnExit) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_handover");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0));
  // The attach edge adds the declared object; its origin is the region centre.
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_handover target=cell:cube"), 1U) << logs.joined();
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "inside the region the exemption survives the attach";
  // The payload origin leaves the region (lift): retired on the next candidate.
  b.payload_x = 0.10;
  rig.warm(&b, 0.0, 100);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_exit"), 1U) << logs.joined();
  // Permanently: the payload back inside on the same declaration re-arms nothing.
  b.payload_x = 0.05;
  rig.warm(&b, 0.0, 300);
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AGraspRegionThatFollowsTheCarriedPayloadStillRetiresOnExit) {
  // The twin's producer re-measures the target at the carried body's live pose,
  // so after the attach its region moves with the payload. The kernel latched
  // the box at the handover edge: the payload leaving THAT box retires the
  // declaration, whatever the moving region says.
  LogCapture logs;
  GraspRig rig("kernel_grasp_follow");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0));
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_latched target=cell:cube at handover"), 1U)
      << logs.joined();
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "inside the latched region the exemption survives";
  // Lift: the payload origin leaves the latched box, and the producer's region
  // follows it, so the payload is still inside the region on the wire.
  b.payload_x = 0.10;
  b.region_x = 0.10;
  rig.warm(&b, 0.0, 100);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_exit"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("grasp_exemption_active=0"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("grasp_exemption_active=1"), 0U) << logs.joined();
  EXPECT_EQ(logs.count("grasp_exemption_source=none "), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_moved_after_handover target=cell:cube"), 1U)
      << "announced once, not on every heartbeat: " << logs.joined();
  EXPECT_EQ(logs.max_severity("safety.grasp_region_moved_after_handover"),
            static_cast<int>(RCUTILS_LOG_SEVERITY_WARN));
}

TEST_F(LifecycleKernelTest, AGraspRegionMovedBeforeTheAttachIsStillUpdated) {
  // Only the post-handover region is latched: before the grasp the producer's
  // re-measurement replaces the box, so a box moved off the cell exempts nothing.
  LogCapture logs;
  GraspRig rig("kernel_grasp_premove");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.region_x = 0.06;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << "the cell centre 0.05 is inside 0.04..0.08";
  b.region_x = 0.10;
  rig.warm(&b, 0.0, 100);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "the moved box no longer covers the cell";
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_latched"), 0U) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_moved_after_handover"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AGraspDetachRetiresTheExemption) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_detach");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0));
  b.carrying = false;
  b.revision = 2;
  rig.warm(&b, kGraspClearQ, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=detached"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, TheGraspRegionStateIsOnTheDiagnosticsHeartbeat) {
  GraspRig rig("kernel_grasp_diag");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
  while (rig.grasp_diag.rfind("live:", 0) != 0 && std::chrono::steady_clock::now() < end) {
    rig.beat(&b, 0.0);
  }
  EXPECT_EQ(rig.grasp_diag, "live:cell:cube:links=1");
}

TEST_F(LifecycleKernelTest, AGraspBackstopPastTheCapIsRefused) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_timeout_cap");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.timeout_s = osk::kMaxGraspDeclarationTimeoutS + 1.0;
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "the kernel bounds the backstop itself";
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=timeout_out_of_range"), 1U)
      << logs.joined();
}

// ── Region measurement age (kernel-region-age) ───────────────────────────────
// A producer region is a MEASUREMENT of the voxel map, not a surveyed fixture:
// its own `stamp_ns` must be young, independently of the declaration's
// `timeout_s` backstop (up to 120 s). These pin `*_region_max_age_s`.

std::vector<rclcpp::Parameter> grasp_age_params(double max_age_s) {
  return with_param(grasp_params(), "grasp_region_max_age_s", rclcpp::ParameterValue(max_age_s));
}

TEST_F(LifecycleKernelTest, AFreshGraspRegionExemptsAndStopsOnceItAgesPastTheBound) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_age_fresh", grasp_age_params(0.5));
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();  // the region is measured at the same instant
  rig.warm(&b, 0.0, 100);
  ASSERT_TRUE(rig.offer(&b, 0.0, 300))
      << "a region measured just now exempts the finger; " << logs.joined();
  // The declaration stays live (60 s backstop) and the stream stays fresh, but
  // nobody re-measures the region: past 0.5 s it is no longer evidence.
  rig.warm(&b, 0.0, 600);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "an unrefreshed region exempts nothing";
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=region_stale"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=region_stale"), 1U)
      << "logged once, on the transition, not per heartbeat: " << logs.joined();
}

TEST_F(LifecycleKernelTest, AGraspRegionMeasuredTooLongAgoExemptsNothing) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_age_stale", grasp_age_params(0.5));
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();  // a brand-new, live declaration...
  b.region_stamp_ns = rig.now_ns() - std::int64_t{5'000'000'000};  // ...over an old measurement
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 0U) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=region_stale"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AGraspRegionMeasuredInTheFutureExemptsNothing) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_age_future", grasp_age_params(0.5));
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.region_stamp_ns = rig.now_ns() + std::int64_t{30'000'000'000};
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "a measurement from the future is not evidence";
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=region_stale"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, TheAgeBoundDoesNotRetireALatchedHandover) {
  // After the handover the box is latched (d1f378dc) and producer updates are
  // ignored; the fingers occlude the target, so the producer cannot re-measure
  // it anyway. The exemption is bounded by the payload origin staying in the
  // latched box (measured FK, per candidate), the stream deadline and
  // timeout_s — not by the region's measurement age.
  LogCapture logs;
  GraspRig rig("kernel_grasp_age_handover", grasp_age_params(0.5));
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 100);
  ASSERT_TRUE(rig.offer(&b, 0.0, 300)) << logs.joined();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 100);
  ASSERT_EQ(logs.count("safety.grasp_region_latched target=cell:cube"), 1U) << logs.joined();
  rig.warm(&b, 0.0, 700);  // the region's stamp is now well past 0.5 s
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "a valid handover survives its region's age: "
                                  << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("region_stale"), 0U) << logs.joined();
  // The handover rule itself is untouched: leaving the box still retires.
  b.payload_x = 0.10;
  rig.warm(&b, 0.0, 100);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_exit"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AStaleRegionAtTheAttachEdgeLatchesNoHandover) {
  // The age bound applies up to and including the handover edge: the box that
  // gets latched must itself be a fresh measurement.
  LogCapture logs;
  GraspRig rig("kernel_grasp_age_edge", grasp_age_params(0.5));
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.region_stamp_ns = rig.now_ns() - std::int64_t{5'000'000'000};
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 200);
  EXPECT_EQ(logs.count("safety.grasp_region_latched"), 0U) << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, RegionAgeBoundsAreValidatedAtConfigure) {
  for (const double bad :
       {-1.0, std::numeric_limits<double>::quiet_NaN(), osk::kMaxRegionMeasurementAgeS + 0.1}) {
    GraspRig rig("kernel_grasp_age_bad", grasp_age_params(bad));
    EXPECT_FALSE(rig.configure()) << "grasp_region_max_age_s=" << bad;
  }
  {
    GraspRig off("kernel_grasp_age_off", with_param(grasp_params(false), "grasp_region_max_age_s",
                                                    rclcpp::ParameterValue(-1.0)));
    EXPECT_TRUE(off.configure()) << "with the grasp allowance off the bound is not read";
  }
  {
    GraspRig cap("kernel_grasp_age_cap", grasp_age_params(osk::kMaxRegionMeasurementAgeS));
    EXPECT_TRUE(cap.configure());
  }
  {
    // 0 (the default) derives 2 x world_voxel_deadline_ms, and says so.
    LogCapture logs;
    GraspRig derived(
        "kernel_grasp_age_derived",
        with_param(grasp_params(), "world_voxel_deadline_ms", rclcpp::ParameterValue(750.0)));
    ASSERT_TRUE(derived.configure());
    EXPECT_EQ(logs.count("safety.region_max_age grasp_s=1.5 place_s=1.5"), 1U) << logs.joined();
  }
  for (const double bad : {-1.0, osk::kMaxRegionMeasurementAgeS + 0.1}) {
    GraspRig rig("kernel_place_age_bad",
                 with_param(place_declaration_params(), "place_region_max_age_s",
                            rclcpp::ParameterValue(bad)));
    EXPECT_FALSE(rig.configure()) << "place_region_max_age_s=" << bad;
  }
  {
    GraspRig off("kernel_place_age_off",
                 with_param(with_param(place_declaration_params(), "place_region_max_age_s",
                                       rclcpp::ParameterValue(-1.0)),
                            "attached_collision_enabled", rclcpp::ParameterValue(false)));
    EXPECT_TRUE(off.configure()) << "with attached checking off the place bound is not read";
  }
}

// The place allowance under the same bound, on the declared-carry fixture.
// Fresh: the backstop test's phase 1 passes. The region's stamp is pinned via
// the declaration's (the fixture stamps both alike), with a 60 s backstop, so
// only the measurement age can withdraw the allowance.
TEST_F(LifecycleKernelTest, APlaceRegionAgeingPastItsBoundStopsTheAllowance) {
  LogCapture logs;
  GraspRig rig("kernel_place_age", with_param(place_declaration_params(), "place_region_max_age_s",
                                              rclcpp::ParameterValue(0.5)));
  rig.voxels = declared_target_voxels();
  const std::int64_t measured_ns = rig.now_ns();
  rig.state_fn = [measured_ns](std::int64_t stream_ns) {
    return declared_carry_state(stream_ns, measured_ns, /*timeout_s=*/60.0);
  };
  rig.start();
  rig.warm(nullptr, 0.0, 100);
  ASSERT_TRUE(rig.offer_chunk(nullptr, 0.0, declared_carry_chunk(), 300))
      << "a region measured just now grants the approach allowance; " << logs.joined();
  rig.warm(nullptr, 0.0, 600);
  EXPECT_FALSE(rig.offer_chunk(nullptr, 0.0, declared_carry_chunk()));
  EXPECT_TRUE(rig.node->fault_latched()) << "an unrefreshed place region exempts nothing";
  EXPECT_EQ(logs.count("safety.place_region_dropped reason=region_stale"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.place_region_rejected reason=region_stale"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, APlaceRegionMeasuredInTheFutureGrantsNoAllowance) {
  LogCapture logs;
  GraspRig rig("kernel_place_age_future",
               with_param(place_declaration_params(), "place_region_max_age_s",
                          rclcpp::ParameterValue(0.5)));
  rig.voxels = declared_target_voxels();
  rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = declared_carry_state(stream_ns, stream_ns, /*timeout_s=*/60.0);
    msg.place_declaration.region.stamp_ns = stream_ns + std::int64_t{30'000'000'000};
    return msg;
  };
  rig.start();
  rig.warm(nullptr, 0.0, 200);
  EXPECT_FALSE(rig.offer_chunk(nullptr, 0.0, declared_carry_chunk()));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.place_region_armed"), 0U) << logs.joined();
  EXPECT_EQ(logs.count("safety.place_region_rejected reason=region_stale"), 1U) << logs.joined();
}

// The grasp rig on a bimanual-shaped tree: a fixed root `base`, the swept
// finger `link0` (j0) as before, and a second gripper link `other` on the root.
// Both grippers are allowlisted; the declaration names `link0` only.
std::vector<rclcpp::Parameter> bimanual_grasp_params() {
  auto params = grasp_params(true, {"link0", "other"});
  const auto set = [&params](const std::string& name, const rclcpp::ParameterValue& value) {
    for (auto& p : params) {
      if (p.get_name() == name) {
        p = rclcpp::Parameter(name, value);
        return;
      }
    }
    params.emplace_back(name, value);
  };
  set("collision_n_links", rclcpp::ParameterValue(std::int64_t{3}));
  set("collision_parent", rclcpp::ParameterValue(std::vector<std::int64_t>{-1, 0, 0}));
  set("collision_joint_kind", rclcpp::ParameterValue(std::vector<std::int64_t>{0, 1, 0}));
  set("collision_dof_index", rclcpp::ParameterValue(std::vector<std::int64_t>{-1, 0, -1}));
  set("collision_origin_xyzrpy", rclcpp::ParameterValue(std::vector<double>(18, 0.0)));
  set("collision_axis", rclcpp::ParameterValue(std::vector<double>{0, 0, 1, 0, 0, 1, 0, 0, 1}));
  set("collision_capsule_link", rclcpp::ParameterValue(std::vector<std::int64_t>{1}));
  set("collision_link_names",
      rclcpp::ParameterValue(std::vector<std::string>{"base", "link0", "other"}));
  // Room for one payload per hand.
  set("attached_max_objects", rclcpp::ParameterValue(std::int64_t{2}));
  set("attached_max_primitives", rclcpp::ParameterValue(std::int64_t{2}));
  return params;
}

TEST_F(LifecycleKernelTest, AGraspHandoverBindsOnlyToAPayloadOnTheDeclaringGripper) {
  // Review finding: the handover took the first carried object whose id
  // matched, wherever it was attached. Bimanual, the OTHER hand's payload (or
  // a released payload frozen on the base link) could stand in for the
  // handover, and its leaving the region retired — or its staying kept — the
  // exemption of a gripper that never grasped anything.
  for (const char* elsewhere : {"other", "base"}) {
    LogCapture logs;
    GraspRig rig(std::string("kernel_grasp_bind_") + elsewhere, bimanual_grasp_params());
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.carrying = true;
    b.revision = 1;
    b.attach_link = elsewhere;
    rig.warm(&b, 0.0, 300);
    ASSERT_TRUE(rig.offer(&b, 0.0)) << elsewhere << ": " << logs.joined();
    EXPECT_EQ(logs.count("safety.grasp_region_handover"), 0U)
        << elsewhere << " is not on the declaring gripper's chain: " << logs.joined();
    // That payload leaving the region is not this grasp's handover exit.
    b.payload_x = 0.10;
    rig.warm(&b, 0.0, 100);
    EXPECT_TRUE(rig.offer(&b, 0.0)) << elsewhere << ": " << logs.joined();
    EXPECT_EQ(logs.count("safety.grasp_region_dropped"), 0U) << elsewhere << ": " << logs.joined();
  }
  // The control: the same payload on the declaring gripper IS the handover.
  LogCapture logs;
  GraspRig rig("kernel_grasp_bind_own", bimanual_grasp_params());
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_handover target=cell:cube object=cell:cube"), 1U)
      << logs.joined();
  b.payload_x = 0.10;
  rig.warm(&b, 0.0, 100);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_exit"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AnUndeclaredObjectAttachedOnTheDeclaringGripperRetiresTheExemption) {
  // Review finding: a declared object_id that names nothing attached meant the
  // handover never happened, so the exemption lived on to timeout_s after the
  // gripper had grasped something else. Fail closed: retire it, for good.
  LogCapture logs;
  GraspRig rig("kernel_grasp_wrong_object");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.carrying = true;
  b.revision = 1;
  b.object_label = "cell:not_the_cube";
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_object_mismatch"), 1U)
      << logs.joined();
  // A producer naming one object while the gripper holds another is a
  // rejection, not a routine disarm: WARN, attributable, once per declaration.
  const std::string rejected =
      "safety.grasp_region_rejected reason=handover_object_mismatch target=cell:cube "
      "object=cell:cube attached=cell:not_the_cube rskill=pick_cube "
      "trace=00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
  EXPECT_EQ(logs.count(rejected), 1U) << logs.joined();
  EXPECT_EQ(logs.max_severity(rejected), static_cast<int>(RCUTILS_LOG_SEVERITY_WARN));
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
  // The heartbeat of the retired declaration re-arms nothing, attached or not.
  b.carrying = false;
  b.revision = 2;
  rig.warm(&b, kGraspClearQ, 300);
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=handover_object_mismatch"), 1U)
      << "the retired declaration's heartbeats must not repeat the rejection:\n"
      << logs.joined();
}

// ── Multi-pick per goal (design note §2.2, HZ-0115-3) ────────────────────────
// The producer arms one identity per pick, `approach:<link>:<n>`, all under the
// goal's stamp_ns. Each pick's declaration retires at its release; a later pick
// arms under a fresh identity; no retired identity ever arms again.

namespace {

// One full pick under `target`: armed and exempt, attached (handover), released.
// The release leaves nothing on the declaring chain.
void pick_and_release(GraspRig& rig, GraspBeat& b, const std::string& target) {
  b.target_id = target;
  b.carrying = false;
  rig.warm(&b, 0.0, 200);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << target << " did not arm";
  b.carrying = true;
  ++b.revision;
  rig.warm(&b, 0.0, 100);
  b.carrying = false;
  ++b.revision;
  rig.warm(&b, kGraspClearQ, 100);
}

}  // namespace

TEST_F(LifecycleKernelTest, ASecondPickInTheGoalArmsUnderItsOwnIdentity) {
  LogCapture logs;
  GraspRig rig("kernel_grasp_second_pick");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  pick_and_release(rig, b, "approach:link0:1");
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=detached target=approach:link0:1"), 1U)
      << logs.joined();
  // Same goal stamp, fresh identity: the second pick is exempt.
  b.target_id = "approach:link0:2";
  rig.warm(&b, 0.0, 200);
  EXPECT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_armed target=approach:link0:2"), 1U) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, EveryRetiredPickIdentityStaysRefusedEvenFromARestartedProducer) {
  // A re-activated HAL whose counter restarted would re-send an identity the
  // kernel already retired: none re-arms, whatever arrives in between.
  LogCapture logs;
  GraspRig rig("kernel_grasp_retired_set");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  for (int n = 1; n <= 4; ++n) {
    pick_and_release(rig, b, "approach:link0:" + std::to_string(n));
  }
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 4U) << logs.joined();
  for (int n = 1; n <= 4; ++n) {
    b.target_id = "approach:link0:" + std::to_string(n);
    rig.warm(&b, kGraspClearQ, 100);
  }
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 4U)
      << "a retired pick identity re-armed: " << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "a retired identity exempted the finger";
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AReleaseOnTheDeclaringChainRetiresWhileTheOtherHandHolds) {
  // Bimanual: the declaring hand (link0) lets go while the other hand still
  // holds its payload — or the released payload stays frozen on the base link
  // through the release window. The attachment set is not empty either way,
  // yet the pick is over: the declaration retires at the release.
  for (const char* remaining : {"other", "base"}) {
    LogCapture logs;
    GraspRig rig(std::string("kernel_grasp_release_") + remaining, bimanual_grasp_params());
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.target_id = "approach:link0:1";
    if (std::string(remaining) == "other") {
      b.second_attach_link = "other";
    }
    rig.warm(&b, 0.0, 200);
    ASSERT_TRUE(rig.offer(&b, 0.0)) << remaining << ": " << logs.joined();
    b.carrying = true;
    b.revision = 1;
    rig.warm(&b, 0.0, 100);
    ASSERT_EQ(logs.count("safety.grasp_region_handover target=approach:link0:1"), 1U)
        << remaining << ": " << logs.joined();
    b.carrying = false;
    b.second_attach_link = remaining;  // the other hand's payload, or the frozen record
    b.revision = 2;
    rig.warm(&b, 0.0, 100);
    EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=released target=approach:link0:1"), 1U)
        << remaining << ": " << logs.joined();
    EXPECT_FALSE(rig.offer(&b, 0.0)) << remaining << ": the released pick still exempted";
    EXPECT_TRUE(rig.node->fault_latched());
  }
}

TEST_F(LifecycleKernelTest, AHandedOverDeclarationThatLosesItsRegionRetires) {
  // The producer drops a pick's region at its DETACH. Before the handover a
  // region-less declaration only exempts nothing; after it, the pick is over:
  // the identity retires, so a region re-sent under it later never re-arms.
  LogCapture logs;
  GraspRig rig("kernel_grasp_region_lost");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.target_id = "approach:link0:1";
  rig.warm(&b, 0.0, 200);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 100);
  ASSERT_EQ(logs.count("safety.grasp_region_handover target=approach:link0:1"), 1U)
      << logs.joined();
  // The region-less snapshot (the payload still held, as at a DETACH's next beat).
  rig.state_fn = [&b](std::int64_t stream_ns) {
    auto msg = grasp_state(stream_ns, b);
    msg.grasp_declaration.region_valid = false;
    return msg;
  };
  rig.warm(&b, 0.0, 100);
  rig.state_fn = nullptr;
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=no_region target=approach:link0:1"), 1U)
      << logs.joined();
  // The region back under the same identity, the payload still in the box: refused.
  b.region_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 200);
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "a handed-over identity re-armed after losing its region";
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AnotherHandsDetachRetiresAPreHandoverDeclaration) {
  // Review finding (on 21c74585): dropping, not retiring, a pre-handover
  // declaration at a detach "elsewhere" was less conservative. "Elsewhere" was
  // judged from the last snapshot seen — with KeepLast(1) a missed ATTACH made the
  // declaring hand's own release look like another hand's — and the drop re-armed
  // the identical pre-detach region in the same callback, exempting newly
  // un-cleared payload cells up to the age bound. A detach retires whatever is
  // armed, before or after the handover; the old identity stays refused even with
  // a fresh region, and only a fresh identity (the producer re-measures after the
  // detach) arms.
  LogCapture logs;
  GraspRig rig("kernel_grasp_other_detach", bimanual_grasp_params());
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.target_id = "approach:link0:1";
  b.second_attach_link = "other";  // the other hand holds; link0 approaches
  b.revision = 1;
  rig.warm(&b, 0.0, 200);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  ASSERT_EQ(logs.count("safety.grasp_region_handover"), 0U) << logs.joined();
  // The other hand lets go: the attachment set empties at a new revision.
  b.second_attach_link.clear();
  b.revision = 2;
  rig.warm(&b, kGraspClearQ, 200);
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=detached target=approach:link0:1"), 1U)
      << logs.joined();
  // The old identity, even with a region measured after the detach, never re-arms.
  b.region_stamp_ns = rig.now_ns();
  rig.warm(&b, kGraspClearQ, 200);
  EXPECT_EQ(logs.count("safety.grasp_region_armed target=approach:link0:1"), 1U)
      << "a retired identity re-armed: " << logs.joined();
  // The producer's liveness: a fresh identity, re-measured after the detach, arms.
  b.target_id = "approach:link0:2";
  b.region_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 200);
  EXPECT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_armed target=approach:link0:2"), 1U) << logs.joined();
  // ... and the retired one re-sent afterwards is refused.
  b.target_id = "approach:link0:1";
  rig.warm(&b, kGraspClearQ, 200);
  EXPECT_EQ(logs.count("safety.grasp_region_armed target=approach:link0:1"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "a retired identity exempted the finger";
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AFaultRetiredPreHandoverIdentityStaysRefused) {
  // A grid re-frame and a rejected attachment model are genuine faults: the
  // pre-handover declaration retires and its identity never re-arms, even with
  // a fresh region in the new frame. Liveness is the producer's job (it mints a
  // fresh identity only after the hand left the approach distance and backed off).
  for (const char* fault : {"grid_frame_changed", "attachment_rejected"}) {
    LogCapture logs;
    GraspRig rig(std::string("kernel_grasp_fault_") + fault);
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.target_id = "approach:link0:1";
    rig.warm(&b, 0.0, 200);
    ASSERT_TRUE(rig.offer(&b, 0.0)) << fault << ": " << logs.joined();
    if (std::string(fault) == "grid_frame_changed") {
      rig.voxels.header.frame_id = "base_link_reframed";
      b.region_frame = "base_link_reframed";
    } else {
      rig.state_fn = [&b](std::int64_t stream_ns) {
        auto msg = grasp_state(stream_ns, b);
        msg.attachment_stamp_ns = 0;  // an unstamped attachment model: rejected
        return msg;
      };
      rig.warm(&b, kGraspClearQ, 100);
      rig.state_fn = nullptr;
    }
    b.region_stamp_ns = rig.now_ns();
    rig.warm(&b, kGraspClearQ, 200);
    EXPECT_EQ(logs.count(std::string("safety.grasp_region_dropped reason=") + fault +
                         " target=approach:link0:1"),
              1U)
        << fault << ": " << logs.joined();
    EXPECT_EQ(logs.count("safety.grasp_region_armed"), 1U) << fault << ": " << logs.joined();
    EXPECT_FALSE(rig.offer(&b, 0.0)) << fault << ": the retired identity re-armed";
    EXPECT_TRUE(rig.node->fault_latched());
  }
}

TEST_F(LifecycleKernelTest, AHandedOverDeclarationRetractedByTheProducerRetires) {
  // A latched (handed-over) declaration that goes inactive ends its pick: it
  // retires, and the same identity re-sent active afterwards — the payload still
  // in the box — never re-arms. The control: before any handover, a retraction
  // only drops, and the same identity re-arms.
  LogCapture logs;
  GraspRig rig("kernel_grasp_retracted_latched");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.target_id = "approach:link0:1";
  rig.warm(&b, 0.0, 200);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.active = false;
  rig.warm(&b, kGraspClearQ, 100);
  b.active = true;
  b.region_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 200);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << "a pre-handover retraction must only drop\n" << logs.joined();
  ASSERT_EQ(logs.count("safety.grasp_region_armed target=approach:link0:1"), 2U) << logs.joined();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 100);
  ASSERT_EQ(logs.count("safety.grasp_region_latched target=approach:link0:1"), 1U) << logs.joined();
  b.active = false;
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=retracted target=approach:link0:1"), 2U)
      << logs.joined();
  b.active = true;
  b.region_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 200);
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 2U)
      << "the retracted handover re-armed: " << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "a retracted handover's identity exempted the finger";
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AnExemptFingerInsideItsTargetStillLeavesTheChunkScaled) {
  // Review finding: the exempt finger IS inside the target, so its pair reads a
  // negative distance. Fed raw into the sweep minimum it made the chunk's slack
  // negative, which the velocity band discards as "tripped" — the chunk went out
  // at full rate even with a non-exempt cell (the one above the target, outside
  // the region) 2.5 mm from the same finger. The band now clamps an untripped
  // check's slack to 0 (`note_slack`), so the exempt contact reads as the
  // band's slowest rate.
  auto params = grasp_params();
  params.emplace_back("collision_scale_proximity_m", 0.1);
  params.emplace_back("collision_scale_k", 20.0);
  params.emplace_back("collision_scale_min", 0.1);
  params.emplace_back("collision_seed_dt_s", 0.0);  // reactive: the measured pose only
  GraspRig rig("kernel_grasp_band", params);
  // Two stacked cells: the target (centre z = 0, inside the region) and one
  // above it (centre z = 0.025, outside the region's 0.02 half-extent), whose
  // lower face is 2.5 mm above the r = 10 mm finger sphere.
  rig.voxels.size_z = 2;
  rig.voxels.occupancy.assign(2, 1);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, velocity_chunk(1.0)))
      << "the exempt finger in its target and a cell 2.5 mm clear of the margin: accepted";
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_LT(rig.last_flat[0], 1.0) << "the band must still slow the chunk";
  EXPECT_NEAR(rig.last_flat[0], std::exp(20.0 * (0.0 - 0.1)), 1e-9)
      << "the exempt pair reads as slack 0 — never a negative slack the band throws away";
  EXPECT_GE(rig.node->chunks_scaled(), 1U);
}

namespace {

// A payload resting on a witnessed support, next to a cell it is NOT allowed to
// touch. Geometry, all on the x axis (25 mm lattice from x = 0.2625):
//   payload   20 mm half-extent box on link0 at x = 0.30 → faces at 0.28 / 0.32
//   support   cell 0, x in [0.2625, 0.2875]: 7.5 mm into the payload's -x face
//             (the lattice's own inflation of a resting contact), exempted by
//             the witness — so the sweep minimum reads -0.0075
//   neighbour cell 4, x in [0.3625, 0.3875]: 42.5 mm off the +x face, i.e.
//             12.5 mm of slack at the 30 mm attached margin, inside a 0.1 m band
// The robot's own r = 10 mm sphere at the origin is 0.25 m from every cell, so
// the only thing that can slow the chunk is the neighbour's slack.
ScaleOutcome run_witnessed_support_chunk(const std::string& node_name, bool support_cell) {
  auto params = place_declaration_params();
  params.emplace_back("collision_scale_proximity_m", 0.1);
  params.emplace_back("collision_scale_k", 20.0);
  params.emplace_back("collision_scale_min", 0.1);
  params.emplace_back("collision_seed_dt_s", 0.0);  // reactive: the measured pose only
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(params);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(node_name, opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  EXPECT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);

  rclcpp::Node helper(node_name + "_helper");
  rclcpp::QoS reliable(rclcpp::KeepLast(1));
  reliable.reliable();
  rclcpp::QoS js_qos(rclcpp::KeepLast(1));
  js_qos.best_effort();
  auto cand_pub = helper.create_publisher<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", reliable);
  auto js_pub = helper.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
  auto voxel_pub = helper.create_publisher<openral_msgs::msg::OccupancyVoxels>(
      "/openral/world_voxels", reliable);
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", reliable);
  ScaleOutcome out;
  auto safe_sub = helper.create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", reliable,
      [&out](const openral_msgs::msg::ActionChunk::SharedPtr msg) {
        if (!out.published) {
          out.published = true;
          out.flat = msg->flat;
        }
      });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.header.frame_id = "base_link";
  vox.resolution = 0.025;
  vox.size_x = 5;
  vox.size_y = 1;
  vox.size_z = 1;
  vox.origin.x = 0.2625;
  vox.origin.y = -0.0125;
  vox.origin.z = -0.0125;
  vox.occupancy = {static_cast<std::uint8_t>(support_cell ? 1 : 0), 0, 0, 0, 1};

  openral_msgs::msg::WorldStateStamped ws;
  ws.attachment_revision = 1;
  openral_msgs::msg::AttachedCollisionObject obj;
  obj.object_id = "sim:obj_main";
  obj.attach_link = "link0";
  obj.pose_in_link.position.x = 0.30;
  obj.pose_in_link.orientation.w = 1.0;
  openral_msgs::msg::AttachedCollisionPrimitive prim;
  prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
  prim.shape_dimensions = {0.02, 0.02, 0.02};
  prim.pose_in_object.orientation.w = 1.0;
  obj.primitives.push_back(prim);
  obj.support_contact_valid = true;
  obj.support_contact.support_id = "sim:counter_main";
  obj.support_contact.contact_point_in_object.x = -0.02;  // the payload's -x face
  obj.support_contact.contact_normal_in_object.x = 1.0;   // support → payload
  obj.support_contact.patch_radius_m = 0.02;
  obj.support_contact.max_penetration_m = 0.002;
  obj.support_contact.evidence_kind = "sim_geom_distance";
  ws.attached_objects.push_back(obj);

  sensor_msgs::msg::JointState js;
  js.name = {"j0"};
  js.position = {0.0};
  const auto pump = [&]() {
    js_pub->publish(js);
    vox.source_stamp = helper.now();
    voxel_pub->publish(vox);
    ws.attachment_stamp_ns = node->now().nanoseconds();
    ws.attached_objects[0].support_contact.stamp_ns = 1;  // one attestation, held
    ws_pub->publish(ws);
    exec.spin_some(std::chrono::milliseconds(10));
  };
  const auto warm = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < warm) {
    pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (!out.published && std::chrono::steady_clock::now() < deadline) {
    pump();
    cand_pub->publish(velocity_chunk(1.0));
    exec.spin_some(std::chrono::milliseconds(10));
  }
  out.latched = node->fault_latched();
  out.scaled = node->chunks_scaled();
  exec.remove_node(node->get_node_base_interface());
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  node->on_deactivate(active);
  node->on_cleanup(inactive);
  return out;
}

}  // namespace

TEST_F(LifecycleKernelTest, AWitnessKeepsItsStateWhenItsRecordMovesSlot) {
  // Review finding (#750): witness re-arming compared keys slot by slot, so a record that moved
  // slot when another payload joined ahead of it re-armed a witness the kernel had already seen
  // (a bimanual partial grasp). The key is looked up across every previous slot: only a key new
  // to the set arms. The control: a fresh attestation stamp for the same object does re-arm.
  LogCapture logs;
  auto params = with_param(place_declaration_params(), "attached_max_objects",
                           rclcpp::ParameterValue(std::int64_t{2}));
  params = with_param(params, "attached_max_primitives", rclcpp::ParameterValue(std::int64_t{2}));
  rclcpp::NodeOptions opts;
  opts.parameter_overrides(params);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_witness_slot_move", opts);
  rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
  ASSERT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  // Scope-owned teardown from here on: an ASSERT that returns early still deactivates (when
  // active) and cleans up, so the node is never destroyed mid-lifecycle (as GraspRig does).
  struct Teardown {
    std::shared_ptr<osk::SafetyKernelLifecycleNode> node;
    bool active{false};
    ~Teardown() {
      if (active) {
        node->on_deactivate(
            rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac"));
      }
      node->on_cleanup(
          rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in"));
    }
  } teardown{node};
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  ASSERT_EQ(node->on_activate(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  teardown.active = true;
  rclcpp::Node helper("kernel_witness_slot_move_helper");
  rclcpp::QoS reliable(rclcpp::KeepLast(1));
  reliable.reliable();
  auto ws_pub = helper.create_publisher<openral_msgs::msg::WorldStateStamped>(
      "/openral/world_state_fast", reliable);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper.get_node_base_interface());

  const auto payload = [](const std::string& id, double x, std::int64_t witness_stamp) {
    openral_msgs::msg::AttachedCollisionObject obj;
    obj.object_id = id;
    obj.attach_link = "link0";
    obj.pose_in_link.position.x = x;
    obj.pose_in_link.orientation.w = 1.0;
    openral_msgs::msg::AttachedCollisionPrimitive prim;
    prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    prim.shape_dimensions = {0.02, 0.02, 0.02};
    prim.pose_in_object.orientation.w = 1.0;
    obj.primitives.push_back(prim);
    if (witness_stamp > 0) {
      obj.support_contact_valid = true;
      obj.support_contact.support_id = "sim:counter_main";
      obj.support_contact.contact_point_in_object.x = -0.02;
      obj.support_contact.contact_normal_in_object.x = 1.0;
      obj.support_contact.patch_radius_m = 0.02;
      obj.support_contact.max_penetration_m = 0.002;
      obj.support_contact.evidence_kind = "sim_geom_distance";
      obj.support_contact.stamp_ns = witness_stamp;
    }
    return obj;
  };
  const auto publish = [&](std::uint64_t revision,
                           const std::vector<openral_msgs::msg::AttachedCollisionObject>& objs) {
    openral_msgs::msg::WorldStateStamped ws;
    ws.attachment_revision = revision;
    ws.attached_objects = objs;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (std::chrono::steady_clock::now() < until) {
      ws.attachment_stamp_ns = node->now().nanoseconds();
      ws_pub->publish(ws);
      exec.spin_some(std::chrono::milliseconds(10));
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  };
  const std::string armed = "safety.support_witness_armed object=sim:obj_main";
  publish(1, {payload("sim:obj_main", 0.30, 1)});
  ASSERT_EQ(logs.count(armed), 1U) << logs.joined();
  // Another payload joins AHEAD of it: the witnessed record moves from slot 0 to slot 1.
  publish(2, {payload("sim:obj_other", 0.05, 0), payload("sim:obj_main", 0.30, 1)});
  EXPECT_EQ(logs.count(armed), 1U) << "a moved record re-armed its witness: " << logs.joined();
  // The control: a fresh attestation (new stamp) of the same object arms again.
  publish(3, {payload("sim:obj_other", 0.05, 0), payload("sim:obj_main", 0.30, 2)});
  EXPECT_EQ(logs.count(armed), 2U) << logs.joined();
  exec.remove_node(node->get_node_base_interface());
}

TEST_F(LifecycleKernelTest, APayloadOnItsWitnessedSupportStillLeavesTheChunkScaled) {
  // Review finding: ANY exempted pair (the support witness, the embedded
  // attach-time residue, the grasp target) reads a negative distance, and the
  // velocity band discarded a negative slack as "tripped" — so a payload resting
  // on its attested support threw away every other pair's graded slowdown, and
  // the chunk went out at full rate 12.5 mm from a cell it must not touch.
  const double expected = std::exp(20.0 * (0.0125 - 0.1));

  // The control: the neighbour alone sets the scale.
  const auto alone = run_witnessed_support_chunk("kernel_witness_band_alone", false);
  ASSERT_TRUE(alone.published);
  ASSERT_FALSE(alone.latched);
  ASSERT_EQ(alone.flat.size(), 1U);
  ASSERT_NEAR(alone.flat[0], expected, 1e-6) << "the neighbour's 12.5 mm of slack";

  // On its support: the witness clears the contact, and the band still slows
  // the chunk — at least as much as the neighbour alone does.
  const auto resting = run_witnessed_support_chunk("kernel_witness_band_resting", true);
  ASSERT_TRUE(resting.published) << "the witnessed contact must not stop the chunk";
  EXPECT_FALSE(resting.latched);
  ASSERT_EQ(resting.flat.size(), 1U);
  EXPECT_LE(resting.flat[0], expected + 1e-12) << "an exempt pair must never speed the chunk up";
  EXPECT_NEAR(resting.flat[0], std::exp(20.0 * (0.0 - 0.1)), 1e-9)
      << "the exempt contact reads as slack 0: the band's slowest rate";
  EXPECT_GE(resting.scaled, 1U);
}

// ---------------------------------------------------------------------------
// ADR-0102 slot rows: a JOINT_POSITION chunk naming a strict subset of the
// robot's joints (the real OpenArm sends left arm, left gripper, right arm,
// right gripper as four chunks per tick, each zero-padded to full dof) must be
// checked with every joint it does NOT command at its MEASURED pose — never
// at the zero padding, which places the other arm at a phantom pose.
//
// Model: two one-link "arms" on prismatic-x joints, both roots. The left
// capsule sits at x = q_left, the right one at x = 1 + q_right; radius 0.05
// each, so they touch when |q_left - 1 - q_right| < 0.10.
namespace {

std::vector<rclcpp::Parameter> two_arm_params() {
  return {
      {"n_dof", std::int64_t{2}},
      {"joint_position_min", std::vector<double>{-3.0, -3.0}},
      {"joint_position_max", std::vector<double>{3.0, 3.0}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0}},
      {"self_collision_enabled", true},
      {"self_collision_margin_m", 0.0},
      {"collision_n_links", std::int64_t{2}},
      {"collision_parent", std::vector<std::int64_t>{-1, -1}},
      {"collision_joint_kind", std::vector<std::int64_t>{2, 2}},  // prismatic, prismatic
      {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
      {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0}},
      {"collision_axis", std::vector<double>{1, 0, 0, 1, 0, 0}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
      {"collision_capsule_radius", std::vector<double>{0.05, 0.05}},
      {"collision_capsule_half_length", std::vector<double>{0.05, 0.05}},
      {"collision_capsule_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"left_link", "right_link"}},
      {"collision_joint_names", std::vector<std::string>{"left_j", "right_j"}},
      {"collision_state_deadline_ms", 2000.0},
  };
}

class SlotRig {
public:
  explicit SlotRig(const std::string& name) : helper_(name + "_helper"), spy_(helper_) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(two_arm_params());
    node_ = std::make_shared<osk::SafetyKernelLifecycleNode>(name, opts);
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
    rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
    configured_ =
        node_->on_configure(unconf) == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS &&
        node_->on_activate(inactive) == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS;
    rclcpp::QoS chunk_qos(rclcpp::KeepLast(10));
    chunk_qos.reliable();
    cand_pub_ = helper_.create_publisher<openral_msgs::msg::ActionChunk>(
        "/openral/candidate_action", chunk_qos);
    safe_sub_ = helper_.create_subscription<openral_msgs::msg::ActionChunk>(
        "/openral/safe_action", chunk_qos,
        [this](const openral_msgs::msg::ActionChunk::SharedPtr) { ++safe_; });
    rclcpp::QoS js_qos(rclcpp::KeepLast(1));
    js_qos.best_effort();
    js_pub_ = helper_.create_publisher<sensor_msgs::msg::JointState>("/joint_states", js_qos);
    exec_.add_node(node_->get_node_base_interface());
    exec_.add_node(helper_.get_node_base_interface());
  }

  // Same teardown as GraspRig: `on_cleanup` flushes the span processor, and
  // dropping an active node races process teardown into a segfault at exit.
  ~SlotRig() {
    exec_.remove_node(node_->get_node_base_interface());
    exec_.remove_node(helper_.get_node_base_interface());
    if (configured_) {
      rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
      node_->on_deactivate(active);
      rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
      node_->on_cleanup(inactive);
    }
  }
  SlotRig(const SlotRig&) = delete;
  SlotRig& operator=(const SlotRig&) = delete;

  bool configured() const { return configured_; }
  osk::SafetyKernelLifecycleNode& node() { return *node_; }
  /// Spin until a non-latched status with `drop_code` has arrived.
  bool saw_drop(std::uint8_t drop_code) {
    spin_until(exec_, [&] { return spy_.saw(false, drop_code); });
    return spy_.saw(false, drop_code);
  }

  /// Publish the measured state until the kernel has a fresh copy of it.
  void measure(double left, double right) {
    js_.name = {"left_j", "right_j"};
    js_.position = {left, right};
    measured_ = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (std::chrono::steady_clock::now() < deadline) {
      js_pub_->publish(js_);
      exec_.spin_some(std::chrono::milliseconds(10));
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  /// Send one chunk and spin until the kernel decides it. Returns true when
  /// it reached /openral/safe_action.
  bool send(const openral_msgs::msg::ActionChunk& c) {
    const int safe_before = safe_;
    const auto passed_before = node_->chunks_passed();
    const auto dropped_before = node_->chunks_dropped();
    cand_pub_->publish(c);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    while (std::chrono::steady_clock::now() < deadline &&
           node_->chunks_dropped() == dropped_before &&
           (node_->chunks_passed() == passed_before || safe_ == safe_before)) {
      if (measured_) {
        js_pub_->publish(js_);
      }
      exec_.spin_some(std::chrono::milliseconds(10));
    }
    return safe_ > safe_before;
  }

private:
  rclcpp::Node helper_;
  StatusSpy spy_;
  std::shared_ptr<osk::SafetyKernelLifecycleNode> node_;
  bool configured_{false};
  rclcpp::Publisher<openral_msgs::msg::ActionChunk>::SharedPtr cand_pub_;
  rclcpp::Subscription<openral_msgs::msg::ActionChunk>::SharedPtr safe_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub_;
  rclcpp::executors::SingleThreadedExecutor exec_;
  sensor_msgs::msg::JointState js_;
  bool measured_{false};
  int safe_{0};
};

/// A JOINT_POSITION chunk padded to full dof, as `_pad_joint_payload` emits.
openral_msgs::msg::ActionChunk position_chunk(double left, double right,
                                              std::vector<std::string> names = {},
                                              std::uint32_t tick = 0) {
  openral_msgs::msg::ActionChunk c;
  c.control_mode = 0;  // JOINT_POSITION
  c.horizon = 1;
  c.n_dof = 2;
  c.flat = {left, right};
  c.joint_names = std::move(names);
  c.tick_index = tick;
  c.tick_group_size = tick == 0 ? 0 : 2;
  c.runner_session_id = tick == 0 ? 0 : 0xABCDu;
  return c;
}

}  // namespace

TEST_F(LifecycleKernelTest, ASlotRowIsCheckedAgainstTheOtherArmsMeasuredPose) {
  SlotRig rig("kernel_slot_measured_hit");
  ASSERT_TRUE(rig.configured());
  // Right arm measured at x = 0.5. The left slot drives the left arm to 0.5:
  // straight into it. Zero padding would put the right arm at x = 1.0, 0.5 m
  // away, and the chunk would pass.
  rig.measure(0.0, -0.5);
  EXPECT_FALSE(rig.send(position_chunk(0.5, 0.0, {"left_j"})));
  EXPECT_TRUE(rig.node().fault_latched())
      << "the left target collides with the right arm where it really is";
}

TEST_F(LifecycleKernelTest, ASlotRowIsNotStoppedByThePaddingsPhantomPose) {
  SlotRig rig("kernel_slot_phantom");
  ASSERT_TRUE(rig.configured());
  // Right arm measured at x = 1.5. The left slot drives the left arm to 0.95,
  // 0.55 m clear of it, but 0.05 m from where the zero padding puts the right
  // arm (x = 1.0) — a false stop against a pose nobody commanded. Grouped
  // (tick_group_size 2): only a HAL staging the group composes it by name; an
  // ungrouped row's padding IS executed, see AnUngroupedSlotRowIsAlsoCheckedAsPublished.
  rig.measure(0.0, 0.5);
  EXPECT_TRUE(rig.send(position_chunk(0.95, 0.0, {"left_j"}, /*tick=*/1)));
  EXPECT_FALSE(rig.node().fault_latched());
}

TEST_F(LifecycleKernelTest, ASlotRowWithoutAFreshMeasuredStateIsDroppedNotLatched) {
  SlotRig rig("kernel_slot_no_state");
  ASSERT_TRUE(rig.configured());
  const auto dropped_before = rig.node().chunks_dropped();
  EXPECT_FALSE(rig.send(position_chunk(0.0, 0.0, {"left_j"})));
  EXPECT_GT(rig.node().chunks_dropped(), dropped_before);
  EXPECT_FALSE(rig.node().fault_latched());
  EXPECT_TRUE(rig.saw_drop(openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE));
}

TEST_F(LifecycleKernelTest, ASlotRowNamingAnUnknownJointIsDroppedNotLatched) {
  SlotRig rig("kernel_slot_unknown");
  ASSERT_TRUE(rig.configured());
  rig.measure(0.0, 0.5);
  EXPECT_FALSE(rig.send(position_chunk(0.0, 0.0, {"left_j", "no_such_joint"})));
  EXPECT_FALSE(rig.node().fault_latched());
  EXPECT_TRUE(rig.saw_drop(openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE));
}

TEST_F(LifecycleKernelTest, AFullRowIsCheckedAsTheConfigurationItCommands) {
  // Unchanged behaviour: no names, or names covering every joint, means the
  // row IS the configuration — no measured state needed, none consulted.
  {
    SlotRig rig("kernel_full_row_clear");
    ASSERT_TRUE(rig.configured());
    EXPECT_TRUE(rig.send(position_chunk(0.0, 0.0)));
    EXPECT_TRUE(rig.send(position_chunk(0.0, 0.0, {"right_j", "left_j"})));
    EXPECT_FALSE(rig.node().fault_latched());
  }
  {
    SlotRig rig("kernel_full_row_hit");
    ASSERT_TRUE(rig.configured());
    // Measured state says clear; the row itself collides.
    rig.measure(0.0, 0.5);
    EXPECT_FALSE(rig.send(position_chunk(0.95, 0.0)));
    EXPECT_TRUE(rig.node().fault_latched());
  }
}

TEST_F(LifecycleKernelTest, ASlotRowIsAlsoCheckedAgainstTheOtherArmsTargetInTheSameTick) {
  SlotRig rig("kernel_slot_tick_target");
  ASSERT_TRUE(rig.configured());
  rig.measure(0.0, 0.0);  // left at 0, right at 1.0
  // Tick 7: the right slot drives the right arm to x = 0.5 (clear of the
  // measured left arm at 0) ...
  ASSERT_TRUE(rig.send(position_chunk(0.0, -0.5, {"right_j"}, 7)));
  // ... and the left slot drives the left arm to x = 0.5 (clear of the
  // measured right arm at 1.0). The HAL commits both at once: the two
  // targets collide with each other.
  EXPECT_FALSE(rig.send(position_chunk(0.5, 0.0, {"left_j"}, 7)));
  EXPECT_TRUE(rig.node().fault_latched());
}

TEST_F(LifecycleKernelTest, AnEarlierTicksTargetIsNotHeldAgainstTheNextTick) {
  SlotRig rig("kernel_slot_tick_stale");
  ASSERT_TRUE(rig.configured());
  rig.measure(0.0, 0.0);
  ASSERT_TRUE(rig.send(position_chunk(0.0, -0.5, {"right_j"}, 7)));
  // Tick 8: only the measured right arm (x = 1.0) is the truth now.
  EXPECT_TRUE(rig.send(position_chunk(0.5, 0.0, {"left_j"}, 8)));
  EXPECT_FALSE(rig.node().fault_latched());
}

// ── Code-review hardening (#289 review, findings 7 and 8) ───────────────────

TEST_F(LifecycleKernelTest, AGraspRegionWithANonUnitQuaternionIsRefused) {
  // An unset orientation is the all-zero quaternion, which the transform reads
  // as identity: a yawed box would exempt cells along the wrong axis. Refused
  // exactly as the voxel-grid ingest refuses one.
  for (const auto& [qx, qw] : {std::pair{0.0, 0.0}, std::pair{0.0, 0.5}, std::pair{0.6, 0.9}}) {
    LogCapture logs;
    GraspRig rig("kernel_grasp_quat");
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.region_qx = qx;
    b.region_qw = qw;
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0)) << "q=(" << qx << "," << qw << ")";
    EXPECT_TRUE(rig.node->fault_latched());
    EXPECT_EQ(logs.count("safety.grasp_region_armed"), 0U) << logs.joined();
    EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=bad_pose"), 1U) << logs.joined();
  }
}

TEST_F(LifecycleKernelTest, APlaceRegionWithANonUnitQuaternionGrantsNoAllowance) {
  for (const double qw : {0.0, 0.5}) {
    LogCapture logs;
    GraspRig rig("kernel_place_quat", place_declaration_params());
    rig.voxels = declared_target_voxels();
    const std::int64_t measured_ns = rig.now_ns();
    rig.state_fn = [measured_ns, qw](std::int64_t stream_ns) {
      auto msg = declared_carry_state(stream_ns, measured_ns, /*timeout_s=*/60.0);
      msg.place_declaration.region.pose.orientation.w = qw;
      return msg;
    };
    rig.start();
    rig.warm(nullptr, 0.0, 200);
    EXPECT_FALSE(rig.offer_chunk(nullptr, 0.0, declared_carry_chunk())) << "qw=" << qw;
    EXPECT_TRUE(rig.node->fault_latched());
    EXPECT_EQ(logs.count("safety.place_region_armed"), 0U) << logs.joined();
    EXPECT_EQ(logs.count("safety.place_region_rejected reason=bad_pose"), 1U) << logs.joined();
  }
}

TEST_F(LifecycleKernelTest, ALatchedGraspCannotMoveToAnotherObjectOrHand) {
  // The handover latch froze the box but not who it exempts: a later heartbeat
  // of the same (target, stamp) naming another object inside the box, or the
  // other hand, kept the frozen exemption for it. Either retires the pick.
  struct Case {
    const char* name;
    std::vector<std::string> links;
    std::string object;
    std::string second_link;
  };
  for (const Case& c : {Case{"object", {"link0"}, "cell:other", "link0"},
                        Case{"hand", {"other"}, "cell:other", "other"}}) {
    LogCapture logs;
    GraspRig rig(std::string("kernel_grasp_latch_") + c.name, bimanual_grasp_params());
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.carrying = true;
    b.revision = 1;
    rig.warm(&b, 0.0, 300);
    ASSERT_TRUE(rig.offer(&b, 0.0)) << c.name << ": " << logs.joined();
    ASSERT_EQ(logs.count("safety.grasp_region_latched target=cell:cube at handover"), 1U)
        << c.name << ": " << logs.joined();
    b.contact_links = c.links;
    b.declared_object = c.object;
    b.second_attach_link = c.second_link;
    b.revision = 2;
    rig.warm(&b, 0.0, 100);
    EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=latch_mismatch"), 1U)
        << c.name << ": " << logs.joined();
    EXPECT_FALSE(rig.offer(&b, 0.0)) << c.name;
    EXPECT_TRUE(rig.node->fault_latched()) << c.name;
  }
}

TEST_F(LifecycleKernelTest, ADetachWhileTheArmedRegionIsMomentarilyStaleStillRetiresIt) {
  // The detach retire ran only while the region was valid: one stale heartbeat
  // at the detach edge let the same identity re-arm on the next fresh region,
  // against a scene the detach had changed.
  LogCapture logs;
  GraspRig rig(
      "kernel_grasp_detach_stale",
      with_param(bimanual_grasp_params(), "grasp_region_max_age_s", rclcpp::ParameterValue(2.0)));
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.second_attach_link = "other";  // the other hand holds something
  b.revision = 1;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  // The producer's measurement ages out, and the other hand lets go meanwhile.
  b.region_stamp_ns = rig.now_ns() - std::int64_t{5'000'000'000};
  rig.warm(&b, 0.0, 100);
  ASSERT_EQ(logs.count("safety.grasp_region_rejected reason=region_stale"), 1U) << logs.joined();
  b.second_attach_link.clear();
  b.revision = 2;
  rig.warm(&b, 0.0, 100);
  // A fresh measurement of the same identity re-arms nothing.
  b.region_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0, 800));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_armed"), 1U) << logs.joined();
}

// ── Mimic follower finger, end to end (docs/reference/finger-mimic-geometry.md)
//
// A two-jaw gripper on one joint `j0`: `finger_pair` (link 1) slides along -x
// from x = -0.015 (prismatic, column 0) and `finger_follower` (link 2) is a
// `kMimicPrismatic` link on the SAME column and axis with multiplier -1 from
// x = +0.015, each a 10 x 20 x 80 mm box. Closed (q = 0) the inner faces are
// 20 mm apart; q = 0.03 opens them to 80 mm. Driven through the GraspRig.

namespace {

std::vector<rclcpp::Parameter> mimic_kernel_params(std::vector<std::string> allowlist) {
  auto params = grasp_params(true, std::move(allowlist));
  const auto drop = [&](const char* name) {
    params.erase(
        std::remove_if(params.begin(), params.end(),
                       [name](const rclcpp::Parameter& p) { return p.get_name() == name; }),
        params.end());
  };
  for (const char* name :
       {"collision_n_links", "collision_parent", "collision_joint_kind", "collision_dof_index",
        "collision_origin_xyzrpy", "collision_axis", "collision_capsule_link",
        "collision_capsule_radius", "collision_capsule_half_length",
        "collision_capsule_origin_xyzrpy", "collision_link_names", "collision_ee_link_index"}) {
    drop(name);
  }
  params.insert(
      params.end(),
      {
          {"collision_n_links", std::int64_t{3}},
          {"collision_parent", std::vector<std::int64_t>{-1, 0, 0}},
          // fixed root, prismatic leader, mimic-prismatic follower
          {"collision_joint_kind", std::vector<std::int64_t>{0, 2, 4}},
          {"collision_dof_index", std::vector<std::int64_t>{-1, 0, 0}},
          {"collision_origin_xyzrpy",
           std::vector<double>{0, 0, 0, 0, 0, 0, -0.015, 0, 0, 0, 0, 0, 0.015, 0, 0, 0, 0, 0}},
          {"collision_axis", std::vector<double>{0, 0, 1, -1, 0, 0, -1, 0, 0}},
          {"collision_mimic_multiplier", std::vector<double>{1.0, 1.0, -1.0}},
          {"collision_mimic_offset", std::vector<double>{0.0, 0.0, 0.0}},
          {"collision_box_link", std::vector<std::int64_t>{1, 2}},
          {"collision_box_half_extents", std::vector<double>{0.005, 0.01, 0.04, 0.005, 0.01, 0.04}},
          {"collision_box_origin_xyzrpy", std::vector<double>(12, 0.0)},
          {"collision_link_names",
           std::vector<std::string>{"hand", "finger_pair", "finger_follower"}},
          {"collision_ee_link_index", std::int64_t{1}},
      });
  return params;
}

// One occupied 20 mm cell centred at (x, 0, 0).
openral_msgs::msg::OccupancyVoxels mimic_cell(double x) {
  openral_msgs::msg::OccupancyVoxels vox;
  vox.orientation.w = 1.0;
  vox.header.frame_id = "base_link";
  vox.resolution = 0.02;
  vox.size_x = 1;
  vox.size_y = 1;
  vox.size_z = 1;
  vox.origin.x = x - 0.01;
  vox.origin.y = -0.01;
  vox.origin.z = -0.01;
  vox.occupancy.assign(1, 1);
  return vox;
}

const std::vector<std::string> kBothJaws{"finger_pair", "finger_follower"};

}  // namespace

TEST_F(LifecycleKernelTest, AMimicFollowerIsCheckedAtTheCommandedOpening) {
  {
    GraspRig rig("kernel_mimic_open", mimic_kernel_params(kBothJaws));
    rig.voxels = mimic_cell(0.0);  // between the jaws
    rig.start();
    EXPECT_TRUE(rig.offer(nullptr, 0.03)) << "open: both jaws clear the cell";
    EXPECT_FALSE(rig.node->fault_latched());
  }
  {
    GraspRig rig("kernel_mimic_closed", mimic_kernel_params(kBothJaws));
    rig.voxels = mimic_cell(0.0);
    rig.start();
    EXPECT_FALSE(rig.offer(nullptr, 0.0)) << "closed: the jaws touch the cell";
    EXPECT_TRUE(rig.node->fault_latched());
  }
  {
    // A cell only the follower reaches, at the follower's commanded place.
    GraspRig rig("kernel_mimic_follower_cell", mimic_kernel_params(kBothJaws));
    rig.voxels = mimic_cell(0.03);  // x in [0.02, 0.04]: the closed follower spans [0.01, 0.02]
    rig.start();
    EXPECT_FALSE(rig.offer(nullptr, 0.0)) << "closed follower touches the cell";
    EXPECT_TRUE(rig.node->fault_latched());
  }
}

TEST_F(LifecycleKernelTest, AGraspDeclarationNamingTheLeaderExemptsItsMimicFollower) {
  // Target cell at x = 0.03, where only the follower is; the declaration names
  // only `finger_pair` (what the HAL names) with its region over the cell.
  {
    GraspRig rig("kernel_mimic_grasp", mimic_kernel_params(kBothJaws));
    rig.voxels = mimic_cell(0.03);
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.contact_links = {"finger_pair"};
    b.region_x = 0.03;
    b.attach_link = "hand";
    rig.warm(&b, 0.0, 300);
    EXPECT_TRUE(rig.offer(&b, 0.0))
        << "the follower is the same joint column's other jaw: exempt with the leader";
    EXPECT_FALSE(rig.node->fault_latched());
  }
  {
    // Control: the follower off the allowlist stays checked.
    GraspRig rig("kernel_mimic_grasp_ctrl", mimic_kernel_params({"finger_pair"}));
    rig.voxels = mimic_cell(0.03);
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    b.contact_links = {"finger_pair"};
    b.region_x = 0.03;
    b.attach_link = "hand";
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0)) << "a non-allowlisted follower is never exempt";
    EXPECT_TRUE(rig.node->fault_latched());
  }
}

TEST_F(LifecycleKernelTest, MisShapedOrUnsoundMimicParamsFailConfigure) {
  const auto configure = [](const std::string& name, std::vector<rclcpp::Parameter> params) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(std::move(params));
    auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(name, opts);
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
    return node->on_configure(unconf);
  };
  const auto with = [](const char* key, rclcpp::Parameter value) {
    auto params = mimic_kernel_params(kBothJaws);
    for (auto& p : params) {
      if (p.get_name() == key) {
        p = std::move(value);
      }
    }
    return params;
  };
  EXPECT_EQ(configure("kernel_mimic_ok", mimic_kernel_params(kBothJaws)),
            osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_EQ(configure("kernel_mimic_short",
                      with("collision_mimic_offset",
                           rclcpp::Parameter("collision_mimic_offset", std::vector<double>{0.0}))),
            osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
      << "mimic arrays must be per link";
  EXPECT_EQ(
      configure("kernel_mimic_zero", with("collision_mimic_multiplier",
                                          rclcpp::Parameter("collision_mimic_multiplier",
                                                            std::vector<double>{1.0, 1.0, 0.0}))),
      osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
      << "a zero multiplier is a fixed link wearing a moving kind";
  EXPECT_EQ(configure("kernel_mimic_nodof",
                      with("collision_dof_index",
                           rclcpp::Parameter("collision_dof_index",
                                             std::vector<std::int64_t>{-1, 0, -1}))),
            osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
      << "a mimic link needs the column it reads";
  EXPECT_EQ(configure("kernel_mimic_ee",
                      with("collision_ee_link_index",
                           rclcpp::Parameter("collision_ee_link_index", std::int64_t{2}))),
            osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
      << "the EE Jacobian cannot predict through a mimic link";
  EXPECT_EQ(
      configure("kernel_mimic_kind", with("collision_joint_kind",
                                          rclcpp::Parameter("collision_joint_kind",
                                                            std::vector<std::int64_t>{0, 2, 7}))),
      osk::SafetyKernelLifecycleNode::CallbackReturn::FAILURE)
      << "an unknown joint code";
}

// ── Manipulation-workspace contact (issue #349, draft; Safety-WG pending) ────
//
// The grasp rig's finger on link0 (a hand link here), no target region: only
// the producer-confirmed workspace around the occupied cell can let it touch.
// Row 0 of a JOINT_POSITION chunk is reached from the measured state in one
// control period; link0's reach is 60 mm (50 mm offset + 10 mm radius), so a
// 0.3 rad step in one 1/30 s period bounds the hand at 0.54 m/s.

namespace {

constexpr double kWsPeriodS = 1.0 / 30.0;
constexpr double kWsMaxMps = 0.10;

constexpr double kWsMaxLeadM = 0.05;

std::vector<rclcpp::Parameter> workspace_params(bool enabled = true, double max_mps = kWsMaxMps,
                                                double period_s = kWsPeriodS,
                                                std::vector<std::string> links = {"link0"},
                                                double max_lead_m = kWsMaxLeadM) {
  auto params = grasp_params();
  params.emplace_back("hal_mode", std::string("sim"));  // the rule is sim-only
  params.emplace_back("workspace_contact_enabled", enabled);
  params.emplace_back("workspace_contact_links", links);
  params.emplace_back("workspace_contact_max_speed_mps", max_mps);
  params.emplace_back("workspace_contact_control_period_s", period_s);
  params.emplace_back("workspace_contact_max_lead_m", max_lead_m);
  return params;
}

// The lag rig (the Isaac defect, #349 follow-up). A position-controlled hand
// trails its command: the measured j0 sits at 0.5 rad (finger 1.5 mm clear of
// the cell, ~3 cm of hand behind a command at 0) while the policy walks the
// command into the cell 0.1 rad per row. With a 0.5 s period that is
// 0.1 * 0.06 / 0.5 = 0.012 m/s commanded, under the 0.02 bound; measured from
// the lagging state, row 0 reads up to 0.5 * 0.06 / 0.5 = 0.06 m/s. The long
// period keeps the 2-period freshness window (1 s) far above the rig's beat.
constexpr double kLagMeasuredQ = 0.5;
constexpr double kLagPeriodS = 0.5;
constexpr double kLagMaxMps = 0.02;

std::vector<rclcpp::Parameter> lag_params(double max_lead_m = kWsMaxLeadM) {
  return with_param(workspace_params(true, kLagMaxMps, kLagPeriodS, {"link0"}, max_lead_m),
                    "estop_reset_cooldown_s", rclcpp::ParameterValue(0.2));
}

// The lag rig with a second arm: link1 on j1, a metre away along y, no hand.
std::vector<rclcpp::Parameter> lag_params_two_arm() {
  auto p = lag_params();
  const auto set = [&](const char* name, const rclcpp::ParameterValue& v) {
    p = with_param(p, name, v);
  };
  set("n_dof", rclcpp::ParameterValue(std::int64_t{2}));
  set("joint_position_min", rclcpp::ParameterValue(std::vector<double>{-3.14, -3.14}));
  set("joint_position_max", rclcpp::ParameterValue(std::vector<double>{3.14, 3.14}));
  set("joint_velocity_max", rclcpp::ParameterValue(std::vector<double>{3.15, 3.15}));
  set("joint_torque_max", rclcpp::ParameterValue(std::vector<double>{5.0, 5.0}));
  set("collision_n_links", rclcpp::ParameterValue(std::int64_t{2}));
  set("collision_parent", rclcpp::ParameterValue(std::vector<std::int64_t>{-1, -1}));
  set("collision_joint_kind", rclcpp::ParameterValue(std::vector<std::int64_t>{1, 1}));
  set("collision_dof_index", rclcpp::ParameterValue(std::vector<std::int64_t>{0, 1}));
  set("collision_origin_xyzrpy",
      rclcpp::ParameterValue(std::vector<double>{0, 0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0}));
  set("collision_axis", rclcpp::ParameterValue(std::vector<double>{0, 0, 1, 0, 0, 1}));
  set("collision_capsule_link", rclcpp::ParameterValue(std::vector<std::int64_t>{0, 1}));
  set("collision_capsule_radius", rclcpp::ParameterValue(std::vector<double>{0.01, 0.01}));
  set("collision_capsule_half_length", rclcpp::ParameterValue(std::vector<double>{0.0, 0.0}));
  set("collision_capsule_origin_xyzrpy",
      rclcpp::ParameterValue(std::vector<double>{0.05, 0, 0, 0, 0, 0, 0.05, 0, 0, 0, 0, 0}));
  set("collision_link_names", rclcpp::ParameterValue(std::vector<std::string>{"link0", "link1"}));
  set("collision_joint_names", rclcpp::ParameterValue(std::vector<std::string>{"j0", "j1"}));
  return p;
}

openral_msgs::msg::ActionChunk two_arm_chunk(double q0, double q1, std::vector<std::string> names,
                                             std::uint32_t tick) {
  openral_msgs::msg::ActionChunk c = grasp_chunk(q0);
  c.n_dof = 2;
  c.flat = {q0, q1};
  c.joint_names = std::move(names);
  c.tick_index = tick;
  c.tick_group_size = 2;
  c.runner_session_id = 0xABCDu;
  return c;
}

// Walk the command 0.5 -> `to` in 0.1 rad rows, the measured state held at
// kLagMeasuredQ. True iff every row passed.
bool walk_in(GraspRig& rig, const GraspBeat& b, double to) {
  for (double q = kLagMeasuredQ; q >= to - 1e-9; q -= 0.1) {
    if (!rig.send_once(&b, kLagMeasuredQ, grasp_chunk(std::max(q, 0.0)))) {
      return false;
    }
  }
  return true;
}

GraspBeat workspace_beat(std::int64_t stamp_ns) {
  GraspBeat b;
  b.declaration_stamp_ns = stamp_ns;
  b.region = false;  // independent of the target region
  b.workspace = true;
  return b;
}

}  // namespace

TEST_F(LifecycleKernelTest, ASlowHandInsideTheConfirmedWorkspaceDoesNotTripAndIsDisclosed) {
  LogCapture logs;
  GraspRig rig("kernel_ws_slow", workspace_params());
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_region_armed target=cell:cube"), 1U) << logs.joined();
  EXPECT_GE(logs.count("safety.workspace_contact link=link0"), 1U) << "never silent";
  EXPECT_EQ(logs.count("safety.workspace_contact enabled"), 1U) << "configure WARNs the rule";
  EXPECT_EQ(logs.count("owner=in_tree rskill="), 1U) << logs.joined();
  // The declaration ends: the exemption with it, and its summary is logged.
  b.active = false;
  rig.warm(&b, kGraspClearQ, 100);
  EXPECT_EQ(logs.count("safety.workspace_region_dropped reason=retracted"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_contact_summary target=cell:cube pairs="), 1U);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "no live declaration: today's stop";
}

// #349 review E: a declaration whose grasp part the kernel refused (here a contact link
// off the allowlist) arms no workspace: its producer is not trusted with either.
TEST_F(LifecycleKernelTest, ARefusedGraspPartArmsNoWorkspace) {
  LogCapture logs;
  GraspRig rig("kernel_ws_grasp_refused", workspace_params());
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  b.region = true;
  b.contact_links = {"not_a_link"};
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "no workspace: today's stop";
  EXPECT_GE(logs.count("safety.grasp_region_rejected reason=link_not_allowed"), 1U);
  EXPECT_EQ(logs.count("safety.workspace_region_rejected reason=grasp_refused"), 1U)
      << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_region_armed"), 0U);
}

// #349 review E: a grasp identity retired because its claim was wrong (the declaring
// gripper attached another object) disarms the workspace it armed, and its heartbeat
// does not re-arm it. A correct handover keeps it (TheWorkspaceOutlivesThe...).
TEST_F(LifecycleKernelTest, AWrongGraspClaimDisarmsItsWorkspace) {
  LogCapture logs;
  GraspRig rig("kernel_ws_wrong_claim", workspace_params());
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.workspace = true;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  ASSERT_EQ(logs.count("safety.workspace_region_armed"), 1U) << logs.joined();
  b.carrying = true;
  b.revision = 1;
  b.object_label = "cell:not_the_cube";
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_object_mismatch"), 1U)
      << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_region_dropped reason=grasp_claim_wrong"), 1U)
      << logs.joined();
  b.carrying = false;
  b.revision = 2;
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "no workspace for the wrong claim's heartbeat";
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.workspace_region_armed"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AFastHandInsideTheWorkspaceStillTrips) {
  LogCapture logs;
  GraspRig rig("kernel_ws_fast", workspace_params());
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.3, 300);
  // Measured at 0.3 rad, commanded to the cell at 0: 0.018 m in one period.
  EXPECT_FALSE(rig.offer_chunk(&b, 0.3, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("workspace_gate_active=1"), 1U) << logs.joined();
  // The stop's evidence says the declaration was live, so a reader can tell "inside a live
  // workspace, too fast" from "no workspace" (with a provider the in-tree flag reads false).
  rig.spin_for(200);
  EXPECT_NE(rig.collision_evidence.find(R"("workspace_declaration_live":true)"), std::string::npos)
      << rig.collision_evidence;
}

TEST_F(LifecycleKernelTest, NoConfirmedWorkspaceOrTheRuleOffMeansTodaysStop) {
  {
    GraspRig rig("kernel_ws_none", workspace_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    b.workspace = false;
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0));
    EXPECT_TRUE(rig.node->fault_latched());
  }
  {
    GraspRig rig("kernel_ws_off", workspace_params(false));
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0)) << "a workspace on the wire exempts nothing while off";
    EXPECT_TRUE(rig.node->fault_latched());
  }
}

TEST_F(LifecycleKernelTest, AStaleOrForeignFrameWorkspaceExemptsNothing) {
  LogCapture logs;
  {
    GraspRig rig("kernel_ws_stale", workspace_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    b.workspace_stamp_ns = rig.now_ns() - std::int64_t{10'000'000'000};  // > 4 s max age
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0));
    EXPECT_TRUE(rig.node->fault_latched());
    EXPECT_EQ(logs.count("safety.workspace_region_rejected reason=region_stale"), 1U)
        << "a standing refusal is announced once";
  }
  {
    GraspRig rig("kernel_ws_frame", workspace_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    b.workspace_frame = "map";
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0));
    EXPECT_EQ(logs.count("safety.workspace_region_rejected reason=frame_mismatch"), 1U);
  }
}

TEST_F(LifecycleKernelTest, AConfirmedWorkspaceAgesOutBetweenMessages) {
  // The producer stops re-confirming: the same box, its stamp frozen, stops
  // exempting once past grasp_region_max_age_s (0.6 s here), without a message —
  // the stream itself stays fresh (2 s deadline), so the age alone ends it.
  GraspRig rig("kernel_ws_age",
               with_param(with_param(workspace_params(), "grasp_region_max_age_s",
                                     rclcpp::ParameterValue(0.6)),
                          "attached_collision_deadline_ms", rclcpp::ParameterValue(2000.0)));
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 100);
  ASSERT_TRUE(rig.offer(&b, 0.0, 400));
  rig.warm(nullptr, 0.0, 700);
  EXPECT_FALSE(rig.offer(nullptr, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, NoMeasuredStateMeansTheHandSpeedIsUnknownAndItTrips) {
  // /joint_states never maps (the rig publishes `j0`): row 0's speed cannot be
  // measured, so the workspace exempts nothing — fail closed.
  auto params = with_param(workspace_params(), "collision_joint_names",
                           rclcpp::ParameterValue(std::vector<std::string>{"not_j0"}));
  GraspRig rig("kernel_ws_no_state", params);
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, TheGraspTargetExemptionIsUnchangedWithTheWorkspaceRuleOn) {
  // ADR-0115 alone (target region, no workspace) still exempts the finger at
  // full speed: the workspace rule adds an exemption, it removes none.
  GraspRig rig("kernel_ws_adr0115", workspace_params());
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.3, 300);
  EXPECT_TRUE(rig.offer_chunk(&b, 0.3, grasp_chunk(0.0)));
}

TEST_F(LifecycleKernelTest, ALaggingHandWalkedSlowlyIntoTheWorkspaceIsExempt) {
  // The Isaac regression: row 0 measured against the lagging state reads the
  // tracking lag as speed (0.024 m/s by the 0.3 row, 0.06 at 0). Against the
  // previously accepted command it reads the commanded 0.012 m/s.
  LogCapture logs;
  GraspRig rig("kernel_ws_lag", lag_params());
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(walk_in(rig, b, 0.0)) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("safety.workspace_contact link=link0"), 1U) << "never silent";
  EXPECT_GE(logs.count("lead_m="), 1U) << "the WARN discloses the lead";
  // Holding the command at the cell keeps passing: speed 0, lead 0.03 <= 0.05.
  EXPECT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  b.active = false;
  rig.warm(&b, kLagMeasuredQ, 100);
  EXPECT_EQ(logs.count("safety.workspace_contact_summary target=cell:cube pairs="), 1U);
  EXPECT_GE(logs.count("max_lead_m=0.03"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ACommandedStepAboveTheSpeedBoundTrips) {
  LogCapture logs;
  GraspRig rig("kernel_ws_cmd_fast", lag_params());
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(kLagMeasuredQ)));
  // From the accepted 0.5 straight to 0: 0.03 m in one period, 0.06 m/s.
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("workspace_gate_active=1 hand_speed_mps=0.06"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("hand_lead_m=0.03"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ALeadAboveTheBoundTripsWithAStationaryCommand) {
  // Lead bound 0.02 m. Walked in to 0.2 (lead 0.018) it passes; then the hand
  // is pushed back to 0.55 while the command stays put (speed 0): the lead
  // grows to 0.35 * 0.06 = 0.021 m and the drives would push harder — stop.
  LogCapture logs;
  GraspRig rig("kernel_ws_lead", lag_params(0.02));
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(walk_in(rig, b, 0.2)) << logs.joined();
  EXPECT_FALSE(rig.send_once(&b, 0.55, grasp_chunk(0.2)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("hand_lead_m=0.021"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AJawJointsStrokeIsNotLead) {
  // The same push as above, but j0 is declared a jaw joint: the lead is taken
  // with it at its measured value, so a jaw still closing on its stroke (the
  // OpenArm grasp squeeze, #349 p_mix02) reads no lead and passes.
  LogCapture logs;
  GraspRig rig("kernel_ws_jaw_lead",
               with_param(lag_params(0.02), "workspace_contact_jaw_joints",
                          rclcpp::ParameterValue(std::vector<std::string>{"j0"})));
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(walk_in(rig, b, 0.2)) << logs.joined();
  EXPECT_TRUE(rig.send_once(&b, 0.55, grasp_chunk(0.2))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, WithoutAPreviousCommandRowZeroFallsBackToTheMeasuredState) {
  // First row after activation: no previous command, the lag reads as speed.
  {
    GraspRig rig("kernel_ws_first", lag_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.25)));
    EXPECT_TRUE(rig.node->fault_latched()) << "0.25 * 0.06 / 0.5 = 0.03 m/s from measured";
  }
  // After an E-stop and its reset: the commands before it are forgotten.
  {
    GraspRig rig("kernel_ws_after_estop", lag_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    ASSERT_TRUE(walk_in(rig, b, 0.3));
    rig.estop();
    ASSERT_TRUE(rig.node->fault_latched());
    std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
    ASSERT_TRUE(rig.reset());
    EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.25)));
    EXPECT_TRUE(rig.node->fault_latched()) << "from 0.3 it would pass; from measured it trips";
  }
  // After a refused chunk (dropped, not latched): forgotten too.
  {
    GraspRig rig("kernel_ws_after_refusal", lag_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    ASSERT_TRUE(walk_in(rig, b, 0.3));
    auto bogus = grasp_chunk(0.3);
    bogus.joint_names = {"no_such_joint"};
    EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, bogus));
    ASSERT_FALSE(rig.node->fault_latched()) << "slot_joints_unmapped drops without a latch";
    EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.25)));
    EXPECT_TRUE(rig.node->fault_latched());
  }
  // Control: the same step straight after the walk passes.
  {
    GraspRig rig("kernel_ws_fresh_control", lag_params());
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    ASSERT_TRUE(walk_in(rig, b, 0.3));
    EXPECT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.25)));
  }
}

TEST_F(LifecycleKernelTest, AStalePreviousCommandFallsBackToTheMeasuredState) {
  // Fresh = accepted within 2 control periods (1 s here). Past that, row 0 is
  // measured against the lagging state again.
  GraspRig rig("kernel_ws_stale_cmd", lag_params());
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(walk_in(rig, b, 0.3));
  rig.warm(&b, kLagMeasuredQ, 1200);
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.25)));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, TheTickPartnerCheckSeedsFromThePreviousCommandToo) {
  // Two arms, slot-dispatched per tick: j1's slot first, then the hand's (j0).
  // The hand's slot is checked twice — j1 measured, and j1 at its tick
  // target — and both must read the hand's speed from its previous command.
  LogCapture logs;
  GraspRig rig("kernel_ws_partner", lag_params_two_arm());
  rig.js_names = {"j0", "j1"};
  rig.js_tail = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  std::uint32_t tick = 1;
  for (double q = kLagMeasuredQ; q >= -1e-9; q -= 0.1, ++tick) {
    ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.0, 0.1, {"j1"}, tick)))
        << "tick " << tick << logs.joined();
    ASSERT_TRUE(
        rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(std::max(q, 0.0), 0.0, {"j0"}, tick)))
        << "tick " << tick << logs.joined();
  }
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("safety.workspace_contact link=link0"), 1U);
  // And a fast commanded step (0 -> 0.4, 0.048 m/s, still in the cell) trips.
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.0, 0.1, {"j1"}, tick)));
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.4, 0.0, {"j0"}, tick)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("hand_speed_mps=0.048"), 1U) << logs.joined();
}

// An UNGROUPED slot row (tick_group_size 1) is also checked as published, zero padding
// included (AnUngroupedSlotRowIsAlsoCheckedAsPublished). That check read the hand's speed and
// lead as unknown, so the workspace rule never applied to it: a slow hand touching inside the
// workspace was refused on every chunk, braked, and latched at the hold cap (openral-pro#109,
// openamrobot_v2 aisle: both robots, the finger on a carton in the tote). The as-published row
// is now measured as the composed one is, from the same previous row, on a copy.
TEST_F(LifecycleKernelTest, AnUngroupedSlotRowAsPublishedKeepsTheHandMeasurement) {
  LogCapture logs;
  GraspRig rig("kernel_ws_ungrouped_slot", lag_params_two_arm());
  rig.js_names = {"j0", "j1"};
  rig.js_tail = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  std::uint32_t tick = 1;
  for (double q = kLagMeasuredQ; q >= -1e-9; q -= 0.1, ++tick) {
    auto c = two_arm_chunk(std::max(q, 0.0), 0.0, {"j0"}, tick);  // j1's padding = its measure
    c.tick_group_size = 1;
    ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, c)) << "tick " << tick << logs.joined();
  }
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("safety.workspace_contact link=link0"), 1U);
  // A fast commanded step (0 -> 0.4, 0.048 m/s, still in the cell) still trips, as published.
  auto fast = two_arm_chunk(0.4, 0.0, {"j0"}, tick);
  fast.tick_group_size = 1;
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, fast));
  EXPECT_TRUE(rig.node->fault_latched());
}

// #349 follow-up (Isaac deploy sim, 4/4 runs): the chunk executor jumps
// 0.5-1 rad at chunk boundaries, so the COMMANDED speed read 0.91-1.10 m/s
// while PhysX measured the hand at <= 0.66 m/s. The speed bound now uses the
// MEASURED hand speed (FK of q_meas + dq_meas * period vs q_meas); the lead
// bound catches a commanded jump into the obstacle; with no fresh measured
// velocity the commanded speed is the fallback (it reads faster).

// #349 review B: within a chunk (rows s >= 1) the larger of the measured and the
// commanded row-to-row speed governs, so a fast command does not read slow; under the
// brake the creep scales that step down to the speed bound and the arm still moves.
TEST_F(LifecycleKernelTest, ACommandedJumpIsReadAtItsCommandedSpeedEvenWithASlowMeasuredHand) {
  // Row 0 holds at 0.5, row 1 jumps to the cell at 0 in one period: commanded 0.06 m/s.
  // Measured at 0.1 rad/s the hand moves 0.1 * 0.06 = 0.006 m/s; the lead, 0.03 m less
  // the free hand's one-period allowance 0.01, is 0.02 <= 0.05.
  openral_msgs::msg::ActionChunk chunk = grasp_chunk(kLagMeasuredQ);
  chunk.horizon = 2;
  chunk.flat = {kLagMeasuredQ, 0.0};
  {
    LogCapture logs;
    GraspRig rig("kernel_ws_meas_slow", lag_params());
    rig.js_velocity = {-0.1};
    rig.start();
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, chunk)) << logs.joined();
    EXPECT_TRUE(rig.node->fault_latched());
    EXPECT_EQ(logs.count("b=voxel_0 step=1"), 1U) << logs.joined();
    EXPECT_EQ(logs.count("hand_speed_mps=0.06 hand_lead_m=0.02 hand_speed_source=commanded"), 1U)
        << logs.joined();
  }
  LogCapture logs;
  GraspRig rig(
      "kernel_ws_meas_slow_brake",
      with_param(lag_params(), "workspace_contact_brake_enabled", rclcpp::ParameterValue(true)));
  rig.js_velocity = {-0.1};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, chunk)) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched()) << "speed only: a creep, no latch";
  EXPECT_GE(logs.count("reason=speed_lead"), 1U) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 2U);
  // The 0.5 rad step scaled to the 0.02 m/s bound: at most 0.5 / 3 of it, and moving.
  EXPECT_LT(rig.last_flat[1], kLagMeasuredQ) << "a creep moves";
  EXPECT_GE(rig.last_flat[1], kLagMeasuredQ - 0.5 / 3.0 - 1e-3) << logs.joined();
}

// #349 r41: row 0's commanded step (from the previously accepted command, or the
// measured state, to the new chunk's first row) is the chunk-boundary jump the arm
// smooths. With a fresh measured velocity it is not read as speed — the lead bounds it
// — so a jump within the lead bound with a slow measured hand goes out whole.
TEST_F(LifecycleKernelTest, ARowZeroBoundaryJumpWithinTheLeadBoundDoesNotBrake) {
  LogCapture logs;
  GraspRig rig("kernel_ws_row0_jump", with_param(lag_params(), "workspace_contact_brake_enabled",
                                                 rclcpp::ParameterValue(true)));
  rig.js_velocity = {-0.1};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(kLagMeasuredQ))) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.0) << "unscaled: no brake";
  EXPECT_EQ(logs.count("safety.workspace_brake"), 0U) << logs.joined();
  EXPECT_GE(logs.count("speed_mps=0.006 speed_source=measured"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AMeasuredHandSpeedAboveTheBoundTrips) {
  // 0.5 rad/s measured: 0.03 m/s > 0.02, whatever the command does (it holds).
  LogCapture logs;
  GraspRig rig("kernel_ws_meas_fast", lag_params());
  rig.js_velocity = {-0.5};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.send_once(&b, 0.0, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("hand_speed_mps=0.03 hand_lead_m=0 hand_speed_source=measured"), 1U)
      << logs.joined();
}

TEST_F(LifecycleKernelTest, AMeasuredVelocityItsPositionsDoNotCorroborateIsNotHandSpeed) {
  // Spark R262: PhysX reported wrist_roll at 10 rad/s while it sat 6 mrad from its command.
  // Stamped, the same 0.5 rad/s with the joint standing still reads 0 m/s; it passes.
  LogCapture logs;
  GraspRig rig("kernel_ws_meas_spike", lag_params());
  rig.js_velocity = {-0.5};
  rig.js_stamped = true;
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  EXPECT_TRUE(rig.send_once(&b, 0.0, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AJawJointsMeasuredVelocityIsNotHandSpeed) {
  // The same 0.5 rad/s, but j0 is a jaw joint: a jaw jittering at its squeeze
  // contact (#349 p4_mix00) is not the hand moving — 0 m/s, it passes.
  LogCapture logs;
  GraspRig rig("kernel_ws_meas_jaw",
               with_param(lag_params(), "workspace_contact_jaw_joints",
                          rclcpp::ParameterValue(std::vector<std::string>{"j0"})));
  rig.js_velocity = {-0.5};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  EXPECT_TRUE(rig.send_once(&b, 0.0, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
}

// #349 workspace brake: the measured hand speed (0.03 m/s) is the ONLY reason to
// stop, so the chunk is held at the measured pose instead — no latch.
// #349 p12_mix04: the grasp region retires on handover_exit, the workspace does
// not — the carry happens in the same declared, confirmed workspace.
TEST_F(LifecycleKernelTest, TheWorkspaceOutlivesTheGraspRegionsHandoverExit) {
  LogCapture logs;
  GraspRig rig("kernel_ws_handover", workspace_params());
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.workspace = true;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 100);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.payload_x = 0.10;  // the payload leaves the region: the region retires
  rig.warm(&b, 0.0, 100);
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "the slow hand in the workspace still may touch\n"
                                  << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.grasp_region_dropped reason=handover_exit"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_region_dropped reason=retired"), 0U);
}

// #349 workspace brake: the measured hand speed (0.03 m/s) is the ONLY reason to
// stop. No latch: the command creeps toward its target at the speed bound — here it
// leads only 0.006 m, under one period at the bound (0.02 x 0.5 = 0.01 m), so it goes
// out whole.
TEST_F(LifecycleKernelTest, AWorkspaceBrakeCreepsWhenSpeedIsTheOnlyReason) {
  LogCapture logs;
  GraspRig rig("kernel_ws_brake", with_param(lag_params(), "workspace_contact_brake_enabled",
                                             rclcpp::ParameterValue(true)));
  rig.js_velocity = {-0.5};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.send_once(&b, 0.0, grasp_chunk(0.1))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.1) << "within one period at the bound: unscaled";
  EXPECT_GE(logs.count("safety.workspace_brake hand_speed_mps=0.030"), 1U) << logs.joined();
  EXPECT_GE(logs.count("creep=1.000"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AWorkspaceBrakeAlsoAnswersAPushOverTheLeadBound) {
  // A still hand, a 0.005 m lead bound, the 0.1 rad command leads 0.006 m: the
  // push is the only reason: the command creeps at half the lead bound.
  LogCapture logs;
  GraspRig rig("kernel_ws_brake_lead",
               with_param(lag_params(0.005), "workspace_contact_brake_enabled",
                          rclcpp::ParameterValue(true)));
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.send_once(&b, 0.0, grasp_chunk(0.1))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  // Scaled so the lead is half the 0.005 m bound: 0.1 x 0.0025 / 0.006.
  EXPECT_NEAR(rig.last_flat[0], 0.1 * 0.0025 / 0.006, 1e-3) << logs.joined();
}

// #349 r31: row s of a chunk runs s periods from now, so over the measured pose a
// FREE hand may lead s periods at the speed bound on top of the lead bound. Lag rig:
// 0.02 m/s x 0.5 s = 0.01 m per row, 0.06 m/rad, bound 0.005 m. Measured at 0.5 rad
// (1.5 mm clear of the cell), rows 0.45/0.4/0.3 rad lead 0.003/0.006/0.012 m against
// 0.005/0.015/0.025: the chunk goes out whole. Row 0 gets no allowance: the same
// 0.1 rad push at row 0 still brakes. Inside the first chunk's first period its row 0
// (0.45 rad) is the hold anchor (#480 review: the row due now); already leading the
// measured hand by 0.003 m, over half the lead bound, no creep from it passes, so the
// brake holds there — never at the 0.4 rad push, never back at the measured pose.
TEST_F(LifecycleKernelTest, ALaterRowMayLeadByItsPeriodsAtTheSpeedBound) {
  LogCapture logs;
  GraspRig rig("kernel_ws_lead_rows",
               with_param(lag_params(0.005), "workspace_contact_brake_enabled",
                          rclcpp::ParameterValue(true)));
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  openral_msgs::msg::ActionChunk chunk = grasp_chunk(0.45);
  chunk.horizon = 3;
  chunk.flat = {0.45, 0.4, 0.3};
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, chunk)) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 3U);
  EXPECT_DOUBLE_EQ(rig.last_flat[2], 0.3) << "unscaled";
  EXPECT_EQ(logs.count("safety.workspace_brake"), 0U) << logs.joined();
  chunk.flat = {0.4, 0.4, 0.3};
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, chunk)) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("reason=speed_lead"), 1U) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 3U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.45) << logs.joined();
  EXPECT_DOUBLE_EQ(rig.last_flat[2], 0.45) << logs.joined();
  EXPECT_GE(logs.count("anchor=command"), 1U) << logs.joined();
}

// #349 review A: a hand already touching is not carried along by its command, so no
// row gets the allowance: one open-loop chunk could otherwise push a blocked hand
// max_lead + s*v*T. Measured in the cell at 0 rad, row 1 at 0.1 rad leads 0.006 m:
// within 0.005 + one period's 0.01 m, over the bare 0.005 m — it now creeps at half
// the lead bound on every row.
TEST_F(LifecycleKernelTest, AHandAlreadyTouchingGetsNoLaterRowAllowance) {
  LogCapture logs;
  GraspRig rig("kernel_ws_lead_touching",
               with_param(lag_params(0.005), "workspace_contact_brake_enabled",
                          rclcpp::ParameterValue(true)));
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  openral_msgs::msg::ActionChunk chunk = grasp_chunk(0.0);
  chunk.horizon = 3;
  chunk.flat = {0.0, 0.1, 0.1};
  ASSERT_TRUE(rig.send_once(&b, 0.0, chunk)) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("reason=speed_lead"), 1U) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 3U);
  EXPECT_NEAR(rig.last_flat[1], 0.1 * 0.0025 / 0.006, 1e-3) << logs.joined();
}

// #349 r20: a command the relaxed check still refuses (here: into a cell outside
// the workspace box) while the measured pose is clear is held — never executed — up
// to `workspace_contact_hold_max_consecutive` chunks in a row; the next one is refused
// without a latch (openral-pro#109: the arm is held and clear, the goal ends, no operator
// reset), and the run of holds starts again.
TEST_F(LifecycleKernelTest, ARefusedCommandWithAClearMeasuredPoseHoldsUpToTheCap) {
  LogCapture logs;
  auto params =
      with_param(lag_params(), "workspace_contact_brake_enabled", rclcpp::ParameterValue(true));
  params = with_param(params, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{2}));
  GraspRig rig("kernel_ws_hold_cap", params);
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;  // the box well away from the cell: no exemption for it
  rig.warm(&b, kLagMeasuredQ, 300);
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << i << logs.joined();
    EXPECT_FALSE(rig.node->fault_latched());
    ASSERT_EQ(rig.last_flat.size(), 1U);
    EXPECT_DOUBLE_EQ(rig.last_flat[0], kLagMeasuredQ) << "held, the command never executed";
  }
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << "past the cap: refused";
  EXPECT_FALSE(rig.node->fault_latched()) << "the held arm is clear: no latch";
  EXPECT_EQ(logs.count("safety.workspace_hold_exhausted"), 1U) << logs.joined();
  EXPECT_GE(logs.count("reason=command_refused"), 1U) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << "a new run of holds";
  EXPECT_DOUBLE_EQ(rig.last_flat[0], kLagMeasuredQ);
}

namespace {

// The hold-cap rig: the cell outside the workspace box, so a command into it is refused
// even relaxed and the brake holds (cap `cap`).
GraspRig* hold_rig(std::unique_ptr<GraspRig>& slot, const char* name, std::int64_t cap = 5) {
  auto params =
      with_param(lag_params(), "workspace_contact_brake_enabled", rclcpp::ParameterValue(true));
  params =
      with_param(params, "workspace_contact_hold_max_consecutive", rclcpp::ParameterValue(cap));
  slot = std::make_unique<GraspRig>(name, params);
  slot->js_velocity = {0.0};
  slot->start();
  return slot.get();
}

}  // namespace

// pro#51: a position-controlled arm under gravity rests (gravity torque / kp) below its
// command, so a hold at the measured pose commands it down by that much, and each next
// hold re-anchors lower: the OpenArm restock twin (real gains, kp 60) lost 0.3 rad on
// joint 4 in 0.4 s, the carton fell 14 cm. The hold keeps the last command the kernel
// itself accepted instead, and keeps it across consecutive holds.
TEST_F(LifecycleKernelTest, AHoldKeepsTheLastAcceptedCommandNotTheSaggedMeasuredPose) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_anchor");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.6))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  ASSERT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "accepted as-is";
  // The arm trails its command (j0 sags toward larger q here, clear of the cell), then
  // the next command is refused.
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "held at the accepted command, not measured";
  // It moves on: the anchor does not follow it.
  ASSERT_TRUE(rig.send_once(&b, 0.54, grasp_chunk(0.0))) << logs.joined();
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "no ratchet";
  EXPECT_GE(logs.count("anchor=command"), 1U) << logs.joined();
}

// The anchor is the accepted command only while it is fresh (kWorkspaceHoldFreshPeriods
// past its last row's due time); after that the hold is the measured pose.
TEST_F(LifecycleKernelTest, AStaleAcceptedCommandIsNoHoldAnchor) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_stale");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.55))) << logs.joined();
  // Past the window, the workspace re-confirmed each second (its measurement age never
  // lapses: a re-armed workspace would forget the anchor for another reason).
  const double wait_s = osk::kWorkspaceHoldFreshPeriods * kLagPeriodS + 0.5;
  for (double t = 0.0; t < wait_s; t += 1.0) {
    b.workspace_stamp_ns = rig.now_ns();
    rig.warm(&b, kLagMeasuredQ, 1000);
  }
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], kLagMeasuredQ) << logs.joined();
  EXPECT_GE(logs.count("anchor=measured"), 1U) << logs.joined();
}

namespace {

// A 3-row chunk for the hold rig: rows due at acceptance + 0/1/2 periods.
openral_msgs::msg::ActionChunk hold_rows_chunk() {
  openral_msgs::msg::ActionChunk chunk = grasp_chunk(0.55);
  chunk.horizon = 3;
  chunk.flat = {0.55, 0.6, 0.65};
  return chunk;
}

}  // namespace

// #480 review: a brake while a multi-row chunk is still playing holds at the row due
// NOW — what the arm is tracking — not the chunk's last row (a future target, i.e. a
// motion command), and not the sagged measured pose (the last-row anchor was "not yet
// due" until the chunk ended, so mid-chunk brakes fell back to measured: 1 of 29 on the
// Spark restock twin).
TEST_F(LifecycleKernelTest, AMidChunkHoldKeepsTheRowDueNow) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_row0");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, hold_rows_chunk())) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 3U);
  ASSERT_DOUBLE_EQ(rig.last_flat[2], 0.65) << "accepted as-is";
  // Well inside the first period: row 0 is due, rows 1 and 2 are not.
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.55) << "held at row 0: " << logs.joined();
  EXPECT_GE(logs.count("anchor=command anchor_why=-"), 1U) << logs.joined();
}

// One and a half periods in: row 1 is due — never row 2, which is still ahead.
TEST_F(LifecycleKernelTest, AMidChunkHoldNeverHoldsAheadOfTheRowDueNow) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_row1");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, hold_rows_chunk())) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 3U);
  rig.warm(&b, 0.52, static_cast<int>(1.5 * kLagPeriodS * 1000.0));
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "held at row 1: " << logs.joined();
  EXPECT_GE(logs.count("anchor=command"), 1U) << logs.joined();
}

// A multi-row chunk past its last row's freshness window is no anchor either.
TEST_F(LifecycleKernelTest, AStaleMultiRowChunkIsNoHoldAnchor) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_rows_stale");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, hold_rows_chunk())) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 3U);
  const double wait_s = (osk::kWorkspaceHoldFreshPeriods + 2.0) * kLagPeriodS + 0.5;
  for (double t = 0.0; t < wait_s; t += 1.0) {
    b.workspace_stamp_ns = rig.now_ns();
    rig.warm(&b, kLagMeasuredQ, 1000);
  }
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], kLagMeasuredQ) << logs.joined();
  EXPECT_GE(logs.count("anchor=measured anchor_why=stale"), 1U) << logs.joined();
}

// An accepted command the measured hand has since fallen (or been pushed) far behind
// is no hold: it would lead past the workspace lead bound. Here 0.85 rad x 0.06 m/rad =
// 0.051 m > 0.05 m: the hold is the measured pose.
TEST_F(LifecycleKernelTest, AnAnchorLeadingPastTheLeadBoundHoldsAtMeasured) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_far");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.55))) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, 1.4, grasp_chunk(0.0))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 1.4) << logs.joined();
  EXPECT_GE(logs.count("anchor=measured anchor_why=lead"), 1U) << logs.joined();
}

// pro#51: with no candidate for a slot tick (one in six on the OpenArm twin) the accepted
// command is two periods old at the next brake — still what the robot tracks, so still
// the anchor (the speed chain's 2-period window refused it, and the hold sagged).
TEST_F(LifecycleKernelTest, AHoldKeepsTheAcceptedCommandAcrossAMissedTick) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_gap");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.6))) << logs.joined();
  rig.warm(&b, 0.52, static_cast<int>(2.0 * kLagPeriodS * 1000.0) + 100);  // > 2 periods
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "held at the accepted command: " << logs.joined();
  EXPECT_GE(logs.count("anchor=command"), 1U) << logs.joined();
}

// pro#51: a refused chunk is never published, so the robot still tracks the last accepted
// command: a refusal ends the speed chain but not the hold anchor.
TEST_F(LifecycleKernelTest, ARefusedChunkKeepsTheHoldAnchor) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_refused");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.6))) << logs.joined();
  // No beat past the 2 s world deadline: the next chunk is dropped fail-closed, unlatched.
  rig.spin_for(2300);
  const std::uint64_t dropped = rig.node->chunks_dropped();
  EXPECT_FALSE(rig.publish_once(grasp_chunk(0.6)));
  ASSERT_GT(rig.node->chunks_dropped(), dropped);
  ASSERT_FALSE(rig.node->fault_latched()) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "held at the accepted command: " << logs.joined();
}

// #480 review: an accepted chunk that records no anchor (here JOINT_VELOCITY) is published,
// so the robot no longer tracks the earlier position command: the next brake must not hold
// (i.e. move the arm back) there. It holds at the measured pose, as before pro#51.
TEST_F(LifecycleKernelTest, AnAcceptedNonPositionChunkForgetsTheHoldAnchor) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_mode_switch");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.6))) << logs.joined();
  openral_msgs::msg::ActionChunk vel = grasp_chunk(0.0);
  vel.control_mode = 1;  // JOINT_VELOCITY, at rest
  ASSERT_TRUE(rig.send_once(&b, 0.52, vel)) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.52) << "held at measured: " << logs.joined();
  EXPECT_GE(logs.count("anchor=measured anchor_why=no_command"), 1U) << logs.joined();
}

// #480 review: a BODY_TWIST chunk moves the base only (it carries no joint_names), so it keeps
// the arm's hold anchor: the next brake still holds at the accepted arm command.
TEST_F(LifecycleKernelTest, ABaseTwistChunkKeepsTheArmHoldAnchor) {
  LogCapture logs;
  std::unique_ptr<GraspRig> slot;
  GraspRig& rig = *hold_rig(slot, "kernel_ws_hold_body_twist");
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.6))) << logs.joined();
  openral_msgs::msg::ActionChunk twist = grasp_chunk(0.0);
  twist.control_mode = 7;  // BODY_TWIST, at rest
  twist.n_dof = 6;
  twist.flat = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  ASSERT_TRUE(rig.send_once(&b, 0.52, twist)) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, 0.52, grasp_chunk(0.0))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.6) << "held at the accepted command: " << logs.joined();
  EXPECT_EQ(logs.count("anchor_why=no_command"), 0U) << logs.joined();
}

// Review of #480: a chunk that records no anchor forgets the anchors of the joints IT commands
// only. Two arms slot-dispatched: j0's position slot records its anchor; j1's velocity slot is
// accepted next; j0's brake still holds at j0's accepted command, not at the measured pose.
TEST_F(LifecycleKernelTest, AnotherSlotsChunkKeepsThisSlotsHoldAnchor) {
  LogCapture logs;
  auto params = with_param(lag_params_two_arm(), "workspace_contact_brake_enabled",
                           rclcpp::ParameterValue(true));
  params = with_param(params, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{5}));
  GraspRig rig("kernel_ws_hold_other_slot", params);
  rig.js_names = {"j0", "j1"};
  rig.js_tail = {0.0};
  rig.js_velocity = {0.0, 0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.6, 0.0, {"j0"}, 1)))
      << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.6, 0.0, {"j1"}, 1)))
      << logs.joined();
  openral_msgs::msg::ActionChunk vel = two_arm_chunk(0.0, 0.0, {"j1"}, 2);
  vel.control_mode = 1;  // JOINT_VELOCITY, at rest
  ASSERT_TRUE(rig.send_once(&b, 0.52, vel)) << logs.joined();
  ASSERT_TRUE(rig.send_once(&b, 0.52, two_arm_chunk(0.0, 0.0, {"j0"}, 2))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("anchor_why=no_command"), 0U) << "j0 kept its anchor: " << logs.joined();
}

// pro#51: with the #349 rule in the exemption provider (the in-tree rule off, the deploy's
// configuration) accepted commands are the anchor too: unrecorded, every brake after free
// motion held at the sagged measured pose.
TEST_F(LifecycleKernelTest, AProviderBrakeHoldsAtTheAcceptedCommand) {
  osk_test::serve_test_providers();
  auto params =
      with_param(lag_params(), "workspace_contact_enabled", rclcpp::ParameterValue(false));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("Braker")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  LogCapture logs;
  GraspRig rig("kernel_provider_brake_anchor", params);
  rig.js_velocity = {0.0};
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.send_once(&b, 0.0, grasp_chunk(0.1))) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  ASSERT_DOUBLE_EQ(rig.last_flat[0], 0.1) << "accepted as-is: " << logs.joined();
  // The hand now moves at 0.03 m/s, past the provider's 0.02 m/s bound, trailing its command.
  rig.js_velocity = {-0.5};
  rig.warm(&b, 0.05, 100);
  ASSERT_TRUE(rig.send_once(&b, 0.05, grasp_chunk(0.2))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("anchor=command"), 1U) << logs.joined();
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_GE(rig.last_flat[0], 0.1) << "never below the accepted command: " << logs.joined();
}

// #349 review F: the brake's dry run records its trips without building strings; a
// stop it does not answer reports the dry run's first trip once, not a re-check.
TEST_F(LifecycleKernelTest, ARefusedBrakeReportsTheDryRunsFirstTripOnce) {
  LogCapture logs;
  GraspRig rig("kernel_ws_brake_replay", with_param(lag_params(), "workspace_contact_brake_enabled",
                                                    rclcpp::ParameterValue(true)));
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;  // the box well away from the cell: the relaxed check refuses too
  rig.warm(&b, kLagMeasuredQ, 300);
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.collision kind=world a=link0 b=voxel_0 step=0"), 1U)
      << logs.joined();
}

// #349 review F: the brake's whole decision on a refused chunk — the relaxed pass, the
// hold check, the creep scan and its scaled-row checks, the jaw hold — allocates
// nothing; the kernel's probe brackets it, before any report, log or publish. Three
// outcomes: a creep (speed only), a held refused command, a refusal past the hold cap.
TEST_F(LifecycleKernelTest, TheWorkspaceBrakeDecisionDoesNotAllocate) {
  LogCapture logs;
  auto params = with_param(lag_params(0.005), "workspace_contact_brake_enabled",
                           rclcpp::ParameterValue(true));
  params = with_param(params, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{1}));
  GraspRig rig("kernel_ws_brake_noalloc", params);
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  g_brake_allocs.store(0);
  g_brake_decisions.store(0);
  osk::SafetyKernelLifecycleNode::workspace_brake_probe.store(&brake_probe);
  openral_msgs::msg::ActionChunk chunk = grasp_chunk(0.4);
  chunk.horizon = 3;
  chunk.flat = {0.4, 0.4, 0.3};  // row 0 leads 0.006 > 0.005: speed/lead only, a creep
  const bool crept = rig.send_once(&b, kLagMeasuredQ, chunk);
  b.workspace_x = 0.5;  // the cell now outside the box: the relaxed check refuses
  const bool held = rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0));
  const std::vector<double> held_flat = rig.last_flat;
  const bool stopped = !rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0));
  osk::SafetyKernelLifecycleNode::workspace_brake_probe.store(nullptr);
  t_count_allocs = false;
  EXPECT_TRUE(crept) << logs.joined();
  EXPECT_TRUE(held) << logs.joined();
  EXPECT_TRUE(stopped) << logs.joined();
  EXPECT_GE(logs.count("reason=speed_lead"), 1U) << logs.joined();
  EXPECT_EQ(held_flat, std::vector<double>{kLagMeasuredQ}) << "held, never executed";
  EXPECT_FALSE(rig.node->fault_latched()) << "past the hold cap: refused, no latch";
  EXPECT_EQ(g_brake_decisions.load(), 3U) << "every refused chunk ran the decision";
  EXPECT_EQ(g_brake_allocs.load(), 0U)
      << "the workspace brake decision allocated; CLAUDE.md §2 forbids this.";
}

TEST_F(LifecycleKernelTest, AHoldCapNeedsTheBrake) {
  GraspRig rig("kernel_ws_hold_nobrake",
               with_param(lag_params(), "workspace_contact_hold_max_consecutive",
                          rclcpp::ParameterValue(std::int64_t{3})));
  EXPECT_FALSE(rig.configure());
}

TEST_F(LifecycleKernelTest, AWorkspaceBrakeNeedsAFreshMeasuredVelocity) {
  // No measured velocity: the speed is the commanded fallback, nothing measured
  // says the arm can be held where it is — the stop latches as before.
  LogCapture logs;
  GraspRig rig("kernel_ws_brake_nov", with_param(lag_params(), "workspace_contact_brake_enabled",
                                                 rclcpp::ParameterValue(true)));
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.workspace_brake"), 0U);
}

TEST_F(LifecycleKernelTest, ACommandedJumpWhoseLeadExceedsTheBoundTripsWithAStillHand) {
  // The jump guard: the hand is still (0 m/s measured), the command jumps 0.5
  // rad into the cell — a 0.03 m lead over a 0.02 bound. Row 0's step is read by the
  // lead, not as speed (#349 r41).
  LogCapture logs;
  GraspRig rig("kernel_ws_meas_lead", lag_params(0.02));
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("hand_speed_mps=0 hand_lead_m=0.03 hand_speed_source=measured"), 1U)
      << logs.joined();
}

TEST_F(LifecycleKernelTest, JointStatesWithoutAVelocityFallBackToTheCommandedSpeed) {
  // Velocities published, then a message without them: the measured velocity
  // is forgotten and the commanded jump (0.06 m/s) trips.
  LogCapture logs;
  GraspRig rig("kernel_ws_meas_none", lag_params());
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(kLagMeasuredQ)));
  rig.js_velocity = {};
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("hand_speed_mps=0.06 hand_lead_m=0.03 hand_speed_source=commanded"), 1U)
      << logs.joined();
}

TEST_F(LifecycleKernelTest, AStaleMeasuredVelocityFallsBackToTheCommandedSpeed) {
  // j0's velocity last landed > collision_state_deadline (300 ms) ago; the
  // stream stays alive on another joint name, so positions read fresh while
  // j0's velocity does not — the commanded jump (0.06 m/s) trips.
  LogCapture logs;
  GraspRig rig("kernel_ws_meas_stale", with_param(lag_params(), "collision_state_deadline_ms",
                                                  rclcpp::ParameterValue(300.0)));
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kLagMeasuredQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(kLagMeasuredQ)));
  rig.js_names = {"j_unrelated"};
  rig.warm(&b, kLagMeasuredQ, 400);
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("hand_speed_source=commanded"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, WorkspaceContactConfigureRefusals) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  GraspRig ok("kernel_ws_cfg_ok", workspace_params());
  EXPECT_TRUE(ok.configure());
  auto no_grasp =
      with_param(workspace_params(), "grasp_allowance_enabled", rclcpp::ParameterValue(false));
  GraspRig a("kernel_ws_cfg_grasp", no_grasp);
  EXPECT_FALSE(a.configure()) << "the workspace rides the grasp declaration";
  for (const double v : {0.0, -0.1, nan, std::numeric_limits<double>::infinity()}) {
    GraspRig speed("kernel_ws_cfg_speed", workspace_params(true, v));
    EXPECT_FALSE(speed.configure()) << "speed " << v;
    GraspRig period("kernel_ws_cfg_period", workspace_params(true, kWsMaxMps, v));
    EXPECT_FALSE(period.configure()) << "period " << v;
  }
  for (const double v : {0.0, -0.01, 0.1001, nan, std::numeric_limits<double>::infinity()}) {
    GraspRig lead("kernel_ws_cfg_lead",
                  workspace_params(true, kWsMaxMps, kWsPeriodS, {"link0"}, v));
    EXPECT_FALSE(lead.configure()) << "lead " << v;
  }
  GraspRig lead_cap("kernel_ws_cfg_lead_cap",
                    workspace_params(true, kWsMaxMps, kWsPeriodS, {"link0"}, 0.10));
  EXPECT_TRUE(lead_cap.configure()) << "0.10 m is the cap, inclusive";
  GraspRig empty("kernel_ws_cfg_empty", workspace_params(true, kWsMaxMps, kWsPeriodS, {}));
  EXPECT_FALSE(empty.configure());
  GraspRig unknown("kernel_ws_cfg_unknown",
                   workspace_params(true, kWsMaxMps, kWsPeriodS, {"link0", "openarm_hand"}));
  EXPECT_FALSE(unknown.configure());
  const auto jaws = [](std::vector<std::string> names) {
    return with_param(workspace_params(), "workspace_contact_jaw_joints",
                      rclcpp::ParameterValue(std::move(names)));
  };
  GraspRig jaw_ok("kernel_ws_cfg_jaw_ok", jaws({"j0"}));
  EXPECT_TRUE(jaw_ok.configure());
  GraspRig jaw_bad("kernel_ws_cfg_jaw_bad", jaws({"left_gripper"}));
  EXPECT_FALSE(jaw_bad.configure()) << "a jaw joint the model does not have";
  GraspRig brake_alone("kernel_ws_cfg_brake",
                       with_param(workspace_params(false, 0.0, 0.0, {}),
                                  "workspace_contact_brake_enabled", rclcpp::ParameterValue(true)));
  EXPECT_FALSE(brake_alone.configure()) << "the brake needs the workspace rule";
  GraspRig off("kernel_ws_cfg_off", workspace_params(false, 0.0, 0.0, {}));
  EXPECT_TRUE(off.configure()) << "off, nothing is read";
  // Sim-only until Safety-WG review, enforced by the kernel itself (#349 review):
  // a real or unknown HAL mode never arms the rule, whatever launched the kernel.
  for (const char* mode : {"real", "", "Sim"}) {
    GraspRig real("kernel_ws_cfg_real", with_param(workspace_params(), "hal_mode",
                                                   rclcpp::ParameterValue(std::string(mode))));
    EXPECT_FALSE(real.configure()) << "hal_mode '" << mode << "'";
  }
  GraspRig real_off("kernel_ws_cfg_real_off",
                    with_param(workspace_params(false, 0.0, 0.0, {}), "hal_mode",
                               rclcpp::ParameterValue(std::string("real"))));
  EXPECT_TRUE(real_off.configure()) << "the rule off: real configures as before";
}

// #773: `collision_carrier_links` names collision links only, and only on a sim deploy;
// empty is master's configure.
TEST_F(LifecycleKernelTest, CollisionCarrierLinksConfigureRefusals) {
  const auto carriers = [](const char* mode, std::vector<std::string> names) {
    return with_param(
        with_param(grasp_params(false), "hal_mode", rclcpp::ParameterValue(std::string(mode))),
        "collision_carrier_links", rclcpp::ParameterValue(std::move(names)));
  };
  GraspRig sim_ok("kernel_carrier_sim", carriers("sim", {"link0"}));
  EXPECT_TRUE(sim_ok.configure());
  GraspRig unknown("kernel_carrier_unknown", carriers("sim", {"tote"}));
  EXPECT_FALSE(unknown.configure()) << "not a collision link";
  for (const char* mode : {"real", "", "Sim"}) {
    GraspRig real("kernel_carrier_real", carriers(mode, {"link0"}));
    EXPECT_FALSE(real.configure()) << "hal_mode '" << mode << "'";
  }
  GraspRig real_empty("kernel_carrier_real_empty", carriers("real", {}));
  EXPECT_TRUE(real_empty.configure()) << "no carrier: real configures as before";
}

// #349 review: a hold publishes the arm at measured but the jaws at their command,
// so a refused command whose jaw motion is itself the collision must stop, not hold.
// Hold-cap rig with j0 as the jaw: the command walks j0 into a cell outside the box.
TEST_F(LifecycleKernelTest, AHoldWhoseJawCommandCollidesStops) {
  LogCapture logs;
  auto params =
      with_param(lag_params(), "workspace_contact_brake_enabled", rclcpp::ParameterValue(true));
  params = with_param(params, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{5}));
  params = with_param(params, "workspace_contact_jaw_joints",
                      rclcpp::ParameterValue(std::vector<std::string>{"j0"}));
  GraspRig rig("kernel_ws_hold_jaw", params);
  rig.js_velocity = {0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;  // the box well away from the cell: no exemption for it
  rig.warm(&b, kLagMeasuredQ, 300);
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))) << logs.joined();
  EXPECT_TRUE(rig.node->fault_latched()) << "the jaw command is the collision: today's stop";
  EXPECT_GE(logs.count("jaw_hold_clear=0"), 1U) << logs.joined();
}

// #349 CodeRabbit: the brake's own row checks (creep, jaw hold) also check this tick's
// other committed targets, as the row check does. Two arms with self-collision, link1
// 0.1 m behind link0; j0 the jaw. j1's slot moves link1 to (-0.05, 0); j0's slot then
// closes link0 onto that spot (3.0 rad) — clear of link1's measured pose, so only the
// partner check refuses it. Held, that jaw command would go out: it must stop.
TEST_F(LifecycleKernelTest, AJawHoldIsCheckedAgainstTheOtherArmsTickTarget) {
  LogCapture logs;
  auto params = with_param(lag_params_two_arm(), "workspace_contact_brake_enabled",
                           rclcpp::ParameterValue(true));
  params = with_param(params, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{5}));
  params = with_param(params, "workspace_contact_jaw_joints",
                      rclcpp::ParameterValue(std::vector<std::string>{"j0"}));
  params = with_param(params, "self_collision_enabled", rclcpp::ParameterValue(true));
  params = with_param(
      params, "collision_origin_xyzrpy",
      rclcpp::ParameterValue(std::vector<double>{0, 0, 0, 0, 0, 0, -0.1, 0, 0, 0, 0, 0}));
  GraspRig rig("kernel_ws_hold_jaw_partner", params);
  rig.js_names = {"j0", "j1"};
  rig.js_tail = {kGraspClearQ};
  rig.js_velocity = {0.0, 0.0};
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, kGraspClearQ, 300);
  ASSERT_TRUE(rig.send_once(&b, kGraspClearQ, two_arm_chunk(0.0, 0.0, {"j1"}, 1))) << logs.joined();
  EXPECT_FALSE(rig.send_once(&b, kGraspClearQ, two_arm_chunk(3.0, 0.0, {"j0"}, 1)))
      << logs.joined();
  EXPECT_TRUE(rig.node->fault_latched()) << "the jaw meets the other arm's target: a stop";
  EXPECT_EQ(logs.count("safety.collision kind=self a=link0 b=link1 step=0"), 1U) << logs.joined();
}

// #349 review: holds are counted per commanded joint. Two arms slot-dispatched per
// tick: j1's slot passes every tick, j0's command is refused every tick (into a cell
// outside the box) — j1 passing must not reset j0's run, so j0 is refused at the cap.
TEST_F(LifecycleKernelTest, TheOtherArmPassingDoesNotResetAHoldRun) {
  LogCapture logs;
  auto params = with_param(lag_params_two_arm(), "workspace_contact_brake_enabled",
                           rclcpp::ParameterValue(true));
  params = with_param(params, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{2}));
  GraspRig rig("kernel_ws_hold_two_arm", params);
  rig.js_names = {"j0", "j1"};
  rig.js_tail = {0.0};
  rig.js_velocity = {0.0, 0.0};
  rig.start();
  StatusSpy spy(rig.helper());
  GraspBeat b = workspace_beat(rig.now_ns());
  b.workspace_x = 0.5;
  rig.warm(&b, kLagMeasuredQ, 300);
  std::uint32_t tick = 1;
  for (; tick <= 2; ++tick) {
    ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.0, 0.0, {"j1"}, tick)))
        << "tick " << tick << logs.joined();
    ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.0, 0.0, {"j0"}, tick)))
        << "held, tick " << tick << logs.joined();
    EXPECT_FALSE(rig.node->fault_latched());
  }
  ASSERT_TRUE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.0, 0.0, {"j1"}, tick)));
  EXPECT_FALSE(rig.send_once(&b, kLagMeasuredQ, two_arm_chunk(0.0, 0.0, {"j0"}, tick)));
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("safety.workspace_hold_exhausted"), 1U)
      << "past j0's cap despite j1 passing every tick" << logs.joined();
  // Review of #792: j1's accepted slots do not publish DROP_NONE over j0's standing hold
  // (the status alternated every tick): one HOLD_WORKSPACE, then the exhausted drop.
  using Status = openral_msgs::msg::SafetyStatus;
  std::vector<std::uint8_t> after_hold;
  for (const auto& m : spy.all()) {
    if (!after_hold.empty() || m.drop_reason == Status::HOLD_WORKSPACE) {
      if (after_hold.empty() || after_hold.back() != m.drop_reason) {  // 1 Hz repeats
        after_hold.push_back(m.drop_reason);
      }
    }
  }
  // (The exhausted drop may not have reached the spy yet: only the absence is asserted.)
  ASSERT_FALSE(after_hold.empty()) << "HOLD_WORKSPACE from half the cap";
  EXPECT_EQ(std::count(after_hold.begin(), after_hold.end(), Status::DROP_NONE), 0);
  EXPECT_EQ(std::count(after_hold.begin(), after_hold.end(), Status::HOLD_WORKSPACE), 1);
}

// ── Issue #418 K1/K3/K6: tracked objects, binding check, (id, epoch) retirement ──
//
// The GraspRig's finger (link0, a 10 mm capsule at x = 0.05 for j0 = 0) is the
// hand. A TRACKED_OBJECT attachment binds only to a live object of the last
// accepted set whose box meets it at the MEASURED configuration; otherwise the
// payload stays a checked payload but can never be a grasp handover.
namespace {

GraspBeat tracked_beat(GraspRig& rig) {
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.object_label = "trk:1";
  b.declared_object = "trk:1";
  b.evidence_kind = "tracked_object";
  b.tracked_set = true;
  return b;
}

// Arm, then attach: true when the attach became the handover.
bool attach_tracked(GraspRig& rig, GraspBeat& b) {
  b.carrying = false;
  rig.warm(&b, 0.0, 200);
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "the declaration did not arm";
  b.carrying = true;
  ++b.revision;
  rig.warm(&b, 0.0, 150);
  return rig.node->fault_latched() == false && rig.offer(&b, 0.0, 600);
}

std::vector<rclcpp::Parameter> tracked_payload_params() {
  auto params = grasp_params();
  for (auto& p : params) {
    if (p.get_name() == "attached_collision_enabled") {
      p = rclcpp::Parameter("attached_collision_enabled", true);
    }
  }
  params.emplace_back("attached_collision_margin_m", 0.03);
  params.emplace_back("attached_contact_tolerance_m", 0.001);
  // Room for a tracked payload's K4 union (a moved pose is unioned, not replaced).
  for (auto& p : params) {
    if (p.get_name() == "attached_max_primitives") {
      p = rclcpp::Parameter("attached_max_primitives", std::int64_t{4});
    }
  }
  return params;
}

}  // namespace

TEST_F(LifecycleKernelTest, ATrackedBindingAtTheHandIsTheHandover) {
  LogCapture logs;
  GraspRig rig("kernel_tracked_on_hand");
  rig.start();
  GraspBeat b = tracked_beat(rig);
  EXPECT_TRUE(attach_tracked(rig, b)) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_handover target=cell:cube object=trk:1"), 1U)
      << logs.joined();
  EXPECT_EQ(logs.count("safety.attachment_binding_off_hand"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ATrackedBindingOffTheHandIsNeverTheHandover) {
  struct Case {
    const char* reason;
    std::function<void(GraspBeat&)> edit;
  };
  const std::vector<Case> cases{
      {"box_off_hand", [](GraspBeat& b) { b.tracked_x = 0.5; }},
      {"no_live_track", [](GraspBeat& b) { b.tracked_id = "trk:2"; }},
      {"no_live_track", [](GraspBeat& b) { b.tracked_epoch = 1; }},
      {"no_live_track", [](GraspBeat& b) { b.tracked_status = "lost"; }},
      {"no_live_track", [](GraspBeat& b) { b.tracked_status = "released"; }},
      {"no_accepted_set", [](GraspBeat& b) { b.tracked_set = false; }},
      // A provisional fit may under-contain the object: never payload geometry.
      {"provisional_track", [](GraspBeat& b) { b.tracked_provisional = true; }},
  };
  int n = 0;
  for (const auto& c : cases) {
    LogCapture logs;
    GraspRig rig("kernel_tracked_off_hand_" + std::to_string(n++));
    rig.start();
    GraspBeat b = tracked_beat(rig);
    c.edit(b);
    EXPECT_FALSE(attach_tracked(rig, b)) << c.reason << ": " << logs.joined();
    EXPECT_GE(logs.count(std::string("safety.attachment_binding_off_hand object=trk:1 epoch=0 "
                                     "reason=") +
                         c.reason),
              1U)
        << logs.joined();
    EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=binding_off_hand"), 1U)
        << c.reason << ": " << logs.joined();
    EXPECT_EQ(logs.count("safety.grasp_region_handover"), 0U) << c.reason << ": " << logs.joined();
  }
  // The control: a LEGACY producer's payload (no evidence kind) is untouched by
  // the tracker's set, even one that puts the object off the hand.
  LogCapture logs;
  GraspRig rig("kernel_tracked_legacy");
  rig.start();
  GraspBeat b = tracked_beat(rig);
  b.evidence_kind.clear();
  b.tracked_x = 0.5;
  EXPECT_TRUE(attach_tracked(rig, b)) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_handover target=cell:cube object=trk:1"), 1U)
      << logs.joined();
  EXPECT_EQ(logs.count("safety.attachment_binding_off_hand"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AnOffHandBindingIsStillCheckedAsAPayload) {
  // Off the hand, the payload is never dropped: moved to 20 mm of the occupied
  // cell (inside the 30 mm attached margin) it stops exactly as a legacy
  // producer's payload does. Trips never decrease.
  for (const char* kind : {"", "tracked_object"}) {
    LogCapture logs;
    GraspRig rig(std::string("kernel_tracked_payload_") + (*kind != 0 ? "tracked" : "legacy"),
                 tracked_payload_params());
    rig.voxels = declared_target_voxels();  // one cell, x in [0.140, 0.165]
    rig.start();
    GraspBeat b = tracked_beat(rig);
    b.evidence_kind = kind;
    b.tracked_x = 0.5;  // the tracker's box is nowhere near the hand
    b.carrying = true;
    b.revision = 1;
    rig.warm(&b, 0.0, 300);
    ASSERT_TRUE(rig.offer(&b, 0.0)) << kind << ": 70 mm clear must pass: " << logs.joined();
    b.payload_x = 0.11;  // box face at 0.120
    rig.warm(&b, 0.0, 100);
    EXPECT_FALSE(rig.offer(&b, 0.0)) << kind << ": " << logs.joined();
    EXPECT_TRUE(rig.node->fault_latched()) << kind;
  }
}

TEST_F(LifecycleKernelTest, ARefusedTrackedSetMakesEveryObjectIneligible) {
  struct Case {
    const char* reason;
    std::function<void(GraspBeat&, std::int64_t)> edit;
  };
  const std::vector<Case> cases{
      {"frame_mismatch", [](GraspBeat& b, std::int64_t) { b.tracked_frame = "odom"; }},
      {"oversize", [](GraspBeat& b, std::int64_t) { b.tracked_half = 0.25; }},
      {"oversize_volume", [](GraspBeat& b, std::int64_t) { b.tracked_half = 0.19; }},
      {"hull_too_many_vertices", [](GraspBeat& b, std::int64_t) { b.tracked_hull_vertices = 65; }},
      {"future_stamp",
       [](GraspBeat& b, std::int64_t now) { b.tracked_stamp_ns = now + 30'000'000'000; }},
  };
  int n = 0;
  for (const auto& c : cases) {
    LogCapture logs;
    GraspRig rig("kernel_tracked_refused_" + std::to_string(n++));
    rig.start();
    GraspBeat b = tracked_beat(rig);
    c.edit(b, rig.now_ns());
    EXPECT_FALSE(attach_tracked(rig, b)) << c.reason << ": " << logs.joined();
    EXPECT_EQ(logs.count(std::string("safety.tracked_objects_rejected reason=") + c.reason), 1U)
        << "announced once, on the change: " << logs.joined();
    EXPECT_GE(logs.count("safety.attachment_binding_off_hand object=trk:1 epoch=0 "
                         "reason=no_accepted_set"),
              1U)
        << c.reason << ": " << logs.joined();
  }
  // A 64-vertex hull is within the cap: the control.
  LogCapture logs;
  GraspRig rig("kernel_tracked_hull_ok");
  rig.start();
  GraspBeat b = tracked_beat(rig);
  b.tracked_hull_vertices = 64;
  EXPECT_TRUE(attach_tracked(rig, b)) << logs.joined();
  EXPECT_EQ(logs.count("safety.tracked_objects_rejected"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ATrackedSetWhoseRevisionGoesBackIsRefused) {
  LogCapture logs;
  GraspRig rig("kernel_tracked_revision");
  rig.start();
  GraspBeat b = tracked_beat(rig);
  b.tracked_revision = 5;
  ASSERT_TRUE(attach_tracked(rig, b)) << logs.joined();
  // The aggregator re-sends the same revision every beat: still accepted.
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.tracked_objects_rejected"), 0U) << logs.joined();
  // Back to 4: the whole set is refused, so the latched handover's binding is
  // no longer verified and the declaration retires.
  b.tracked_revision = 4;
  rig.warm(&b, 0.0, 100);
  EXPECT_EQ(logs.count("safety.tracked_objects_rejected reason=revision_regressed"), 1U)
      << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_rejected reason=binding_off_hand"), 1U)
      << logs.joined();
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "the finger in the target cell is no longer exempt";
}

TEST_F(LifecycleKernelTest, ARetiredTrackedIdentityNeverReArmsButANewEpochDoes) {
  LogCapture logs;
  auto params = grasp_params();
  params.emplace_back("estop_reset_cooldown_s", 0.2);
  GraspRig rig("kernel_tracked_epochs", params);
  rig.start();
  GraspBeat b = tracked_beat(rig);
  // Pick and release trk:1 at epoch 0: the release retires (trk:1, 0).
  pick_and_release(rig, b, "approach:link0:1");
  EXPECT_EQ(logs.count("safety.grasp_region_handover target=approach:link0:1 object=trk:1"), 1U)
      << logs.joined();
  // A fresh declaration, the same (id, epoch) re-attached: never the handover.
  b.target_id = "approach:link0:2";
  EXPECT_FALSE(attach_tracked(rig, b)) << logs.joined();
  EXPECT_EQ(
      logs.count("safety.grasp_region_rejected reason=object_retired target=approach:link0:2"), 1U)
      << logs.joined();
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // past the cooldown
  ASSERT_TRUE(rig.reset());
  // Re-grounded after the release: epoch 1 arms.
  b.target_id = "approach:link0:3";
  b.carrying = false;
  ++b.revision;
  b.epoch = 1;
  b.tracked_epoch = 1;
  EXPECT_TRUE(attach_tracked(rig, b)) << logs.joined();
  EXPECT_EQ(logs.count("safety.grasp_region_handover target=approach:link0:3 object=trk:1"), 1U)
      << logs.joined();
}

// ── Issue #418 K4: the monotone bound geometry ──────────────────────────────
//
// One payload on link0 at x = 0.05; each primitive a 10 mm half box at an
// object-frame offset. The one occupied cell spans x in [0.140, 0.165], so a
// primitive at object x = 0.06 (face at 0.12) is inside the 30 mm attached
// margin and stops, and one at object x = -0.05 is far clear.
namespace {

constexpr double kTripX = 0.06;
constexpr double kClearX = -0.05;

struct BoundBeat {
  std::string kind{"tracked_object"};
  std::uint32_t epoch{0};
  std::uint64_t geometry_revision{0};
  std::vector<std::pair<double, double>> prims;  ///< (x, y) in the object frame
};

openral_msgs::msg::WorldStateStamped bound_state(std::int64_t stream_ns, const BoundBeat& b) {
  openral_msgs::msg::WorldStateStamped msg;
  msg.attachment_stamp_ns = stream_ns;
  msg.attachment_revision = 1;
  openral_msgs::msg::AttachedCollisionObject obj;
  obj.object_id = "trk:1";
  obj.attach_link = "link0";
  obj.pose_in_link.position.x = 0.05;
  obj.pose_in_link.orientation.w = 1.0;
  obj.evidence_kind = b.kind;
  obj.epoch = b.epoch;
  obj.geometry_revision = b.geometry_revision;
  for (const auto& [x, y] : b.prims) {
    openral_msgs::msg::AttachedCollisionPrimitive prim;
    prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX;
    prim.shape_dimensions = {0.01, 0.01, 0.01};
    prim.pose_in_object.position.x = x;
    prim.pose_in_object.position.y = y;
    prim.pose_in_object.orientation.w = 1.0;
    obj.primitives.push_back(prim);
  }
  msg.attached_objects.push_back(obj);
  return msg;
}

std::vector<rclcpp::Parameter> bound_params() {
  auto params = tracked_payload_params();
  for (auto& p : params) {
    if (p.get_name() == "attached_max_primitives") {
      p = rclcpp::Parameter("attached_max_primitives", std::int64_t{32});
    }
  }
  return params;
}

// A rig publishing `b` every beat, its one cell next to the payload's x.
struct BoundRig {
  BoundBeat b;
  GraspRig rig;
  explicit BoundRig(const std::string& name) : rig(name, bound_params()) {
    rig.voxels = declared_target_voxels();
    rig.state_fn = [this](std::int64_t ns) { return bound_state(ns, b); };
    rig.start();
  }
  void publish(std::uint64_t revision, std::vector<std::pair<double, double>> prims) {
    b.geometry_revision = revision;
    b.prims = std::move(prims);
    rig.warm(nullptr, 0.0, 150);
  }
  bool passes() { return rig.offer(nullptr, 0.0, 600); }
};

std::vector<std::pair<double, double>> clear_prims(std::size_t n) {
  std::vector<std::pair<double, double>> out;
  for (std::size_t k = 0; k < n; ++k) {
    out.emplace_back(kClearX, 0.002 * static_cast<double>(k));
  }
  return out;
}

}  // namespace

TEST_F(LifecycleKernelTest, ATrackedBoundGeometryGrowsAndNeverShrinks) {
  for (const char* kind : {"", "tracked_object"}) {
    LogCapture logs;
    BoundRig r(std::string("kernel_bound_grows_") + (*kind != 0 ? "tracked" : "legacy"));
    r.b.kind = kind;
    r.publish(0, {{kTripX, 0.0}});
    r.publish(1, {{kClearX, 0.0}});  // the producer moved its estimate clear
    if (*kind == 0) {
      EXPECT_TRUE(r.passes()) << "legacy: the new record replaces the old: " << logs.joined();
    } else {
      EXPECT_FALSE(r.passes()) << "tracked: revision 0's primitive stays in the union";
      EXPECT_TRUE(r.rig.node->fault_latched());
    }
  }
}

TEST_F(LifecycleKernelTest, ALowerOrEqualGeometryRevisionNeverRemovesGeometry) {
  LogCapture logs;
  BoundRig r("kernel_bound_revision");
  r.publish(1, {{kTripX, 0.0}});
  r.publish(1, {{kTripX, 0.0}});  // the heartbeat re-send: nothing new, nothing said
  EXPECT_EQ(logs.count("safety.tracked_geometry_unrevised"), 0U) << logs.joined();
  // A lower revision moving the estimate clear: unioned (never a replacement)
  // and disclosed, since the producer changed geometry without a new revision.
  r.publish(0, {{kClearX, 0.0}});
  EXPECT_EQ(logs.count("safety.tracked_geometry_unrevised object=trk:1 epoch=0 revision=0 held=1"),
            1U)
      << logs.joined();
  EXPECT_FALSE(r.passes()) << "revision 1's primitive is still held: " << logs.joined();
}

TEST_F(LifecycleKernelTest, AGeometryUpdatePastTheCapIsRefusedAndTheUnionStays) {
  {
    LogCapture logs;
    BoundRig r("kernel_bound_cap_refused");
    r.publish(0, clear_prims(16));
    r.publish(1, {{kTripX, 0.0}});  // the 17th primitive: refused whole
    EXPECT_EQ(logs.count("safety.tracked_geometry_cap object=trk:1 epoch=0 revision=1 cap=16"), 1U)
        << "WARN, rate-limited: " << logs.joined();
    EXPECT_TRUE(r.passes()) << logs.joined();
  }
  {
    LogCapture logs;
    BoundRig r("kernel_bound_cap_keeps");
    auto prims = clear_prims(15);
    prims.emplace_back(kTripX, 0.0);
    r.publish(0, prims);
    r.publish(1, {{kClearX, 0.1}, {kClearX, 0.2}});  // 18: refused, the 16 stay
    EXPECT_GE(logs.count("safety.tracked_geometry_cap"), 1U) << logs.joined();
    EXPECT_FALSE(r.passes()) << logs.joined();
  }
}

TEST_F(LifecycleKernelTest, ANewEpochStartsAFreshBoundGeometry) {
  LogCapture logs;
  BoundRig r("kernel_bound_epoch");
  r.publish(0, {{kTripX, 0.0}});
  r.b.epoch = 1;  // released and re-grounded
  r.publish(0, {{kClearX, 0.0}});
  EXPECT_TRUE(r.passes()) << logs.joined();
}

// ── Issue #418 K5: the kernel's jaw-open release ────────────────────────────
//
// Three links. link0 "hand" (j0 about z): a palm capsule at x = 0.05. link1
// "finger" (the jaw, about x): a capsule ON the x axis at 0.10, so the jaw angle
// moves nothing and is only the measured signal. link2 "other" (j2 along y):
// a capsule at (0.10, -0.05), 35 mm clear of the payload; j2 = 0.03 drives it
// into the payload. The payload is a 10 mm sphere on the hand at x = 0.10,
// touch link "finger", bound to the tracker's box at the same place. The trace
// mirrors t9: hold ~0.3, the jaw opens to 0.988.
namespace {

std::vector<rclcpp::Parameter> release_params() {
  return {
      {"n_dof", std::int64_t{3}},
      {"joint_position_min", std::vector<double>{-3.14, -3.14, -0.5}},
      {"joint_position_max", std::vector<double>{3.14, 3.14, 0.5}},
      {"joint_velocity_max", std::vector<double>{3.15, 3.15, 3.15}},
      {"joint_torque_max", std::vector<double>{5.0, 5.0, 5.0}},
      {"self_collision_enabled", false},
      {"world_voxel_enabled", true},
      {"world_voxel_margin_m", 0.0},
      {"world_voxel_deadline_ms", 2000.0},
      {"world_voxel_max_cells", std::int64_t{64}},
      {"attached_collision_enabled", true},
      {"attached_collision_deadline_ms", 200.0},
      {"attached_collision_margin_m", 0.02},
      {"attached_max_objects", std::int64_t{1}},
      {"attached_max_primitives", std::int64_t{16}},
      {"attached_max_touch_links", std::int64_t{4}},
      {"collision_n_links", std::int64_t{3}},
      {"collision_parent", std::vector<std::int64_t>{-1, 0, -1}},
      {"collision_joint_kind", std::vector<std::int64_t>{1, 1, 2}},
      {"collision_dof_index", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_origin_xyzrpy", std::vector<double>(18, 0.0)},
      {"collision_axis", std::vector<double>{0, 0, 1, 1, 0, 0, 0, 1, 0}},
      {"collision_capsule_link", std::vector<std::int64_t>{0, 1, 2}},
      {"collision_capsule_radius", std::vector<double>{0.01, 0.005, 0.005}},
      {"collision_capsule_half_length", std::vector<double>{0.0, 0.0, 0.0}},
      {"collision_capsule_origin_xyzrpy",
       std::vector<double>{0.05, 0, 0, 0, 0, 0, 0.10, 0, 0, 0, 0, 0, 0.10, -0.05, 0, 0, 0, 0}},
      {"collision_allowed_pairs", std::vector<std::int64_t>{}},
      {"collision_link_names", std::vector<std::string>{"hand", "finger", "other"}},
      {"collision_joint_names", std::vector<std::string>{"j0", "jaw", "j2"}},
      {"collision_state_deadline_ms", 5000.0},
      {"tracked_release_clear_m", 0.02},
      {"tracked_release_timeout_s", 0.4},
      {"hal_mode", std::string("sim")},  // an exemption provider is sim-only
      // ADR-0121: the release DECISION is a provider's (OpenRAL Pro's K5); the test Releaser
      // releases on the tracker's let-go, and the freeze and window below are the kernel's.
      {"exemption_provider", osk_test::test_provider("Releaser")},
      {"exemption_provider_links", std::vector<std::string>{"hand", "finger"}},
  };
}

// The same rig with no provider: the open kernel alone.
std::vector<rclcpp::Parameter> release_params_open() {
  auto p = release_params();
  p = with_param(p, "exemption_provider", rclcpp::ParameterValue(std::string{}));
  return with_param(p, "exemption_provider_links",
                    rclcpp::ParameterValue(std::vector<std::string>{}));
}

openral_msgs::msg::WorldStateStamped release_state(std::int64_t stream_ns) {
  openral_msgs::msg::WorldStateStamped msg;
  msg.attachment_stamp_ns = stream_ns;
  msg.attachment_revision = 1;
  openral_msgs::msg::AttachedCollisionObject obj;
  obj.object_id = "trk:1";
  obj.attach_link = "hand";
  obj.touch_links = {"finger"};
  obj.pose_in_link.position.x = 0.10;
  obj.pose_in_link.orientation.w = 1.0;
  obj.evidence_kind = "tracked_object";
  openral_msgs::msg::AttachedCollisionPrimitive prim;
  prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_SPHERE;
  prim.shape_dimensions = {0.01};
  prim.pose_in_object.orientation.w = 1.0;
  obj.primitives.push_back(prim);
  msg.attached_objects.push_back(obj);
  msg.tracked_objects_valid = true;
  auto& set = msg.tracked_objects;
  set.schema_version = "1";
  set.frame_id = "base_link";
  set.stamp_ns = stream_ns;
  set.revision = 1;
  openral_msgs::msg::TrackedObject o;
  o.object_id = "trk:1";
  o.label = "banana";
  o.role = "target";
  o.status = "bound";
  o.box.frame_id = "base_link";
  o.box.pose.position.x = 0.10;
  o.box.pose.orientation.w = 1.0;
  o.box.half_extents.x = 0.02;
  o.box.half_extents.y = 0.02;
  o.box.half_extents.z = 0.02;
  set.objects.push_back(o);
  return msg;
}

openral_msgs::msg::ActionChunk release_chunk(double j0, double jaw, double j2) {
  openral_msgs::msg::ActionChunk chunk;
  chunk.control_mode = 0;  // JOINT_POSITION
  chunk.horizon = 1;
  chunk.n_dof = 3;
  chunk.flat = {j0, jaw, j2};
  chunk.rskill_id = "pick_cube";
  return chunk;
}

struct ReleaseRig {
  GraspRig rig;
  explicit ReleaseRig(const std::string& name,
                      std::vector<rclcpp::Parameter> params = release_params())
      : rig((osk_test::serve_test_providers(), name), std::move(params)) {
    rig.voxels = grasp_target_voxels();
    rig.voxels.origin.x = 1.0;  // one cell, far from everything
    rig.js_names = {"j0", "jaw", "j2"};
    rig.js_tail = {0.30, 0.0};
    rig.state_fn = release_state;
    rig.start();
  }
  void jaw(double q, int ms, double j0 = 0.0) {
    rig.js_tail = {q, 0.0};
    rig.warm(nullptr, j0, ms);
  }
  // The t9 trace past the hold: opens to 0.988 and stays.
  void open_t9() {
    for (const double q : {0.6, 0.8, 0.988}) {
      jaw(q, 60);
    }
    jaw(0.988, 250);
  }
  // The tracker lets go of trk:1 (the Releaser's trigger), the jaw open.
  void release() {
    rig.state_fn = [](std::int64_t stream_ns) {
      auto msg = release_state(stream_ns);
      msg.tracked_objects.objects[0].status = "released";
      return msg;
    };
    jaw(0.988, 200);
  }
  bool passes(double j0, double j2 = 0.0) {
    return rig.offer_chunk(nullptr, j0, release_chunk(j0, 0.988, j2), 400);
  }
};

}  // namespace

TEST_F(LifecycleKernelTest, WithoutAProviderTheKernelNeverReleasesAPayload) {
  // ADR-0121 step 3: the release decision (the jaw-open and tracker-release rules) lives in
  // OpenRAL Pro's provider. The open kernel alone keeps a bound payload on the hand whatever the
  // jaw or the tracker says, so it rides along and stays checked as a payload.
  LogCapture logs;
  ReleaseRig r("kernel_release_open_alone", release_params_open());
  ASSERT_FALSE(r.rig.node->exemption_provider_loaded());
  r.jaw(0.30, 300);
  r.open_t9();  // the jaw opens past the old in-tree gap for longer than its dwell
  r.release();  // and the tracker lets go
  EXPECT_EQ(logs.count("safety.tracked_release"), 0U) << logs.joined();
  EXPECT_TRUE(r.passes(0.0)) << "the payload still rides the hand: " << logs.joined();
  // The hand retreats; with the payload still on it nothing is left behind to stop on.
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_TRUE(r.passes(kGraspClearQ)) << logs.joined();
  EXPECT_FALSE(r.rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AFrozenReleasedPayloadIsNotCheckedAgainstTheWorld) {
  // 2026-10-22, Spark R168-R176: the banana's frozen box on the bowl it was dropped into
  // latched a world stop ~60 ms after release. Not carried, it cannot be moved into the map.
  LogCapture logs;
  ReleaseRig r("kernel_release_frozen_world");
  r.jaw(0.30, 300);
  r.release();
  ASSERT_EQ(logs.count("safety.tracked_release object=trk:1 epoch=0"), 1U) << logs.joined();
  r.jaw(0.988, 150, kGraspClearQ);  // the hand clears it: a plain obstacle from here
  ASSERT_EQ(logs.count("safety.tracked_release_closed object=trk:1 epoch=0 reason=separation"), 1U)
      << logs.joined();
  r.rig.voxels.origin.x = 0.0875;  // a cell right on the frozen payload (base 0.10, 0, 0)
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_TRUE(r.passes(kGraspClearQ)) << "a static box on a static cell: " << logs.joined();
  EXPECT_EQ(logs.count("a=attached:trk:1"), 0U) << logs.joined();
}

// Two 1 cm cells inside the frozen payload's box (sphere r=0.01 at base 0.10, 0, 0).
openral_msgs::msg::OccupancyVoxels cells_on_the_frozen_payload() {
  auto vox = grasp_target_voxels();
  vox.resolution = 0.01;
  vox.size_x = 2;
  vox.origin.x = 0.09;
  vox.origin.y = -0.005;
  vox.origin.z = -0.005;
  vox.occupancy.assign(2, 1);
  return vox;
}

TEST_F(LifecycleKernelTest, AClosedReleaseHandsTheFrozenBoxToTheMapOnceTheMapCarriesIt) {
  // Spark R263, 2026-10-22: the orange's frozen box blocked the regrasp for 16 s.
  LogCapture logs;
  ReleaseRig r("kernel_release_in_map");
  r.jaw(0.30, 300);
  r.release();
  r.jaw(0.988, 150, kGraspClearQ);
  ASSERT_EQ(logs.count("safety.tracked_release_closed object=trk:1 epoch=0 reason=separation"), 1U)
      << logs.joined();
  r.rig.voxels = cells_on_the_frozen_payload();
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_EQ(logs.count("safety.tracked_release_in_map"), 0U)
      << "the tracker still calls it released (the bridge may be clearing it): " << logs.joined();
  r.rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = release_state(stream_ns);
    msg.tracked_objects.objects[0].status = "confirmed";  // re-found by the tracker
    return msg;
  };
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_EQ(logs.count("safety.tracked_release_in_map object=trk:1 epoch=0 cells=2"), 1U)
      << logs.joined();
  r.rig.voxels.origin.x = 1.0;  // the hand occludes it: the drop is latched
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_TRUE(r.passes(0.0)) << "no frozen box around the finger: " << logs.joined();
  EXPECT_EQ(logs.count("a=attached:trk:1"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AClosedReleaseKeepsTheFrozenBoxWhileTheMapIsEmptyThere) {
  LogCapture logs;
  ReleaseRig r("kernel_release_not_in_map");
  r.jaw(0.30, 300);
  r.release();
  r.jaw(0.988, 150, kGraspClearQ);
  r.rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = release_state(stream_ns);
    msg.tracked_objects.objects[0].status = "confirmed";
    return msg;
  };
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_EQ(logs.count("safety.tracked_release_in_map"), 0U) << logs.joined();
  EXPECT_FALSE(r.passes(0.0)) << "nothing measured there: the box stays: " << logs.joined();
  EXPECT_EQ(logs.count("b=finger step="), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ANewBindingNeverInheritsAReleasedOnesSlot) {
  // Spark R285: trk:1 released and retired; trk:2, bound to the same hand next, took its
  // slot with the closed window and frozen box, and the gripper stopped against it.
  LogCapture logs;
  ReleaseRig r("kernel_release_slot_reuse");
  r.jaw(0.30, 300);
  r.release();
  r.jaw(0.988, 150, kGraspClearQ);
  ASSERT_EQ(logs.count("safety.tracked_release_closed object=trk:1 epoch=0 reason=separation"), 1U)
      << logs.joined();
  r.rig.state_fn = [](std::int64_t stream_ns) {  // trk:1 retired; trk:2 bound in its place
    auto msg = release_state(stream_ns);
    msg.attached_objects[0].object_id = "trk:2";
    msg.tracked_objects.objects[0].object_id = "trk:2";
    return msg;
  };
  r.jaw(0.30, 300);  // the new hold
  EXPECT_TRUE(r.passes(0.0)) << "the finger on the payload it carries: " << logs.joined();
  EXPECT_EQ(logs.count("a=attached:trk:2"), 0U) << logs.joined();
  EXPECT_EQ(logs.count("safety.tracked_geometry_unrevised object=trk:2"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AReleaseWindowThatNeverSeparatesClosesOnTimeout) {
  LogCapture logs;
  ReleaseRig r("kernel_release_timeout");
  r.jaw(0.30, 300);
  r.release();
  ASSERT_EQ(logs.count("safety.tracked_release object=trk:1 epoch=0"), 1U) << logs.joined();
  r.jaw(0.988, 500);  // the hand never moves; 0.4 s timeout
  EXPECT_EQ(logs.count("safety.tracked_release_closed object=trk:1 epoch=0 reason=timeout"), 1U)
      << logs.joined();
  EXPECT_FALSE(r.passes(0.0)) << "the touching finger is no longer exempt: " << logs.joined();
  EXPECT_EQ(logs.count("b=finger step="), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, DuringTheReleaseWindowANonTouchLinkStillTripsOnThePayload) {
  LogCapture logs;
  ReleaseRig r("kernel_release_other_link");
  r.jaw(0.30, 300);
  r.release();
  ASSERT_EQ(logs.count("safety.tracked_release object=trk:1 epoch=0"), 1U) << logs.joined();
  ASSERT_TRUE(r.passes(0.0)) << logs.joined();
  EXPECT_FALSE(r.passes(0.0, 0.03)) << "link2 into the frozen payload: " << logs.joined();
  EXPECT_EQ(logs.count("b=other step="), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.tracked_release_closed"), 0U) << "still in the window";
}

// ── A producer-declared release (`released_by_link`) ────────────────────────
//
// The release rig plus a fixed root link "base" (no geometry, origin x = 0.05), the link a
// producer re-attaches a released payload to. 2026-11-02, Spark v_off_dr: the HAL froze the
// released banana on `panda_link0` and the kernel, which read that record as an ordinary
// carried payload, latched a world stop on it 170 ms later. A record that names the link that
// let it go is the same frozen payload as the kernel's own K5 release, with the same window.
namespace {

std::vector<rclcpp::Parameter> declared_release_params() {
  auto p = release_params_open();
  p = with_param(p, "collision_n_links", rclcpp::ParameterValue(std::int64_t{4}));
  p = with_param(p, "collision_parent",
                 rclcpp::ParameterValue(std::vector<std::int64_t>{-1, 0, -1, -1}));
  p = with_param(p, "collision_joint_kind",
                 rclcpp::ParameterValue(std::vector<std::int64_t>{1, 1, 2, 0}));
  p = with_param(p, "collision_dof_index",
                 rclcpp::ParameterValue(std::vector<std::int64_t>{0, 1, 2, -1}));
  std::vector<double> origin(24, 0.0);
  origin[18] = 0.05;  // base: x = 0.05
  p = with_param(p, "collision_origin_xyzrpy", rclcpp::ParameterValue(origin));
  p = with_param(p, "collision_axis",
                 rclcpp::ParameterValue(std::vector<double>{0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1}));
  return with_param(
      p, "collision_link_names",
      rclcpp::ParameterValue(std::vector<std::string>{"hand", "finger", "other", "base"}));
}

// The HAL's vision payload: on the hand while held; let go, the producer re-attaches it to
// `attach_link` at its base-frame pose (base origin 0.05 + 0.05 = the hand's 0.10) and names the
// hand in `released_by_link` ("" = no release declared).
openral_msgs::msg::WorldStateStamped producer_state(bool released, const std::string& attach_link,
                                                    const std::string& released_by,
                                                    std::int64_t stamp_ns = 7) {
  openral_msgs::msg::WorldStateStamped msg;
  msg.attachment_stamp_ns = 1;
  msg.attachment_revision = released ? 2 : 1;
  openral_msgs::msg::AttachedCollisionObject obj;
  obj.object_id = "grasped_payload:hand";
  obj.attach_link = released ? attach_link : "hand";
  obj.touch_links =
      released ? std::vector<std::string>{"hand", "finger"} : std::vector<std::string>{"finger"};
  obj.pose_in_link.position.x = released && attach_link == "base" ? 0.05 : 0.10;
  obj.pose_in_link.orientation.w = 1.0;
  obj.evidence_kind = "vision_segmentation";
  obj.stamp_ns = stamp_ns;
  if (released) {
    obj.released_by_link = released_by;
  }
  openral_msgs::msg::AttachedCollisionPrimitive prim;
  prim.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_SPHERE;
  prim.shape_dimensions = {0.01};
  prim.pose_in_object.orientation.w = 1.0;
  obj.primitives.push_back(prim);
  msg.attached_objects.push_back(obj);
  return msg;
}

struct DeclaredReleaseRig : ReleaseRig {
  explicit DeclaredReleaseRig(const std::string& name,
                              std::vector<rclcpp::Parameter> params = declared_release_params())
      : ReleaseRig(name, std::move(params)) {
    rig.state_fn = [](std::int64_t stream_ns) {
      auto msg = producer_state(false, "", "");
      msg.attachment_stamp_ns = stream_ns;
      return msg;
    };
  }
  // The producer lets go: the record on `attach_link`, released by `released_by`.
  void let_go(const std::string& attach_link = "base", const std::string& released_by = "hand",
              std::int64_t stamp_ns = 7) {
    rig.state_fn = [attach_link, released_by, stamp_ns](std::int64_t stream_ns) {
      auto msg = producer_state(true, attach_link, released_by, stamp_ns);
      msg.attachment_stamp_ns = stream_ns;
      return msg;
    };
    jaw(0.988, 200);
  }
};

}  // namespace

TEST_F(LifecycleKernelTest, AReleasedRecordIsFrozenAndNotCheckedAgainstTheWorld) {
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_world");
  r.jaw(0.30, 300);
  r.let_go();
  ASSERT_EQ(logs.count("safety.released_payload object=grasped_payload:hand by=hand"), 1U)
      << logs.joined();
  r.rig.voxels.origin.x = 0.0875;  // a cell right on the frozen payload (base 0.10, 0, 0)
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_TRUE(r.passes(kGraspClearQ)) << "a static box on a static cell: " << logs.joined();
  EXPECT_EQ(logs.count("a=attached:grasped_payload:hand"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ARootAttachedRecordThatDeclaresNoReleaseIsStillWorldChecked) {
  // The kernel never infers a release from the attach link: without `released_by_link` the
  // record is a payload like any other (v_off_dr's stop, kept for a producer that declares none).
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_none");
  r.jaw(0.30, 300);
  r.let_go("base", "");
  EXPECT_EQ(logs.count("safety.released_payload "), 0U) << logs.joined();
  r.rig.voxels.origin.x = 0.0875;
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_FALSE(r.passes(kGraspClearQ)) << logs.joined();
  EXPECT_GE(logs.count("a=attached:grasped_payload:hand"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AReleasedRecordsWindowClosesOnSeparation) {
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_separation");
  r.jaw(0.30, 300);
  r.let_go();
  r.jaw(0.988, 150, kGraspClearQ);  // the hand clears it (inside the 0.4 s window)
  ASSERT_EQ(logs.count("safety.released_payload_closed object=grasped_payload:hand reason="
                       "separation"),
            1U)
      << logs.joined();
  r.jaw(0.988, 150, 0.0);  // and comes back: a plain obstacle, the producer's touch links too
  EXPECT_FALSE(r.passes(0.0)) << logs.joined();
  EXPECT_EQ(logs.count("b=finger step="), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AReleasedRecordsWindowClosesOnTimeoutAndNoHeartbeatReopensIt) {
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_timeout");
  r.jaw(0.30, 300);
  r.let_go();
  r.jaw(0.988, 500);  // the hand never moves; 0.4 s timeout, the record republished all along
  EXPECT_EQ(logs.count("safety.released_payload_closed object=grasped_payload:hand reason=timeout"),
            1U)
      << logs.joined();
  EXPECT_FALSE(r.passes(0.0)) << "the touching finger is no longer exempt: " << logs.joined();
  EXPECT_EQ(logs.count("b=finger step="), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.released_payload object="), 1U) << "one window: " << logs.joined();
}

TEST_F(LifecycleKernelTest, DuringAReleasedRecordsWindowANonTouchLinkStillTrips) {
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_other_link");
  r.jaw(0.30, 300);
  r.let_go();
  ASSERT_TRUE(r.passes(0.0)) << logs.joined();
  EXPECT_FALSE(r.passes(0.0, 0.03)) << "link2 into the frozen payload: " << logs.joined();
  EXPECT_EQ(logs.count("b=other step="), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AReleaseOnALinkTheRobotMovesIsRefused) {
  // Frozen means FK never moves it: a released record on the hand would ride the hand.
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_moving");
  r.jaw(0.30, 300);
  r.let_go("hand", "hand");
  EXPECT_GE(logs.count("safety.released_payload_rejected object=grasped_payload:hand "
                       "reason=attach_link_moves"),
            1U)
      << logs.joined();
  EXPECT_FALSE(r.passes(0.0)) << "an unaccepted payload model fails closed: " << logs.joined();
}

TEST_F(LifecycleKernelTest, AReleaseByALinkTheModelDoesNotKnowIsRefused) {
  LogCapture logs;
  DeclaredReleaseRig r("kernel_declared_release_unknown");
  r.jaw(0.30, 300);
  r.let_go("base", "no_such_link");
  EXPECT_GE(logs.count("safety.attached_ingest_rejected"), 1U) << logs.joined();
  EXPECT_FALSE(r.passes(0.0)) << logs.joined();
}

// ── ADR-0121 step 3: the tracker-based rules live in OpenRAL Pro's provider ──
//
// K2 (the tracked grasp exemption), K5's release decision, K7 (explained cells), the contact
// hold and OT-10 (a payload's own cells) were ported to OpenRAL Pro's exemption provider
// (openral_pro_safety_exemptions: test_contact_rules / test_lifecycle_rules /
// test_payload_own_cells / test_release_and_brake). The open kernel alone must be at least as
// conservative: every scene those rules exempted stops here, and a stale switch that still asks
// for one refuses configure instead of silently running without it.
//
// The GraspRig's finger (link0, its TCP the capsule origin at x = 0.05 for j0 = 0) is the one
// hand. Two occupied cells, centred at x = 0.025 and 0.05; the finger sits in the second. A
// tracked target's box (centre 0.0375, half 0.03) holds both, so the kernel's own cover check
// passes.
namespace {

openral_msgs::msg::OccupancyVoxels k2_voxels() {
  auto vox = grasp_target_voxels();
  vox.size_x = 2;
  vox.origin.x = 0.0125;
  vox.occupancy.assign(2, 1);
  return vox;
}

// A tracked CONTEXT carton (a neighbour, not the target) whose box holds both cells.
void k7_neighbour(GraspBeat& b) {
  b.tracked_set = true;
  b.tracked_status = "confirmed";
  b.tracked_role = "context";
  b.tracked_key = "deploy@0";
  b.tracked_x = 0.0375;
  b.tracked_half = 0.03;
}

std::vector<rclcpp::Parameter> payload_params(const std::string& hal_mode = "sim") {
  auto params = tracked_payload_params();
  params.emplace_back("hal_mode", hal_mode);
  return params;
}

// Arm and attach at the hand, then carry the payload onto the cell; true when it was accepted.
bool own_payload_passes(const std::string& name, const std::function<void(GraspBeat&)>& edit,
                        std::vector<rclcpp::Parameter> params = payload_params(),
                        bool* latched = nullptr,
                        const std::function<void(openral_msgs::msg::OccupancyVoxels&)>& grid = {}) {
  GraspRig rig(name, std::move(params));
  rig.voxels = declared_target_voxels();  // one cell, x in [0.140, 0.165]
  if (grid) {
    grid(rig.voxels);
  }
  rig.start();
  GraspBeat b = tracked_beat(rig);
  b.carrying = true;
  b.revision = 1;
  edit(b);
  rig.warm(&b, 0.0, 300);
  if (!rig.offer(&b, 0.0)) {
    ADD_FAILURE() << name << ": the 70 mm clear payload must pass";
    return false;
  }
  b.payload_x = 0.1525;  // the payload box is the cell
  b.payload_half = 0.0125;
  if (std::isfinite(b.carry_z)) {
    b.payload_z = b.carry_z;
  }
  // The attachment revision stays: a new revision re-baselines the embedded-residue exemption
  // with the payload already on the cell, which would hide what this test is about.
  rig.warm(&b, 0.0, 100);
  const bool ok = rig.offer(&b, 0.0);
  if (latched != nullptr) {
    *latched = rig.node->fault_latched();
  }
  return ok;
}

void untracked_hold(GraspBeat& b) {
  b.evidence_kind = "pinch_fallback";
  b.payload_evidence_ref = "untracked_grasp";
  b.tracked_status = "confirmed";  // the set holds a track; none explains the hold
  b.payload_source = 0;            // the pinch volume: fallback
}

}  // namespace

TEST_F(LifecycleKernelTest, TheTrackedGraspSceneStopsInOpenWithoutAProvider) {
  // The scene in-tree K2 exempted (the finger in its unique eligible tracked target, no producer
  // region): with the ADR-0115 allowance on and a live declaration, the open kernel has no
  // tracked source, so the finger stops and the stop line names no exemption.
  LogCapture logs;
  auto params = grasp_params(true);
  params.emplace_back("hal_mode", std::string("sim"));
  GraspRig rig("kernel_open_tracked_grasp_stops", params);
  rig.voxels = k2_voxels();
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.region = false;
  b.tracked_set = true;
  b.tracked_status = "confirmed";
  b.tracked_x = 0.0375;
  b.tracked_half = 0.03;
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0, 600)) << logs.joined();
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_EQ(logs.count("grasp_exemption_source=none "), 1U) << logs.joined();
  EXPECT_EQ(logs.count("grasp_exemption_source=tracked"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, APayloadsOwnMeasuredCellStopsItInOpenWithoutAProvider) {
  // The scenes OT-10 exempted (a bound payload's MEASURED / GROWN primitive on its own cell, and
  // an untracked pinch hold's fallback on its own cell) latch in the open kernel.
  for (const std::uint8_t source : {std::uint8_t{1}, std::uint8_t{2}}) {
    bool latched = false;
    EXPECT_FALSE(own_payload_passes(
        "kernel_open_own_" + std::to_string(source),
        [source](GraspBeat& b) { b.payload_source = source; }, payload_params(), &latched))
        << "source " << static_cast<int>(source);
    EXPECT_TRUE(latched);
  }
  bool latched = false;
  EXPECT_FALSE(
      own_payload_passes("kernel_open_pinch_own", untracked_hold, payload_params(), &latched));
  EXPECT_TRUE(latched);
}

// ── Open `tracking` must not let a track widen an allowance ─────────────────
//
// The attach-time embedded-residue exemption is re-snapshotted on an attachment-revision change
// only when the SET of carried objects changed (id, epoch, link) or an exemption provider is
// loaded (ADR-0121 `on`). The object tracker bumps the revision when a carried payload's geometry
// GROWS; in the open kernel that must not exempt the newly overlapped cells.
namespace {

// Two occupied 25 mm cells 50 mm apart (clear of the 30 mm margin): A, x in [0.140, 0.165], and
// B, x in [0.215, 0.240].
void two_cells(openral_msgs::msg::OccupancyVoxels& vox) {
  vox.size_x = 4;
  vox.occupancy = {1, 0, 0, 1};
}

std::vector<rclcpp::Parameter> residue_params(bool provider) {
  auto params = payload_params();
  if (provider) {
    osk_test::serve_test_providers();
    // The Recorder refuses every pair: every verdict stays the open kernel's.
    params = with_param(params, "exemption_provider",
                        rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
    params = with_param(params, "exemption_provider_links",
                        rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  }
  return params;
}

// Attach a payload exactly on cell A (revision 1, snapshot exempts A), then `second` is the beat
// published afterwards. True when the chunk still passes.
bool residue_after(const std::string& name, bool provider,
                   const std::function<void(GraspBeat&)>& second, LogCapture& logs,
                   bool* latched = nullptr) {
  GraspRig rig(name, residue_params(provider));
  rig.voxels = declared_target_voxels();
  two_cells(rig.voxels);
  rig.start();
  EXPECT_EQ(rig.node->exemption_provider_loaded(), provider);
  GraspBeat b = tracked_beat(rig);
  b.carrying = true;
  b.revision = 1;
  b.payload_x = 0.1475;
  b.payload_half = 0.0075;
  rig.warm(&b, 0.0, 300);
  if (!rig.offer(&b, 0.0)) {
    ADD_FAILURE() << name
                  << ": a payload embedded in A at attach is the exempt residue: " << logs.joined();
    return false;
  }
  second(b);
  rig.warm(&b, 0.0, 100);
  const bool ok = rig.offer(&b, 0.0);
  if (latched != nullptr) {
    *latched = rig.node->fault_latched();
  }
  return ok;
}

// The same object grown over B: bumped revision, same id / epoch / link.
void grow_over_b(GraspBeat& b) {
  ++b.revision;
  b.payload_x = 0.18875;
  b.payload_half = 0.04875;  // x in [0.140, 0.2375]: deep in A and in B
}

}  // namespace

TEST_F(LifecycleKernelTest, AGrownPayloadOfTheSameObjectDoesNotWidenTheResidueWithoutAProvider) {
  LogCapture logs;
  bool latched = false;
  // Control: the same revision bump with the payload unmoved stays on A -- A stays exempt.
  EXPECT_TRUE(residue_after(
      "kernel_residue_control", false, [](GraspBeat& b) { ++b.revision; }, logs))
      << logs.joined();
  EXPECT_EQ(logs.count("safety.attached_residue_kept reason=same_objects revision=2"), 1U)
      << logs.joined();
  EXPECT_FALSE(residue_after("kernel_residue_grown", false, grow_over_b, logs, &latched))
      << "B must not be exempt: " << logs.joined();
  EXPECT_TRUE(latched);
}

TEST_F(LifecycleKernelTest, ANewObjectOrEpochStillReSnapshotsTheResidue) {
  LogCapture logs;
  EXPECT_TRUE(residue_after(
      "kernel_residue_new_id", false,
      [](GraspBeat& b) {
        grow_over_b(b);
        b.object_label = "trk:9";
      },
      logs))
      << logs.joined();
  EXPECT_TRUE(residue_after(
      "kernel_residue_new_epoch", false,
      [](GraspBeat& b) {
        grow_over_b(b);
        b.epoch = 1;
      },
      logs))
      << logs.joined();
}

TEST_F(LifecycleKernelTest, ADetachThenReattachReSnapshotsTheResidue) {
  LogCapture logs;
  GraspRig rig("kernel_residue_reattach", residue_params(false));
  rig.voxels = declared_target_voxels();
  two_cells(rig.voxels);
  rig.start();
  GraspBeat b = tracked_beat(rig);
  b.carrying = true;
  b.revision = 1;
  b.payload_x = 0.1475;
  b.payload_half = 0.0075;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.carrying = false;
  ++b.revision;
  rig.warm(&b, 0.0, 100);
  b.carrying = true;
  ++b.revision;
  b.payload_x = 0.18875;
  b.payload_half = 0.04875;  // deep in A and in B
  rig.warm(&b, 0.0, 100);
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "a fresh attach snapshots again: " << logs.joined();
}

TEST_F(LifecycleKernelTest, ASameRevisionReorderKeepsEachResidueWithItsPayload) {
  // Review finding: baselines were carried only on a revision edge. [A, B] at revision 1, then
  // [B, A] under the SAME revision, then [B] at revision 2: B took slot 0, whose baseline was
  // still A's, and inherited A's exempt cell. A set change now carries baselines whether or not
  // the revision moved, so B arrives with its own (empty) residue and stops on A's cell.
  LogCapture logs;
  auto params = with_param(residue_params(false), "attached_max_objects",
                           rclcpp::ParameterValue(std::int64_t{2}));
  params = with_param(params, "attached_max_primitives", rclcpp::ParameterValue(std::int64_t{2}));
  GraspRig rig("kernel_residue_same_revision_reorder", params);
  rig.voxels = declared_target_voxels();
  two_cells(rig.voxels);
  rig.start();
  GraspBeat b = tracked_beat(rig);
  b.carrying = true;
  b.revision = 1;
  b.payload_x = 0.1475;  // A, embedded in cell A at attach: its exempt residue
  b.payload_half = 0.0075;
  b.second_attach_link = "link0";  // B, clear of every cell
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << "A's attach-time residue is exempt: " << logs.joined();
  b.second_first = true;  // [B, A], same revision
  rig.warm(&b, 0.0, 100);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.first_present = false;  // A let go: [B] at revision 2, B now on cell A
  b.second_x = 0.1525;
  ++b.revision;
  rig.warm(&b, 0.0, 100);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "B inherited A's exempt cell: " << logs.joined();
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, ALoadedProviderStillReSnapshotsTheResidueOnGrowth) {
  LogCapture logs;
  EXPECT_TRUE(residue_after("kernel_residue_provider", true, grow_over_b, logs)) << logs.joined();
  EXPECT_EQ(logs.count("safety.attached_residue_kept"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ARemovedRuleSwitchLeftOnRefusesConfigure) {
  // A launch that still turns a moved rule on fails configure: K7 narrowed the #349 workspace,
  // so running on without it would widen what the kernel tolerates, and K2 / K5 / OT-10 would
  // silently not run. Left off (as the provider's parity rigs pass them), they are inert.
  const std::vector<rclcpp::Parameter> on = {
      {"tracked_grasp_exemption_enabled", true},
      {"workspace_explained_cells_enabled", true},
      {"payload_own_cells_enabled", true},
      {"pinch_payload_own_cells_enabled", true},
      {"tracked_release_jaw_joints", std::vector<std::string>{"j0"}},
  };
  for (const auto& p : on) {
    auto params = grasp_params(true);
    params.emplace_back("hal_mode", std::string("sim"));
    params.push_back(p);
    GraspRig rig("kernel_removed_on_" + p.get_name(), params);
    EXPECT_FALSE(rig.configure()) << p.get_name();
  }
  auto params = grasp_params(true);
  params.emplace_back("hal_mode", std::string("sim"));
  for (const char* name : {"tracked_grasp_exemption_enabled", "workspace_explained_cells_enabled",
                           "payload_own_cells_enabled", "pinch_payload_own_cells_enabled"}) {
    params.emplace_back(name, false);
  }
  params.emplace_back("tracked_release_jaw_joints", std::vector<std::string>{});
  params.emplace_back("tracked_release_jaw_open_sign", std::vector<double>{1.0});
  params.emplace_back("tracked_release_gap", 0.2);
  params.emplace_back("tracked_release_dwell_s", 0.1);
  LogCapture logs;
  GraspRig rig("kernel_removed_off", params);
  rig.voxels = k2_voxels();
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.region = false;
  b.tracked_set = true;
  b.tracked_status = "confirmed";
  b.tracked_x = 0.0375;
  b.tracked_half = 0.03;
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer(&b, 0.0, 600)) << "inert values exempt nothing: " << logs.joined();
}

TEST_F(LifecycleKernelTest, TheExtraFixedJawsWithoutAProviderAreRefused) {
  // tracked_grasp_extra_contact_links feeds only a provider's hands; set with no provider it has
  // no reader in the open kernel, so configure refuses it rather than ignore it.
  auto params = grasp_params(true);
  params.emplace_back("hal_mode", std::string("sim"));
  params.emplace_back("tracked_grasp_extra_contact_links", std::vector<std::string>{"link0"});
  GraspRig rig("kernel_extra_jaw_no_provider", params);
  EXPECT_FALSE(rig.configure());
}

// ── Exemption provider on the live check (ADR-0121; Safety-WG pending) ────────
//
// The grasp-target rig with the ADR-0115 allowance OFF: the finger on its cell stops. With the most
// permissive test provider loaded (sim, mask {link0}) the same chunk passes, and the tolerated
// pair is disclosed on the log. Proves the per-candidate wiring, not only the collision function.

TEST_F(LifecycleKernelTest, ALoadedExemptionProviderToleratesAHandCellAndDisclosesIt) {
  osk_test::serve_test_providers();
  {
    GraspRig control("kernel_provider_control", grasp_params(false));
    control.start();
    control.warm(nullptr, 0.0, 300);
    EXPECT_FALSE(control.offer(nullptr, 0.0)) << "no provider: today's stop";
    EXPECT_TRUE(control.node->fault_latched());
  }
  LogCapture logs;
  auto params = with_param(grasp_params(false), "hal_mode", rclcpp::ParameterValue("sim"));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("TolerateEveryPair")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_on", params);
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  rig.warm(nullptr, 0.0, 300);
  EXPECT_TRUE(rig.offer(nullptr, 0.0)) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_GE(logs.count("safety.exemption_provider_contact provider=tolerate-every-pair/1 "
                       "link=link0"),
            1U)
      << "never silent";
}

TEST_F(LifecycleKernelTest, AnExemptionProviderOffSimLeavesTodaysStop) {
  osk_test::serve_test_providers();
  auto params = with_param(grasp_params(false), "exemption_provider",
                           rclcpp::ParameterValue(osk_test::test_provider("TolerateEveryPair")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_real", params);  // hal_mode defaults to real
  rig.start();
  EXPECT_FALSE(rig.node->exemption_provider_loaded());
  rig.warm(nullptr, 0.0, 300);
  EXPECT_FALSE(rig.offer(nullptr, 0.0));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AnExemptionProviderSeesTheValidatedViewAndTheChunkOutcomes) {
  // API v2: per candidate, the kernel's measured FK, its ADR-0115 declaration verdict and region,
  // the hands and the region age bound; on acceptance the chunk's last row; on an external E-stop
  // a reset. The Recorder refuses every pair, so every verdict here is the open kernel's.
  osk_test::serve_test_providers();
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  auto params = with_param(grasp_params(true), "hal_mode", rclcpp::ParameterValue("sim"));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_recorder", params);
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, kGraspClearQ, 300);
  ASSERT_TRUE(rig.offer(&b, kGraspClearQ));
  const auto& log = *osk_test_recorder();
  EXPECT_GE(log.begins, 1);
  EXPECT_TRUE(log.measured) << "the kernel's FK at the fresh measured state";
  EXPECT_TRUE(log.declaration_live) << "the kernel's own ADR-0115 verdict";
  EXPECT_TRUE(log.grasp_region);
  EXPECT_TRUE(log.hands) << "built from grasp_contact_links";
  EXPECT_GT(log.region_max_age_ns, 0);
  EXPECT_GE(log.ends, 1) << "an accepted JOINT_POSITION chunk is reported";
  EXPECT_GT(log.horizon, 0);
  EXPECT_EQ(log.n_dof, 1U);
  EXPECT_NEAR(log.q_last, kGraspClearQ, 1e-9);
  // The finger on its target cell: refused by the Recorder, exempted by the open ADR-0115 region.
  EXPECT_TRUE(rig.offer(&b, 0.0)) << "the open exemption still decides, the provider adds none";
  const int resets_before = log.resets;
  rig.estop();
  EXPECT_GT(log.resets, resets_before);
  EXPECT_EQ(log.last_reset, static_cast<int>(osk::ResetReason::kExternalEstop));
}

TEST_F(LifecycleKernelTest, AProviderGetsTheExtraFixedJaws) {
  // The extra fixed jaws (SO-101's fixed jaw) are hand geometry: with K2 in a provider
  // (ADR-0121) the open kernel resolves tracked_grasp_extra_contact_links only for it, and hands
  // them to the provider in DeclarationView::hands.
  osk_test::serve_test_providers();
  const auto params = [](std::vector<std::string> extra, bool provider) {
    auto p = grasp_params(true);
    p.emplace_back("hal_mode", std::string("sim"));
    p.emplace_back("tracked_grasp_extra_contact_links", extra);
    if (provider) {
      p = with_param(p, "exemption_provider",
                     rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
      p = with_param(p, "exemption_provider_links",
                     rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
    }
    return p;
  };
  GraspRig none("kernel_provider_extra_none", params({"link0"}, false));
  EXPECT_FALSE(none.configure()) << "no provider: a parameter with no reader";
  GraspRig unknown("kernel_provider_extra_unknown", params({"gripper"}, true));
  EXPECT_FALSE(unknown.configure()) << "not a collision link, with a provider too";
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  GraspRig rig("kernel_provider_extra_ok", params({"link0"}, true));
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, kGraspClearQ, 300);
  ASSERT_TRUE(rig.offer(&b, kGraspClearQ));
  EXPECT_TRUE(osk_test_recorder()->hands);
  // One link, a finger: `extra & ~fingers` is empty here. The two-link extra jaw is in
  // test_exemption_provider_kernel.cpp.
  EXPECT_EQ(osk_test_recorder()->hands_extra, 0U);
}

TEST_F(LifecycleKernelTest, AProviderOwnedWorkspaceSummaryNamesTheProvider) {
  // With #349 handed to a provider the in-tree counters are idle; the declaration's summary names
  // the owner and its tolerated pairs instead of an in-tree pairs=0 (pro review, r2 master_dr).
  LogCapture logs;
  osk_test::serve_test_providers();
  auto params = with_param(workspace_params(false), "exemption_provider",
                           rclcpp::ParameterValue(osk_test::test_provider("TolerateEveryPair")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_ws_summary", params);
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  b.active = false;
  rig.warm(&b, kGraspClearQ, 100);
  EXPECT_EQ(logs.count("safety.workspace_contact_summary target=cell:cube "
                       "owner=provider:tolerate-every-pair/1 provider_pairs="),
            1U)
      << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_contact_summary target=cell:cube pairs="), 0U);
  EXPECT_EQ(logs.count("owner=provider:tolerate-every-pair/1 rskill="), 1U)
      << "the armed line names the owner too: " << logs.joined();
}

TEST_F(LifecycleKernelTest, AnExemptionProviderGetsTheKernelsHandMeasurementWithTheRuleOff) {
  // With the in-tree #349 rule OFF and a provider loaded, the kernel still ingests the workspace
  // and measures the hand (the measurement stays open) and quotes it in every pair query. The
  // Recorder refuses, so the finger on the cell stops exactly as with no provider.
  osk_test::serve_test_providers();
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  auto params = with_param(workspace_params(false), "exemption_provider",
                           rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_measure", params);
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "the provider refuses: today's stop";
  const auto& log = *osk_test_recorder();
  EXPECT_TRUE(log.workspace) << "the kernel ingested the workspace for the provider";
  EXPECT_GT(log.grid_seq, 0U);
  EXPECT_DOUBLE_EQ(log.workspace_period_s, kWsPeriodS);
  EXPECT_GE(log.voxel_asked, 1);
  EXPECT_TRUE(std::isfinite(log.hand_speed_mps)) << "the kernel's measured / commanded speed";
  EXPECT_TRUE(std::isfinite(log.hand_lead_m)) << "the kernel's raw lead";
}

TEST_F(LifecycleKernelTest, AProviderThatReplacesTheGraspRegionOnlyNarrowsTheOpenKernel) {
  // ADR-0115 alone exempts the finger on its target cell. A provider that replaces the region as
  // the exemption source and then refuses leaves that cell a stop: the open kernel narrowed.
  osk_test::serve_test_providers();
  {
    GraspRig open_only("kernel_provider_region_open", grasp_params(true));
    open_only.start();
    GraspBeat b;
    b.declaration_stamp_ns = open_only.now_ns();
    open_only.warm(&b, 0.0, 300);
    ASSERT_TRUE(open_only.offer(&b, 0.0)) << "ADR-0115 exempts the target cell";
  }
  auto params = with_param(grasp_params(true), "hal_mode", rclcpp::ParameterValue("sim"));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("RecorderReplacing")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_region_replaced", params);
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0)) << "the region no longer exempts; the provider refused";
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AProviderGraspSourceIsReportedOnlyWhileTheDeclarationLives) {
  // The stop line names the provider as the grasp exemption source only while the declaration
  // passes its backstop: an accepted declaration past its timeout_s reads "none", though the
  // world-state heartbeats carrying it stay fresh (CodeRabbit #432).
  osk_test::serve_test_providers();
  auto params = with_param(grasp_params(true), "hal_mode", rclcpp::ParameterValue("sim"));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("RecorderReplacing")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  for (const bool expired : {false, true}) {
    LogCapture logs;
    GraspRig rig(expired ? "kernel_provider_source_expired" : "kernel_provider_source_live",
                 params);
    rig.start();
    ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
    GraspBeat b;
    b.declaration_stamp_ns = expired ? rig.now_ns() - 120'000'000'000LL : rig.now_ns();
    rig.warm(&b, 0.0, 300);
    EXPECT_FALSE(rig.offer(&b, 0.0));
    EXPECT_EQ(
        logs.count(expired ? "grasp_exemption_source=none " : "grasp_exemption_source=provider"),
        1U)
        << logs.joined();
  }
}

TEST_F(LifecycleKernelTest, AProviderCoverHoldKeepsTheKernelsBoundsAndNeverReStamps) {
  // API v3: the target's kernel cover passes (2 of 2), then the hand hides it (2 of the 3 needed).
  // A provider that holds every cover keeps `cover_ok` inside the kernel's age bound (0.6 s) and
  // loses it past that bound, because the kernel never re-stamps a held pass. A provider that does
  // not hold (the Recorder) loses it at once. In-tree #349 is off.
  osk_test::serve_test_providers();
  const auto run = [&](const char* provider, const std::string& name) {
    *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
    auto params =
        with_param(workspace_params(false), "grasp_region_max_age_s", rclcpp::ParameterValue(0.6));
    params = with_param(params, "exemption_provider",
                        rclcpp::ParameterValue(osk_test::test_provider(provider)));
    params = with_param(params, "exemption_provider_links",
                        rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
    auto rig = std::make_unique<GraspRig>(name, params);
    rig->voxels = k2_voxels();
    rig->start();
    EXPECT_TRUE(rig->node->exemption_provider_loaded()) << rig->node->exemption_provider_status();
    return rig;
  };
  const auto& log = *osk_test_recorder();
  {
    auto rig = run("Holder", "kernel_provider_hold");
    GraspBeat b = workspace_beat(rig->now_ns());
    k7_neighbour(b);
    b.tracked_role = "target";
    b.tracked_visible = 2;
    rig->warm(&b, kGraspClearQ, 300);
    ASSERT_TRUE(rig->offer(&b, kGraspClearQ));
    ASSERT_EQ(log.n_tracked, 1);
    EXPECT_TRUE(log.cover_ok0) << "the kernel's own check passes";
    b.tracked_visible = 5;
    rig->warm(&b, kGraspClearQ, 150);
    ASSERT_TRUE(rig->offer(&b, kGraspClearQ));
    EXPECT_GE(log.hold_asked, 1);
    EXPECT_TRUE(log.cover_ok0) << "held within the age bound";
    rig->warm(&b, kGraspClearQ, 700);
    ASSERT_TRUE(rig->offer(&b, kGraspClearQ));
    EXPECT_FALSE(log.cover_ok0) << "past grasp_region_max_age_s the hold ends, whatever it says";
  }
  {
    auto rig = run("Recorder", "kernel_provider_nohold");
    GraspBeat b = workspace_beat(rig->now_ns());
    k7_neighbour(b);
    b.tracked_role = "target";
    b.tracked_visible = 2;
    rig->warm(&b, kGraspClearQ, 300);
    ASSERT_TRUE(rig->offer(&b, kGraspClearQ));
    EXPECT_TRUE(log.cover_ok0);
    b.tracked_visible = 5;
    rig->warm(&b, kGraspClearQ, 150);
    ASSERT_TRUE(rig->offer(&b, kGraspClearQ));
    EXPECT_FALSE(log.cover_ok0) << "a provider that refuses: no hold";
  }
}

TEST_F(LifecycleKernelTest, AProviderReleaseIsFrozenAndClosedByTheKernelsOwnWindow) {
  // API v3: a provider that releases on the tracker's let-go decides WHEN; the kernel freezes the
  // payload where it is, exempts the touching finger in its window, closes the window on FK
  // separation, and the frozen payload is then a plain obstacle.
  LogCapture logs;
  ReleaseRig r("kernel_provider_release");  // release_params() loads the Releaser
  ASSERT_TRUE(r.rig.node->exemption_provider_loaded()) << r.rig.node->exemption_provider_status();
  r.jaw(0.30, 300);
  r.open_t9();  // the jaw opens: the open kernel has no jaw rule, so nothing releases
  ASSERT_EQ(logs.count("safety.tracked_release object="), 0U) << logs.joined();
  r.rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = release_state(stream_ns);
    msg.tracked_objects.objects[0].status = "released";
    return msg;
  };
  r.jaw(0.988, 200);
  EXPECT_EQ(logs.count("safety.tracked_release object=trk:1 epoch=0 by=provider:releaser/1"), 1U)
      << logs.joined();
  EXPECT_TRUE(r.passes(0.0)) << "the touching finger is exempt in the window: " << logs.joined();
  r.jaw(0.988, 150, kGraspClearQ);
  EXPECT_EQ(logs.count("safety.tracked_release_closed object=trk:1 epoch=0 reason=separation"), 1U)
      << logs.joined();
  EXPECT_FALSE(r.passes(0.0)) << "the frozen payload is a plain obstacle now";
  EXPECT_TRUE(r.rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AProviderBrakeIsTheKernelsBrakeOnTheProvidersBounds) {
  // API v3: the in-tree #349 rule off; a provider with a #349-style rule asks for the brake on its
  // bounds (0.02 m/s, 0.05 m). The lag rig's measured hand moves at 0.03 m/s, so the rows trip;
  // read as still, they pass: the kernel holds / creeps instead of stopping, exactly as the
  // in-tree brake does (AWorkspaceBrakeCreepsWhenSpeedIsTheOnlyReason).
  osk_test::serve_test_providers();
  auto params =
      with_param(lag_params(), "workspace_contact_enabled", rclcpp::ParameterValue(false));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("Braker")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  LogCapture logs;
  GraspRig rig("kernel_provider_brake", params);
  rig.js_velocity = {-0.5};
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.send_once(&b, 0.0, grasp_chunk(0.1))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  ASSERT_EQ(rig.last_flat.size(), 1U);
  EXPECT_DOUBLE_EQ(rig.last_flat[0], 0.1) << "within one period at the bound: unscaled";
  EXPECT_GE(logs.count("safety.workspace_brake hand_speed_mps=0.030"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AProviderBrakeWithoutTheHandMeasurementIsRefused) {
  osk_test::serve_test_providers();
  auto params = with_param(grasp_params(true), "hal_mode", rclcpp::ParameterValue("sim"));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("Braker")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_provider_brake_nomeasure", params);  // no control period: no measurement
  rig.start();
  EXPECT_FALSE(rig.node->exemption_provider_loaded());
  EXPECT_NE(rig.node->exemption_provider_status().find("the brake needs the hand measurement"),
            std::string::npos)
      << rig.node->exemption_provider_status();
}

TEST_F(LifecycleKernelTest, AProviderRuleWithoutTheHandMeasurementIsRefused) {
  // The rule alone (no brake): without the measurement the hand speed stays +inf, so the quoted
  // `workspace_exempt` is false for every pair and the rule could never fire. Refused at load,
  // not loaded "OK" as a dead rule.
  osk_test::serve_test_providers();
  auto params = with_param(grasp_params(true), "hal_mode", rclcpp::ParameterValue("sim"));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("QuotesTheVerdict")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  params = with_param(params, "workspace_contact_max_speed_mps", rclcpp::ParameterValue(0.02));
  params = with_param(params, "workspace_contact_max_lead_m", rclcpp::ParameterValue(0.05));
  GraspRig rig("kernel_provider_rule_nomeasure", params);  // no control period: no measurement
  rig.start();
  EXPECT_FALSE(rig.node->exemption_provider_loaded());
  EXPECT_EQ(rig.node->exemption_provider_status(),
            "refused: workspace_contact_config: the workspace-contact rule needs the hand "
            "measurement (workspace_contact_control_period_s and workspace links)");
}

TEST_F(LifecycleKernelTest, AProviderSeesEachAttachmentsIdentityMatch) {
  // API v4: the kernel's identity match per attachment (index-aligned with the AttachedModel): a
  // tracked_object payload bound to the live trk:1 of the same epoch, on the hand by K3.
  osk_test::serve_test_providers();
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  const auto params = with_param(release_params(), "exemption_provider",
                                 rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
  ReleaseRig r("kernel_provider_attachments", params);
  ASSERT_TRUE(r.rig.node->exemption_provider_loaded()) << r.rig.node->exemption_provider_status();
  r.jaw(0.30, 300);
  ASSERT_TRUE(r.passes(0.0)) << "the hand at its payload, the finger an allowed touch link";
  const auto& log = *osk_test_recorder();
  EXPECT_EQ(log.n_attachments, 1);
  EXPECT_EQ(log.att0_evidence, static_cast<int>(osk::AttachmentView::Evidence::kTracked));
  EXPECT_EQ(log.att0_track_index, 0) << "the live trk:1, epoch 0";
  EXPECT_TRUE(log.att0_on_hand);
  EXPECT_FALSE(log.static_points_declared);
}

TEST_F(LifecycleKernelTest, AProviderSeesAnUntrackedHoldsBindFloor) {
  // API v4: an untracked pinch hold's floor is a measurement the kernel takes at the first ingest
  // that sees the hold, for a loaded provider only; the provider's attachment view carries it,
  // and the AttachedModel.
  osk_test::serve_test_providers();
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  auto params = with_param(payload_params(), "exemption_provider",
                           rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  bool latched = false;
  EXPECT_FALSE(own_payload_passes("kernel_provider_pinch_floor", untracked_hold, params, &latched))
      << "the Recorder refusing: today's stop";
  const auto& log = *osk_test_recorder();
  EXPECT_EQ(log.n_attachments, 1);
  EXPECT_EQ(log.att0_evidence, static_cast<int>(osk::AttachmentView::Evidence::kUntrackedGrasp));
  EXPECT_TRUE(std::isfinite(log.att0_bind_low_z)) << "the bind-time floor";
  EXPECT_TRUE(log.attached_model_set);
}

// ── API v5: the views a provider reads are the kernel's own state ──────────────────────────────

namespace {

// The same rig with #349 handed to the QuotesTheVerdict test provider, as the deploy launch hands
// it to a provider (`_hand_rules_to_provider`): the in-tree switches off, the provider enabling
// the kernel's rule on the same bounds and its brake on the same switch.
std::vector<rclcpp::Parameter> quoted(std::vector<rclcpp::Parameter> p) {
  bool brake = false;
  std::int64_t hold = 0;
  for (const auto& q : p) {
    if (q.get_name() == "workspace_contact_brake_enabled") {
      brake = q.as_bool();
    } else if (q.get_name() == "workspace_contact_hold_max_consecutive") {
      hold = q.as_int();
    }
  }
  p = with_param(p, "workspace_contact_enabled", rclcpp::ParameterValue(false));
  p = with_param(p, "workspace_contact_brake_enabled", rclcpp::ParameterValue(false));
  p = with_param(p, "workspace_contact_hold_max_consecutive",
                 rclcpp::ParameterValue(std::int64_t{0}));
  p = with_param(p, "verdict.brake_enabled", rclcpp::ParameterValue(brake));
  p = with_param(p, "verdict.hold_max_consecutive", rclcpp::ParameterValue(hold));
  p = with_param(p, "exemption_provider",
                 rclcpp::ParameterValue(osk_test::test_provider("QuotesTheVerdict")));
  return with_param(p, "exemption_provider_links",
                    rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
}

// One #349 scenario's observable outcome: every chunk's verdict, the latch and the republished
// chunk (the brake's hold / creep).
struct WsOutcome {
  std::vector<bool> passed;
  bool latched{false};
  std::vector<double> last_flat;
};

using WsScenario = std::function<std::vector<bool>(GraspRig&)>;

WsOutcome run_ws(const std::string& name, const std::vector<rclcpp::Parameter>& params,
                 bool js_still, bool provider, const WsScenario& scenario) {
  osk_test::serve_test_providers();
  GraspRig rig(name, params);
  if (js_still) {
    rig.js_velocity = {0.0};
  }
  rig.start();
  EXPECT_EQ(rig.node->exemption_provider_loaded(), provider)
      << rig.node->exemption_provider_status();
  WsOutcome out;
  out.passed = scenario(rig);
  out.latched = rig.node->fault_latched();
  out.last_flat = rig.last_flat;
  return out;
}

void expect_same_ws(const std::string& name, const std::vector<rclcpp::Parameter>& params,
                    bool js_still, const WsScenario& scenario) {
  const WsOutcome in_tree = run_ws(name + "_in_tree", params, js_still, false, scenario);
  const WsOutcome moved = run_ws(name + "_quoted", quoted(params), js_still, true, scenario);
  EXPECT_EQ(moved.passed, in_tree.passed) << name;
  EXPECT_EQ(moved.latched, in_tree.latched) << name;
  ASSERT_EQ(moved.last_flat.size(), in_tree.last_flat.size()) << name;
  for (std::size_t i = 0; i < moved.last_flat.size(); ++i) {
    EXPECT_NEAR(moved.last_flat[i], in_tree.last_flat[i], 1e-12) << name << " row " << i;
  }
}

}  // namespace

TEST_F(LifecycleKernelTest, TheQuotedWorkspaceVerdictIsTheInTreeRuleThroughTheKernel) {
  // API v5: a provider that tolerates exactly the kernel's quoted #349 verdict reproduces the
  // in-tree rule on the in-tree rule's own scenarios: the speed (measured and commanded), the
  // workspace box, the per-row allowance and its loss while touching, and the brake's hold and
  // creep. Not the lag rig's walk-in (ALaggingHandWalkedSlowlyIntoTheWorkspaceIsExempt): the
  // previously-accepted-command memory row 0 reads its speed from is kept only for the in-tree
  // rule, so with a provider row 0 reads from the measured state, which is stricter (API v4
  // measured the same way; AProviderOwnedRowZeroReadsTheMeasuredState below).
  expect_same_ws("kernel_v5_slow", workspace_params(), false, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, 0.0, 300);
    const bool slow = rig.offer(&b, 0.0);
    EXPECT_TRUE(slow) << "the tolerated case";
    return std::vector<bool>{slow};
  });
  expect_same_ws("kernel_v5_fast", workspace_params(), false, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, 0.3, 300);
    return std::vector<bool>{rig.offer_chunk(&b, 0.3, grasp_chunk(0.0))};
  });
  expect_same_ws("kernel_v5_outside", workspace_params(), false, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    b.workspace_x = 0.5;
    rig.warm(&b, 0.0, 300);
    return std::vector<bool>{rig.offer(&b, 0.0)};
  });
  expect_same_ws("kernel_v5_cmd_fast", lag_params(), false, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    const bool hold = rig.send_once(&b, kLagMeasuredQ, grasp_chunk(kLagMeasuredQ));
    return std::vector<bool>{hold, rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))};
  });
  const auto braked = with_param(lag_params(0.005), "workspace_contact_brake_enabled",
                                 rclcpp::ParameterValue(true));
  expect_same_ws("kernel_v5_rows", braked, true, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    openral_msgs::msg::ActionChunk chunk = grasp_chunk(0.45);
    chunk.horizon = 3;
    chunk.flat = {0.45, 0.4, 0.3};
    const bool first = rig.send_once(&b, kLagMeasuredQ, chunk);
    chunk.flat = {0.4, 0.4, 0.3};
    return std::vector<bool>{first, rig.send_once(&b, kLagMeasuredQ, chunk)};
  });
  expect_same_ws("kernel_v5_touching", braked, true, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, 0.0, 300);
    openral_msgs::msg::ActionChunk chunk = grasp_chunk(0.0);
    chunk.horizon = 3;
    chunk.flat = {0.0, 0.1, 0.1};
    return std::vector<bool>{rig.send_once(&b, 0.0, chunk)};
  });
  auto capped =
      with_param(lag_params(), "workspace_contact_brake_enabled", rclcpp::ParameterValue(true));
  capped = with_param(capped, "workspace_contact_hold_max_consecutive",
                      rclcpp::ParameterValue(std::int64_t{2}));
  expect_same_ws("kernel_v5_hold_cap", capped, true, [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    b.workspace_x = 0.5;
    rig.warm(&b, kLagMeasuredQ, 300);
    std::vector<bool> v;
    for (int i = 0; i < 3; ++i) {
      v.push_back(rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0)));
    }
    return v;
  });
}

TEST_F(LifecycleKernelTest, AProviderStopLineNamesTheProvidersFailingConjunct) {
  // Output only (ADR-0121 API v5): with the rule handed to a provider the in-tree region is
  // empty, so the stop line read `workspace_contact_active=0 ... workspace_denied=0` on every
  // provider stop (AMR aisle 2026-11-16). It reports the provider's gate and the conjunct that
  // failed on it, exactly as the in-tree rule reports its own, and no verdict changes. The stop
  // line's key is `workspace_gate_active=`, so it never reads as the FailureTrigger's
  // in-tree-only `workspace_contact_active` (asserted false below under a provider).
  struct Seen {
    WsOutcome outcome;
    std::string logs;
    std::string evidence;
  };
  const auto run = [](const std::string& name, const std::vector<rclcpp::Parameter>& params,
                      bool js_still, bool provider, const WsScenario& scenario) {
    LogCapture logs;
    osk_test::serve_test_providers();
    GraspRig rig(name, params);
    if (js_still) {
      rig.js_velocity = {0.0};
    }
    rig.start();
    EXPECT_EQ(rig.node->exemption_provider_loaded(), provider)
        << rig.node->exemption_provider_status();
    Seen seen;
    seen.outcome.passed = scenario(rig);
    seen.outcome.latched = rig.node->fault_latched();
    rig.spin_for(200);
    seen.logs = logs.joined();
    seen.evidence = rig.collision_evidence;
    return seen;
  };
  struct Case {
    std::string name;
    std::vector<rclcpp::Parameter> params;
    bool js_still;
    WsScenario scenario;
    int denied;
    const char* reason;
  };
  const std::vector<Case> cases = {
      {"kernel_ws_gate_speed", workspace_params(), false,
       [](GraspRig& rig) {
         GraspBeat b = workspace_beat(rig.now_ns());
         rig.warm(&b, 0.3, 300);
         return std::vector<bool>{rig.offer_chunk(&b, 0.3, grasp_chunk(0.0))};
       },
       2, "hand_speed_over_limit_or_unknown"},
      {"kernel_ws_gate_lead", lag_params(0.005), true,
       [](GraspRig& rig) {
         GraspBeat b = workspace_beat(rig.now_ns());
         rig.warm(&b, kLagMeasuredQ, 300);
         return std::vector<bool>{rig.send_once(&b, kLagMeasuredQ, grasp_chunk(0.0))};
       },
       3, "hand_lead_over_limit_or_unknown"},
      {"kernel_ws_gate_outside", workspace_params(), false,
       [](GraspRig& rig) {
         GraspBeat b = workspace_beat(rig.now_ns());
         b.workspace_x = 0.5;
         rig.warm(&b, 0.0, 300);
         return std::vector<bool>{rig.offer(&b, 0.0)};
       },
       4, "cell_center_outside_workspace"},
  };
  for (const Case& c : cases) {
    const Seen in_tree = run(c.name + "_in_tree", c.params, c.js_still, false, c.scenario);
    const Seen by_provider =
        run(c.name + "_provider", quoted(c.params), c.js_still, true, c.scenario);
    EXPECT_EQ(by_provider.outcome.passed, in_tree.outcome.passed) << c.name << ": same verdict";
    EXPECT_EQ(by_provider.outcome.latched, in_tree.outcome.latched) << c.name;
    ASSERT_TRUE(in_tree.outcome.latched) << c.name << ": a stop\n" << in_tree.logs;
    const std::string denied = "workspace_denied=" + std::to_string(c.denied) + " workspace_gate=";
    for (const auto& [seen, gate] :
         {std::pair{&in_tree, "in_tree"}, std::pair{&by_provider, "provider"}}) {
      EXPECT_EQ(seen->logs.find("workspace_gate_active=0"), std::string::npos)
          << c.name << " " << gate << "\n"
          << seen->logs;
      EXPECT_NE(seen->logs.find("workspace_gate_active=1"), std::string::npos)
          << c.name << " " << gate;
      EXPECT_NE(seen->logs.find(denied + gate), std::string::npos) << c.name << " " << gate << "\n"
                                                                   << seen->logs;
    }
    const std::string reason = std::string(R"("workspace_denial_reason":")") + c.reason + '"';
    EXPECT_NE(by_provider.evidence.find(reason), std::string::npos) << c.name << "\n"
                                                                    << by_provider.evidence;
    // The FailureTrigger's `workspace_contact_active` stays the in-tree rule (schema-documented);
    // `workspace_declaration_live` already names the provider-owned workspace.
    EXPECT_NE(by_provider.evidence.find(R"("workspace_contact_active":false)"), std::string::npos)
        << c.name;
  }
}

TEST_F(LifecycleKernelTest, AProviderThatDidNotEnableTheRuleGetsNoVerdict) {
  // The Recorder keeps the default (rule off): the kernel quotes no #349 verdict, whatever the
  // hand.
  osk_test::serve_test_providers();
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  auto params = with_param(workspace_params(false), "exemption_provider",
                           rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_v5_no_verdict", params);
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_GE(osk_test_recorder()->voxel_asked, 1);
  EXPECT_FALSE(osk_test_recorder()->workspace_exempt);
}

TEST_F(LifecycleKernelTest, ATrackedViewsConfirmedFreshIsTheKernelsOwnAgeVerdict) {
  // API v5: `confirmed_fresh` is `region_measurement_fresh` on the confirmation stamp against
  // grasp_region_max_age_s (0.6 s here): fresh at the stream stamp and 0.3 s old, stale 1 s old
  // and in the future.
  osk_test::serve_test_providers();
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  auto params =
      with_param(workspace_params(false), "grasp_region_max_age_s", rclcpp::ParameterValue(0.6));
  params = with_param(params, "exemption_provider",
                      rclcpp::ParameterValue(osk_test::test_provider("Recorder")));
  params = with_param(params, "exemption_provider_links",
                      rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
  GraspRig rig("kernel_v5_confirmed_fresh", params);
  rig.voxels = k2_voxels();
  rig.start();
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  const auto& log = *osk_test_recorder();
  GraspBeat b = workspace_beat(rig.now_ns());
  k7_neighbour(b);
  const auto seen = [&](std::int64_t confirmed_offset_ns, bool stream_stamp) {
    b.tracked_confirmed_ns = stream_stamp ? 0 : rig.now_ns() + confirmed_offset_ns;
    rig.warm(&b, kGraspClearQ, 150);
    EXPECT_TRUE(rig.offer(&b, kGraspClearQ));
    EXPECT_EQ(log.n_tracked, 1);
    return log.confirmed_fresh0;
  };
  EXPECT_TRUE(seen(0, true)) << "confirmed at the stream stamp";
  EXPECT_TRUE(seen(-300'000'000, false)) << "0.3 s old";
  EXPECT_FALSE(seen(-1'000'000'000, false)) << "1 s old, past the 0.6 s bound";
  EXPECT_FALSE(seen(1'000'000'000, false)) << "in the future";
}

TEST_F(LifecycleKernelTest, AProvidersReleaseMemoryIsTheBindingsOwn) {
  // API v5: the kernel hands each ask the bound payload's own release memory: fresh at the first
  // ask of a binding, the provider's mark at every later one, fresh again for a new epoch.
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  ReleaseRig r("kernel_v5_release_memory",
               with_param(release_params(), "exemption_provider",
                          rclcpp::ParameterValue(osk_test::test_provider("MemoryReleaser"))));
  ASSERT_TRUE(r.rig.node->exemption_provider_loaded()) << r.rig.node->exemption_provider_status();
  r.jaw(0.30, 300);
  const auto& log = *osk_test_recorder();
  ASSERT_GE(log.release_asks, 2);
  EXPECT_EQ(log.release_fresh, 1) << "one binding: fresh once";
  r.rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = release_state(stream_ns);
    msg.attached_objects[0].epoch = 1;
    msg.tracked_objects.objects[0].epoch = 1;
    return msg;
  };
  const int asks = log.release_asks;
  r.jaw(0.30, 300);
  EXPECT_GT(log.release_asks, asks + 1);
  EXPECT_EQ(log.release_fresh, 2) << "a new epoch is a new binding: fresh again";
  EXPECT_EQ(log.release_foreign, 0);
  EXPECT_EQ(log.release_no_memory, 0);
}

TEST_F(LifecycleKernelTest, AProviderOwnedRowZeroReadsTheMeasuredState) {
  // With #349 handed to a provider the kernel keeps no previously-accepted-command memory (it is
  // the in-tree rule's), so row 0's speed is read against the measured state: the lagging hand the
  // in-tree rule tolerates by its command memory is refused. Stricter, never looser; unchanged
  // from API v4, where the provider read the same measurement.
  const WsScenario walk = [](GraspRig& rig) {
    GraspBeat b = workspace_beat(rig.now_ns());
    rig.warm(&b, kLagMeasuredQ, 300);
    return std::vector<bool>{walk_in(rig, b, 0.0)};
  };
  const WsOutcome in_tree = run_ws("kernel_v5_lag_in_tree", lag_params(), false, false, walk);
  const WsOutcome moved = run_ws("kernel_v5_lag_quoted", quoted(lag_params()), false, true, walk);
  EXPECT_EQ(in_tree.passed, std::vector<bool>{true});
  EXPECT_EQ(moved.passed, std::vector<bool>{false});
  EXPECT_TRUE(moved.latched);
}

// Security (real-robot DDS confinement): the kernel's limits are configuration.
// A peer on the ROS graph must not relax them with `ros2 param set` — the values
// were re-read on the next configure, so a refused change has to be refused
// outright, not just ignored until then. Driven through the real lifecycle state
// machine and the real /set_parameters service, as an attacker would reach it.
TEST_F(LifecycleKernelTest, SafetyLimitParametersAreRefusedAfterConfigure) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  overrides.emplace_back("workspace_box_min_xyz", std::vector<double>{-0.5, -0.5, 0.0});
  overrides.emplace_back("workspace_box_max_xyz", std::vector<double>{0.5, 0.5, 0.8});
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_param_guard", opts);
  ASSERT_EQ(node->configure().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(node->activate().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);

  auto helper = std::make_shared<rclcpp::Node>("param_guard_attacker");
  auto client = std::make_shared<rclcpp::AsyncParametersClient>(helper, "kernel_param_guard");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  exec.add_node(helper);
  spin_until(exec, [&] { return client->service_is_ready(); }, std::chrono::milliseconds(5000));
  ASSERT_TRUE(client->service_is_ready());

  const std::vector<rclcpp::Parameter> relaxed{
      rclcpp::Parameter("joint_velocity_max", std::vector<double>{100.0, 100.0, 100.0}),
      rclcpp::Parameter("joint_torque_max", std::vector<double>{1000.0, 1000.0, 1000.0}),
      rclcpp::Parameter("workspace_box_min_xyz", std::vector<double>{-9.0, -9.0, -9.0}),
      rclcpp::Parameter("workspace_box_max_xyz", std::vector<double>{9.0, 9.0, 9.0}),
      rclcpp::Parameter("max_ee_speed_m_s", 50.0),
      rclcpp::Parameter("max_force_n", 1.0e6),
      rclcpp::Parameter("self_collision_margin_m", -1.0),
      rclcpp::Parameter("estop_reset_cooldown_s", 0.0),
  };
  for (const auto& p : relaxed) {
    auto fut = client->set_parameters({p});
    spin_until(
        exec, [&] { return fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
        std::chrono::milliseconds(5000));
    ASSERT_EQ(fut.wait_for(std::chrono::seconds(0)), std::future_status::ready) << p.get_name();
    const auto results = fut.get();
    ASSERT_EQ(results.size(), 1U);
    EXPECT_FALSE(results[0].successful) << p.get_name() << " was relaxable over the graph";
  }
  // The in-process path is refused too (same callback).
  EXPECT_FALSE(node->set_parameter(rclcpp::Parameter("deadman_required", false)).successful);

  EXPECT_EQ(node->get_parameter("joint_velocity_max").as_double_array(),
            (std::vector<double>{3.15, 3.15, 3.15}));
  EXPECT_EQ(node->get_parameter("workspace_box_max_xyz").as_double_array(),
            (std::vector<double>{0.5, 0.5, 0.8}));
  EXPECT_DOUBLE_EQ(node->get_parameter("max_ee_speed_m_s").as_double(), 0.5);

  // cleanup -> set -> configure must not relax them either: cleanup latches.
  ASSERT_EQ(node->deactivate().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(node->cleanup().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
  EXPECT_FALSE(node->set_parameter(relaxed[0]).successful);
  ASSERT_EQ(node->configure().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(node->envelope().joint_velocity_max.size(), 3U);
  for (const double v : node->envelope().joint_velocity_max) {
    EXPECT_LE(v, 3.15) << "the re-configured envelope must keep the loaded limit";
  }
  EXPECT_DOUBLE_EQ(node->envelope().max_ee_speed_m_s, 0.5);
  exec.remove_node(helper);
  exec.remove_node(node->get_node_base_interface());
  node->shutdown();
}

// A configure that FAILS leaves the node UNCONFIGURED without on_cleanup; the guard
// must not reopen for the retry (a peer relaxing a limit between attempts).
TEST_F(LifecycleKernelTest, AFailedConfigureStillLocksTheParameters) {
  rclcpp::NodeOptions opts;
  auto overrides = minimal_envelope_params();
  for (auto& p : overrides) {
    if (p.get_name() == "n_dof") {
      p = rclcpp::Parameter("n_dof", std::int64_t{0});  // fails on_configure
    }
  }
  opts.parameter_overrides(overrides);
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>("kernel_param_guard_fail", opts);
  ASSERT_EQ(node->configure().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
  EXPECT_FALSE(
      node->set_parameter(rclcpp::Parameter("joint_velocity_max", std::vector<double>{100.0}))
          .successful);
  EXPECT_FALSE(node->set_parameter(rclcpp::Parameter("n_dof", std::int64_t{3})).successful);
  node->shutdown();
}

// ── Gripper calibration curve, end to end (JointSpec.urdf_curve, issue #533) ──
//
// The mimic gripper rig with a FALLING curve on both jaws: a commanded 0.0 is the
// URDF finger at 0.03 (open), 0.03 is 0.0 (closed) — the Robotiq's sense, where the
// fraction and its URDF finger_joint run opposite ways. The EE is the hand (link 0):
// the Jacobian cannot predict through a curved link.

namespace {

std::vector<rclcpp::Parameter> curved_kernel_params() {
  auto params = mimic_kernel_params(kBothJaws);
  for (auto& p : params) {
    if (p.get_name() == "collision_ee_link_index") {
      p = rclcpp::Parameter("collision_ee_link_index", std::int64_t{0});
    }
  }
  params.insert(params.end(),
                {
                    {"collision_curve_point_first", std::vector<std::int64_t>{-1, 0, 0}},
                    {"collision_curve_point_count", std::vector<std::int64_t>{0, 2, 2}},
                    {"collision_curve_points", std::vector<double>{0.0, 0.03, 0.03, 0.0}},
                });
  return params;
}

}  // namespace

TEST_F(LifecycleKernelTest, ACurvedGripperIsCheckedAtItsUrdfValue) {
  {
    GraspRig rig("kernel_curve_open", curved_kernel_params());
    rig.voxels = mimic_cell(0.0);  // between the jaws
    rig.start();
    EXPECT_TRUE(rig.offer(nullptr, 0.0)) << "command 0.0 is the URDF finger at 0.03: open";
    EXPECT_FALSE(rig.node->fault_latched());
  }
  {
    GraspRig rig("kernel_curve_closed", curved_kernel_params());
    rig.voxels = mimic_cell(0.0);
    rig.start();
    EXPECT_FALSE(rig.offer(nullptr, 0.03)) << "command 0.03 is the URDF finger at 0.0: closed";
    EXPECT_TRUE(rig.node->fault_latched());
  }
}

TEST_F(LifecycleKernelTest, MisShapedOrUnsoundCurveParamsFailConfigure) {
  const auto configure = [](const std::string& name, std::vector<rclcpp::Parameter> params) {
    rclcpp::NodeOptions opts;
    opts.parameter_overrides(std::move(params));
    auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(name, opts);
    rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED, "uc");
    const auto result = node->on_configure(unconf);
    if (result == osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS) {
      // Drain what configure started (tracing) before the node is destroyed.
      rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
      node->on_cleanup(inactive);
    }
    return result;
  };
  const auto with = [](const char* key, rclcpp::Parameter value) {
    auto params = curved_kernel_params();
    for (auto& p : params) {
      if (p.get_name() == key) {
        p = std::move(value);
      }
    }
    return params;
  };
  using CR = osk::SafetyKernelLifecycleNode::CallbackReturn;
  EXPECT_EQ(configure("kernel_curve_ok", curved_kernel_params()), CR::SUCCESS);
  EXPECT_EQ(
      configure("kernel_curve_short", with("collision_curve_point_first",
                                           rclcpp::Parameter("collision_curve_point_first",
                                                             std::vector<std::int64_t>{-1, 0}))),
      CR::FAILURE)
      << "curve arrays must be per link";
  EXPECT_EQ(configure("kernel_curve_one_point",
                      with("collision_curve_point_count",
                           rclcpp::Parameter("collision_curve_point_count",
                                             std::vector<std::int64_t>{0, 1, 1}))),
            CR::FAILURE)
      << "a curve needs two points";
  EXPECT_EQ(configure("kernel_curve_past_end",
                      with("collision_curve_point_count",
                           rclcpp::Parameter("collision_curve_point_count",
                                             std::vector<std::int64_t>{0, 3, 2}))),
            CR::FAILURE)
      << "a curve's points must lie inside collision_curve_points";
  EXPECT_EQ(configure("kernel_curve_not_increasing",
                      with("collision_curve_points",
                           rclcpp::Parameter("collision_curve_points",
                                             std::vector<double>{0.03, 0.03, 0.0, 0.0}))),
            CR::FAILURE)
      << "values must strictly increase";
  EXPECT_EQ(configure("kernel_curve_flat",
                      with("collision_curve_points",
                           rclcpp::Parameter("collision_curve_points",
                                             std::vector<double>{0.0, 0.03, 0.03, 0.03}))),
            CR::FAILURE)
      << "urdf values must be strictly monotonic";
  EXPECT_EQ(configure("kernel_curve_nan",
                      with("collision_curve_points",
                           rclcpp::Parameter("collision_curve_points",
                                             std::vector<double>{0.0, 0.03, 0.03, NAN}))),
            CR::FAILURE)
      << "points must be finite";
  EXPECT_EQ(
      configure("kernel_curve_fixed", with("collision_curve_point_first",
                                           rclcpp::Parameter("collision_curve_point_first",
                                                             std::vector<std::int64_t>{0, 0, 0}))),
      CR::FAILURE)
      << "a curve on the fixed root moves nothing";
  EXPECT_EQ(configure("kernel_curve_ee",
                      with("collision_ee_link_index",
                           rclcpp::Parameter("collision_ee_link_index", std::int64_t{1}))),
            CR::FAILURE)
      << "the EE Jacobian cannot predict through a curved link";
  EXPECT_EQ(configure("kernel_curve_huge_first",
                      with("collision_curve_point_first",
                           rclcpp::Parameter("collision_curve_point_first",
                                             std::vector<std::int64_t>{-1, 4294967296, 0}))),
            CR::FAILURE)
      << "an offset past int range must not narrow to a valid one";
}

// ── Station mode: allowances retire when the mobile base moves ──────────────
//
// A mobile manipulator standing still is a fixed-base station. Every contact
// allowance (grasp region, place region, #349 workspace, the tracked grasp key)
// is declared in the base frame the voxel grid lives in, so it is valid only
// while the base holds the pose it had when the allowance was declared. These
// rigs mount the 1-dof finger rigs above on a prismatic base dof (`base_x`,
// dof 1, `collision_base_dofs={1}`); FK zeroes it, so the geometry is exactly
// the fixed-base rig's and only the measured base displacement differs.

namespace {

std::vector<rclcpp::Parameter> on_mobile_base(std::vector<rclcpp::Parameter> p) {
  const auto set = [&](const char* name, const rclcpp::ParameterValue& v) {
    p = with_param(p, name, v);
  };
  set("n_dof", rclcpp::ParameterValue(std::int64_t{2}));
  set("joint_position_min", rclcpp::ParameterValue(std::vector<double>{-3.14, -10.0}));
  set("joint_position_max", rclcpp::ParameterValue(std::vector<double>{3.14, 10.0}));
  set("joint_velocity_max", rclcpp::ParameterValue(std::vector<double>{3.15, 10.0}));
  set("joint_torque_max", rclcpp::ParameterValue(std::vector<double>{5.0, 100.0}));
  set("collision_n_links", rclcpp::ParameterValue(std::int64_t{2}));
  set("collision_parent", rclcpp::ParameterValue(std::vector<std::int64_t>{-1, 0}));
  // base_x prismatic along x (dof 1), the finger link revolute about z (dof 0).
  set("collision_joint_kind", rclcpp::ParameterValue(std::vector<std::int64_t>{2, 1}));
  set("collision_dof_index", rclcpp::ParameterValue(std::vector<std::int64_t>{1, 0}));
  set("collision_origin_xyzrpy", rclcpp::ParameterValue(std::vector<double>(12, 0.0)));
  set("collision_axis", rclcpp::ParameterValue(std::vector<double>{1, 0, 0, 0, 0, 1}));
  set("collision_capsule_link", rclcpp::ParameterValue(std::vector<std::int64_t>{1}));
  set("collision_link_names",
      rclcpp::ParameterValue(std::vector<std::string>{"base_x_link", "link0"}));
  set("collision_joint_names", rclcpp::ParameterValue(std::vector<std::string>{"j0", "base_x"}));
  set("collision_base_dofs", rclcpp::ParameterValue(std::vector<std::int64_t>{1}));
  return p;
}

// `chunk` (a 1-dof finger row) with the base dof held at `base`.
openral_msgs::msg::ActionChunk with_base(openral_msgs::msg::ActionChunk chunk, double base) {
  chunk.n_dof = 2;
  chunk.flat = {chunk.flat.at(0), base};
  return chunk;
}

void mount(GraspRig& rig, double base) {
  rig.js_names = {"j0", "base_x"};
  rig.js_tail = {base};
}

}  // namespace

TEST_F(LifecycleKernelTest, AStillMobileBaseKeepsTheGraspExemptionThroughOdometryNoise) {
  LogCapture logs;
  GraspRig rig("kernel_station_still", on_mobile_base(grasp_params()));
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  // Standstill jitter of +/-5 mm on the base: under the 10 mm default.
  for (int i = 0; i < 40; ++i) {
    rig.js_tail = {(i % 2 == 0) ? 0.005 : -0.005};
    rig.beat(&b, 0.0);
  }
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), -0.005)))
      << "a still base is a station: the declared finger is exempt as on a fixed base; "
      << logs.joined();
  EXPECT_EQ(logs.count("base_moving"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ADrivingBaseRetiresTheGraspExemptionAndAStopDoesNotRestoreIt) {
  LogCapture logs;
  GraspRig rig("kernel_station_grasp", on_mobile_base(grasp_params()));
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0))) << logs.joined();
  // The base drives 50 mm and stops there; the producer keeps heartbeating the
  // SAME declaration (its stamp predates the drive).
  rig.js_tail = {0.05};
  rig.warm(&b, kGraspClearQ, 300);
  EXPECT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("reason=base_moving target=cell:cube"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.05)));
  EXPECT_TRUE(rig.node->fault_latched())
      << "the same contact is a violation again once the base has moved";
}

TEST_F(LifecycleKernelTest, AFreshDeclarationAfterTheBaseStopsArmsAgain) {
  LogCapture logs;
  GraspRig rig("kernel_station_fresh", on_mobile_base(grasp_params()));
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, kGraspClearQ, 200);
  rig.js_tail = {0.05};
  rig.warm(&b, kGraspClearQ, 200);
  ASSERT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
  // At the new station: a new declaration (stamped after the drive) arms.
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  EXPECT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.05))) << logs.joined();
}

TEST_F(LifecycleKernelTest, ATurningBaseRetiresTheGraspExemption) {
  // The same rig with the base dof revolute (base_yaw): 0.05 rad > 0.01 rad.
  LogCapture logs;
  auto params = on_mobile_base(grasp_params());
  params = with_param(params, "collision_joint_kind",
                      rclcpp::ParameterValue(std::vector<std::int64_t>{1, 1}));
  params = with_param(params, "collision_axis",
                      rclcpp::ParameterValue(std::vector<double>{0, 0, 1, 0, 0, 1}));
  GraspRig rig("kernel_station_turn", params);
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0))) << logs.joined();
  rig.js_tail = {0.05};
  rig.warm(&b, kGraspClearQ, 300);
  EXPECT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.05)));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, ADrivingBaseRetiresTheConfirmedWorkspace) {
  LogCapture logs;
  GraspRig rig("kernel_station_ws", on_mobile_base(workspace_params()));
  mount(rig, 0.0);
  rig.start();
  GraspBeat b = workspace_beat(rig.now_ns());
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0))) << logs.joined();
  ASSERT_EQ(logs.count("safety.workspace_region_armed target=cell:cube"), 1U) << logs.joined();
  rig.js_tail = {0.05};
  rig.warm(&b, kGraspClearQ, 300);
  EXPECT_EQ(logs.count("safety.workspace_region_dropped reason=base_moving"), 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.workspace_region_armed target=cell:cube"), 1U)
      << "the stale declaration's workspace never re-arms at the new pose";
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.05)));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, ADrivingBaseRetiresThePlaceRegion) {
  LogCapture logs;
  GraspRig rig("kernel_station_place", on_mobile_base(place_declaration_params()));
  mount(rig, 0.0);
  rig.voxels = declared_target_voxels();
  const std::int64_t measured_ns = rig.now_ns();
  rig.state_fn = [measured_ns](std::int64_t stream_ns) {
    return declared_carry_state(stream_ns, measured_ns, /*timeout_s=*/60.0);
  };
  rig.start();
  rig.warm(nullptr, 0.0, 100);
  ASSERT_TRUE(rig.offer_chunk(nullptr, 0.0, with_base(declared_carry_chunk(), 0.0), 300))
      << logs.joined();
  rig.js_tail = {0.05};
  rig.warm(nullptr, 0.0, 300);
  EXPECT_EQ(logs.count("safety.place_region_dropped reason=base_moving"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer_chunk(nullptr, 0.0, with_base(declared_carry_chunk(), 0.05)));
  EXPECT_TRUE(rig.node->fault_latched())
      << "a place region declared at the previous station allows nothing here";
}

// Issue #790: the station exit used to be a log line only, so the runner kept a skill going
// with its allowances gone until a finger step latched. It is published on the status topic:
// `station_epoch` counts the exits that retired something, `station_detail` says what.
TEST_F(LifecycleKernelTest, ABaseMoveThatRetiresAnAllowancePublishesTheStationEpoch) {
  LogCapture logs;
  GraspRig rig("kernel_station_epoch", on_mobile_base(grasp_params()));
  StatusSpy status(rig.helper());
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, kGraspClearQ, 300);
  ASSERT_FALSE(status.empty()) << "activation publishes a status";
  EXPECT_EQ(status.latest().station_epoch, 0U) << "no exit yet";
  rig.js_tail = {0.05};
  rig.warm(&b, kGraspClearQ, 300);
  ASSERT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
  ASSERT_EQ(status.latest().station_epoch, 1U) << "the exit is published, once";
  EXPECT_NE(status.latest().station_detail.find("reason=base_moving"), std::string::npos)
      << status.latest().station_detail;
  EXPECT_NE(status.latest().station_detail.find("grasp=1"), std::string::npos)
      << status.latest().station_detail;
  EXPECT_FALSE(status.latest().latched) << "an exit is not a stop";
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, ARetiredGraspIsNotAnotherStationExitOnTheNextStep) {
  // The retired declaration keeps its armed identity so it never re-arms (HZ-0115-3), but that
  // history is not a live allowance: the next station step retires nothing and publishes no
  // second exit, though the producer keeps re-sending the same declaration.
  LogCapture logs;
  GraspRig rig("kernel_station_epoch_retired", on_mobile_base(grasp_params()));
  StatusSpy status(rig.helper());
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, kGraspClearQ, 300);
  rig.js_tail = {0.05};
  rig.warm(&b, kGraspClearQ, 300);
  ASSERT_EQ(status.latest().station_epoch, 1U) << logs.joined();
  rig.js_tail = {0.10};
  rig.warm(&b, kGraspClearQ, 300);
  EXPECT_EQ(status.latest().station_epoch, 1U) << logs.joined();
  EXPECT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.10)))
      << "the retired declaration still allows nothing";
}

TEST_F(LifecycleKernelTest, ABaseDriveWithNothingLiveLeavesTheStationEpochAlone) {
  // A Nav2 drive between goals trips the station check every 10 mm but retires nothing: not
  // an event any goal must end on.
  LogCapture logs;
  GraspRig rig("kernel_station_epoch_idle", on_mobile_base(grasp_params()));
  StatusSpy status(rig.helper());
  mount(rig, 0.0);
  rig.start();
  for (double x = 0.0; x <= 0.2; x += 0.01) {
    rig.js_tail = {x};
    rig.warm(nullptr, kGraspClearQ, 20);
  }
  rig.warm(nullptr, kGraspClearQ, 100);
  ASSERT_FALSE(status.empty());
  EXPECT_EQ(status.latest().station_epoch, 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AFixedBaseArmNeverLeavesItsStation) {
  // No collision_base_dofs: the arm swinging through its whole range is not a
  // base motion; the exemption stands exactly as before station mode.
  LogCapture logs;
  GraspRig rig("kernel_station_fixed");
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  for (double q = -1.5; q <= 1.5; q += 0.25) {
    rig.beat(&b, q);
  }
  rig.warm(&b, 0.0, 200);
  EXPECT_TRUE(rig.offer(&b, 0.0)) << logs.joined();
  EXPECT_EQ(logs.count("station"), 0U) << logs.joined();
  EXPECT_EQ(logs.count("base_moving"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, StationMotionThresholdsAreBoundedAtConfigure) {
  // Tunable, never off: a threshold that is not finite, not positive, or past
  // the cap would let a moved base keep its allowances.
  int n = 0;
  for (const char* name : {"station_motion_translation_m", "station_motion_rotation_rad"}) {
    for (const double v : {0.0, -0.01, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(), 0.051}) {
      GraspRig rig(std::string("kernel_") + name + "_" + std::to_string(n++),
                   with_param(on_mobile_base(grasp_params()), name, rclcpp::ParameterValue(v)));
      EXPECT_FALSE(rig.configure()) << name << "=" << v;
    }
    GraspRig cap(std::string("kernel_") + name + "_cap",
                 with_param(on_mobile_base(grasp_params()), name, rclcpp::ParameterValue(0.05)));
    EXPECT_TRUE(cap.configure()) << name << " at the cap";
  }
}

TEST_F(LifecycleKernelTest, ADrivingBaseClosesAnOpenReleaseWindowOnTheSameTick) {
  // The released record is frozen in the BASE frame: once the base drives, the box rides with
  // the robot while the object stays put. The window closes on the tick the motion is seen (the
  // HAL's own close follows on its 0.2 s heartbeat), so the touching finger is no longer exempt.
  // `j2` (the root-level prismatic `other`) is the mobile-base dof here.
  LogCapture logs;
  DeclaredReleaseRig r("kernel_station_release",
                       with_param(declared_release_params(), "collision_base_dofs",
                                  rclcpp::ParameterValue(std::vector<std::int64_t>{2})));
  r.jaw(0.30, 300);
  r.let_go();  // 200 ms into the 0.4 s window
  ASSERT_EQ(logs.count("safety.released_payload object=grasped_payload:hand by=hand"), 1U)
      << logs.joined();
  r.rig.js_tail = {0.988, 0.05};  // the base drives 50 mm
  r.rig.warm(nullptr, 0.0, 60);
  EXPECT_EQ(logs.count("safety.released_payload_closed object=grasped_payload:hand "
                       "reason=base_moving"),
            1U)
      << logs.joined();
  EXPECT_EQ(logs.count("reason=timeout"), 0U) << "closed by the drive, not the timeout";
  EXPECT_FALSE(r.passes(0.0, 0.05)) << logs.joined();
  EXPECT_EQ(logs.count("b=finger step="), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AStillBaseLeavesTheReleaseWindowToItsOwnClose) {
  // Control for the test above: the same rig, base still, the finger touching inside the window
  // is exempt exactly as on a fixed base.
  LogCapture logs;
  DeclaredReleaseRig r("kernel_station_release_still",
                       with_param(declared_release_params(), "collision_base_dofs",
                                  rclcpp::ParameterValue(std::vector<std::int64_t>{2})));
  r.jaw(0.30, 300);
  r.let_go();
  EXPECT_TRUE(r.passes(0.0)) << logs.joined();
  EXPECT_EQ(logs.count("base_moving"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, ABaseYawCrossingPiIsNoMotion) {
  // The revolute base dof's delta wraps: 3.137 rad -> -3.14 rad is 0.0062 rad of turn (< the
  // 0.01 station bound), not 6.28 rad. Unwrapped, a base parked near +-pi left its station on
  // odometry noise.
  LogCapture logs;
  auto params = on_mobile_base(grasp_params());
  params = with_param(params, "collision_joint_kind",
                      rclcpp::ParameterValue(std::vector<std::int64_t>{1, 1}));
  params = with_param(params, "collision_axis",
                      rclcpp::ParameterValue(std::vector<double>{0, 0, 1, 0, 0, 1}));
  GraspRig rig("kernel_station_yaw_wrap", params);
  mount(rig, 3.137);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 3.137))) << logs.joined();
  rig.js_tail = {-3.14};
  rig.warm(&b, 0.0, 200);
  EXPECT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), -3.14))) << logs.joined();
  EXPECT_EQ(logs.count("base_moving"), 0U) << logs.joined();
  // A real turn across +-pi still trips: 3.137 -> -3.10 is 0.046 rad.
  rig.js_tail = {-3.10};
  rig.warm(&b, kGraspClearQ, 200);
  EXPECT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, TheFirstAllowanceReAnchorsTheStationWhereTheBaseStopped) {
  // The base drives 7.5 mm with nothing live (under the 10 mm bound: the anchor stays at 0) and
  // stops; the grasp then arms. The anchor moves to the 7.5 mm pose, so settling 5 mm further
  // (12.5 mm from the old anchor) keeps the exemption, while 12.5 mm from the declared pose still
  // trips.
  LogCapture logs;
  GraspRig rig("kernel_station_reanchor", on_mobile_base(grasp_params()));
  mount(rig, 0.0);
  rig.start();
  rig.warm(nullptr, kGraspClearQ, 100);
  rig.js_tail = {0.0075};
  rig.warm(nullptr, kGraspClearQ, 100);
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0075))) << logs.joined();
  rig.js_tail = {0.0125};
  rig.warm(&b, 0.0, 200);
  EXPECT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0125)))
      << "5 mm from the declared pose is the same station; " << logs.joined();
  EXPECT_EQ(logs.count("base_moving"), 0U) << logs.joined();
  rig.js_tail = {0.02};
  rig.warm(&b, kGraspClearQ, 200);
  EXPECT_EQ(logs.count("safety.station_left reason=base_moving"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.02)));
  EXPECT_TRUE(rig.node->fault_latched());
}

namespace {

// `on_mobile_base` with a planar base: base_x (dof 1) then base_y (dof 2), both prismatic.
std::vector<rclcpp::Parameter> on_planar_base(std::vector<rclcpp::Parameter> p) {
  p = on_mobile_base(std::move(p));
  const auto set = [&](const char* name, const rclcpp::ParameterValue& v) {
    p = with_param(p, name, v);
  };
  set("n_dof", rclcpp::ParameterValue(std::int64_t{3}));
  set("joint_position_min", rclcpp::ParameterValue(std::vector<double>{-3.14, -10.0, -10.0}));
  set("joint_position_max", rclcpp::ParameterValue(std::vector<double>{3.14, 10.0, 10.0}));
  set("joint_velocity_max", rclcpp::ParameterValue(std::vector<double>{3.15, 10.0, 10.0}));
  set("joint_torque_max", rclcpp::ParameterValue(std::vector<double>{5.0, 100.0, 100.0}));
  set("collision_n_links", rclcpp::ParameterValue(std::int64_t{3}));
  set("collision_parent", rclcpp::ParameterValue(std::vector<std::int64_t>{-1, 0, 1}));
  set("collision_joint_kind", rclcpp::ParameterValue(std::vector<std::int64_t>{2, 2, 1}));
  set("collision_dof_index", rclcpp::ParameterValue(std::vector<std::int64_t>{1, 2, 0}));
  set("collision_origin_xyzrpy", rclcpp::ParameterValue(std::vector<double>(18, 0.0)));
  set("collision_axis", rclcpp::ParameterValue(std::vector<double>{1, 0, 0, 0, 1, 0, 0, 0, 1}));
  set("collision_capsule_link", rclcpp::ParameterValue(std::vector<std::int64_t>{2}));
  set("collision_link_names",
      rclcpp::ParameterValue(std::vector<std::string>{"base_x_link", "base_y_link", "link0"}));
  set("collision_joint_names",
      rclcpp::ParameterValue(std::vector<std::string>{"j0", "base_x", "base_y"}));
  set("collision_base_dofs", rclcpp::ParameterValue(std::vector<std::int64_t>{1, 2}));
  return p;
}

openral_msgs::msg::ActionChunk with_planar_base(openral_msgs::msg::ActionChunk chunk, double x,
                                                double y) {
  chunk.n_dof = 3;
  chunk.flat = {chunk.flat.at(0), x, y};
  return chunk;
}

}  // namespace

TEST_F(LifecycleKernelTest, ADiagonalDriftLeavesTheStationOnItsPlanarDistance) {
  // 7.5 mm in x and 7.5 mm in y: each dof under the 10 mm bound, the base 10.6 mm away.
  LogCapture logs;
  GraspRig rig("kernel_station_planar", on_planar_base(grasp_params()));
  rig.js_names = {"j0", "base_x", "base_y"};
  rig.js_tail = {0.0, 0.0};
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_planar_base(grasp_chunk(0.0), 0.0, 0.0)))
      << logs.joined();
  rig.js_tail = {0.006, 0.006};  // 8.5 mm: still the station
  rig.warm(&b, 0.0, 150);
  EXPECT_EQ(logs.count("base_moving"), 0U) << logs.joined();
  rig.js_tail = {0.0075, 0.0075};
  rig.warm(&b, kGraspClearQ, 200);
  EXPECT_EQ(logs.count("safety.station_left reason=base_moving dof=1"), 1U) << logs.joined();
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_planar_base(grasp_chunk(0.0), 0.0075, 0.0075)));
  EXPECT_TRUE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AReleaseStampedBeforeTheDriveOpensClosed) {
  // The base drives (nothing live), then a release record arrives stamped before the drive: its
  // payload was frozen at the previous station, so no window opens and the touching finger stops.
  // A record stamped after the drive opens its window as usual.
  for (const bool stale : {true, false}) {
    LogCapture logs;
    DeclaredReleaseRig r(stale ? "kernel_station_release_stale" : "kernel_station_release_fresh",
                         with_param(declared_release_params(), "collision_base_dofs",
                                    rclcpp::ParameterValue(std::vector<std::int64_t>{2})));
    r.jaw(0.30, 300);
    r.rig.js_tail = {0.30, 0.05};  // the base drives 50 mm, nothing live
    r.rig.warm(nullptr, 0.0, 100);
    const std::int64_t stamp_ns = stale ? 7 : r.rig.now_ns();
    r.rig.state_fn = [stamp_ns](std::int64_t stream_ns) {
      auto msg = producer_state(true, "base", "hand", stamp_ns);
      msg.attachment_stamp_ns = stream_ns;
      return msg;
    };
    r.rig.js_tail = {0.988, 0.05};
    r.rig.warm(nullptr, 0.0, 200);
    if (stale) {
      EXPECT_EQ(logs.count("safety.released_payload_closed object=grasped_payload:hand "
                           "reason=predates_base_motion"),
                1U)
          << logs.joined();
      EXPECT_EQ(logs.count("safety.released_payload object="), 0U) << logs.joined();
      EXPECT_FALSE(r.passes(0.0, 0.05)) << logs.joined();
    } else {
      EXPECT_EQ(logs.count("safety.released_payload object=grasped_payload:hand by=hand"), 1U)
          << logs.joined();
      EXPECT_TRUE(r.passes(0.0, 0.05)) << logs.joined();
    }
  }
}

TEST_F(LifecycleKernelTest, ADrivingBaseDropsTheProvidersCoverHold) {
  // A provider may hold a tracked cover only on a pass of the kernel's own check within the age
  // bound. A pass measured at the previous station is not one: after the drive the hidden target's
  // cover is not held. Control: the same base, still, holds it.
  osk_test::serve_test_providers();
  const auto& log = *osk_test_recorder();
  for (const bool drive : {false, true}) {
    *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
    auto params = with_param(on_mobile_base(workspace_params(false)), "grasp_region_max_age_s",
                             rclcpp::ParameterValue(0.6));
    params = with_param(params, "exemption_provider",
                        rclcpp::ParameterValue(osk_test::test_provider("Holder")));
    params = with_param(params, "exemption_provider_links",
                        rclcpp::ParameterValue(std::vector<std::string>{"link0"}));
    GraspRig rig(drive ? "kernel_station_cover_drive" : "kernel_station_cover_still", params);
    rig.voxels = k2_voxels();
    mount(rig, 0.0);
    rig.start();
    ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
    GraspBeat b = workspace_beat(rig.now_ns());
    k7_neighbour(b);
    b.tracked_role = "target";
    b.tracked_visible = 2;
    rig.warm(&b, kGraspClearQ, 300);
    ASSERT_TRUE(rig.offer_chunk(&b, kGraspClearQ, with_base(grasp_chunk(kGraspClearQ), 0.0)));
    ASSERT_TRUE(log.cover_ok0) << "the kernel's own check passes";
    b.tracked_visible = 5;  // the hand hides it
    const double base = drive ? 0.05 : 0.0;
    rig.js_tail = {base};
    rig.warm(&b, kGraspClearQ, 150);
    ASSERT_TRUE(rig.offer_chunk(&b, kGraspClearQ, with_base(grasp_chunk(kGraspClearQ), base)));
    EXPECT_EQ(log.cover_ok0, !drive)
        << (drive ? "a pass from the old station holds nothing" : "held within the age bound");
  }
}

TEST_F(LifecycleKernelTest, AClockResetLeavesTheStationAndLetsTheNewTimelineDeclare) {
  // A sim reset runs the clock backwards. The last base motion (stamped on the old timeline) must
  // not refuse every declaration of the new one: the kernel leaves the station on the reset and
  // restamps, so a declaration made after it arms.
  LogCapture logs;
  auto clock_node = std::make_shared<rclcpp::Node>("kernel_station_clock_src");
  auto clock_pub =
      clock_node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
  GraspRig rig(
      "kernel_station_clock_reset",
      with_param(on_mobile_base(grasp_params()), "use_sim_time", rclcpp::ParameterValue(true)));
  const auto set_clock = [&](std::int64_t ns) {
    rosgraph_msgs::msg::Clock c;
    c.clock = rclcpp::Time(ns, RCL_ROS_TIME);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (rig.now_ns() != ns && std::chrono::steady_clock::now() < end) {
      clock_pub->publish(c);
      rig.spin_for(10);
    }
    ASSERT_EQ(rig.now_ns(), ns);
  };
  constexpr std::int64_t kS = 1'000'000'000;
  set_clock(100 * kS);
  mount(rig, 0.0);
  rig.start();
  rig.warm(nullptr, kGraspClearQ, 100);
  rig.js_tail = {0.05};  // a drive at t = 100 s
  rig.warm(nullptr, kGraspClearQ, 100);
  set_clock(1 * kS);  // the reset
  rig.warm(nullptr, kGraspClearQ, 100);
  set_clock(2 * kS);
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  EXPECT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.05)))
      << "a declaration on the new timeline arms; " << logs.joined();
  EXPECT_EQ(logs.count("reason=base_moved"), 0U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AClockResetWithAnUnmeasuredBaseStillRetiresTheAllowances) {
  // A reset sample whose base position is not finite cannot re-anchor the station. The reset
  // still teleported the base: a declaration stamped before it (on the new timeline's clock)
  // must not survive to the next heartbeat. Control: the same declaration armed before the reset.
  LogCapture logs;
  auto clock_node = std::make_shared<rclcpp::Node>("kernel_station_clock_nan_src");
  auto clock_pub =
      clock_node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
  GraspRig rig(
      "kernel_station_clock_reset_nan",
      with_param(on_mobile_base(grasp_params()), "use_sim_time", rclcpp::ParameterValue(true)));
  const auto set_clock = [&](std::int64_t ns) {
    rosgraph_msgs::msg::Clock c;
    c.clock = rclcpp::Time(ns, RCL_ROS_TIME);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (rig.now_ns() != ns && std::chrono::steady_clock::now() < end) {
      clock_pub->publish(c);
      rig.spin_for(10);
    }
    ASSERT_EQ(rig.now_ns(), ns);
  };
  constexpr std::int64_t kMs = 1'000'000;
  set_clock(100'000 * kMs);
  mount(rig, 0.0);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = 99'800 * kMs;
  rig.warm(&b, 0.0, 300);
  ASSERT_TRUE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0))) << logs.joined();
  set_clock(99'900 * kMs);  // the reset, sampled with the base unmeasured
  rig.js_tail = {std::numeric_limits<double>::quiet_NaN()};
  rig.beat(&b, 0.0);
  EXPECT_EQ(logs.count("safety.station_left reason=clock_reset"), 1U) << logs.joined();
  rig.js_tail = {0.0};
  rig.warm(&b, 0.0, 200);
  EXPECT_FALSE(rig.offer_chunk(&b, 0.0, with_base(grasp_chunk(0.0), 0.0)))
      << "a declaration from before the reset allows nothing; " << logs.joined();
}

// ── Station perception off: the base drives, the held payload stays known ───
//
// With a mobile base's station perception off the object tracker still publishes the
// attachment set, carrying only the hands' held payloads and no declaration. These pin what
// that stream means to the kernel: a BODY_TWIST candidate (a base policy; Nav2's /cmd_vel
// bypasses the kernel through the HAL's MobileBaseBridge) passes, the carried payload is
// still checked (its contact with the cell is refused: nothing exempts it), and a STALE
// stream refuses even the base twist — why the tracker must keep publishing while driving.

namespace {

openral_msgs::msg::ActionChunk base_twist_chunk(double vx) {
  openral_msgs::msg::ActionChunk c;
  c.control_mode = 7;  // BODY_TWIST
  c.horizon = 1;
  c.n_dof = 6;
  c.flat = {vx, 0.0, 0.0, 0.0, 0.0, 0.0};
  c.rskill_id = "navigate";
  return c;
}

}  // namespace

TEST_F(LifecycleKernelTest, TheStationOffStreamLetsTheBaseDriveAndKeepsTheHeldPayloadChecked) {
  LogCapture logs;
  GraspRig rig("kernel_station_off_stream", on_mobile_base(place_declaration_params()));
  mount(rig, 0.0);
  rig.voxels = declared_target_voxels();
  rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = declared_carry_state(stream_ns, stream_ns, /*timeout_s=*/60.0);
    msg.place_declaration_valid = false;  // station off: held payloads only, no declaration
    msg.grasp_declaration_valid = false;
    return msg;
  };
  rig.start();
  rig.warm(nullptr, kGraspClearQ, 200);
  EXPECT_TRUE(rig.send_once(nullptr, kGraspClearQ, base_twist_chunk(0.1))) << logs.joined();
  EXPECT_FALSE(rig.node->fault_latched());
  // The arm brings the carried payload onto the cell: no allowance, a violation.
  EXPECT_FALSE(rig.offer_chunk(nullptr, 0.0, with_base(declared_carry_chunk(), 0.0)));
  EXPECT_TRUE(rig.node->fault_latched()) << "the held payload is still checked: " << logs.joined();
  EXPECT_GE(logs.count("a=attached:sim:obj_main"), 1U) << logs.joined();
}

TEST_F(LifecycleKernelTest, AStaleAttachmentStreamRefusesEvenABaseTwist) {
  LogCapture logs;
  GraspRig rig("kernel_station_stale_stream", on_mobile_base(place_declaration_params()));
  mount(rig, 0.0);
  rig.voxels = declared_target_voxels();
  rig.state_fn = [](std::int64_t stream_ns) {
    auto msg = declared_carry_state(stream_ns, stream_ns, /*timeout_s=*/60.0);
    msg.place_declaration_valid = false;
    return msg;
  };
  rig.start();
  rig.warm(nullptr, kGraspClearQ, 200);
  ASSERT_TRUE(rig.send_once(nullptr, kGraspClearQ, base_twist_chunk(0.1))) << logs.joined();
  rig.state_fn = nullptr;  // the attachment producer goes quiet (a deactivated tracker)
  rig.warm(nullptr, kGraspClearQ, 400);  // past attached_collision_deadline_ms (200)
  EXPECT_FALSE(rig.send_once(nullptr, kGraspClearQ, base_twist_chunk(0.1)));
  EXPECT_FALSE(rig.node->fault_latched()) << "a drop, not a latch";
  EXPECT_GE(logs.count("reason=attached_unavailable"), 1U) << logs.joined();
}

// ── Peer grid (ADR-0137, hazard Entry 103) ──────────────────────────────────
//
// The other robots of the workcell reach the kernel as a second grid,
// /openral/peer_voxels. It is checked with no exemption, so a peer cell trips
// even where a live grasp declaration exempts the very same octomap cell.

namespace {

std::vector<rclcpp::Parameter> peer_params() {
  return with_param(grasp_params(), "peer_voxel_enabled", rclcpp::ParameterValue(true));
}

openral_msgs::msg::OccupancyVoxels empty_like(openral_msgs::msg::OccupancyVoxels vox) {
  std::fill(vox.occupancy.begin(), vox.occupancy.end(), std::uint8_t{0});
  return vox;
}

}  // namespace

TEST_F(LifecycleKernelTest, APeerGridNeedsTheWorldGridAndCappedLimits) {
  GraspRig no_world("kernel_peer_no_world", with_param(peer_params(), "world_voxel_enabled",
                                                       rclcpp::ParameterValue(false)));
  EXPECT_FALSE(no_world.configure());
  GraspRig late("kernel_peer_deadline_cap",
                with_param(peer_params(), "peer_voxel_deadline_ms",
                           rclcpp::ParameterValue(osk::kMaxWorldVoxelDeadlineMs + 1.0)));
  EXPECT_FALSE(late.configure());
  GraspRig old("kernel_peer_age_cap", with_param(peer_params(), "peer_voxel_data_age_budget_ms",
                                                 rclcpp::ParameterValue(0.0)));
  EXPECT_FALSE(old.configure());
  GraspRig ok("kernel_peer_ok", peer_params());
  EXPECT_TRUE(ok.configure());
}

TEST_F(LifecycleKernelTest, WithoutAPeerGridEveryChunkIsDroppedNotPassed) {
  GraspRig rig("kernel_peer_missing", peer_params());
  rig.voxels = empty_like(rig.voxels);
  rig.start();
  rig.warm(nullptr, kGraspClearQ, 200);
  EXPECT_FALSE(rig.offer(nullptr, kGraspClearQ, 400))
      << "no peer grid: where the peers are is unknown";
  EXPECT_FALSE(rig.node->fault_latched()) << "a missing input drops; it does not latch";
  EXPECT_GT(rig.node->chunks_dropped(), 0U);
}

TEST_F(LifecycleKernelTest, AStaleOrMisframedPeerGridIsDropped) {
  GraspRig stale("kernel_peer_stale", peer_params());
  stale.voxels = empty_like(stale.voxels);
  stale.peer_voxels = stale.voxels;
  stale.peer_age_s = 1.0;  // past the 300 ms default budget
  stale.start();
  stale.warm(nullptr, kGraspClearQ, 200);
  EXPECT_FALSE(stale.offer(nullptr, kGraspClearQ, 400));
  EXPECT_FALSE(stale.node->fault_latched());

  GraspRig framed("kernel_peer_frame", peer_params());
  framed.voxels = empty_like(framed.voxels);
  framed.peer_voxels = framed.voxels;
  framed.peer_voxels->header.frame_id = "map";
  framed.start();
  framed.warm(nullptr, kGraspClearQ, 200);
  EXPECT_FALSE(framed.offer(nullptr, kGraspClearQ, 400)) << "a peer grid in another frame";
  EXPECT_FALSE(framed.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AFreshEmptyPeerGridPassesAClearChunk) {
  GraspRig rig("kernel_peer_clear", peer_params());
  rig.voxels = empty_like(rig.voxels);
  rig.peer_voxels = rig.voxels;
  rig.start();
  rig.warm(nullptr, kGraspClearQ, 200);
  EXPECT_TRUE(rig.offer(nullptr, kGraspClearQ));
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AGraspExemptionNeverCoversAPeerCell) {
  // Control: the octomap cell under the finger is exempted by the live grasp
  // declaration, and an empty peer grid changes nothing.
  {
    GraspRig rig("kernel_peer_grasp_control", peer_params());
    rig.peer_voxels = empty_like(rig.voxels);
    rig.start();
    GraspBeat b;
    b.declaration_stamp_ns = rig.now_ns();
    rig.warm(&b, 0.0, 300);
    ASSERT_TRUE(rig.offer(&b, 0.0)) << "the grasp exemption covers the octomap cell";
  }
  // The same cell occupied by a peer: the same declaration exempts nothing.
  GraspRig rig("kernel_peer_grasp", peer_params());
  rig.peer_voxels = rig.voxels;
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "a finger inside a peer stops, grasp or not";
  rig.spin_for(200);  // the failure report
  EXPECT_NE(rig.collision_evidence.find("peer_voxel_0"), std::string::npos)
      << rig.collision_evidence;
  // #767: reported as a peer stop, not a world one; the octomap phase keeps "world".
  EXPECT_NE(rig.collision_evidence.find(R"("collision_kind":"peer")"), std::string::npos)
      << rig.collision_evidence;
}

TEST_F(LifecycleKernelTest, APeerAgainstALinkNoChunkMovesDoesNotStopTheArm) {
  // The finger's only joint is a base dof here, which FK holds at zero: no chunk moves
  // it. A peer touching it is base clearance (Nav2's), not this arm moving into it.
  GraspRig rig("kernel_peer_base_link",
               with_param(peer_params(), "collision_base_dofs",
                          rclcpp::ParameterValue(std::vector<std::int64_t>{0})));
  rig.peer_voxels = rig.voxels;
  rig.voxels = empty_like(rig.voxels);
  rig.start();
  rig.warm(nullptr, 0.0, 200);
  EXPECT_TRUE(rig.offer(nullptr, 0.0));
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, APeerGridFromTheFutureOrMalformedIsDropped) {
  // Stamped 1 s ahead: a clock that disagrees with this one. It would never age.
  GraspRig ahead("kernel_peer_future", peer_params());
  ahead.voxels = empty_like(ahead.voxels);
  ahead.peer_voxels = ahead.voxels;
  ahead.peer_age_s = -1.0;
  ahead.start();
  ahead.warm(nullptr, kGraspClearQ, 200);
  EXPECT_FALSE(ahead.offer(nullptr, kGraspClearQ, 400)) << "a peer grid from the future";
  EXPECT_FALSE(ahead.node->fault_latched());

  // Occupancy that does not match its shape: refused, never read as free space.
  GraspRig bad("kernel_peer_malformed", peer_params());
  bad.voxels = empty_like(bad.voxels);
  bad.peer_voxels = bad.voxels;
  bad.peer_voxels->occupancy.clear();
  bad.start();
  bad.warm(nullptr, kGraspClearQ, 200);
  EXPECT_FALSE(bad.offer(nullptr, kGraspClearQ, 400)) << "a malformed peer grid";
  EXPECT_FALSE(bad.node->fault_latched());
}

TEST_F(LifecycleKernelTest, ACarriedPayloadInAPeerCellStops) {
  // The finger's link is a base dof here (skipped by the peer check), so only the
  // carried payload, attached to it at the same spot, can meet the peer cell.
  auto params = with_param(peer_params(), "collision_base_dofs",
                           rclcpp::ParameterValue(std::vector<std::int64_t>{0}));
  params = with_param(params, "attached_collision_enabled", rclcpp::ParameterValue(true));
  GraspRig rig("kernel_peer_payload", params);
  rig.peer_voxels = rig.voxels;
  rig.voxels = empty_like(rig.voxels);
  rig.start();
  GraspBeat b;
  b.declaration_stamp_ns = rig.now_ns();
  b.carrying = true;
  b.revision = 1;
  rig.warm(&b, 0.0, 300);
  EXPECT_FALSE(rig.offer(&b, 0.0));
  EXPECT_TRUE(rig.node->fault_latched()) << "a carried payload inside a peer stops";
  rig.spin_for(200);  // the failure report
  EXPECT_NE(rig.collision_evidence.find("peer_voxel_0"), std::string::npos)
      << rig.collision_evidence;
  EXPECT_NE(rig.collision_evidence.find("attached"), std::string::npos) << rig.collision_evidence;
  EXPECT_NE(rig.collision_evidence.find(R"("collision_kind":"peer")"), std::string::npos)
      << rig.collision_evidence;
}

// ── #847 operator jog ─────────────────────────────────────────────────────────
//
// The prismatic pair (link1 at x = q0 + q1, the links collide when |q1| < 0.2) with a
// jog session enabled: a 0.025 rad row at 0.1 s per row, a step of at most 0.05 rad.
namespace {

std::vector<rclcpp::Parameter> jog_params(double idle_timeout_s = 60.0) {
  auto p = prismatic_pair_params();
  p.emplace_back("estop_reset_cooldown_s", 0.2);
  p.emplace_back("jog_enabled", true);
  p.emplace_back("jog_max_step_rad", 0.05);
  p.emplace_back("jog_max_speed_rad_s", 0.25);
  p.emplace_back("jog_control_period_s", 0.1);
  p.emplace_back("jog_idle_timeout_s", idle_timeout_s);
  return p;
}

// The jog services and step topic on top of an OfferRig.
struct JogRig : OfferRig {
  using JogSession = openral_msgs::srv::JogSession;
  rclcpp::Client<JogSession>::SharedPtr start;
  rclcpp::Client<JogSession>::SharedPtr stop;
  rclcpp::Publisher<openral_msgs::msg::JogStep>::SharedPtr step_pub;
  std::string session;  ///< the id the last successful jog_start returned
  bool wait_for_cooldown{true};

  JogRig(const std::string& name, const std::vector<rclcpp::Parameter>& params)
      : OfferRig(name, params) {
    start = helper->create_client<JogSession>("/openral/jog_start");
    stop = helper->create_client<JogSession>("/openral/jog_stop");
    rclcpp::QoS q(rclcpp::KeepLast(1));
    q.reliable();
    step_pub = helper->create_publisher<openral_msgs::msg::JogStep>("/openral/jog_step", q);
  }

  // Call jog_start / jog_stop with `id` (default: the session this rig opened last); a
  // successful start remembers the new session's id.
  std::optional<JogSession::Response> call(const rclcpp::Client<JogSession>::SharedPtr& client,
                                           const std::optional<std::string>& id = std::nullopt) {
    if (!client->wait_for_service(std::chrono::seconds(2))) {
      return std::nullopt;
    }
    auto req = std::make_shared<JogSession::Request>();
    req->session_id = id.value_or(session);
    auto fut = client->async_send_request(req);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (fut.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready &&
           std::chrono::steady_clock::now() < until) {
      exec.spin_some(std::chrono::milliseconds(10));
    }
    if (fut.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
      return std::nullopt;
    }
    const JogSession::Response r = *fut.get();
    if (client == start && wait_for_cooldown &&
        r.message.find("cooldown not elapsed") != std::string::npos) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      return call(client, id);
    }
    if (client == start && r.success) {
      session = r.session_id;
    }
    return r;
  }

  // Spin until the kernel has played every row of the last admitted step.
  void wait_played(const std::function<void()>& feed) {
    const auto played = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (node->jog_playing() && std::chrono::steady_clock::now() < played) {
      feed();
      exec.spin_some(std::chrono::milliseconds(10));
    }
  }

  // Wait for the previous step's rows to finish playing, then publish one step until the
  // kernel admits or refuses it; true = admitted.
  std::string next_step_id;  // JogStep.step_id of the next jog()

  bool jog(const std::string& joint, double delta, const std::function<void()>& feed,
           const std::optional<std::string>& id = std::nullopt) {
    wait_played(feed);
    const auto admitted = node->jog_steps_admitted();
    const auto refused = node->jog_steps_refused();
    openral_msgs::msg::JogStep step;
    step.session_id = id.value_or(session);
    step.joint = joint;
    step.delta = delta;
    step.step_id = next_step_id;
    feed_for(feed, 50);
    step_pub->publish(step);
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);
    while (node->jog_steps_admitted() == admitted && node->jog_steps_refused() == refused &&
           std::chrono::steady_clock::now() < until) {
      feed();
      exec.spin_some(std::chrono::milliseconds(10));
    }
    return node->jog_steps_admitted() > admitted;
  }
};

// The operator_jog rows a spy saw, in order (each published chunk is one row).
std::vector<std::vector<double>> jog_rows(const std::vector<openral_msgs::msg::ActionChunk>& seen) {
  std::vector<std::vector<double>> rows;
  for (const auto& c : seen) {
    if (c.rskill_id == "operator_jog") {
      EXPECT_EQ(c.horizon, 1) << "a jog ramp is played one row per period";
      rows.emplace_back(c.flat.begin(), c.flat.end());
    }
  }
  return rows;
}

openral_msgs::msg::ActionChunk pair_position_chunk(double q0, double q1) {
  openral_msgs::msg::ActionChunk c;
  c.control_mode = 0;  // JOINT_POSITION
  c.horizon = 1;
  c.n_dof = 2;
  c.flat = {q0, q1};
  return c;
}

}  // namespace

// The issue's case: a policy chunk stops predictively while the measured pose is clear.
// The operator opens a jog session; a policy chunk cannot move the robot meanwhile; a step
// toward the contact is refused without a latch; a step away is admitted. However clear the
// arm ends up, the session stays open until the operator says done (/openral/jog_stop); only
// then do policies move it again.
TEST_F(LifecycleKernelTest, AJogStepLeavesAStopAndAStepDeeperIsRefusedWithoutALatch) {
  JogRig rig("kernel_jog_recovers", jog_params());
  ASSERT_TRUE(rig.activate());
  double q1 = 0.21;  // clear by 0.01 m
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, q1)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed)) << "a chunk into contact";
  ASSERT_TRUE(rig.node->fault_latched());

  const auto started = rig.call(rig.start);
  ASSERT_TRUE(started.has_value());
  EXPECT_TRUE(started->success) << started->message;
  EXPECT_TRUE(rig.node->jog_active());
  EXPECT_FALSE(rig.node->fault_latched());

  // A policy chunk, even a clear one, does not move a robot the operator is jogging.
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.5), feed, 300));
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.node->jog_active());

  // Deeper: 0.21 -> 0.19 crosses into contact. Refused, nothing latched, still jogging.
  const int safe_before = rig.safe_count.load();
  EXPECT_FALSE(rig.jog("j1", -0.02, feed));
  EXPECT_EQ(rig.node->jog_steps_refused(), 1U);
  EXPECT_EQ(rig.safe_count.load(), safe_before) << "a refused step publishes nothing";
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.node->jog_active());

  // A step over the cap is refused whole.
  EXPECT_FALSE(rig.jog("j1", 0.06, feed));
  EXPECT_EQ(rig.node->jog_steps_refused(), 2U);

  // Away: 0.21 -> 0.26, clear by 0.06 m. Admitted; the session stays open.
  EXPECT_TRUE(rig.jog("j1", 0.05, feed));
  EXPECT_TRUE(rig.node->jog_active()) << "clearance alone never ends the session";
  EXPECT_FALSE(rig.node->fault_latched());
  q1 = 0.26;
  rig.wait_played(feed);
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.5), feed, 300))
      << "a policy chunk still waits for done";

  // Done: the session ends unlatched and normal checks resume.
  const auto done = rig.call(rig.stop);
  ASSERT_TRUE(done.has_value());
  EXPECT_TRUE(done->success) << done->message;
  EXPECT_FALSE(rig.node->jog_active());
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.offer(pair_position_chunk(0.0, 0.5), feed)) << "normal checks resume";
}

// Provider wiring (API v7): a jog session tells the provider it opened and closed, and offers it
// the touching self pair in the latching pass (the pose the session opened at), a measured-pose
// pass and the step's rows, with the step's id on the rows.
TEST_F(LifecycleKernelTest, AJogSessionOffersTheProviderItsThreePassesAndTellsItWhenItEnds) {
  osk_test::serve_test_providers();
  auto params = jog_params();
  params.emplace_back("hal_mode", std::string("sim"));
  params.emplace_back("exemption_provider", osk_test::test_provider("JogRecorder"));
  params.emplace_back("exemption_provider_links", std::vector<std::string>{"l0"});
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  JogRig rig("kernel_jog_provider_wiring", params);
  ASSERT_TRUE(rig.activate());
  ASSERT_TRUE(rig.node->exemption_provider_loaded()) << rig.node->exemption_provider_status();
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.15)); };  // 0.05 m deep
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed)) << "a chunk in contact latches";
  ASSERT_TRUE(rig.node->fault_latched());
  const auto& log = *osk_test_recorder();
  EXPECT_EQ(log.jog_opens, 0);

  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_EQ(log.jog_opens, 1);
  EXPECT_EQ(log.jog_latching, 0) << "the latching pass waits for the first step";
  EXPECT_TRUE(rig.jog("j1", 0.02, feed)) << "the provider tolerates the touching pair";
  EXPECT_GT(log.jog_latching, 0);
  EXPECT_GT(log.jog_measured, 0);
  EXPECT_GT(log.jog_rows, 0);
  EXPECT_EQ(log.jog_self, log.jog_latching + log.jog_measured + log.jog_rows);
  EXPECT_EQ(log.jog_peer, 0) << "no world grid, no peer cells";
  EXPECT_EQ(log.jog_last_step, 1U);
  const int latching_after_first = log.jog_latching;
  rig.wait_played(feed);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  EXPECT_EQ(log.jog_latching, latching_after_first) << "the session latches once";
  EXPECT_EQ(log.jog_last_step, 2U);

  ASSERT_TRUE(rig.call(rig.stop).value().success);
  EXPECT_EQ(log.jog_closes, 1);
  EXPECT_EQ(log.jog_opens, 1);
}

// The latching pass only collects pairs: a trip it cannot tolerate (here the provider refuses it,
// as a world cell at the opening pose would be) is never a step's verdict. The measured and row
// passes judge, so the step is admitted and the session latches once (CodeRabbit on openral#888).
TEST_F(LifecycleKernelTest, ATripInTheLatchingPassNeverRefusesAJogStep) {
  osk_test::serve_test_providers();
  auto params = jog_params();
  params.emplace_back("hal_mode", std::string("sim"));
  params.emplace_back("exemption_provider", osk_test::test_provider("JogRecorder"));
  params.emplace_back("exemption_provider_links", std::vector<std::string>{"l0"});
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  osk_test_recorder()->jog_refuse_latching = true;
  JogRig rig("kernel_jog_latch_collects", params);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.15)); };  // 0.05 m deep
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  EXPECT_GT(osk_test_recorder()->jog_latching, 0);
  EXPECT_EQ(rig.node->jog_steps_refused(), 0U);
  const int latching = osk_test_recorder()->jog_latching;
  rig.wait_played(feed);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  EXPECT_EQ(osk_test_recorder()->jog_latching, latching) << "the session latches once";
}

// The opening pose is latched only if every joint was measured within the state deadline: a stale
// one would record contacts the arm met after it. Shutdown (which skips deactivate) still tells
// the provider the session ended, before it is released.
TEST_F(LifecycleKernelTest, AStaleOpeningPoseIsNotLatchedAndShutdownClosesTheSession) {
  osk_test::serve_test_providers();
  auto params = jog_params();
  for (auto& p : params) {
    if (p.get_name() == "collision_state_deadline_ms") {
      p = rclcpp::Parameter("collision_state_deadline_ms", 300.0);
    }
  }
  params.emplace_back("hal_mode", std::string("sim"));
  params.emplace_back("exemption_provider", osk_test::test_provider("JogRecorder"));
  params.emplace_back("exemption_provider_links", std::vector<std::string>{"l0"});
  *osk_test_recorder() = openral_safety_kernel_test::RecorderLog{};
  JogRig rig("kernel_jog_stale_open", params);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.15)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  rig.feed_for([] {}, 600);  // the joint state stops: older than the deadline
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed)) << "the step itself is measured fresh";
  EXPECT_EQ(osk_test_recorder()->jog_latching, 0) << "no latching pass at a stale pose";

  ASSERT_TRUE(rig.node->jog_active());
  EXPECT_EQ(osk_test_recorder()->jog_closes, 0);
  rig.cleanup_without_deactivate();
  EXPECT_EQ(osk_test_recorder()->jog_closes, 1);
}

// An admitted step's chunk is the ramp from the measured pose: 0.05 rad in 0.025 rad rows.
TEST_F(LifecycleKernelTest, AJogStepIsARampFromTheMeasuredPoseAndKeepsTheSessionWhileClose) {
  JogRig rig("kernel_jog_ramp", jog_params());
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.1, 0.21)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.1, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_TRUE(rig.jog("j1", 0.01, feed));  // 0.22: clear by 0.02
  EXPECT_TRUE(rig.node->jog_active());
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows[0][0], 0.1);  // j0 held at its measured value on every row
  EXPECT_DOUBLE_EQ(rows[1][0], 0.1);
  EXPECT_DOUBLE_EQ(rows[0][1], 0.21);  // row 0 is the measured pose
  EXPECT_NEAR(rows[1][1], 0.22, 1e-12);
  const auto stopped = rig.call(rig.stop);
  ASSERT_TRUE(stopped.has_value());
  EXPECT_TRUE(stopped->success);
  EXPECT_FALSE(rig.node->jog_active());
  EXPECT_FALSE(rig.node->fault_latched());
}

// Every HAL holds one command for one control period (ALOHA sends row 0 of a chunk, the
// MuJoCo twin applies its last row), so the kernel plays an admitted ramp itself: one
// single-row chunk per jog_control_period_s. A step while a ramp plays is refused, and an
// E-stop drops the rows not yet played.
TEST_F(LifecycleKernelTest, AJogRampIsPlayedOneRowPerControlPeriod) {
  auto params = jog_params();
  for (auto& prm : params) {
    if (prm.get_name() == "jog_max_speed_rad_s") {
      prm = rclcpp::Parameter("jog_max_speed_rad_s", 0.05);  // 0.005 rad per 0.1 s row
    } else if (prm.get_name() == "jog_max_step_rad") {
      prm = rclcpp::Parameter("jog_max_step_rad", 0.04);  // a full ramp within the headroom
    }
  }
  JogRig rig("kernel_jog_playback", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::uint8_t last_drop = 255;
  auto status_sub = rig.helper->create_subscription<openral_msgs::msg::SafetyStatus>(
      "/openral/safety_status", rclcpp::QoS(10).reliable().transient_local(),
      [&](const openral_msgs::msg::SafetyStatus::SharedPtr m) { last_drop = m->drop_reason; });
  std::vector<openral_msgs::msg::ActionChunk> published;
  std::vector<std::chrono::steady_clock::time_point> at;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(20)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) {
        published.push_back(*m);
        at.push_back(std::chrono::steady_clock::now());
      });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));  // 4 rows of 0.005 + row 0
  EXPECT_TRUE(rig.node->jog_playing());
  // A step while the ramp plays is refused (not queued, not merged).
  openral_msgs::msg::JogStep step;
  step.session_id = rig.session;
  step.joint = "j1";
  step.delta = 0.01;
  const auto refused = rig.node->jog_steps_refused();
  rig.step_pub->publish(step);
  rig.feed_for(feed, 60);
  EXPECT_EQ(rig.node->jog_steps_refused(), refused + 1);
  rig.feed_for(feed, 700);
  EXPECT_FALSE(rig.node->jog_playing());
  EXPECT_EQ(last_drop, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE)
      << "the ramp's end restores the session status after a refusal while it played";
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 5U);
  for (std::size_t s = 0; s < rows.size(); ++s) {
    EXPECT_NEAR(rows[s][1], 0.5 + 0.005 * static_cast<double>(s), 1e-12) << "row " << s;
    EXPECT_DOUBLE_EQ(rows[s][0], 0.0);
  }
  const double span_s = std::chrono::duration<double>(at.back() - at.front()).count();
  EXPECT_GT(span_s, 0.3) << "4 periods of 0.1 s, not one burst";

  // An E-stop mid-ramp drops the rows not yet played.
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 700);
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_FALSE(rig.node->jog_playing());
  EXPECT_LT(jog_rows(published).size(), 5U) << "the stop cut the ramp";
}

// The console's flow: the operator presses E-STOP, then chooses to jog instead of releasing.
// A jog opens from that latch, steps move the arm, and only "done" (/openral/jog_stop) hands
// it back to the policy, already unlatched. A second E-STOP during the session ends it latched.
TEST_F(LifecycleKernelTest, AnOperatorEstopOpensAJogAndDoneHandsTheRobotBackUnlatched) {
  JogRig rig("kernel_jog_from_estop", jog_params());
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::EstopCleared> releases;
  auto release_sub = rig.helper->create_subscription<openral_msgs::msg::EstopCleared>(
      "/openral/estop_cleared", rclcpp::QoS(10).reliable(),
      [&releases](const openral_msgs::msg::EstopCleared::SharedPtr m) { releases.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  double q1 = 0.5;
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, q1)); };
  rig.feed_for(feed, 100);
  const auto latch = [&] {
    estop_pub->publish(std_msgs::msg::Empty{});
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
      feed();
      rig.exec.spin_some(std::chrono::milliseconds(10));
    }
  };
  latch();
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.node->fault_latched());
  // ADR-0140: the kernel itself releases the HAL and runner when the session opens.
  rig.feed_for(feed, 100);
  ASSERT_EQ(releases.size(), 1U);
  EXPECT_EQ(releases.back().reason, "jog_start");
  EXPECT_GT(releases.back().stop_epoch, 0U);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  q1 = 0.52;
  rig.wait_played(feed);
  rig.feed_for(feed, 100);
  EXPECT_TRUE(rig.node->jog_active());
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.6), feed, 300)) << "no policy until done";
  ASSERT_TRUE(rig.call(rig.stop).value().success);
  EXPECT_FALSE(rig.node->jog_active());
  EXPECT_FALSE(rig.node->fault_latched()) << "done leaves the robot unlatched";
  EXPECT_TRUE(rig.offer(pair_position_chunk(0.0, 0.6), feed)) << "the policy runs again";

  // E-STOP mid-session ends the session latched; no step moves the arm after it.
  const std::uint64_t first = releases.back().stop_epoch;
  latch();
  ASSERT_TRUE(rig.call(rig.start).value().success);
  rig.feed_for(feed, 100);
  ASSERT_EQ(releases.size(), 2U);
  EXPECT_GT(releases.back().stop_epoch, first) << "a later stop, a later release";
  latch();
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_FALSE(rig.node->jog_active());
  EXPECT_FALSE(rig.jog("j1", 0.02, feed));
}

// The open kernel relaxes nothing: from a MEASURED contact (row 0 of every step is in
// contact) every step is refused, toward or away, and nothing latches. Tolerating the
// latched pair is an exemption provider's (ADR-0121, OpenRAL Pro).
// A joint resting a hair past its limit (encoder noise on an arm parked at a stop: the
// OpenArm's elbow settles 4 urad under its 0 rad limit in sim) made every chunk holding it at
// its measured value an envelope violation, so no jog step could leave the stop. A jog holds
// such a joint at the limit instead, when it is at most kJogLimitNoiseRad (1 mrad) past it;
// further past (the OpenArm sim's arms hang 3-26 mrad past joint3's limit at a stop) it is
// held where it measures: a step may hold it or bring it back in, never take it further out.
TEST_F(LifecycleKernelTest, AJointPastItsLimitIsHeldAndOnlyEverSteppedBackIn) {
  JogRig rig("kernel_jog_at_limit", jog_params());
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  double q0 = -3.0001;  // 1e-4 under joint_position_min
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(q0, 0.21)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(q0, 0.21), feed)) << "the measured pose violates";
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_TRUE(rig.jog("j1", 0.005, feed));  // clear by 0.015
  EXPECT_TRUE(rig.node->jog_active());
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows[0][0], -3.0);  // held at the limit, not at -3.0001
  EXPECT_DOUBLE_EQ(rows[1][0], -3.0);

  // On a session's first step (later ones start at the session's command) the jogged
  // joint's own correction counts toward its travel: 0.0001 + 0.05 > 0.05.
  const auto restart = [&] {  // Done, then the measured pose stops the robot again
    ASSERT_TRUE(rig.call(rig.stop).value().success);
    EXPECT_FALSE(rig.offer(pair_position_chunk(q0, 0.21), feed));
    ASSERT_TRUE(rig.call(rig.start).value().success);
  };
  restart();
  EXPECT_FALSE(rig.jog("j0", 0.05, feed));
  EXPECT_TRUE(rig.jog("j0", 0.049, feed));
  restart();

  // Past by 2 mrad: no longer encoder noise (kJogLimitNoiseRad), so held where it measures.
  // Another joint's step is admitted; this joint's step further out is refused, back in
  // admitted. Nothing latches.
  q0 = -3.002;
  rig.feed_for(feed, 100);
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.005, feed));
  rig.feed_for(feed, 400);
  const auto held = jog_rows(published);
  ASSERT_FALSE(held.empty());
  for (const auto& row : held) {
    EXPECT_DOUBLE_EQ(row[0], -3.002);  // held, not corrected to -3.0 and not further out
  }
  restart();
  const std::uint64_t refused = rig.node->jog_steps_refused();
  EXPECT_FALSE(rig.jog("j0", -0.005, feed)) << "further past its limit";
  EXPECT_EQ(rig.node->jog_steps_refused(), refused + 1);
  EXPECT_TRUE(rig.jog("j0", 0.005, feed)) << "back toward its range";
  EXPECT_FALSE(rig.node->fault_latched());
}

// Row 0 carries the limit correction unramped, so it keeps the row speed cap: with one row
// worth 0.0005 rad, a 0.0003 correction is admitted and a 0.0008 one refused, whether the
// corrected joint is the jogged one (j0) or a held one (j1 jogged).
TEST_F(LifecycleKernelTest, ALimitCorrectionKeepsTheRowSpeedCap) {
  auto params = jog_params();
  for (auto& prm : params) {
    if (prm.get_name() == "jog_max_speed_rad_s") {
      prm = rclcpp::Parameter("jog_max_speed_rad_s", 0.005);  // 0.0005 rad per 0.1 s row
    } else if (prm.get_name() == "jog_max_step_rad") {
      prm = rclcpp::Parameter("jog_max_step_rad", 0.0045);  // a 0.9 s ramp, within the cap
    }
  }
  JogRig rig("kernel_jog_correction_rate", params);
  ASSERT_TRUE(rig.activate());
  double q0 = -3.0003;
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(q0, 0.5)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(q0, 0.5), feed)) << "the measured pose violates";
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  // Each a session's first step (later ones start at the session's command, no correction).
  const auto restart = [&] {  // Done, then the measured pose stops the robot again
    ASSERT_TRUE(rig.call(rig.stop).value().success);
    EXPECT_FALSE(rig.offer(pair_position_chunk(q0, 0.5), feed));
    ASSERT_TRUE(rig.call(rig.start).value().success);
  };
  // 0.004: the jogged j0's travel from measured, correction included, stays within 0.0045.
  EXPECT_TRUE(rig.jog("j0", 0.004, feed));
  restart();
  EXPECT_TRUE(rig.jog("j1", 0.004, feed));
  restart();
  q0 = -3.0008;
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.jog("j0", 0.004, feed));
  EXPECT_FALSE(rig.jog("j1", 0.004, feed));
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.node->jog_active());
}

// The limit correction never hides a measured contact: the pair touches at |q1| < 0.2, j1
// rests 0.7 mrad under its 0.2005 limit (in contact), and the jog rows (held at the limit)
// would all be clear. The measured pose is checked too, so the step is refused.
TEST_F(LifecycleKernelTest, ALimitCorrectionNeverHidesAMeasuredContact) {
  auto params = jog_params();
  for (auto& prm : params) {
    if (prm.get_name() == "joint_position_min") {
      prm = rclcpp::Parameter("joint_position_min", std::vector<double>{-3.0, 0.2005});
    }
  }
  JogRig rig("kernel_jog_clamp_contact", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.1998)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    feed();
    rig.exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.jog("j1", 0.01, feed)) << "rows from 0.2005 are clear; measured 0.1998 is not";
  EXPECT_FALSE(rig.jog("j0", 0.01, feed));
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.node->jog_active());
}

TEST_F(LifecycleKernelTest, FromAMeasuredContactEveryOpenJogStepIsRefused) {
  JogRig rig("kernel_jog_measured_contact", jog_params());
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.15)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.15), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.jog("j1", 0.05, feed));
  EXPECT_FALSE(rig.jog("j1", -0.05, feed));
  EXPECT_EQ(rig.node->jog_steps_refused(), 2U);
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.node->jog_active());
}

// A jog session is a recovery from a stop: not from a running robot. An unknown joint is
// refused, and a session nobody drives re-latches after jog_idle_timeout_s.
TEST_F(LifecycleKernelTest, AJogNeedsAStopAndAnIdleSessionReLatches) {
  JogRig rig("kernel_jog_idle", jog_params(1.0));
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  const auto refused = rig.call(rig.start);
  ASSERT_TRUE(refused.has_value());
  EXPECT_FALSE(refused->success) << "nothing latched";
  EXPECT_FALSE(rig.node->jog_active());

  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.jog("no_such_joint", 0.01, feed));
  EXPECT_TRUE(rig.node->jog_active());
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(3500);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    rig.exec.spin_some(std::chrono::milliseconds(50));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  EXPECT_TRUE(rig.node->fault_latched()) << "an idle jog session re-latches";
  EXPECT_FALSE(rig.node->jog_active());
}

// ── A log line that is held up (a full pipe) holds up no stop ──────────────
namespace {

std::function<void()> g_on_line;
std::string g_on_line_needle;

void on_line_handler(const rcutils_log_location_t* /*where*/, int /*severity*/,
                     const char* /*name*/, rcutils_time_point_value_t /*stamp*/, const char* format,
                     va_list* /*args*/) {
  if (g_on_line && std::string(format).find(g_on_line_needle) != std::string::npos) {
    std::exchange(g_on_line, nullptr)();
  }
}

// While the kernel is inside its first log line holding `needle`: what has the rest of the
// graph heard by then? `status` is the last one heard, `estop` whether /openral/estop came.
class HeldUpLine {
public:
  explicit HeldUpLine(const std::string& needle)
      : previous_(rcutils_logging_get_output_handler()), graph_("held_up_line"), status_(graph_) {
    rclcpp::QoS qos(rclcpp::KeepLast(10));
    estop_sub_ = graph_.create_subscription<std_msgs::msg::Empty>(
        "/openral/estop", qos, [this](std_msgs::msg::Empty::SharedPtr) { estop = true; });
    exec_.add_node(graph_.get_node_base_interface());
    spin_until(exec_, [this] { return !status_.empty(); });
    g_on_line_needle = needle;
    g_on_line = [this] {
      reached = true;
      spin_until(
          exec_, [this] { return status_.latest().latched && estop; },
          std::chrono::milliseconds(700));
      latched = status_.latest().latched;
    };
    rcutils_logging_set_output_handler(on_line_handler);
  }
  ~HeldUpLine() {
    rcutils_logging_set_output_handler(previous_);
    g_on_line = nullptr;
  }
  HeldUpLine(const HeldUpLine&) = delete;
  HeldUpLine& operator=(const HeldUpLine&) = delete;
  HeldUpLine(HeldUpLine&&) = delete;
  HeldUpLine& operator=(HeldUpLine&&) = delete;

  bool reached{false};
  bool latched{false};
  bool estop{false};

private:
  rcutils_logging_output_handler_t previous_;
  rclcpp::Node graph_;
  StatusSpy status_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr estop_sub_;
  rclcpp::executors::SingleThreadedExecutor exec_;
};

}  // namespace

TEST_F(LifecycleKernelTest, AReportedStopIsLatchedBeforeItsLogLine) {
  JogRig rig("kernel_held_up_report", jog_params());
  ASSERT_TRUE(rig.activate());
  auto held = rig.helper->create_publisher<std_msgs::msg::UInt64>("/openral/stop_held", 10);
  spin_until(rig.exec, [&] { return held->get_subscription_count() > 0; });
  HeldUpLine line("safety.stop_held_reported");
  std_msgs::msg::UInt64 count;
  count.data = std::uint64_t{1} << 62U;
  held->publish(count);
  spin_until(rig.exec, [&] { return line.reached; });
  ASSERT_TRUE(line.reached);
  EXPECT_TRUE(line.latched);
}

TEST_F(LifecycleKernelTest, AStopDuringAJogIsLatchedBeforeTheSessionsLogLine) {
  JogRig rig("kernel_held_up_jog", jog_params());
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  auto estop = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  spin_until(rig.exec, [&] { return estop->get_subscription_count() > 0; });
  HeldUpLine line("safety.jog_ended");
  estop->publish(std_msgs::msg::Empty{});
  spin_until(rig.exec, [&] { return line.reached; });
  ASSERT_TRUE(line.reached);
  EXPECT_TRUE(line.latched);
}

TEST_F(LifecycleKernelTest, AnIdleJogReLatchesAndStopsBeforeItsLogLine) {
  JogRig rig("kernel_held_up_idle", jog_params(1.0));
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  HeldUpLine line("safety.jog_ended");
  spin_until(rig.exec, [&] { return line.reached; }, std::chrono::milliseconds(4000));
  ASSERT_TRUE(line.reached);
  EXPECT_TRUE(line.latched);
  EXPECT_TRUE(line.estop);
}

// A gripper closed on an object measures open of its command. A jog row holds every
// jog_hold_command_joints dof at its last accepted command, not at measured, or the first
// jog step would let go of the object.
TEST_F(LifecycleKernelTest, AJogHoldsTheGripperAtItsLastCommandNotAtMeasured) {
  auto params = jog_params();
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  JogRig rig("kernel_jog_holds_jaw", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };  // jaw blocked at 0
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.offer(pair_position_chunk(0.03, 0.5), feed)) << "the jaw commanded to 0.03";
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    feed();
    rig.exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows[0][0], 0.03) << "row 0 holds the jaw at its command";
  EXPECT_DOUBLE_EQ(rows[1][0], 0.03);
}

// The jaw's command is recorded where it is published, whatever checks ran: with every
// geometric check off, a jog still holds the jaw at its last command, not at measured.
TEST_F(LifecycleKernelTest, AJogHoldsTheGripperCommandWithNoGeometricCheck) {
  auto params = jog_params();
  for (auto& prm : params) {
    if (prm.get_name() == "self_collision_enabled") {
      prm = rclcpp::Parameter("self_collision_enabled", false);
    }
  }
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  JogRig rig("kernel_jog_holds_jaw_no_geom", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };  // jaw blocked at 0
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.offer(pair_position_chunk(0.03, 0.5), feed)) << "the jaw commanded to 0.03";
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    feed();
    rig.exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows[0][0], 0.03) << "held at its command, not at measured 0";
}

// A ramp cut short (an E-stop after row 0) leaves the HAL commanded at the last PLAYED row:
// the next session holds the jaw there, not at the unplayed ramp end (an unramped jump).
TEST_F(LifecycleKernelTest, ACutShortJogRampHoldsTheJawAtTheLastPlayedRow) {
  auto params = jog_params();
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  JogRig rig("kernel_jog_cut_short", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };  // jaw blocked at 0
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.offer(pair_position_chunk(0.03, 0.5), feed)) << "the jaw commanded to 0.03";
  const auto latch = [&] {
    estop_pub->publish(std_msgs::msg::Empty{});
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
      feed();
      rig.exec.spin_some(std::chrono::milliseconds(5));
    }
  };
  latch();
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  ASSERT_TRUE(rig.jog("j0", 0.02, feed));  // rows 0.03, 0.05; the E-stop lands before row 1
  latch();
  ASSERT_TRUE(rig.node->fault_latched());
  rig.feed_for(feed, 300);
  ASSERT_EQ(jog_rows(published).size(), 1U) << "row 1 (0.05) was never played";
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows[0][0], 0.03) << "the jaw's last played command, not 0.05";
  EXPECT_DOUBLE_EQ(rows[1][0], 0.03);
}

// A policy chunk is a future the HAL may not reach (#847 review): a jaw stopped mid-chunk
// (here at 0.01 of a 0.01 -> 0.03 ramp) is held where it is, never sent on to the chunk's
// last row in the jog's first row.
// Any difference counts, a sub-millirad one too: 0.0100 vs 0.0105 is not one target.
TEST_F(LifecycleKernelTest, AJawWhoseRowsDifferByAHairStillHasNoKnownTarget) {
  auto params = jog_params();
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  JogRig rig("kernel_jog_jaw_hair", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0105, 0.5)); };
  rig.feed_for(feed, 100);
  openral_msgs::msg::ActionChunk ramp = pair_position_chunk(0.01, 0.5);
  ramp.horizon = 2;
  ramp.flat = {0.01, 0.5, 0.0105, 0.5};
  ASSERT_TRUE(rig.offer(ramp, feed));
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.jog("j1", 0.01, feed)) << "the jaw's target is 0.0100 or 0.0105";
  EXPECT_FALSE(rig.node->fault_latched());
}

TEST_F(LifecycleKernelTest, AJawWhoseLastChunkMovedHasNoKnownTargetUntilItIsJogged) {
  auto params = jog_params();
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  JogRig rig("kernel_jog_jaw_mid_chunk", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.01, 0.5)); };
  rig.feed_for(feed, 100);
  openral_msgs::msg::ActionChunk ramp = pair_position_chunk(0.01, 0.5);
  ramp.horizon = 3;
  ramp.flat = {0.01, 0.5, 0.02, 0.5, 0.03, 0.5};
  ASSERT_TRUE(rig.offer(ramp, feed)) << "the jaw commanded along 0.01 -> 0.03";
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  // ALOHA executes row 0 (0.01), the MuJoCo twin the last (0.03): the kernel cannot tell
  // which target the HAL holds, so an arm step that would hold the jaw is refused.
  const std::uint64_t refused = rig.node->jog_steps_refused();
  EXPECT_FALSE(rig.jog("j1", 0.01, feed));
  EXPECT_EQ(rig.node->jog_steps_refused(), refused + 1);
  EXPECT_FALSE(rig.node->fault_latched()) << "a refusal never latches";
  // A step of the jaw itself starts where it is measured and leaves it a known command.
  published.clear();
  EXPECT_TRUE(rig.jog("j0", 0.01, feed));
  rig.feed_for(feed, 400);
  const auto jaw = jog_rows(published);
  ASSERT_GE(jaw.size(), 2U);
  EXPECT_DOUBLE_EQ(jaw.front()[0], 0.01) << "where the jaw is, not an unreached row";
  EXPECT_NEAR(jaw.back()[0], 0.02, 1e-12);
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.01, feed)) << "the jaw's target is known again";
  rig.feed_for(feed, 400);
  const auto arm = jog_rows(published);
  ASSERT_GE(arm.size(), 2U);
  EXPECT_NEAR(arm.front()[0], 0.02, 1e-12) << "the jaw held at its played command";
  EXPECT_NEAR(arm.back()[0], 0.02, 1e-12);
}

// A chunk the inactive lifecycle publisher never sent is never a jaw command to hold
// (#877 review): before activation the jaw has no command, so a jog holds it at measured.
TEST_F(LifecycleKernelTest, AnUnpublishedChunkBeforeActivationIsNotAJawCommand) {
  auto params = jog_params();
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  JogRig rig("kernel_jog_inactive_hold", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.configure());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.03, 0.5), feed, 300)) << "inactive: nothing out";
  ASSERT_TRUE(rig.activate());
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  EXPECT_TRUE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_GE(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows.front()[0], 0.0) << "measured, not the never-published 0.03";
}

// A step that reaches the kernel after the idle deadline (before the 1 Hz check) re-latches
// instead of renewing the session, and a foreign id's steps never keep a session open.
TEST_F(LifecycleKernelTest, AnExpiredOrForeignStepNeverRenewsAnIdleJogSession) {
  JogRig rig("kernel_jog_expiry", jog_params(1.0));
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.call(rig.start).value().success);
  // Control: a matching step inside the deadline is admitted and renews it.
  rig.feed_for(feed, 500);
  EXPECT_TRUE(rig.jog("j1", 0.01, feed));
  EXPECT_TRUE(rig.node->jog_active());
  // Foreign steps across the deadline: the session still re-latches.
  openral_msgs::msg::JogStep foreign;
  foreign.session_id = std::string(32, '0');
  foreign.joint = "j1";
  foreign.delta = 0.01;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    rig.step_pub->publish(foreign);
    rig.feed_for(feed, 100);
  }
  EXPECT_TRUE(rig.node->fault_latched()) << "foreign steps never postpone the idle re-latch";
  EXPECT_FALSE(rig.node->jog_active());

  // A matching step late by 0.5 s, processed before the 1 Hz check could: re-latched, not
  // admitted.
  JogRig late("kernel_jog_expiry_late", jog_params(0.3));
  auto late_estop = late.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(late.activate());
  const auto feed2 = [&] { late.js_pub->publish(two_joint_state(0.0, 0.5)); };
  late.feed_for(feed2, 100);
  late_estop->publish(std_msgs::msg::Empty{});
  late.feed_for(feed2, 100);
  ASSERT_TRUE(late.call(late.start).value().success);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));  // nothing spun: no 1 Hz tick
  const std::uint64_t admitted = late.node->jog_steps_admitted();
  EXPECT_FALSE(late.jog("j1", 0.01, feed2));
  EXPECT_EQ(late.node->jog_steps_admitted(), admitted);
  EXPECT_TRUE(late.node->fault_latched()) << "an expired session re-latches, never renews";
  EXPECT_FALSE(late.node->jog_active());
}

// The jog cooldown runs from the newest stop received, even one that arrives already
// latched (#877 review): an old latch past its cooldown does not let a jog clear a fresh stop.
TEST_F(LifecycleKernelTest, ARepeatedEStopRestartsTheJogCooldown) {
  auto params = jog_params();
  for (auto& p : params) {
    if (p.get_name() == "estop_reset_cooldown_s") {
      p = rclcpp::Parameter("estop_reset_cooldown_s", 1.0);
    }
  }
  JogRig rig("kernel_jog_cooldown", params);
  rig.wait_for_cooldown = false;
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 1300);  // the first stop's cooldown has passed
  ASSERT_TRUE(rig.node->fault_latched());
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  const auto early = rig.call(rig.start);
  ASSERT_TRUE(early.has_value());
  EXPECT_FALSE(early->success) << "within the newest stop's cooldown";
  EXPECT_TRUE(rig.node->fault_latched());
  rig.feed_for(feed, 1200);
  EXPECT_TRUE(rig.call(rig.start).value().success);
}

// Within a session, a later step holds the joints at the last played row (their command),
// not at measured (#847 review): a joint that sags under load between steps is not
// re-commanded lower each step, so tracking error never accumulates.
TEST_F(LifecycleKernelTest, ALaterJogStepHoldsTheSessionsLastRowNotASaggedMeasurement) {
  JogRig rig("kernel_jog_session_hold", jog_params());
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  double q0 = 0.0;
  double q1 = 0.5;
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(q0, q1)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  ASSERT_TRUE(rig.jog("j1", 0.01, feed));  // ends commanding (0.0, 0.51)
  rig.wait_played(feed);
  q0 = -0.004;  // both joints settle short of their command
  q1 = 0.506;
  rig.feed_for(feed, 100);
  published.clear();
  ASSERT_TRUE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 400);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 2U);
  EXPECT_DOUBLE_EQ(rows[0][0], 0.0) << "j0 at its command, not the sagged -0.004";
  EXPECT_DOUBLE_EQ(rows[0][1], 0.51) << "the ramp starts at the command: no jump back";
  EXPECT_NEAR(rows[1][1], 0.52, 1e-12);
  // An arm that does not follow (blocked 0.022 short of its 0.52 command): the next step
  // still starts at the command, never jumps to measured (the sim's 0.02 rad row-0 jump).
  rig.wait_played(feed);
  q1 = 0.498;
  rig.feed_for(feed, 100);
  published.clear();
  ASSERT_TRUE(rig.jog("j1", -0.01, feed));
  rig.feed_for(feed, 400);
  const auto back = jog_rows(published);
  ASSERT_EQ(back.size(), 2U);
  EXPECT_DOUBLE_EQ(back[0][1], 0.52) << "row 0 is the HAL's command, not measured 0.498";
  // An arm more than one step behind its command: no further step, either way, so the
  // command never winds up ahead of an arm that does not follow.
  rig.wait_played(feed);
  q1 = 0.45;
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.jog("j1", 0.01, feed)) << "0.51 commanded, 0.06 from measured 0.45";
  EXPECT_FALSE(rig.jog("j1", -0.01, feed));
}

// A refusal is the operator's verdict: a policy chunk dropped while the session is open
// never overwrites it with DROP_JOG_ACTIVE (#847 review).
TEST_F(LifecycleKernelTest, APolicyDropNeverHidesAJogRefusal) {
  JogRig rig("kernel_jog_refusal_stands", jog_params());
  StatusSpy spy(*rig.helper);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.21)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.jog("j1", -0.02, feed)) << "into contact: refused";
  rig.feed_for(feed, 50);
  ASSERT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED);
  EXPECT_EQ(spy.latest().detail.rfind("jog step 1 refused: ", 0), 0U) << spy.latest().detail;
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.5), feed, 300)) << "a policy chunk";
  rig.feed_for(feed, 50);
  EXPECT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED);
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  rig.wait_played(feed);
  rig.feed_for(feed, 50);
  EXPECT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE);
  // Every verdict is published and numbered, admissions in a row included: the console
  // tells its own step's verdict from an earlier one by the number.
  EXPECT_EQ(spy.latest().detail.rfind("jog step 2 admitted: j1", 0), 0U) << spy.latest().detail;
  // The sender's step id is echoed, so it matches its own verdict whatever else was
  // published; an id that is not a short token is dropped, never written into the verdict.
  rig.next_step_id = "a1-b2_c3";
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  rig.wait_played(feed);
  rig.feed_for(feed, 50);
  EXPECT_EQ(spy.latest().detail.rfind("jog step 3 id=a1-b2_c3 admitted: j1", 0), 0U)
      << spy.latest().detail;
  rig.next_step_id = "x admitted: forged";
  EXPECT_FALSE(rig.jog("j1", 0.5, feed)) << "over the step cap";
  rig.feed_for(feed, 50);
  EXPECT_EQ(spy.latest().detail.rfind("jog step 4 refused: ", 0), 0U) << spy.latest().detail;
}

// A session belongs to its opener (#847 review): a second jog_start is refused while it is
// open, a step or "done" with another id is ignored / refused (and keeps nothing alive), and
// an E-STOP still ends it whoever holds it, after which a new opener gets a new id.
TEST_F(LifecycleKernelTest, OnlyTheSessionOpenerStepsOrEndsIt) {
  JogRig rig("kernel_jog_owner", jog_params());
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  const auto latch = [&] {
    estop_pub->publish(std_msgs::msg::Empty{});
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
      feed();
      rig.exec.spin_some(std::chrono::milliseconds(5));
    }
  };
  rig.feed_for(feed, 100);
  latch();
  ASSERT_TRUE(rig.call(rig.start).value().success);
  const std::string owner = rig.session;
  ASSERT_EQ(owner.size(), 32U);
  const auto second = rig.call(rig.start);
  ASSERT_TRUE(second.has_value());
  EXPECT_FALSE(second->success) << "an open session is never handed to a second caller";
  EXPECT_TRUE(second->session_id.empty());
  EXPECT_EQ(rig.session, owner);
  const auto admitted = rig.node->jog_steps_admitted();
  const auto refused = rig.node->jog_steps_refused();
  EXPECT_FALSE(rig.jog("j1", 0.01, feed, std::string("not-the-owner")));
  EXPECT_FALSE(rig.jog("j1", 0.01, feed, std::string("")));
  EXPECT_EQ(rig.node->jog_steps_admitted(), admitted);
  EXPECT_EQ(rig.node->jog_steps_refused(), refused) << "a foreign step is ignored, no verdict";
  const auto foreign_done = rig.call(rig.stop, std::string("not-the-owner"));
  ASSERT_TRUE(foreign_done.has_value());
  EXPECT_FALSE(foreign_done->success);
  EXPECT_TRUE(rig.node->jog_active());
  EXPECT_TRUE(rig.jog("j1", 0.01, feed)) << "the opener still steps";
  latch();  // an E-STOP ends it, whoever holds it
  EXPECT_FALSE(rig.node->jog_active());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_NE(rig.session, owner) << "a new session, a new id";
  EXPECT_FALSE(rig.jog("j1", 0.01, feed, owner)) << "the old id is dead";
  ASSERT_TRUE(rig.call(rig.stop).value().success);
  EXPECT_FALSE(rig.node->jog_active());
  EXPECT_FALSE(rig.node->fault_latched());
}

// An E-stop cancels a ramp's unplayed rows at once: a session opened before the next
// period never plays the earlier session's rows (one row per 1 s here).
TEST_F(LifecycleKernelTest, AnEstopCancelsAQueuedJogRampAcrossSessions) {
  auto params = jog_params();
  for (auto& prm : params) {
    if (prm.get_name() == "jog_control_period_s") {
      prm = rclcpp::Parameter("jog_control_period_s", 0.9);
    } else if (prm.get_name() == "jog_max_speed_rad_s") {
      prm = rclcpp::Parameter("jog_max_speed_rad_s", 0.06);  // rows 0.5, 0.55: row 1 at +0.9 s
    }
  }
  JogRig rig("kernel_jog_estop_cancels", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  const auto latch = [&] {
    estop_pub->publish(std_msgs::msg::Empty{});
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
      feed();
      rig.exec.spin_some(std::chrono::milliseconds(5));
    }
  };
  rig.feed_for(feed, 100);
  latch();
  ASSERT_TRUE(rig.call(rig.start).value().success);
  ASSERT_TRUE(rig.jog("j1", 0.05, feed));
  latch();
  EXPECT_FALSE(rig.node->jog_playing()) << "the E-stop cancelled the rest at once";
  ASSERT_TRUE(rig.call(rig.start).value().success);  // a new session within the period
  rig.feed_for(feed, 1300);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 1U) << "row 1 belonged to the earlier session";
  EXPECT_DOUBLE_EQ(rows[0][1], 0.5);
}

// A gripper-mode command is in the HAL's gripper units: after one, the kernel cannot hold the
// jaw at its command, and measured would loosen a grasp. Every jog step is refused (no
// motion, no latch) until a joint-position command names the jaw again.
TEST_F(LifecycleKernelTest, AfterAGripperModeCommandAJogIsRefused) {
  auto params = jog_params();
  params.emplace_back("jog_hold_command_joints", std::vector<std::string>{"j0"});
  params.emplace_back("gripper_ee_names", std::vector<std::string>{"hand"});
  params.emplace_back("gripper_command_min", std::vector<double>{0.0});
  params.emplace_back("gripper_command_max", std::vector<double>{1.0});
  JogRig rig("kernel_jog_gripper_mode", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.offer(pair_position_chunk(0.03, 0.5), feed));
  openral_msgs::msg::ActionChunk grip;
  grip.control_mode = 10;  // GRIPPER_POSITION
  grip.horizon = 1;
  grip.n_dof = 1;
  grip.flat = {0.8};
  ASSERT_TRUE(rig.offer(grip, feed)) << "a gripper-mode command is accepted";
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    feed();
    rig.exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  EXPECT_FALSE(rig.jog("j1", 0.01, feed)) << "the jaw's command is unknown in joint units";
  rig.feed_for(feed, 100);
  EXPECT_TRUE(published.empty()) << "nothing moves: not the old 0.03, not measured";
  EXPECT_FALSE(rig.node->fault_latched());
  EXPECT_TRUE(rig.node->jog_active());
}

// A jog step whose inputs are unavailable is refused like any other jog verdict, with no
// FailureTrigger (an operator's probe; nothing autonomous reacts). An ordinary candidate
// dropped for the same reason still sends one.
TEST_F(LifecycleKernelTest, AnUnavailableInputJogRefusalSendsNoFailureTrigger) {
  auto params = jog_params();
  params.emplace_back("world_voxel_enabled", true);
  params.emplace_back("world_voxel_deadline_ms", 2000.0);
  params.emplace_back("world_voxel_max_cells", std::int64_t{4096});
  JogRig rig("kernel_jog_unavailable", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  int triggers = 0;
  auto failure_sub = rig.helper->create_subscription<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", rclcpp::QoS(10).reliable(),
      [&](const openral_msgs::msg::FailureTrigger::SharedPtr) { ++triggers; });
  std::vector<std::uint8_t> drops;
  auto status_sub = rig.helper->create_subscription<openral_msgs::msg::SafetyStatus>(
      "/openral/safety_status", rclcpp::QoS(10).reliable().transient_local(),
      [&](const openral_msgs::msg::SafetyStatus::SharedPtr m) { drops.push_back(m->drop_reason); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.5), feed)) << "no world grid: dropped";
  rig.feed_for(feed, 100);
  EXPECT_GE(triggers, 1) << "an ordinary unavailable-input drop sends a FailureTrigger";
  EXPECT_FALSE(rig.node->fault_latched());
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    feed();
    rig.exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  const int triggers_before = triggers;
  const int safe_before = rig.safe_count.load();
  EXPECT_FALSE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 200);
  EXPECT_EQ(triggers, triggers_before) << "a jog refusal sends no FailureTrigger";
  EXPECT_EQ(rig.safe_count.load(), safe_before) << "nothing published";
  ASSERT_FALSE(drops.empty());
  EXPECT_EQ(drops.back(), openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED);
  EXPECT_FALSE(rig.node->fault_latched());
}

// While a session is open, every status is a jog verdict or a stop. A step whose input is missing
// named that input (unlatched) before its refusal, and a reader that took only the first one saw no
// session: it reported the robot as reset.
TEST_F(LifecycleKernelTest, AJogStepWithoutItsInputNeverHidesTheOpenSession) {
  using Status = openral_msgs::msg::SafetyStatus;
  auto params = jog_params();
  params.emplace_back("world_voxel_enabled", true);
  params.emplace_back("world_voxel_deadline_ms", 2000.0);
  params.emplace_back("world_voxel_max_cells", std::int64_t{4096});
  JogRig rig("kernel_jog_unavailable_status", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<Status> all;
  auto sub = rig.helper->create_subscription<Status>(
      "/openral/safety_status", rclcpp::QoS(50).reliable().transient_local(),
      [&](const Status::SharedPtr m) { all.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.5), feed));
  rig.feed_for(feed, 100);
  ASSERT_FALSE(all.empty());
  EXPECT_EQ(all.back().drop_reason, Status::DROP_VOXEL_UNAVAILABLE) << "a policy still reads why";
  estop_pub->publish(std_msgs::msg::Empty{});
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!rig.node->fault_latched() && std::chrono::steady_clock::now() < until) {
    feed();
    rig.exec.spin_some(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(rig.node->fault_latched());
  rig.feed_for(feed, 100);
  all.clear();
  ASSERT_TRUE(rig.call(rig.start).value().success);
  EXPECT_FALSE(rig.jog("j1", 0.01, feed));
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.5), feed));
  EXPECT_FALSE(rig.jog("j1", 0.01, feed));
  rig.feed_for(feed, 200);
  ASSERT_TRUE(rig.node->jog_active());
  int refused = 0;
  for (const Status& m : all) {
    const bool verdict =
        m.drop_reason == Status::DROP_JOG_ACTIVE || m.drop_reason == Status::DROP_JOG_REFUSED;
    EXPECT_TRUE(m.latched || verdict) << static_cast<int>(m.drop_reason) << " " << m.detail;
    refused += m.detail.find("refused: not checkable now: voxel_unavailable") != std::string::npos;
  }
  EXPECT_GE(refused, 2) << "each refusal still names the missing input";
}

// The operator reads each step's verdict on /openral/safety_status: every refusal is
// published (not only the first of a run), and an admitted step never reads DROP_NONE while
// the session is open (that reads as the robot handed back to the policy).
TEST_F(LifecycleKernelTest, EveryJogVerdictIsPublishedAndASessionNeverReadsNominal) {
  JogRig rig("kernel_jog_status", jog_params());
  StatusSpy spy(*rig.helper);
  ASSERT_TRUE(rig.activate());
  double q1 = 0.21;
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, q1)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  rig.feed_for(feed, 100);
  const std::size_t from = spy.size();
  EXPECT_FALSE(rig.jog("j1", -0.02, feed));
  EXPECT_FALSE(rig.jog("j1", -0.02, feed));
  EXPECT_TRUE(rig.jog("j1", 0.02, feed));
  q1 = 0.23;
  rig.feed_for(feed, 200);
  std::size_t refused = 0;
  for (std::size_t i = from; i < spy.size(); ++i) {
    const auto& m = spy.all()[i];
    refused += m.drop_reason == openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED ? 1U : 0U;
    EXPECT_NE(m.drop_reason, openral_msgs::msg::SafetyStatus::DROP_NONE)
        << "a jog session read nominal: " << m.detail;
  }
  EXPECT_EQ(refused, 2U) << "each refusal is published";
  EXPECT_EQ(spy.latest().drop_reason, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE);
}

// A deactivated kernel publishes nothing, so an open session ends latched (the HAL is told
// while the estop publisher is still up), and no session opens on an inactive kernel.
TEST_F(LifecycleKernelTest, DeactivatingTheKernelEndsAJogLatched) {
  JogRig rig("kernel_jog_deactivate", jog_params());
  int estops = 0;
  auto estop_spy = rig.helper->create_subscription<std_msgs::msg::Empty>(
      "/openral/estop", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
      [&](const std_msgs::msg::Empty::SharedPtr) { ++estops; });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.21)); };
  rig.feed_for(feed, 100);
  EXPECT_FALSE(rig.offer(pair_position_chunk(0.0, 0.1), feed));
  ASSERT_TRUE(rig.node->fault_latched());
  ASSERT_TRUE(rig.call(rig.start).value().success);
  rig.feed_for(feed, 200);
  const int estops_before = estops;
  rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "ac");
  rig.node->on_deactivate(active);
  rig.feed_for(feed, 200);
  EXPECT_FALSE(rig.node->jog_active());
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_GT(estops, estops_before) << "the HAL is told to stop";
  const auto refused = rig.call(rig.start);
  ASSERT_TRUE(refused.has_value());
  EXPECT_FALSE(refused->success) << "no session on an inactive kernel";
  rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "in");
  rig.node->on_activate(inactive);  // the rig's teardown deactivates an active node
}

// A jog row commands every dof, and a base column is not a hold on every HAL: a robot with
// base dofs refuses the jog at configure, and so does a hold joint the kernel cannot place.
TEST_F(LifecycleKernelTest, AJogRefusesConfigureOnABaseOrAnUnknownHoldJoint) {
  auto with_base = jog_params();
  with_base.emplace_back("collision_base_dofs", std::vector<std::int64_t>{0});
  JogRig base_rig("kernel_jog_base", with_base);
  EXPECT_FALSE(base_rig.activate());
  auto unknown_hold = jog_params();
  unknown_hold.emplace_back("jog_hold_command_joints", std::vector<std::string>{"no_such_jaw"});
  JogRig hold_rig("kernel_jog_hold_unknown", unknown_hold);
  EXPECT_FALSE(hold_rig.activate());
}

// Every jog bound is refused at configure outside its range, never clamped.
TEST_F(LifecycleKernelTest, JogBoundsOutsideTheirCapsRefuseConfigure) {
  const std::vector<std::pair<std::string, double>> bad = {
      {"jog_max_step_rad", 0.06},     {"jog_max_step_rad", 0.0},
      {"jog_max_speed_rad_s", 0.3},   {"jog_control_period_s", 0.0},
      {"jog_idle_timeout_s", 301.0},  {"jog_max_speed_rad_s", 1e-9},  // too many rows per step
      {"jog_max_speed_rad_s", 0.04},   // 0.05 / 0.04: a ramp over 1 s
      {"jog_control_period_s", 1e-5},  // 0.05 / (0.25 * 1e-5): over 1000 rows
  };
  for (const auto& [name, value] : bad) {
    auto params = jog_params();
    for (auto& p : params) {
      if (p.get_name() == name) {
        p = rclcpp::Parameter(name, value);
      }
    }
    JogRig rig("kernel_jog_bounds", params);
    EXPECT_FALSE(rig.activate()) << name << "=" << value;
  }
  // The ramp cap counts the rows' due times, rounded up to whole periods (#877 review):
  // 0.05 / 0.05 rad/s is 1 s, but at a 0.3 s period the last row is due at 4 * 0.3 = 1.2 s.
  const auto with = [](double speed, double period) {
    auto params = jog_params();
    for (auto& p : params) {
      if (p.get_name() == "jog_max_speed_rad_s") {
        p = rclcpp::Parameter("jog_max_speed_rad_s", speed);
      } else if (p.get_name() == "jog_control_period_s") {
        p = rclcpp::Parameter("jog_control_period_s", period);
      }
    }
    return params;
  };
  JogRig late_row("kernel_jog_ramp_rounded", with(0.05, 0.3));
  EXPECT_FALSE(late_row.activate()) << "the last row is due at 1.2 s";
  JogRig no_headroom("kernel_jog_ramp_exact", with(0.05, 0.25));
  EXPECT_FALSE(no_headroom.activate()) << "due at 1.0 s: no room for timer latency";
}

// An accepted full step plays every row, its last one included: configure leaves headroom
// inside the 1 s cap for ordinary timer latency (#877 review).
TEST_F(LifecycleKernelTest, AnAcceptedFullJogStepPlaysToItsLastRow) {
  auto params = jog_params();
  for (auto& p : params) {
    if (p.get_name() == "jog_max_speed_rad_s") {
      p = rclcpp::Parameter("jog_max_speed_rad_s", 0.06);
    } else if (p.get_name() == "jog_control_period_s") {
      p = rclcpp::Parameter("jog_control_period_s", 0.18);  // 5 rows: the last due at 0.9 s
    }
  }
  JogRig rig("kernel_jog_full_ramp", params);
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  std::vector<openral_msgs::msg::ActionChunk> published;
  auto spy = rig.helper->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/safe_action", rclcpp::QoS(rclcpp::KeepLast(20)).reliable(),
      [&](const openral_msgs::msg::ActionChunk::SharedPtr m) { published.push_back(*m); });
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.call(rig.start).value().success);
  published.clear();
  ASSERT_TRUE(rig.jog("j1", 0.05, feed));
  rig.wait_played(feed);
  rig.feed_for(feed, 300);
  const auto rows = jog_rows(published);
  ASSERT_EQ(rows.size(), 6U);
  EXPECT_NEAR(rows.back()[1], 0.55, 1e-12) << "the full step, not cut at the cap";
}

// Done for a session past its idle deadline (before the 1 Hz check) re-latches; it never
// hands the robot back unlatched (#877 review).
TEST_F(LifecycleKernelTest, ADoneAfterTheIdleDeadlineReLatches) {
  JogRig rig("kernel_jog_done_expired", jog_params(0.3));
  auto estop_pub = rig.helper->create_publisher<std_msgs::msg::Empty>("/openral/estop", 10);
  ASSERT_TRUE(rig.activate());
  const auto feed = [&] { rig.js_pub->publish(two_joint_state(0.0, 0.5)); };
  rig.feed_for(feed, 100);
  estop_pub->publish(std_msgs::msg::Empty{});
  rig.feed_for(feed, 100);
  ASSERT_TRUE(rig.call(rig.start).value().success);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));  // nothing spun: no 1 Hz tick
  const auto done = rig.call(rig.stop);
  ASSERT_TRUE(done.has_value());
  EXPECT_FALSE(done->success) << done->message;
  EXPECT_TRUE(rig.node->fault_latched());
  EXPECT_FALSE(rig.node->jog_active());
}
