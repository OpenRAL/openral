// Copyright 2026 OpenRAL Contributors
// SPDX-License-Identifier: Apache-2.0
//
// ADR-0121 exemption-provider loader, on the real lifecycle kernel. Every refusal must leave the
// kernel configured and exactly as with no provider (fail closed, never a configure failure), and
// be announced in `exemption_provider_status()` (also on /diagnostics). The success path loads a
// real pluginlib class from the never-installed test library, served from a temporary ament
// prefix built here.

#include "openral_safety_kernel/lifecycle_kernel.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include <lifecycle_msgs/msg/state.hpp>
#include <rclcpp/rclcpp.hpp>

#include "provider_test_prefix.hpp"
#include "recorder_log.hpp"

namespace osk = openral_safety_kernel;

namespace {

class ExemptionProviderKernelTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { osk_test::serve_test_providers(); }
  void SetUp() override {
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF", 1);
    rclcpp::init(0, nullptr);
  }
  void TearDown() override { rclcpp::shutdown(); }

  // A 2-link collision model (link names "link0", "link1"), world voxels on, plus the provider
  // parameters under test.
  static rclcpp::NodeOptions options(const std::string& provider, const std::string& hal_mode,
                                     const std::vector<std::string>& links) {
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
        {"collision_joint_kind", std::vector<std::int64_t>{1, 1}},
        {"collision_dof_index", std::vector<std::int64_t>{0, 1}},
        {"collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0.3, 0, 0, 0}},
        {"collision_axis", std::vector<double>{0, 0, 1, 0, 1, 0}},
        {"collision_capsule_link", std::vector<std::int64_t>{0, 1}},
        {"collision_capsule_radius", std::vector<double>{0.05, 0.05}},
        {"collision_capsule_half_length", std::vector<double>{0.15, 0.15}},
        {"collision_capsule_origin_xyzrpy",
         std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {"collision_allowed_pairs", std::vector<std::int64_t>{0, 1}},
        {"collision_link_names", std::vector<std::string>{"link0", "link1"}},
        {"hal_mode", hal_mode},
        {"exemption_provider", provider},
        {"exemption_provider_links", links},
    });
    return opts;
  }

  static std::shared_ptr<osk::SafetyKernelLifecycleNode> configured(const std::string& name,
                                                                    const rclcpp::NodeOptions& o) {
    auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(name, o);
    const rclcpp_lifecycle::State unconf(lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED,
                                         "unconfigured");
    EXPECT_EQ(node->on_configure(unconf), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS)
        << "a provider refusal must never fail configure";
    return node;
  }

  static std::string cls(const char* c) { return osk_test::test_provider(c); }
};

bool starts_with(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

}  // namespace

TEST_F(ExemptionProviderKernelTest, NoProviderByDefault) {
  auto node = configured("osk_prov_none", options("", "sim", {}));
  EXPECT_FALSE(node->exemption_provider_loaded());
  EXPECT_EQ(node->exemption_provider_status(), "none");
}

TEST_F(ExemptionProviderKernelTest, LoadsARealPluginInSimWithAValidMask) {
  auto node = configured("osk_prov_ok", options(cls("TolerateEveryPair"), "sim", {"link1"}));
  EXPECT_TRUE(node->exemption_provider_loaded());
  EXPECT_EQ(node->exemption_provider_status(), "loaded: tolerate-every-pair/1");
  const rclcpp_lifecycle::State inactive(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE,
                                         "inactive");
  EXPECT_EQ(node->on_cleanup(inactive), osk::SafetyKernelLifecycleNode::CallbackReturn::SUCCESS);
  EXPECT_FALSE(node->exemption_provider_loaded()) << "cleanup unloads the provider";
  EXPECT_EQ(node->exemption_provider_status(), "none");
}

// A kernel that dies while it cleans up has not ended cleanly: its stop record still says so when
// the provider goes, and says "clear" only after that.
TEST_F(ExemptionProviderKernelTest, TheStopRecordSaysClearOnlyAfterTheCleanup) {
  static std::string path;
  static std::string at_unload;
  const auto read = [] {
    std::ifstream in(path, std::ios::binary);
    return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  };
  path = ::testing::TempDir() + "provider_stop_record_" + std::to_string(::getpid());
  std::string error;
  {
    osk::StopRecord last;
    ASSERT_TRUE(last.open(path, error)) << error;
    ASSERT_TRUE(last.mark_clear());
  }
  const std::string clear = read();
  auto opts = options(cls("TolerateEveryPair"), "sim", {"link1"});
  opts.append_parameter_override("stop_record_file", path);
  auto node = configured("osk_prov_stop_record", opts);
  ASSERT_TRUE(node->exemption_provider_loaded());
  ASSERT_FALSE(node->fault_latched());
  osk_test_recorder()->at_unload = [] {
    std::ifstream in(path, std::ios::binary);
    at_unload.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  };
  node->on_cleanup(
      rclcpp_lifecycle::State(lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE, "inactive"));
  osk_test_recorder()->at_unload = nullptr;
  EXPECT_NE(at_unload.find(" running"), std::string::npos) << at_unload;
  EXPECT_EQ(read(), clear);
  std::filesystem::remove(path);
}

TEST_F(ExemptionProviderKernelTest, OffSimIsRefusedWhateverTheProvider) {
  for (const char* mode : {"real", "", "SIM", "sim "}) {
    auto node = configured(std::string("osk_prov_real_") + std::to_string(std::string(mode).size()),
                           options(cls("TolerateEveryPair"), mode, {"link1"}));
    EXPECT_FALSE(node->exemption_provider_loaded()) << "hal_mode '" << mode << "'";
    EXPECT_TRUE(starts_with(node->exemption_provider_status(), "refused: sim only"))
        << node->exemption_provider_status();
  }
}

TEST_F(ExemptionProviderKernelTest, AnEmptyOrUnknownMaskIsRefused) {
  auto empty = configured("osk_prov_nolinks", options(cls("TolerateEveryPair"), "sim", {}));
  EXPECT_FALSE(empty->exemption_provider_loaded());
  EXPECT_TRUE(starts_with(empty->exemption_provider_status(), "refused: exemption_provider_links"))
      << empty->exemption_provider_status();
  auto unknown =
      configured("osk_prov_badlink", options(cls("TolerateEveryPair"), "sim", {"link1", "arm9"}));
  EXPECT_FALSE(unknown->exemption_provider_loaded());
  EXPECT_NE(unknown->exemption_provider_status().find("unknown link: arm9"), std::string::npos)
      << unknown->exemption_provider_status();
}

TEST_F(ExemptionProviderKernelTest, AMissingPluginIsRefused) {
  auto node = configured("osk_prov_missing", options(cls("NoSuchProvider"), "sim", {"link1"}));
  EXPECT_FALSE(node->exemption_provider_loaded());
  EXPECT_TRUE(starts_with(node->exemption_provider_status(), "refused: load failed"))
      << node->exemption_provider_status();
}

TEST_F(ExemptionProviderKernelTest, AnApiVersionMismatchIsRefused) {
  auto node = configured("osk_prov_api", options(cls("WrongApiVersion"), "sim", {"link1"}));
  EXPECT_FALSE(node->exemption_provider_loaded());
  EXPECT_TRUE(starts_with(node->exemption_provider_status(), "refused: api_version"))
      << node->exemption_provider_status();
}

TEST_F(ExemptionProviderKernelTest, AnApiV4ProviderIsRefused) {
  // API v5 quotes the kernel's own #349 verdict, freshness and release memory; a provider built
  // against v4 re-derives them and is refused with the typed log path.
  ASSERT_EQ(osk::kExemptionProviderApiVersion, 7U);
  auto node = configured("osk_prov_api_v4", options(cls("ApiV4"), "sim", {"link1"}));
  EXPECT_FALSE(node->exemption_provider_loaded());
  EXPECT_EQ(node->exemption_provider_status(), "refused: api_version 4 != 7");
}

TEST_F(ExemptionProviderKernelTest, AnUnsoundWorkspaceContactConfigIsRefused) {
  auto unsound =
      configured("osk_prov_ws_unsound", options(cls("UnsoundWorkspaceConfig"), "sim", {"link1"}));
  EXPECT_FALSE(unsound->exemption_provider_loaded());
  EXPECT_TRUE(starts_with(unsound->exemption_provider_status(),
                          "refused: workspace_contact_config needs a finite max_speed_mps"))
      << unsound->exemption_provider_status();
  auto brake =
      configured("osk_prov_ws_brake", options(cls("BrakeWithoutContact"), "sim", {"link1"}));
  EXPECT_FALSE(brake->exemption_provider_loaded());
  EXPECT_EQ(brake->exemption_provider_status(),
            "refused: workspace_contact_config: the brake requires the workspace-contact rule");
}

TEST_F(ExemptionProviderKernelTest, AProviderThatDeclinesOrThrowsIsRefused) {
  auto declines = configured("osk_prov_declines", options(cls("Declines"), "sim", {"link1"}));
  EXPECT_FALSE(declines->exemption_provider_loaded());
  EXPECT_EQ(declines->exemption_provider_status(), "refused: initialize declined");
  auto throws = configured("osk_prov_throws", options(cls("Throws"), "sim", {"link1"}));
  EXPECT_FALSE(throws->exemption_provider_loaded());
  EXPECT_TRUE(starts_with(throws->exemption_provider_status(), "refused: initialize threw"))
      << throws->exemption_provider_status();
}

TEST_F(ExemptionProviderKernelTest, TheProvidersHandsCarryTheExtraFixedJaws) {
  // ADR-0121: K2 lives in the provider, so the open kernel resolves the extra fixed jaws (hand
  // geometry: SO-101's fixed jaw) only for the provider's hands: the finger link1 plus link0 as
  // a fixed jaw.
  auto opts = options(cls("Recorder"), "sim", {"link1"});
  auto params = opts.parameter_overrides();
  params.emplace_back("grasp_allowance_enabled", true);
  params.emplace_back("grasp_contact_links", std::vector<std::string>{"link1"});
  params.emplace_back("tracked_grasp_extra_contact_links", std::vector<std::string>{"link0"});
  opts.parameter_overrides(params);
  auto node = configured("osk_prov_extra_jaw", opts);
  ASSERT_TRUE(node->exemption_provider_loaded()) << node->exemption_provider_status();
  EXPECT_EQ(node->exemption_provider_extra_jaws(), 1U);
}

// The parameter guard (real-robot DDS confinement) refuses changes once the node has left
// UNCONFIGURED. The real state machine runs on_configure in CONFIGURING, which is where a
// provider declares its own parameters: a declaration adds a parameter, it cannot relax one, and
// refusing it silently unloaded the provider ("refused: initialize threw").
TEST_F(ExemptionProviderKernelTest, AProviderDeclaresItsParametersUnderTheRealStateMachine) {
  auto node = std::make_shared<osk::SafetyKernelLifecycleNode>(
      "osk_prov_declares", options(cls("DeclaresAParameter"), "sim", {"link1"}));
  ASSERT_EQ(node->configure().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  EXPECT_TRUE(node->exemption_provider_loaded()) << node->exemption_provider_status();
  ASSERT_TRUE(node->has_parameter("declares_a_parameter.gain"));
  // Declared is not mutable: changing it afterwards is refused like any other parameter.
  EXPECT_FALSE(node->set_parameter(rclcpp::Parameter("declares_a_parameter.gain", 9.0)).successful);
  EXPECT_DOUBLE_EQ(node->get_parameter("declares_a_parameter.gain").as_double(), 1.0);
  node->shutdown();
}
