// Copyright 2026 OpenRAL Contributors
// SPDX-License-Identifier: Apache-2.0
//
// What the `Recorder` test exemption provider (ADR-0121) saw, shared between the never-installed
// test provider library and the tests that link it.

#ifndef OPENRAL_SAFETY_KERNEL_TEST__RECORDER_LOG_HPP_
#define OPENRAL_SAFETY_KERNEL_TEST__RECORDER_LOG_HPP_

#include <cstddef>
#include <cstdint>

namespace openral_safety_kernel_test {

/// What the `Recorder` test provider saw (exemption_providers_for_test.cpp).
struct RecorderLog {
  int begins{0};
  int ends{0};
  int resets{0};
  int last_reset{-1};
  bool measured{false};
  bool declaration_live{false};
  bool grasp_region{false};
  bool hands{false};
  std::size_t hands_extra{0};  ///< extra fixed jaws in the view's hands (K2's extra links)
  long long region_max_age_ns{0};
  int horizon{0};
  std::size_t n_dof{0};
  double q_last{0.0};
  bool workspace{false};
  unsigned long long grid_seq{0};
  double workspace_period_s{0.0};
  bool stream_fresh{false};
  int voxel_asked{0};
  double hand_speed_mps{0.0};
  double hand_lead_m{0.0};
  int row{0};
  bool cover_ok0{false};  ///< the first tracked view's cover_ok at the last begin_candidate
  int n_tracked{0};
  int hold_asked{0};
  int n_attachments{0};
  int att0_evidence{-1};
  int att0_track_index{-2};
  bool att0_on_hand{false};
  bool static_points_declared{false};
  double att0_bind_low_z{0.0};
  bool attached_model_set{false};
  bool confirmed_fresh0{false};     ///< API v5: the first tracked view's confirmed_fresh
  bool workspace_exempt{false};     ///< API v5: the last voxel query's quoted #349 verdict
  int release_asks{0};              ///< MemoryReleaser: release_payload calls
  int release_fresh{0};             ///< ... that found the binding's memory fresh
  int release_foreign{0};           ///< ... that found another binding's mark (never)
  int release_no_memory{0};         ///< ... with no memory (never)
  int jog_opens{0};                 ///< API v7: jog_session(true) calls
  int jog_closes{0};                ///< ... jog_session(false) calls
  int jog_latching{0};              ///< jog_pair queries of the latching pass
  int jog_measured{0};              ///< ... of a step's measured-pose pass
  int jog_rows{0};                  ///< ... of a step's rows
  int jog_self{0};                  ///< ... that named a self pair
  int jog_peer{0};                  ///< ... that named a peer cell
  std::uint32_t jog_last_step{0};   ///< the highest step_id seen on a row query
  void (*at_unload)(){nullptr};     ///< TolerateEveryPair: called when the kernel lets go of it
  bool jog_refuse_latching{false};  ///< JogRecorder refuses the latching pass (a world trip)
};

}  // namespace openral_safety_kernel_test

extern "C" openral_safety_kernel_test::RecorderLog* osk_test_recorder();

#endif  // OPENRAL_SAFETY_KERNEL_TEST__RECORDER_LOG_HPP_
