#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <unordered_set>
#include <pcl/kdtree/kdtree_flann.h>
//
// Created by xiang on 25-4-21.
//

#include "core/loop_closing/loop_closing.h"
#include <chrono>
#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/pointcloud_utils.h"

#include <pcl/common/transforms.h>
#include <pcl/common/point_tests.h>
#include <pcl/registration/ndt.h>

#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/edge_se3_height_prior.h"
#include "core/types/vertex_se3.h"
#include "io/yaml_io.h"

namespace lightning {

namespace {
// Shared diagnostic budget; never gates algorithm work.
bool LoopDiagnosticLine(const LoopClosing* owner, size_t current, size_t site) {
    static thread_local const LoopClosing* previous_owner = nullptr;
    static thread_local size_t last = 0, lines = 0;
    if (owner != previous_owner) { previous_owner = owner; last = 0; lines = 0; }
    if ((current / 5) % 3 != site) return false;
    if (lines >= 199 || (lines && current < last + 5)) return false;
    last = current;
    ++lines;
    return true;
}

std::string PendingMiss(const LoopCandidate& candidate, const std::vector<LoopCandidate>& pending,
                        const std::vector<Keyframe::Ptr>& keyframes, const std::vector<double>& arc) {
    const LoopCandidate* best = nullptr;
    double best_rotation = std::numeric_limits<double>::infinity(), best_translation = 0;
    for (const auto& prev : pending) {
        const int gap = std::abs(int(prev.idx2_) - int(candidate.idx2_));
        if (gap < 2 || gap > 40 || std::abs(int(prev.idx1_) - int(candidate.idx1_)) > 40 ||
            arc[std::max(prev.idx2_, candidate.idx2_)] - arc[std::min(prev.idx2_, candidate.idx2_)] < 2.0)
            continue;
        const SE3 recent = keyframes[prev.idx2_]->GetLIOPose().inverse() * keyframes[candidate.idx2_]->GetLIOPose();
        const SE3 history = keyframes[candidate.idx1_]->GetLIOPose().inverse() * keyframes[prev.idx1_]->GetLIOPose();
        const SE3 cycle = prev.Tij_ * recent * candidate.Tij_.inverse() * history;
        const double rotation = cycle.so3().log().norm() * 180.0 / M_PI;
        if (!best || rotation < best_rotation || (rotation == best_rotation && prev.idx2_ > best->idx2_)) {
            best = &prev; best_rotation = rotation; best_translation = cycle.translation().norm();
        }
    }
    if (!best) return "no_window_pair";
    std::ostringstream message;
    message << "best_prev=" << best->idx1_ << "->" << best->idx2_
            << " ct=" << best_translation << " cr=" << best_rotation;
    return message.str();
}

bool FiniteCloud(PointCloudType& cloud) {
    cloud.erase(std::remove_if(cloud.begin(), cloud.end(), [](const PointType& p) {
        return !pcl::isFinite(p);
    }), cloud.end());
    return !cloud.empty();
}
}  // namespace

LoopClosing::~LoopClosing() {
    if (options_.online_mode_) {
        kf_thread_.Quit();
    }
    LogLoopStats();
    LOG(INFO) << "anchor_bev_fallback triggered=" << anchor_bev_fallback_triggers_
              << " replaced=" << anchor_bev_fallback_replacements_;
}

void LoopClosing::Init(const std::string yaml_path) {
    /// setup miao
    miao::OptimizerConfig config(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                 miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
    config.incremental_mode_ = true;
    config.parallel_ = false;
    optimizer_ = miao::SetupOptimizer<6, 3>(config);

    info_motion_.setIdentity();
    info_motion_.block<3, 3>(0, 0) =
        Mat3d::Identity() * 1.0 / (options_.motion_trans_noise_ * options_.motion_trans_noise_);
    info_motion_.block<3, 3>(3, 3) =
        Mat3d::Identity() * 1.0 / (options_.motion_rot_noise_ * options_.motion_rot_noise_);

    info_loops_.setIdentity();
    info_loops_.block<3, 3>(0, 0) = Mat3d::Identity() * 1.0 / (options_.loop_trans_noise_ * options_.loop_trans_noise_);
    info_loops_.block<3, 3>(3, 3) = Mat3d::Identity() * 1.0 / (options_.loop_rot_noise_ * options_.loop_rot_noise_);

    if (!yaml_path.empty()) {
        YAML_IO yaml(yaml_path);
        const auto cfg = YAML::LoadFile(yaml_path)["loop_closing"];
        options_.local_submaps_ = cfg["local_submaps"].as<bool>(true);
        options_.finish_revisit_ = cfg["finish_revisit"].as<bool>(true);
        options_.on_demand_ = cfg["on_demand"].as<bool>(true);
        options_.min_overlap_ = cfg["min_overlap"].as<double>(0.35);
        options_.loop_chi2_ = cfg["loop_chi2"].as<double>(12.592);
        if (!(options_.min_overlap_ >= 0 && options_.min_overlap_ <= 1 &&
              options_.loop_chi2_ > 0 && std::isfinite(options_.loop_chi2_))) {
            throw std::invalid_argument("Invalid loop closure gate");
        }
        // EdgeSE3 uses quaternion imaginary parts (half-angle) for rotation.
        info_motion_.bottomRightCorner<3, 3>() *= 4;
        info_loops_.bottomRightCorner<3, 3>() *= 4;
        options_.rk_loop_th_ = std::sqrt(options_.loop_chi2_);

        options_.loop_kf_gap_ = yaml.GetValue<int>("loop_closing", "loop_kf_gap");
        options_.loop_retry_kf_gap_ =
            cfg["loop_retry_kf_gap"].as<int>(5);
        if (options_.loop_retry_kf_gap_ < 1) throw std::invalid_argument("loop_retry_kf_gap must be positive");
        options_.min_id_interval_ = yaml.GetValue<int>("loop_closing", "min_id_interval");
        options_.closest_id_th_ = yaml.GetValue<int>("loop_closing", "closest_id_th");
        options_.max_range_ = yaml.GetValue<double>("loop_closing", "max_range");
        options_.ndt_score_th_ = yaml.GetValue<double>("loop_closing", "ndt_score_th");
        options_.with_height_ = yaml.GetValue<bool>("loop_closing", "with_height");
        options_.optimize_on_every_keyframe_ =
            cfg["optimize_on_every_keyframe"].as<bool>(true);
    }

    if (options_.online_mode_) {
        LOG(INFO) << "loop closing module is running in online mode";
        kf_thread_.SetProcFunc([this](Keyframe::Ptr kf) {
            static thread_local const int priority = ::nice(5);
            (void)priority;
            HandleKF(kf);
        });
        kf_thread_.SetName("handle loop closure");
        kf_thread_.SetMaxSize(std::numeric_limits<size_t>::max());
        kf_thread_.Start();
    }
}

void LoopClosing::AddKF(Keyframe::Ptr kf) {
    if (options_.online_mode_) {
        kf_thread_.AddMessage(kf);
    } else {
        HandleKF(kf);
    }
}

void LoopClosing::HandleKF(Keyframe::Ptr kf) {
    if (kf == last_kf_) {
        return;
    }

    // A pending keyframe may have been created before the preceding solve finished.
    if (last_kf_) {
        kf->SetOptPose(last_kf_->GetOptPose() * (last_kf_->GetLIOPose().inverse() * kf->GetLIOPose()));
    }
    cur_kf_ = kf;
    arc_.push_back(last_kf_ ? arc_.back() + (kf->GetLIOPose().translation() -
                                            last_kf_->GetLIOPose().translation()).norm() : 0.0);
    all_keyframes_.emplace_back(kf);

    // 检测回环候选
    DetectLoopCandidates();

    if (options_.verbose_) {
        LOG(INFO) << "lc: get kf " << cur_kf_->GetID() << " candi: " << candidates_.size();
    }

    // 计算回环位姿
    ComputeLoopCandidates();

    // 位姿图优化
    AppendOdometry();
    PoseOptimization();

    last_kf_ = kf;
}

void LoopClosing::FinishPending() {
    WaitUntilIdle();
    if (!cur_kf_ || cur_kf_ == finalized_ || !options_.finish_revisit_) return;
    candidates_.clear();
    if (last_attempt_kf_ != cur_kf_) {
        DetectLoopCandidates(true);
        ComputeLoopCandidates(true);
    }
    // At shutdown there may be no later query to corroborate a recent revisit.
    // Use a disjoint scan window and its own odometry prior for confirmation.
    if (candidates_.empty() && !pending_.empty() && pending_.back().idx2_ == cur_kf_->GetID()) {
        const auto& last = pending_.back();
        for (int back : {3, 4}) {
            const int j = static_cast<int>(last.idx2_) - back;
            const int i = static_cast<int>(last.idx1_);
            if (j - i < std::max(45, options_.closest_id_th_) || arc_[j] - arc_[i] < 100.0) continue;
            LoopCandidate check(i, j);
            check.Tij_ = all_keyframes_[i]->GetOptPose().inverse() * all_keyframes_[j]->GetOptPose();
            ComputeForCandidate(check);
            if (check.consistent_ && Compatible(check, last)) {
                candidates_.push_back(check);
                candidates_.push_back(last);
                ClearConsumedPending(last.idx2_, check.idx2_);
                break;
            }
        }
    }
    PoseOptimization(true);
    LogLoopStats();
    finalized_ = cur_kf_;
}

void LoopClosing::DetectLoopCandidates(bool final) {
    candidates_.clear();
    anchors_.clear();
    const int current = cur_kf_->GetID();
    if (!final && last_attempt_kf_ && current - int(last_attempt_kf_->GetID()) < options_.loop_retry_kf_gap_) return;
    const bool cooling = !final && last_loop_kf_ && current - int(last_loop_kf_->GetID()) <= options_.loop_kf_gap_;
    const auto origin = cur_kf_->GetOptPose().translation();
    std::vector<std::pair<double, int>> nearby;
    for (int id = 0; id <= current - std::max(45, options_.closest_id_th_); ++id) {
        if (arc_[current] - arc_[id] < 100.0) break;
        const Vec3d d = all_keyframes_[id]->GetOptPose().translation() - origin;
        const double distance = d.head<2>().norm();
        if (distance >= options_.max_range_) continue;
        if (cooling && (!options_.finish_revisit_ || distance > 10.0 || current - id < 2 * options_.closest_id_th_)) continue;
        nearby.emplace_back(distance, id);
    }
    std::sort(nearby.begin(), nearby.end());
    const size_t limit = options_.online_mode_ ? 8 : 2;
    if (nearby.size() > limit) nearby.resize(limit);
    std::optional<LoopCandidate> best;
    std::optional<LoopCandidate> backup;
    size_t best_rank = 0;
    for (size_t rank = 0; rank < nearby.size(); ++rank) {
        const int id = nearby[rank].second;
        LoopCandidate candidate(id, current);
        candidate.Tij_ = all_keyframes_[id]->GetOptPose().inverse() * cur_kf_->GetOptPose();
        ComputeForCandidate(candidate, options_.online_mode_ && rank >= 2);
        if (candidate.ndt_score_ <= options_.ndt_score_th_ || !candidate.consistent_) continue;
        if (!best || candidate.ndt_score_ > best->ndt_score_ ||
            (candidate.ndt_score_ == best->ndt_score_ && candidate.overlap_ > best->overlap_)) {
            if (!options_.online_mode_) backup = best;
            best = candidate;
            best_rank = rank;
        } else if (!options_.online_mode_) {
            backup = candidate;
        }
    }
    if (best) {
        candidates_.push_back(*best);
        if (backup) candidates_.push_back(*backup);
        if (LoopDiagnosticLine(this, current, 0)) {
            std::ostringstream message;
            message << "Loop cand " << current << " primary=" << best->idx1_ << " score=" << best->ndt_score_
                    << " cov=" << best->forward_overlap_ << "/" << best->reverse_overlap_ << " rank=" << best_rank;
            if (backup) message << " backup=" << backup->idx1_ << "/" << backup->ndt_score_;
            LOG(INFO) << message.str();
        }
    }
    last_attempt_kf_ = cur_kf_;
    LOG(INFO) << "Loop search " << current << " final=" << final << " cooling=" << cooling
              << " candidates=" << candidates_.size();
}

void LoopClosing::ComputeLoopCandidates(bool final) {
    if (candidates_.empty()) {
        return;
    }

    // 执行计算
    std::for_each(candidates_.begin(), candidates_.end(), [this](LoopCandidate& c) {
        if (!c.registered_) ComputeForCandidate(c);
    });
    // 保存成功的候选
    std::vector<LoopCandidate> succ_candidates;
    for (const auto& lc : candidates_) {
        if (lc.ndt_score_ > options_.ndt_score_th_ && lc.consistent_) {
            succ_candidates.emplace_back(lc);
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "success: " << succ_candidates.size() << "/" << candidates_.size();
    }

    candidates_.clear();
    if (succ_candidates.empty()) return;
    const auto& primary = succ_candidates.front();
    bool confirmed = Confirm(primary);
    if (!confirmed && !options_.online_mode_ && succ_candidates.size() > 1 &&
        succ_candidates[1].idx1_ != primary.idx1_ && succ_candidates[1].idx2_ == primary.idx2_) {
        ++offline_top2_attempts_;
        confirmed = Confirm(succ_candidates[1]);
        if (confirmed) {
            offline_backups_.push_back(succ_candidates[1]);
            LOG(INFO) << "Loop Top2 backup " << succ_candidates[1].idx1_ << "->" << primary.idx2_;
        }
    }
    if (!confirmed && primary.ndt_score_ >= 1.4 && primary.Tij_.translation().norm() > 6.0 &&
        std::any_of(edge_loops_.begin(), edge_loops_.end(), [](const auto& e) { return e->Level() == 0; })) {
        const auto& history = all_keyframes_[primary.idx1_];
        LoopCandidate retry(primary.idx1_, primary.idx2_);
        retry.Tij_ = history->GetOptPose().inverse() * all_keyframes_[primary.idx2_]->GetOptPose();
        const SE3 prior = history->GetLIOPose() * retry.Tij_;
        if ((prior.translation() - history->GetLIOPose().translation()).head<2>().norm() <= 6.0) {
            // Keep the registered retry separate from the original primary.
            retry.Tij_.translation().setZero();
            const SE3 seed = retry.Tij_;
            const double missing = std::numeric_limits<double>::quiet_NaN();
            retry.ndt_score_ = retry.reverse_overlap_ = missing;
            ComputeForCandidate(retry, true);
            const bool ndt_measured = !std::isnan(retry.ndt_score_);
            const bool overlap_measured = !std::isnan(retry.reverse_overlap_);
            const bool refined = retry.registered_ || overlap_measured || seed.matrix() != retry.Tij_.matrix();
            const bool ndt_pass = retry.ndt_score_ > options_.ndt_score_th_;
            const bool eligible = retry.consistent_ && ndt_pass;
            Q4bConfirmation diagnostic;
            bool cached = false;
            if (eligible) {
                confirmed = Confirm(retry, &diagnostic, final);
                if (!confirmed && !final &&
                    std::none_of(edge_loops_.begin(), edge_loops_.end(), [&](const auto& edge) {
                        return edge->Level() == 0 && size_t(edge->GetVertex(1)->GetId()) == retry.idx2_;
                    })) {
                    q4b_pending_.erase(std::remove_if(q4b_pending_.begin(), q4b_pending_.end(), [&](const auto& other) {
                        return other.idx2_ == retry.idx2_;
                    }), q4b_pending_.end());
                    q4b_pending_.push_back(retry);
                    cached = true;
                }
            }
            const auto number = [](double value) {
                if (!std::isfinite(value)) return std::string("NA");
                std::ostringstream out;
                out << value;
                return out.str();
            };
            LOG(INFO) << "Q4b " << retry.idx1_ << "->" << retry.idx2_
                      << " refine=" << (refined ? "pass" : ndt_measured ? "no_output_observed" : "not_measured")
                      << " consistent=" << (overlap_measured ? (retry.consistent_ ? "pass" : "fail") : "not_measured")
                      << " ndt=" << (ndt_measured ? (ndt_pass ? "pass" : "fail") : "not_measured")
                      << " rev_overlap=" << (overlap_measured ? (retry.reverse_overlap_ >= 0.05 ? "pass" : "fail")
                                                               : "not_measured")
                      << " reverse_value=" << number(retry.reverse_overlap_)
                      << " pair_rev_overlap=" << (eligible ? diagnostic.reverse : "not_run")
                      << " cached=" << (cached ? "yes" : "no")
                      << " confirmed=" << (eligible ? (confirmed ? "pass" : "fail") : "not_run")
                      << " ndt_score=" << number(retry.ndt_score_)
                      << " Tij_norm3d=" << number(refined ? retry.Tij_.translation().norm() : missing)
                      << " best_cycle_t=" << number(diagnostic.cycle ? diagnostic.cycle->trans : missing)
                      << " best_cycle_r=" << number(diagnostic.cycle ? diagnostic.cycle->deg : missing)
                      << " pool=" << (diagnostic.pool ? diagnostic.pool : "NA")
                      << " edge=" << (diagnostic.pool ? std::to_string(diagnostic.idx1) + "->" +
                                                        std::to_string(diagnostic.idx2) : "NA");
        }
    }
    if (!options_.online_mode_) {
        pending_.erase(std::remove_if(pending_.begin(), pending_.end(), [&](const LoopCandidate& c) {
            return c.idx2_ == primary.idx2_;
        }), pending_.end());
    }
    if (!confirmed) pending_.push_back(primary);
}

bool LoopClosing::Compatible(const LoopCandidate& a, const LoopCandidate& b, CycleError* error) const {
    const int gap = std::abs(int(a.idx2_) - int(b.idx2_));
    if (gap < 2 || gap > 40 || std::abs(int(a.idx1_) - int(b.idx1_)) > 40) return false;
    const auto motion = [this](size_t i, size_t j) {
        return all_keyframes_[i]->GetLIOPose().inverse() * all_keyframes_[j]->GetLIOPose();
    };
    const SE3 recent = motion(a.idx2_, b.idx2_);
    if (arc_[std::max(a.idx2_, b.idx2_)] - arc_[std::min(a.idx2_, b.idx2_)] < 2.0) return false;
    const SE3 history = motion(b.idx1_, a.idx1_);
    const SE3 cycle = a.Tij_ * recent * b.Tij_.inverse() * history;
    const double length = arc_[std::max(a.idx2_, b.idx2_)] - arc_[std::min(a.idx2_, b.idx2_)] +
                          arc_[std::max(a.idx1_, b.idx1_)] - arc_[std::min(a.idx1_, b.idx1_)];
    const bool compatible = cycle.translation().norm() <= std::max(1.2, 0.03 * length) &&
                            cycle.so3().log().norm() <= 3.0 * M_PI / 180.0;
    if (compatible && error) {
        error->trans = cycle.translation().norm();
        error->deg = cycle.so3().log().norm() * 180.0 / M_PI;
    }
    if (compatible && options_.online_mode_ &&
        std::none_of(edge_loops_.begin(), edge_loops_.end(), [](const auto& e) { return e->Level() == 0; })) {
        if (a.forward_overlap_ < 0.70 || b.forward_overlap_ < 0.70) {
            LOG(INFO) << "init_cov70 reject " << a.idx2_ << " " << b.idx2_;
            return false;
        }
        const auto raw_angle = [&](const LoopCandidate& c) {
            return (c.Tij_.inverse() * motion(c.idx1_, c.idx2_)).so3().log().norm();
        };
        constexpr double limit = 20.0 * M_PI / 180.0;
        if (raw_angle(a) > limit || raw_angle(b) > limit) {
            LOG(INFO) << "init_rot20 reject " << a.idx2_ << " " << b.idx2_;
            return false;
        }
    }
    return compatible;
}

Mat4f LoopClosing::CoarseAlignBEV(const PointCloudType& target, const PointCloudType& source,
                                 const Mat4f& seed) const {
    constexpr double resolution = 0.8;
    const auto cell = [](double x, double y) {
        const auto ix = static_cast<int64_t>(std::floor(x / resolution));
        const auto iy = static_cast<int64_t>(std::floor(y / resolution));
        return (static_cast<uint64_t>(ix) << 32) | static_cast<uint32_t>(iy);
    };
    std::unordered_set<uint64_t> occupied;
    occupied.reserve(target.size());
    for (const auto& point : target) occupied.insert(cell(point.x, point.y));
    const size_t source_stride = std::max<size_t>(1, source.size() / 1800);
    struct Sample { double x; double y; };
    std::vector<Sample> samples;
    samples.reserve(source.size() / source_stride + 1);
    for (size_t i = 0; i < source.size(); i += source_stride) samples.push_back({source[i].x, source[i].y});
    const double seed_yaw = std::atan2(seed(1, 0), seed(0, 0));
    const double seed_x = seed(0, 3), seed_y = seed(1, 3);
    double best_x = seed_x, best_y = seed_y, best_yaw = seed_yaw;
    double best_score = -1.0;
    const auto search = [&](double center_x, double center_y, double center_yaw, double xy_radius,
                            double xy_step, double yaw_radius, double yaw_step, double& out_x,
                            double& out_y, double& out_yaw, double& out_score) {
        out_score = -1.0;
        const int xy_count = static_cast<int>(std::round(xy_radius / xy_step));
        const int yaw_count = static_cast<int>(std::round(yaw_radius / yaw_step));
        for (int yi = -yaw_count; yi <= yaw_count; ++yi) {
            const double yaw = center_yaw + yi * yaw_step;
            const double c = std::cos(yaw), s = std::sin(yaw);
            for (int xi = -xy_count; xi <= xy_count; ++xi) {
                for (int yj = -xy_count; yj <= xy_count; ++yj) {
                    const double tx = center_x + xi * xy_step, ty = center_y + yj * xy_step;
                    size_t hits = 0;
                    for (const auto& point : samples) {
                        if (occupied.find(cell(c * point.x - s * point.y + tx,
                                                   s * point.x + c * point.y + ty)) != occupied.end()) ++hits;
                    }
                    const double score = static_cast<double>(hits) / std::max<size_t>(1, samples.size());
                    if (score > out_score) {
                        out_score = score; out_x = tx; out_y = ty; out_yaw = yaw;
                    }
                }
            }
        }
    };
    search(seed_x, seed_y, seed_yaw, 12.0, 2.0, 30.0 * M_PI / 180.0, 5.0 * M_PI / 180.0,
           best_x, best_y, best_yaw, best_score);
    double refined_x = best_x, refined_y = best_y, refined_yaw = best_yaw, refined_score = best_score;
    search(best_x, best_y, best_yaw, 2.0, 0.5, 5.0 * M_PI / 180.0, 1.0 * M_PI / 180.0,
           refined_x, refined_y, refined_yaw, refined_score);
    Mat4f result = seed;
    result.topLeftCorner<3, 3>() = Eigen::AngleAxisf(static_cast<float>(refined_yaw - seed_yaw),
                                                   Eigen::Vector3f::UnitZ()) * seed.topLeftCorner<3, 3>();
    result(0, 3) = static_cast<float>(refined_x); result(1, 3) = static_cast<float>(refined_y);
    return result;
}

void LoopClosing::ClearConsumedPending(size_t current, size_t matched) {
    for (auto* pool : {&pending_, &q4b_pending_}) {
        pool->erase(std::remove_if(pool->begin(), pool->end(), [&](const auto& other) {
            return other.idx2_ == current || other.idx2_ == matched;
        }), pool->end());
    }
}

bool LoopClosing::Confirm(const LoopCandidate& candidate, Q4bConfirmation* q4b, bool final) {
    for (auto* pool : {&pending_, &q4b_pending_}) {
        pool->erase(std::remove_if(pool->begin(), pool->end(), [&](const auto& other) {
            return other.idx2_ + 40 < candidate.idx2_;
        }), pool->end());
    }
    const auto is_active = [](const auto& edge) { return edge->Level() == 0; };
    const auto same_query = std::find_if(edge_loops_.begin(), edge_loops_.end(), [&](const auto& edge) {
        return is_active(edge) && size_t(edge->GetVertex(1)->GetId()) == candidate.idx2_;
    });
    if (!options_.online_mode_ && same_query != edge_loops_.end()) {
        if (q4b) *q4b = {"active", size_t((*same_query)->GetVertex(0)->GetId()), candidate.idx2_, std::nullopt};
        ClearConsumedPending(candidate.idx2_, candidate.idx2_);
        return true;
    }
    const auto observe = [&](const LoopCandidate& other, const char* pool, CycleError cycle,
                             const char* reverse, bool blocked = false) {
        if (q4b) *q4b = {pool, other.idx1_, other.idx2_, cycle, reverse, blocked};
    };
    const auto better_cycle = [&](const CycleError& cycle) {
        return !q4b->cycle || cycle.deg < q4b->cycle->deg ||
               (cycle.deg == q4b->cycle->deg && cycle.trans < q4b->cycle->trans);
    };
    const auto compatible = [&](const LoopCandidate& other, const char* pool, CycleError& cycle) {
        if (Compatible(other, candidate, &cycle)) return true;
        if (!q4b || q4b->reverse_blocked) return false;
        // Report the closest rejected cycle in the original temporal and motion window.
        const auto gap = std::abs(int(other.idx2_) - int(candidate.idx2_));
        if (gap < 2 || gap > 40 || std::abs(int(other.idx1_) - int(candidate.idx1_)) > 40 ||
            arc_[std::max(other.idx2_, candidate.idx2_)] - arc_[std::min(other.idx2_, candidate.idx2_)] < 2.0)
            return false;
        const auto motion = [this](size_t i, size_t j) {
            return all_keyframes_[i]->GetLIOPose().inverse() * all_keyframes_[j]->GetLIOPose();
        };
        const SE3 delta = other.Tij_ * motion(other.idx2_, candidate.idx2_) * candidate.Tij_.inverse() *
                          motion(candidate.idx1_, other.idx1_);
        cycle = {delta.translation().norm(), delta.so3().log().norm() * 180.0 / M_PI};
        if (better_cycle(cycle)) observe(other, pool, cycle, "not_run");
        return false;
    };
    for (auto it = edge_loops_.rbegin(); it != edge_loops_.rend(); ++it) {
        const auto& edge = *it;
        if (!is_active(edge)) continue;
        LoopCandidate active(edge->GetVertex(0)->GetId(), edge->GetVertex(1)->GetId());
        active.Tij_ = edge->GetMeasurement();
        CycleError cycle;
        if (std::abs(int(active.idx2_) - int(candidate.idx2_)) >= 2 && compatible(active, "active", cycle)) {
            if (!q4b) LOG(INFO) << "Loop confirm active " << candidate.idx1_ << "->" << candidate.idx2_
                                 << " cycle_t=" << cycle.trans << " cycle_r=" << cycle.deg;
            observe(active, "active", cycle, "not_run");
            candidates_.push_back(candidate);
            ClearConsumedPending(candidate.idx2_, active.idx2_);
            return true;
        }
    }
    const bool has_active = std::any_of(edge_loops_.begin(), edge_loops_.end(), is_active);
    const auto pair_pending = [&](const auto& pool, const char* name) {
        auto match = pool.end();
        CycleError match_cycle;
        const char* match_reverse = "not_run";
        for (auto it = pool.begin(); it != pool.end(); ++it) {
            CycleError cycle;
            if (!compatible(*it, name, cycle)) continue;
            constexpr double min_reverse = 0.15;
            // Below this threshold the minimum is the reverse overlap only if forward clears it.
            const bool check_reverse = options_.online_mode_ && has_active &&
                                       it->forward_overlap_ >= min_reverse && candidate.forward_overlap_ >= min_reverse;
            if (check_reverse && it->overlap_ < min_reverse && candidate.overlap_ < min_reverse) {
                if (q4b && (!q4b->reverse_blocked || better_cycle(cycle))) observe(*it, name, cycle, "fail", true);
                continue;
            }
            if (match == pool.end() || it->ndt_score_ > match->ndt_score_) {
                match = it;
                match_cycle = cycle;
                match_reverse = check_reverse ? "pass" : "not_run";
            }
        }
        if (match == pool.end()) return false;
        if (!q4b) LOG(INFO) << "PCM pair " << match->idx1_ << " " << match->idx2_ << " " << candidate.idx1_ << " "
                             << candidate.idx2_ << " cycle_t=" << match_cycle.trans << " cycle_r=" << match_cycle.deg;
        observe(*match, name, match_cycle, match_reverse);
        candidates_.push_back(*match);
        candidates_.push_back(candidate);
        ClearConsumedPending(candidate.idx2_, match->idx2_);
        return true;
    };
    if (pair_pending(pending_, "pending")) return true;
    if (q4b && !final && same_query == edge_loops_.end() && pair_pending(q4b_pending_, "q4b")) return true;
    if (!q4b && !pending_.empty() && LoopDiagnosticLine(this, candidate.idx2_, 1))
        LOG(INFO) << "Confirm miss " << candidate.idx1_ << "->" << candidate.idx2_ << " "
                  << PendingMiss(candidate, pending_, all_keyframes_, arc_);
    return false;
}

bool LoopClosing::SolveRescue(const std::vector<Rescue>& batch, const CycleError& cycle) {
    const size_t j = cur_kf_->GetID();
    if (!candidates_.empty() || (rescue_attempt_j_ && *rescue_attempt_j_ == j)) return false;
    rescue_attempt_j_ = j;
    ++rescue_attempts_;
    for (const auto& r : batch) candidates_.push_back(r.edge);
    const bool accepted = PoseOptimization(false, &batch, &cycle);
    candidates_.clear();
    if (!accepted) {
        ++rescue_rollbacks_;
        return false;
    }
    rescue_admitted_ += batch.size();
    const auto used = [&](size_t j) {
        return std::any_of(batch.begin(), batch.end(), [j](const Rescue& r) { return r.edge.idx2_ == j; });
    };
    for (auto* pool : {&pending_, &q4b_pending_}) {
        pool->erase(std::remove_if(pool->begin(), pool->end(), [&](const auto& c) {
            return used(c.idx2_);
        }), pool->end());
    }
    rescue_pending_.erase(std::remove_if(rescue_pending_.begin(), rescue_pending_.end(), [&](const Rescue& r) {
        return used(r.edge.idx2_);
    }), rescue_pending_.end());
    return true;
}

bool LoopClosing::TryRescue() {
    const auto j = cur_kf_->GetID();
    // A regular pending match may already have consumed an older rescue query.
    rescue_pending_.erase(std::remove_if(rescue_pending_.begin(), rescue_pending_.end(), [&](const Rescue& r) {
        return r.edge.idx2_ + 40 < j || std::any_of(edge_loops_.begin(), edge_loops_.end(), [&](const auto& e) {
            return e->Level() == 0 && e->GetVertex(1)->GetId() == r.edge.idx2_;
        });
    }), rescue_pending_.end());
    std::vector<Rescue> gated;
    for (size_t k = 0; k < anchors_.size(); ++k) {
        const auto i = anchors_[k];
        Rescue r{LoopCandidate(i, j), k};
        auto& c = r.edge;
        c.Tij_ = all_keyframes_[i]->GetOptPose().inverse() * cur_kf_->GetOptPose();
        ComputeForCandidate(c, false, &r);
        if (!c.consistent_ || !(c.ndt_score_ > options_.ndt_score_th_)) continue;
        ++rescue_gates_;
        LOG(INFO) << "RESCUE gate " << i << "->" << j << " anchor_idx=" << k << " score=" << c.ndt_score_
                  << " cov=" << c.forward_overlap_ << "/" << r.reverse << " Tij=" << c.Tij_.translation().norm()
                  << " rot_raw=" << r.raw_deg << " rot_opt=" << r.opt_deg;
        CycleError cycle;
        bool direct = false;
        for (const auto& e : edge_loops_) {
            if (e->Level() != 0) continue;
            LoopCandidate active(e->GetVertex(0)->GetId(), e->GetVertex(1)->GetId());
            active.Tij_ = e->GetMeasurement();
            if (Compatible(active, c, &cycle)) {
                direct = true;
                break;
            }
        }
        if (direct) return SolveRescue({r}, cycle);
        gated.push_back(r);
    }
    return MatchRescueCandidates(std::move(gated));
}

bool LoopClosing::MatchRescueCandidates(std::vector<Rescue> gated) {
    if (gated.empty() || (rescue_attempt_j_ && *rescue_attempt_j_ == cur_kf_->GetID())) return false;
    std::stable_sort(gated.begin(), gated.end(), [](const Rescue& a, const Rescue& b) {
        return a.edge.ndt_score_ > b.edge.ndt_score_;
    });
    CycleError cycle;
    for (const auto& current : gated) {
        for (const auto& prev : rescue_pending_) {
            if (Compatible(prev.edge, current.edge, &cycle) && cycle.trans <= 1.5) {
                return SolveRescue({prev, current}, cycle);
            }
        }
    }
    const auto& best = gated.front();
    if (!rescue_pending_.empty() && LoopDiagnosticLine(this, best.edge.idx2_, 2)) {
        std::vector<LoopCandidate> previous;
        for (const auto& rescue : rescue_pending_) previous.push_back(rescue.edge);
        LOG(INFO) << "Rescue miss " << best.edge.idx1_ << "->" << best.edge.idx2_ << " "
                  << PendingMiss(best.edge, previous, all_keyframes_, arc_);
    }
    rescue_pending_.erase(std::remove_if(rescue_pending_.begin(), rescue_pending_.end(), [&](const Rescue& r) {
        return r.edge.idx2_ == best.edge.idx2_;
    }), rescue_pending_.end());
    rescue_pending_.push_back(best);
    return false;
}

void LoopClosing::ComputeForCandidate(lightning::LoopCandidate& c, bool prior_only, Rescue* rescue) {
    if (!rescue) LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
    const int history_end = int(c.idx2_) - std::max(4, options_.closest_id_th_ / 2);
    auto kf1 = all_keyframes_.at(c.idx1_), kf2 = all_keyframes_.at(c.idx2_);

    auto build_submap = [this, history_end](int given_id, bool build_in_world) -> CloudPtr {
        CloudPtr submap(new PointCloudType);
        const int radius = build_in_world ? 20 : 2;
        const int end = build_in_world ? std::min(given_id + radius, history_end) : given_id;
        for (int idx = -radius; idx + given_id <= end; idx += build_in_world ? 2 : 1) {
            int id = idx + given_id;
            if (id < 0 || id >= all_keyframes_.size()) {
                continue;
            }

            auto kf = all_keyframes_[id];
            CloudPtr cloud = kf->GetCloud();

            // RemoveGround(cloud, 0.1);

            if (cloud->empty()) {
                continue;
            }

            // 转到世界系下
            SE3 Twb = kf->GetLIOPose();

            if (!build_in_world) {
                Twb = all_keyframes_.at(given_id)->GetLIOPose().inverse() * Twb;
            }

            CloudPtr cloud_trans(new PointCloudType);
            if (!Twb.matrix().allFinite()) continue;
            pcl::transformPointCloud(*cloud, *cloud_trans, Twb.matrix());
            if (!FiniteCloud(*cloud_trans)) continue;

            *submap += *cloud_trans;
        }
        return submap;
    };

    auto submap_kf1 = build_submap(kf1->GetID(), true);

    CloudPtr submap_kf2 = options_.local_submaps_ ? build_submap(c.idx2_, false) : kf2->GetCloud();

    if (submap_kf1->empty() || submap_kf2->empty()) {
        c.ndt_score_ = 0;
        return;
    }

    if (!c.Tij_.matrix().allFinite() || !kf1->GetLIOPose().matrix().allFinite() ||
        !kf2->GetLIOPose().matrix().allFinite()) return;
    const SE3 prior = kf1->GetLIOPose() * c.Tij_;
    Mat4f Tw2 = prior.matrix().cast<float>();
    // Same-elevation seed for large vertical discrepancies. NDT still fits all six axes.
    if (std::abs(prior.translation().z() - kf1->GetLIOPose().translation().z()) > 3.0) {
        Tw2(2, 3) = kf1->GetLIOPose().translation().z();
    }
    // Map the optimized query orientation into the raw target submap, centered at the anchor.
    if (rescue) Tw2.block<3, 1>(0, 3) = kf1->GetLIOPose().translation().cast<float>();
    if (!Tw2.allFinite()) return;
    if (prior_only) {
        RefineCandidate(c, submap_kf1, submap_kf2, Tw2);
        return;
    }
    const Mat4f bev = CoarseAlignBEV(*submap_kf1, *submap_kf2, Tw2);
    if (rescue) {
        if (bev.allFinite()) RefineCandidate(c, submap_kf1, submap_kf2, bev, rescue);
        return;
    }
    // Ground occupancy can give a distant, ambiguous peak. Verify the odometry seed independently.
    LoopCandidate alternative = c;
    RefineCandidate(c, submap_kf1, submap_kf2, Tw2);
    if (bev.allFinite() && (bev - Tw2).norm() >= 0.01) {
        RefineCandidate(alternative, submap_kf1, submap_kf2, bev);
        if (alternative.consistent_ && (!c.consistent_ || alternative.ndt_score_ > c.ndt_score_)) c = alternative;
    }
    if (!prior_only &&
        (prior.translation() - kf1->GetLIOPose().translation()).head<2>().norm() > 12.0) {
        ++anchor_bev_fallback_triggers_;
        Mat4f Tw2_anchor = prior.matrix().cast<float>();
        Tw2_anchor.block<3, 1>(0, 3) = kf1->GetLIOPose().translation().cast<float>();
        const Mat4f bev_anchor = CoarseAlignBEV(*submap_kf1, *submap_kf2, Tw2_anchor);
        if (bev_anchor.allFinite()) {
            LoopCandidate anchor_alt = c;
            RefineCandidate(anchor_alt, submap_kf1, submap_kf2, bev_anchor);
            if (anchor_alt.consistent_ && anchor_alt.ndt_score_ > options_.ndt_score_th_ &&
                anchor_alt.Tij_.translation().norm() <= 18.0 &&
                (!c.consistent_ || anchor_alt.ndt_score_ > c.ndt_score_)) {
                const double angle = (c.Tij_.inverse() * anchor_alt.Tij_).so3().log().norm();
                const bool veto = !c.consistent_ && angle > 45.0 * M_PI / 180.0;
                LOG(INFO) << "Loop anchor " << c.idx1_ << "->" << c.idx2_ << " veto=" << veto;
                if (veto) return;
                c = anchor_alt;
                ++anchor_bev_fallback_replacements_;
            }
        }
    }
}

void LoopClosing::RefineCandidate(LoopCandidate& c, const CloudPtr& submap_kf1, const CloudPtr& submap_kf2,
                                  Mat4f Tw2, Rescue* rescue) {
    const auto& kf1 = all_keyframes_.at(c.idx1_);
    const auto& kf2 = all_keyframes_.at(c.idx2_);

    /// 不同分辨率下的匹配
    CloudPtr output(new PointCloudType);
    std::vector<double> res{10.0, 5.0, 2.0, 1.0};

    CloudPtr rough_map1, rough_map2;

    for (auto& r : res) {
        pcl::NormalDistributionsTransform<PointType, PointType> ndt;
        ndt.setTransformationEpsilon(0.05);
        ndt.setStepSize(0.7);
        ndt.setMaximumIterations(40);

        ndt.setResolution(r);
        rough_map1 = VoxelGrid(submap_kf1, r * 0.1);
        rough_map2 = VoxelGrid(submap_kf2, std::max(0.20, r * 0.1));
        if (!FiniteCloud(*rough_map1) || !FiniteCloud(*rough_map2) ||
            rough_map1->size() < 30 || rough_map2->size() < 30) {
            c.ndt_score_ = 0;
            return;
        }
        ndt.setInputTarget(rough_map1);
        ndt.setInputSource(rough_map2);

        ndt.align(*output, Tw2);
        Tw2 = ndt.getFinalTransformation();

        if (!Tw2.allFinite() || !FiniteCloud(*output)) {
            c.ndt_score_ = 0;
            return;
        }
        c.ndt_score_ = ndt.hasConverged() ? ndt.getTransformationProbability() : 0;
    }

    Mat4d T = Tw2.cast<double>();
    Quatd q(T.block<3, 3>(0, 0));
    if (!std::isfinite(q.norm()) || q.norm() < 1e-8) return;
    q.normalize();
    Vec3d t = T.block<3, 1>(0, 3);

    c.Tij_ = kf1->GetLIOPose().inverse() * SE3(q, t);
    c.registered_ = c.ndt_score_ > options_.ndt_score_th_;
    const Mat3d relative_rotation = q.toRotationMatrix() * kf2->GetLIOPose().so3().matrix().transpose();
    const Vec3d rotation_delta = SO3(relative_rotation).log();

    if (c.ndt_score_ <= options_.ndt_score_th_) return;
    pcl::KdTreeFLANN<PointType> tree;
    tree.setInputCloud(rough_map1);
    std::vector<int> ids(1);
    std::vector<float> distances(1);
    size_t tested = 0, hits = 0;
    const size_t stride = std::max<size_t>(1, output->size() / 512);
    for (size_t n = 0; n < output->size(); n += stride) {
        if (pcl::isFinite((*output)[n]) &&
            tree.nearestKSearch((*output)[n], 1, ids, distances) && distances[0] < 0.25) ++hits;
        ++tested;
    }
    const double overlap = double(hits) / std::max<size_t>(1, tested);
    pcl::KdTreeFLANN<PointType> source_tree;
    // Query both directions in the same world frame. PointXYZIT does not initialize homogeneous padding.
    source_tree.setInputCloud(output);
    size_t reverse_hits = 0, reverse_tested = 0;
    const size_t reverse_stride = std::max<size_t>(1, rough_map1->size() / 512);
    for (size_t n = 0; n < rough_map1->size(); n += reverse_stride) {
        const auto& point = (*rough_map1)[n];
        if (pcl::isFinite(point) &&
            source_tree.nearestKSearch(point, 1, ids, distances) && distances[0] < 0.25) ++reverse_hits;
        ++reverse_tested;
    }
    const double reverse_overlap = double(reverse_hits) / std::max<size_t>(1, reverse_tested);
    const SE3 odom_relative = kf1->GetLIOPose().inverse() * kf2->GetLIOPose();
    const SE3 registration_relative = kf1->GetLIOPose().inverse() * SE3(q, t);
    const double correction = (registration_relative.translation() - odom_relative.translation()).norm();
    const double drift = correction / std::max(arc_[c.idx2_] - arc_[c.idx1_], 1e-3);
    const double tilt_cos = (q.toRotationMatrix() * kf2->GetLIOPose().so3().matrix().transpose())(2, 2);
    c.reverse_overlap_ = reverse_overlap;
    c.overlap_ = std::min(overlap, reverse_overlap);
    const double tilt_limit = overlap >= 0.70 && reverse_overlap >= 0.15 && drift <= 0.03 ? 8.0 : 5.0;
    c.consistent_ = overlap >= options_.min_overlap_ && reverse_overlap >= 0.05 &&
                    tilt_cos >= std::cos(tilt_limit * M_PI / 180.0) && drift <= 0.15;
    if (options_.online_mode_) {
        c.forward_overlap_ = overlap;
        const SE3 opt = kf1->GetOptPose().inverse() * kf2->GetOptPose();
        constexpr double limit = 25.0 * M_PI / 180.0;
        c.consistent_ = c.consistent_ && c.Tij_.translation().norm() <= 18.0 &&
                        (c.Tij_.inverse() * odom_relative).so3().log().norm() <= limit &&
                        (c.Tij_.inverse() * opt).so3().log().norm() <= limit;
        if (rescue) {
            rescue->reverse = reverse_overlap;
            rescue->raw_deg = rotation_delta.norm() * 180.0 / M_PI;
            rescue->opt_deg = (c.Tij_.inverse() * opt).so3().log().norm() * 180.0 / M_PI;
        }
    }
}

void LoopClosing::AppendOdometry() {
    auto v = std::make_shared<miao::VertexSE3>();
    v->SetId(cur_kf_->GetID());
    v->SetEstimate(cur_kf_->GetOptPose());

    optimizer_->AddVertex(v);
    kf_vert_.emplace_back(v);

    /// 上一个关键帧的运动约束
    /// TODO 3D激光最好是跟前面多个帧都有关联

    for (int i = 1; i < 3; i++) {
        int id = cur_kf_->GetID() - i;
        if (id >= 0) {
            auto last_kf = all_keyframes_[id];
            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, optimizer_->GetVertex(last_kf->GetID()));
            e->SetVertex(1, v);

            SE3 motion = last_kf->GetLIOPose().inverse() * cur_kf_->GetLIOPose();
            e->SetMeasurement(motion);
            e->SetInformation(info_motion_);
            optimizer_->AddEdge(e);
        }
    }

    if (options_.with_height_) {
        /// 高度约束
        auto e = std::make_shared<miao::EdgeHeightPrior>();
        e->SetVertex(0, v);
        e->SetMeasurement(0);
        e->SetInformation(Mat1d::Identity() * 1.0 / (options_.height_noise_ * options_.height_noise_));
        optimizer_->AddEdge(e);
    }

}

bool LoopClosing::PoseOptimization(bool final, const std::vector<Rescue>* batch, const CycleError* cycle) {
    for (auto& c : candidates_) {
        auto e = std::make_shared<miao::EdgeSE3>();
        e->SetVertex(0, optimizer_->GetVertex(c.idx1_));
        e->SetVertex(1, optimizer_->GetVertex(c.idx2_));
        e->SetMeasurement(c.Tij_);
        e->SetInformation(info_loops_);

        auto rk = std::make_shared<miao::RobustKernelCauchy>();
        rk->SetDelta(options_.rk_loop_th_);
        e->SetRobustKernel(rk);

        optimizer_->AddEdge(e);
        edge_loops_.emplace_back(e);
    }

    if (optimizer_->GetEdges().empty()) {
        return false;
    }

    // Odometry-only vertices already start at the relative-pose solution.
    if (candidates_.empty() && !options_.with_height_ &&
        (options_.on_demand_ || !options_.optimize_on_every_keyframe_) && (!final || edge_loops_.empty())) {
        return false;
    }

    const auto started = std::chrono::steady_clock::now();
    optimizer_->InitializeOptimization();
    optimizer_->SetVerbose(false);

    std::vector<SE3> before_solve;
    before_solve.reserve(kf_vert_.size());
    for (const auto& vertex : kf_vert_) before_solve.push_back(vertex->Estimate());
    optimizer_->Optimize(20);
    bool online_resolved = false;
    if (options_.online_mode_ && !final && !candidates_.empty()) {
        const size_t first = edge_loops_.size() - candidates_.size();
        if (batch) {
            bool rollback = false;
            for (size_t k = first; k < edge_loops_.size(); ++k) {
                const double chi = edge_loops_[k]->Chi2();
                if (!std::isfinite(chi) || chi > 12.592) rollback = true;
            }
            for (size_t k = 0; k < batch->size(); ++k) {
                const auto& r = (*batch)[k];
                const auto& c = r.edge;
                LOG(INFO) << "RESCUE solve " << c.idx1_ << "->" << c.idx2_ << " anchor_idx=" << r.anchor
                          << " path=" << batch->size() << " score=" << c.ndt_score_
                          << " cov=" << c.forward_overlap_ << "/" << r.reverse << " Tij=" << c.Tij_.translation().norm()
                          << " rot_raw=" << r.raw_deg << " rot_opt=" << r.opt_deg
                          << " cycle_t=" << cycle->trans << " cycle_r=" << cycle->deg
                          << " chi2=" << edge_loops_[first + k]->Chi2() << (rollback ? " rollback" : " accepted");
            }
            if (rollback) {
                for (size_t k = first; k < edge_loops_.size(); ++k) edge_loops_[k]->SetLevel(1);
                for (size_t k = 0; k < kf_vert_.size(); ++k) kf_vert_[k]->SetEstimate(before_solve[k]);
                return false;
            }
        }
        while (!batch) {
            size_t worst = edge_loops_.size();
            double peak = options_.loop_chi2_;
            for (size_t i = first; i < edge_loops_.size(); ++i) {
                const auto& edge = edge_loops_[i];
                if (edge->Level() != 0) continue;
                const double chi = edge->Chi2();
                if (!std::isfinite(chi) || chi > peak) {
                    worst = i;
                    peak = chi;
                    if (!std::isfinite(chi)) break;
                }
            }
            if (worst == edge_loops_.size()) break;
            LOG(INFO) << "online chi2 reject " << worst << " " << peak << " edge="
                      << edge_loops_[worst]->GetVertex(0)->GetId() << "->"
                      << edge_loops_[worst]->GetVertex(1)->GetId();
            edge_loops_[worst]->SetLevel(1);
            for (size_t i = 0; i < kf_vert_.size(); ++i) kf_vert_[i]->SetEstimate(before_solve[i]);
            optimizer_->InitializeOptimization();
            optimizer_->Optimize(20);
            online_resolved = true;
        }
    }
    /// remove outliers
    int cnt_outliers = 0;
    bool rejected = false;
    for (auto& e : edge_loops_) {
        if (e->Level() != 0) {
            ++cnt_outliers;
            continue;
        }
        if (e->GetRobustKernel() == nullptr) {
            continue;
        }

        if (final && (!std::isfinite(e->Chi2()) || e->Chi2() > options_.loop_chi2_)) {
            LOG(INFO) << "Loop final reject " << e->GetVertex(0)->GetId() << "->"
                      << e->GetVertex(1)->GetId() << " chi2=" << e->Chi2();
            e->SetLevel(1);
            rejected = true;
            cnt_outliers++;
        } else if (final) {
            e->SetRobustKernel(nullptr);
        }
    }

    // Publish/export a solution that no longer contains the rejected constraints.
    if (rejected || (!online_resolved && !candidates_.empty())) {
        // Avoid retaining the free graph's gauge shift from a rejected solve.
        if (rejected) {
            for (size_t i = 0; i < kf_vert_.size(); ++i) kf_vert_[i]->SetEstimate(before_solve[i]);
        }
        optimizer_->InitializeOptimization();
        optimizer_->Optimize(20);
    }
    for (const auto& e : edge_loops_) {
        if (e->Level() == 0 && e->GetVertex(1)->GetId() == cur_kf_->GetID()) {
            last_loop_kf_ = cur_kf_;
            break;
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "loop outliers: " << cnt_outliers << "/" << edge_loops_.size();
    }

    const size_t first_logged = final ? 0 : edge_loops_.size() - candidates_.size();
    for (size_t k = first_logged; k < edge_loops_.size(); ++k) {
        const auto& edge = edge_loops_[k];
        LOG(INFO) << (final ? "Loop final edge " : "Loop added edge ")
                  << edge->GetVertex(0)->GetId() << "->" << edge->GetVertex(1)->GetId()
                  << " level=" << edge->Level() << " chi2=" << edge->Chi2();
    }
    /// get results
    for (auto& vert : kf_vert_) {
        SE3 pose = vert->Estimate();
        all_keyframes_[vert->GetId()]->SetOptPose(pose);
    }

    if (loop_cb_) {
        loop_cb_();
    }

    LOG(INFO) << "Loop solve ms " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    LOG(INFO) << "optimize finished, loops: " << edge_loops_.size();

    // LOG(INFO) << "lc: cur kf " << cur_kf_->GetID() << ", opt: " << cur_kf_->GetOptPose().translation().transpose()
    //           << ", lio: " << cur_kf_->GetLIOPose().translation().transpose();
    return true;
}

void LoopClosing::LogLoopStats() const {
    const auto top2_active = std::count_if(offline_backups_.begin(), offline_backups_.end(), [&](const LoopCandidate& c) {
        return std::any_of(edge_loops_.begin(), edge_loops_.end(), [&](const auto& edge) {
            return edge->Level() == 0 && size_t(edge->GetVertex(0)->GetId()) == c.idx1_ &&
                   size_t(edge->GetVertex(1)->GetId()) == c.idx2_;
        });
    });
    LOG(INFO) << "Loop stats rescue_gate=" << rescue_gates_ << " rescue_attempt=" << rescue_attempts_
              << " rescue_admitted=" << rescue_admitted_ << " rescue_rollback=" << rescue_rollbacks_
              << " offline_top2_attempt=" << offline_top2_attempts_
              << " offline_top2_confirmed=" << offline_backups_.size() << " offline_top2_active=" << top2_active;
}

}  // namespace lightning
