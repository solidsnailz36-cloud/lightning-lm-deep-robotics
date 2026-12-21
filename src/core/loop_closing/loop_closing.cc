#include <iomanip>
#include <algorithm>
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
#include <pcl/registration/ndt.h>

#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/edge_se3_height_prior.h"
#include "core/types/vertex_se3.h"
#include "io/yaml_io.h"

namespace lightning {

LoopClosing::~LoopClosing() {
    if (options_.online_mode_) {
        kf_thread_.Quit();
    }
}

void LoopClosing::Init(const std::string yaml_path) {
    /// setup miao
    miao::OptimizerConfig config(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                 miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
    config.incremental_mode_ = true;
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
        kf_thread_.SetProcFunc([this](Keyframe::Ptr kf) { HandleKF(kf); });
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
    if (last_attempt_kf_ != cur_kf_) {
        DetectLoopCandidates(true);
        ComputeLoopCandidates();
        PoseOptimization(true);
    }
    finalized_ = cur_kf_;
}

void LoopClosing::DetectLoopCandidates(bool final) {
    candidates_.clear();
    const int current = cur_kf_->GetID();
    if (!final && last_attempt_kf_ && current - int(last_attempt_kf_->GetID()) < options_.loop_retry_kf_gap_) return;
    const bool cooling = !final && last_loop_kf_ && current - int(last_loop_kf_->GetID()) <= options_.loop_kf_gap_;
    const auto origin = cur_kf_->GetOptPose().translation();
    std::vector<std::pair<double, int>> nearby;
    for (int id = 0; id <= current - std::max(1, options_.closest_id_th_); ++id) {
        const Vec3d d = all_keyframes_[id]->GetOptPose().translation() - origin;
        const double distance = d.head<2>().norm();
        if (distance >= options_.max_range_) continue;
        if (cooling && (!options_.finish_revisit_ || distance > 10.0 || current - id < 2 * options_.closest_id_th_)) continue;
        nearby.emplace_back(distance, id);
    }
    std::sort(nearby.begin(), nearby.end());
    for (const auto& entry : nearby) {
        const int id = entry.second;
        if (std::any_of(candidates_.begin(), candidates_.end(), [&](const LoopCandidate& c) {
                return std::abs(int(c.idx1_) - id) <= options_.min_id_interval_;
            })) continue;
        candidates_.emplace_back(id, current);
        candidates_.back().Tij_ = all_keyframes_[id]->GetOptPose().inverse() * cur_kf_->GetOptPose();
        if (candidates_.size() == 2) break;
    }
    if (!candidates_.empty()) last_attempt_kf_ = cur_kf_;
    LOG(INFO) << "Loop search " << current << " final=" << final << " cooling=" << cooling
              << " candidates=" << candidates_.size();
}

void LoopClosing::ComputeLoopCandidates() {
    if (candidates_.empty()) {
        return;
    }

    // 执行计算
    std::for_each(candidates_.begin(), candidates_.end(), [this](LoopCandidate& c) { ComputeForCandidate(c); });
    // 保存成功的候选
    std::vector<LoopCandidate> succ_candidates;
    for (const auto& lc : candidates_) {
        LOG(INFO) << "candi " << lc.idx1_ << ", " << lc.idx2_ << " s: " << lc.ndt_score_;
        const auto prior = all_keyframes_[lc.idx1_]->GetOptPose().inverse() * cur_kf_->GetOptPose();
        const auto err = lc.Tij_.inverse() * prior;
        LOG(INFO) << "DIAG_PAIR " << std::setprecision(10) << lc.idx1_ << " " << lc.idx2_ << " " << lc.ndt_score_
                  << " " << lc.Tij_.translation().z() << " " << lc.Tij_.so3().log().transpose()
                  << " " << err.translation().norm() << " " << err.translation().z() << " " << err.so3().log().norm();
        if (lc.ndt_score_ > options_.ndt_score_th_ && lc.consistent_) {
            succ_candidates.emplace_back(lc);
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "success: " << succ_candidates.size() << "/" << candidates_.size();
    }

    candidates_.swap(succ_candidates);
}

void LoopClosing::ComputeForCandidate(lightning::LoopCandidate& c) {
    LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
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
            pcl::transformPointCloud(*cloud, *cloud_trans, Twb.matrix());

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

    const SE3 prior = kf1->GetLIOPose() * c.Tij_;
    Mat4f Tw2 = prior.matrix().cast<float>();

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
        if (rough_map1->size() < 30 || rough_map2->size() < 30) {
            c.ndt_score_ = 0;
            return;
        }
        ndt.setInputTarget(rough_map1);
        ndt.setInputSource(rough_map2);

        ndt.align(*output, Tw2);
        Tw2 = ndt.getFinalTransformation();

        if (!Tw2.allFinite()) {
            c.ndt_score_ = 0;
            return;
        }
        c.ndt_score_ = ndt.hasConverged() ? ndt.getTransformationProbability() : 0;
    }

    Mat4d T = Tw2.cast<double>();
    Quatd q(T.block<3, 3>(0, 0));
    q.normalize();
    Vec3d t = T.block<3, 1>(0, 3);

    c.Tij_ = kf1->GetLIOPose().inverse() * SE3(q, t);

    if (c.ndt_score_ <= options_.ndt_score_th_) return;
    pcl::KdTreeFLANN<PointType> tree;
    tree.setInputCloud(rough_map1);
    std::vector<int> ids(1);
    std::vector<float> distances(1);
    size_t tested = 0, hits = 0;
    const size_t stride = std::max<size_t>(1, output->size() / 512);
    for (size_t n = 0; n < output->size(); n += stride) {
        if (tree.nearestKSearch((*output)[n], 1, ids, distances) && distances[0] < 0.25) ++hits;
        ++tested;
    }
    const double overlap = double(hits) / std::max<size_t>(1, tested);
    const SE3 correction = prior.inverse() * SE3(q, t);
    c.consistent_ = overlap >= options_.min_overlap_ && correction.so3().log().norm() < 0.5 &&
                    std::abs(correction.translation().z()) < 10.0;
    LOG(INFO) << "DIAG_GATE " << c.idx1_ << " " << c.idx2_ << " " << overlap << " " << c.consistent_;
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

void LoopClosing::PoseOptimization(bool final) {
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
        return;
    }

    // Odometry-only vertices already start at the relative-pose solution.
    if (candidates_.empty() && !options_.with_height_ &&
        (options_.on_demand_ || !options_.optimize_on_every_keyframe_) && (!final || edge_loops_.empty())) {
        return;
    }

    const auto started = std::chrono::steady_clock::now();
    optimizer_->InitializeOptimization();
    optimizer_->SetVerbose(false);

    std::vector<SE3> before_solve;
    before_solve.reserve(kf_vert_.size());
    for (const auto& vertex : kf_vert_) before_solve.push_back(vertex->Estimate());
    optimizer_->Optimize(20);
    for (const auto& edge : edge_loops_) {
        if (edge->GetVertex(1)->GetId() != cur_kf_->GetID()) continue;
        LOG(INFO) << "DIAG_SOLVE " << std::setprecision(10) << edge->GetVertex(0)->GetId() << " "
                  << cur_kf_->GetID() << " " << edge->Chi2() << " " << edge->GetError().head<3>().norm();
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

        if (!std::isfinite(e->Chi2()) || e->Chi2() > options_.loop_chi2_) {
            e->SetLevel(1);
            rejected = true;
            cnt_outliers++;
        } else {
            e->SetRobustKernel(nullptr);
        }
    }

    // Publish/export a solution that no longer contains the rejected constraints.
    if (rejected || !candidates_.empty()) {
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

    for (const auto& edge : edge_loops_) {
        const auto i=edge->GetVertex(0)->GetId(), j=edge->GetVertex(1)->GetId();
        if (j != cur_kf_->GetID()) continue;
        const auto rel = kf_vert_[i]->Estimate().inverse()*kf_vert_[j]->Estimate();
        const auto err=edge->GetMeasurement().inverse()*rel;
        LOG(INFO) << "DIAG_POST " << std::setprecision(10) << i << " " << j << " " << edge->Level() << " "
                  << err.translation().norm() << " " << err.translation().z() << " " << err.so3().log().norm() << " "
                  << (before_solve[j].translation()-before_solve[0].translation()).z() << " "
                  << (kf_vert_[j]->Estimate().translation()-kf_vert_[0]->Estimate().translation()).z();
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
}

}  // namespace lightning
