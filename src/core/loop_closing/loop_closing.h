//
// Created by xiang on 25-4-21.
//

#ifndef LIGHTNING_LOOP_CLOSING_H
#define LIGHTNING_LOOP_CLOSING_H

#include <optional>

#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/async_message_process.h"

#include "core/graph/optimizer.h"
#include "core/types/edge_se3.h"

namespace lightning {

/**
 * 基于grid ndt的回环检测
 */
class LoopClosing {
   public:
    struct Options {
        Options() {}

        bool verbose_ = true;       // 输出调试信息
        bool online_mode_ = false;  // 切换离线-在线模式

        int loop_kf_gap_ = 20;       // 每隔多少个关键帧检查一次
        int loop_retry_kf_gap_ = 5;  // Bounded retry after unsuccessful registration
        int min_id_interval_ = 20;   // 被检查的关键帧ID间隔
        int closest_id_th_ = 50;     // 历史关键帧与当前帧的ID间隔
        double max_range_ = 30.0;    // 候选帧的最大距离
        double ndt_score_th_ = 0.6;  // ndt位姿分值

        /// 图优化权重
        double motion_trans_noise_ = 0.1;               // 位移权重
        double motion_rot_noise_ = 3.0 * M_PI / 180.0;  // 旋转权重

        double loop_trans_noise_ = 0.2;               // 位移权重
        double loop_rot_noise_ = 3.0 * M_PI / 180.0;  // 旋转权重

        double rk_loop_th_ = 5.2 / 5;  // 回环的RK阈值

        bool local_submaps_ = true;
        bool finish_revisit_ = true;
        bool on_demand_ = true;
        double min_overlap_ = 0.35;
        double loop_chi2_ = 12.592;  // Six residuals, nominal 95% gate.
        bool with_height_ = true;
        bool optimize_on_every_keyframe_ = true;
        double height_noise_ = 0.1;
    };

    LoopClosing(Options options = Options()) { options_ = options; }
    virtual ~LoopClosing();

    void Init(const std::string yaml_path);

    /// 向回环中添加一个关键帧
    void AddKF(Keyframe::Ptr kf);
    void FinishPending();
    void WaitUntilIdle() { kf_thread_.WaitUntilIdle(); }

    /// 如果检测到新地回环并发生了优化，则调用回调
    using LoopClosedCallback = std::function<void()>;
    void SetLoopClosedCB(LoopClosedCallback cb) { loop_cb_ = cb; }

   protected:
    void HandleKF(Keyframe::Ptr kf);

    void DetectLoopCandidates(bool final = false);

    /// 计算回环候选位姿
    void ComputeLoopCandidates(bool final = false);

    /// 计算单个回环候选
    struct Rescue {
        LoopCandidate edge;
        size_t anchor;
        double reverse = 0, raw_deg = 0, opt_deg = 0;
    };
    struct CycleError {
        double trans = 0, deg = 0;
    };
    std::vector<int> anchors_;
    std::vector<Rescue> rescue_pending_;
    bool TryRescue();
    bool MatchRescueCandidates(std::vector<Rescue> gated);
    bool SolveRescue(const std::vector<Rescue>& batch, const CycleError& cycle);
    void ComputeForCandidate(LoopCandidate& c, bool prior_only = false, Rescue* rescue = nullptr);
    virtual void RefineCandidate(LoopCandidate& c, const CloudPtr& target, const CloudPtr& source, Mat4f seed, Rescue* rescue = nullptr);

    /// 优化位姿
    void AppendOdometry();
    bool PoseOptimization(bool final = false, const std::vector<Rescue>* batch = nullptr,
                          const CycleError* cycle = nullptr);
    Keyframe::Ptr finalized_;

    Options options_;

    Keyframe::Ptr last_kf_ = nullptr;
    Keyframe::Ptr last_loop_kf_ = nullptr;
    Keyframe::Ptr last_attempt_kf_ = nullptr;
    Keyframe::Ptr cur_kf_ = nullptr;
    std::vector<Keyframe::Ptr> all_keyframes_;
    std::vector<LoopCandidate> candidates_;
    std::vector<double> arc_;
    std::vector<LoopCandidate> pending_;
    bool Compatible(const LoopCandidate& a, const LoopCandidate& b, CycleError* error = nullptr) const;
    std::vector<LoopCandidate> q4b_pending_;
    struct Q4bConfirmation {
        const char* pool = nullptr;
        size_t idx1 = 0, idx2 = 0;
        std::optional<CycleError> cycle;
        const char* reverse = "not_measured";
        bool reverse_blocked = false;
    };
    bool Confirm(const LoopCandidate& candidate, Q4bConfirmation* q4b = nullptr, bool final = false);
    void ClearConsumedPending(size_t current, size_t matched);
    void LogLoopStats() const;
    std::optional<size_t> rescue_attempt_j_;
    size_t rescue_gates_ = 0, rescue_attempts_ = 0, rescue_admitted_ = 0, rescue_rollbacks_ = 0;
    size_t offline_top2_attempts_ = 0;
    size_t anchor_bev_fallback_triggers_ = 0, anchor_bev_fallback_replacements_ = 0;
    std::vector<LoopCandidate> offline_backups_;
    virtual Mat4f CoarseAlignBEV(const PointCloudType& target, const PointCloudType& source, const Mat4f& seed) const;

    AsyncMessageProcess<Keyframe::Ptr> kf_thread_;

    std::shared_ptr<miao::Optimizer> optimizer_ = nullptr;

    Mat6d info_motion_ = Mat6d::Identity();  // 关键帧间的运动信息阵
    Mat6d info_loops_ = Mat6d::Identity();   // 回环帧的信息矩阵

    std::vector<std::shared_ptr<miao::VertexSE3>> kf_vert_;
    std::vector<std::shared_ptr<miao::EdgeSE3>> edge_loops_;

    LoopClosedCallback loop_cb_;
};

}  // namespace lightning

#endif  // LIGHTNING_LOOP_CLOSING_H
