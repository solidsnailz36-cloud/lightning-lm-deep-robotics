#include "core/loop_closing/loop_closing.h"
#include "core/types/vertex_se3.h"

#include <cassert>
#include <iostream>

namespace lightning {

class LoopClosingProbe : public LoopClosing {
 public:
    explicit LoopClosingProbe(bool online = false, int count = 10, double spacing = 1.0) {
        options_.with_height_ = false;
        options_.verbose_ = false;
        Init("");
        options_.online_mode_ = online;
        for (int j = 0; j <= count; ++j) {
            NavState state;
            state.pos_ = Vec3d(j * spacing, 0, 0);
            cur_kf_ = std::make_shared<Keyframe>(j, CloudPtr(new PointCloudType), state);
            all_keyframes_.push_back(cur_kf_);
            arc_.push_back(j * spacing);
            AppendOdometry();
        }
        SetLoopClosedCB([this]() { ++callbacks; });
    }

    LoopCandidate Candidate(size_t i, size_t j, double offset = 0, double score = 1) const {
        LoopCandidate c(i, j);
        c.Tij_ = all_keyframes_[i]->GetLIOPose().inverse() * all_keyframes_[j]->GetLIOPose();
        c.Tij_.translation().x() += offset;
        c.ndt_score_ = score;
        c.registered_ = c.consistent_ = true;
        c.overlap_ = c.forward_overlap_ = 0.8;
        return c;
    }

    Rescue Gated(const LoopCandidate& c, size_t anchor = 0) const { return {c, anchor}; }

    void Active(const LoopCandidate& c) {
        auto edge = std::make_shared<miao::EdgeSE3>();
        edge->SetVertex(0, optimizer_->GetVertex(c.idx1_));
        edge->SetVertex(1, optimizer_->GetVertex(c.idx2_));
        edge->SetMeasurement(c.Tij_);
        edge->SetInformation(info_loops_);
        optimizer_->AddEdge(edge);
        edge_loops_.push_back(edge);
    }

    using LoopClosing::candidates_;
    using LoopClosing::Compatible;
    using LoopClosing::ComputeLoopCandidates;
    using LoopClosing::edge_loops_;
    using LoopClosing::kf_vert_;
    using LoopClosing::MatchRescueCandidates;
    using LoopClosing::offline_backups_;
    using LoopClosing::offline_top2_attempts_;
    using LoopClosing::pending_;
    using LoopClosing::PoseOptimization;
    using LoopClosing::rescue_admitted_;
    using LoopClosing::rescue_attempts_;
    using LoopClosing::rescue_pending_;
    using LoopClosing::rescue_rollbacks_;
    using LoopClosing::SolveRescue;
    using LoopClosing::TryRescue;
    int callbacks = 0;
};

void RescueLowerScoreAndCleanup() {
    LoopClosingProbe p(true);
    const auto previous = p.Candidate(0, 5);
    const auto high = p.Candidate(1, 10, 10, 2);
    const auto low = p.Candidate(0, 10);
    p.rescue_pending_ = {p.Gated(previous)};
    p.pending_ = {previous, low, p.Candidate(0, 3)};
    assert(p.MatchRescueCandidates({p.Gated(high), p.Gated(low, 1)}));
    assert(p.rescue_attempts_ == 1 && p.rescue_admitted_ == 2 && p.callbacks == 1);
    assert(p.edge_loops_.size() == 2 && p.edge_loops_.back()->GetVertex(0)->GetId() == 0);
    for (const auto& e : p.edge_loops_) assert(e->Level() == 0 && e->Chi2() <= 12.592);
    assert(p.rescue_pending_.empty() && p.pending_.size() == 1 && p.pending_[0].idx2_ == 3);
    assert(!p.MatchRescueCandidates({p.Gated(low)}));
    assert(p.rescue_attempts_ == 1 && p.edge_loops_.size() == 2);
}

void RescueNoMatchKeepsStableBest() {
    LoopClosingProbe p(true);
    p.rescue_pending_ = {p.Gated(p.Candidate(0, 5))};
    const auto first = p.Gated(p.Candidate(1, 10, 10, 2));
    const auto tie = p.Gated(p.Candidate(2, 10, 20, 2));
    assert(!p.MatchRescueCandidates({first, tie}));
    assert(!p.MatchRescueCandidates({first, tie}));
    assert(p.rescue_pending_.size() == 2 && p.rescue_pending_.back().edge.idx1_ == 1);
    assert(p.rescue_attempts_ == 0 && p.edge_loops_.empty());
}

void RescueDirectSingleTransaction() {
    LoopClosingProbe p(true);
    p.Active(p.Candidate(0, 5));
    const auto current = p.Gated(p.Candidate(0, 10));
    assert(p.SolveRescue({current}, {}));
    assert(p.rescue_attempts_ == 1 && p.rescue_admitted_ == 1 && p.callbacks == 1);
    assert(p.edge_loops_.size() == 2 && p.edge_loops_.back()->Level() == 0);
    assert(!p.SolveRescue({current}, {}));
    assert(p.rescue_attempts_ == 1 && p.edge_loops_.size() == 2);
}

void RescueRollbackIsAtomic() {
    LoopClosingProbe p(true);
    const auto previous = p.Candidate(0, 5, 1000);
    const auto current = p.Candidate(0, 10, 1000, 2);
    assert(p.Compatible(previous, current));
    p.rescue_pending_ = {p.Gated(previous)};
    p.pending_ = {p.Candidate(0, 4)};
    std::vector<SE3> before;
    for (const auto& v : p.kf_vert_) before.push_back(v->Estimate());
    assert(!p.MatchRescueCandidates({p.Gated(current), p.Gated(current, 1)}));
    assert(p.rescue_attempts_ == 1 && p.rescue_rollbacks_ == 1 && p.rescue_admitted_ == 0);
    assert(p.edge_loops_.size() == 2 && p.callbacks == 0 && p.candidates_.empty());
    for (const auto& e : p.edge_loops_) assert(e->Level() == 1);
    for (size_t k = 0; k < before.size(); ++k) {
        assert((before[k].matrix() - p.kf_vert_[k]->Estimate().matrix()).norm() < 1e-12);
    }
    assert(p.rescue_pending_.size() == 1 && p.rescue_pending_[0].edge.idx2_ == 5);
    assert(p.pending_.size() == 1 && p.pending_[0].idx2_ == 4);
    assert(!p.MatchRescueCandidates({p.Gated(current)}));
    assert(p.rescue_attempts_ == 1 && p.edge_loops_.size() == 2);
}

void RescueWindowAndConsumedCleanup() {
    LoopClosingProbe p(true, 60);
    p.Active(p.Candidate(0, 30));
    p.rescue_pending_ = {p.Gated(p.Candidate(0, 19)), p.Gated(p.Candidate(0, 20)),
                         p.Gated(p.Candidate(0, 30))};
    assert(!p.TryRescue());
    assert(p.rescue_pending_.size() == 1 && p.rescue_pending_[0].edge.idx2_ == 20);
}

void RescueExtraTranslationGate() {
    LoopClosingProbe p(true, 60, 10);
    const auto previous = p.Candidate(0, 50);
    const auto current = p.Candidate(0, 60, 2);
    assert(p.Compatible(previous, current));
    p.rescue_pending_ = {p.Gated(previous)};
    assert(!p.MatchRescueCandidates({p.Gated(current)}));
    assert(p.rescue_attempts_ == 0 && p.rescue_pending_.size() == 2);
}

void Top2PrimaryWins(bool active) {
    LoopClosingProbe p;
    const auto previous = p.Candidate(0, 5);
    if (active) p.Active(previous); else p.pending_.push_back(previous);
    p.candidates_ = {p.Candidate(0, 10, 0, 2), p.Candidate(1, 10)};
    p.ComputeLoopCandidates();
    assert(p.offline_top2_attempts_ == 0 && p.offline_backups_.empty());
    assert(p.candidates_.size() == (active ? 1 : 2) && p.candidates_.back().idx1_ == 0);
    assert(p.pending_.empty());
}

void Top2BackupWins(bool active) {
    LoopClosingProbe p;
    const auto previous = p.Candidate(0, 5);
    if (active) p.Active(previous); else p.pending_.push_back(previous);
    p.candidates_ = {p.Candidate(1, 10, 10, 2), p.Candidate(0, 10)};
    p.ComputeLoopCandidates();
    assert(p.offline_top2_attempts_ == 1 && p.offline_backups_.size() == 1);
    assert(p.candidates_.size() == (active ? 1 : 2) && p.candidates_.back().idx1_ == 0);
    assert(p.pending_.empty());
    assert(p.PoseOptimization());
    const auto edge_count = p.edge_loops_.size();
    p.candidates_ = {p.Candidate(0, 10), p.Candidate(1, 10)};
    p.ComputeLoopCandidates();
    assert(p.candidates_.empty() && p.pending_.empty() && p.edge_loops_.size() == edge_count);
    assert(p.offline_top2_attempts_ == 1);
}

void Top2BothFailAndDeduplicate() {
    LoopClosingProbe p(false, 60);
    p.pending_ = {p.Candidate(0, 19), p.Candidate(0, 20)};
    const auto primary = p.Candidate(1, 60, 10, 2);
    const auto backup = p.Candidate(2, 60, 20);
    for (int attempt = 0; attempt < 2; ++attempt) {
        p.candidates_ = {primary, backup};
        p.ComputeLoopCandidates();
        assert(p.candidates_.empty() && p.pending_.size() == 2);
        assert(p.pending_[0].idx2_ == 20 && p.pending_[1].idx1_ == 1 && p.pending_[1].idx2_ == 60);
    }
    assert(p.offline_top2_attempts_ == 2 && p.offline_backups_.empty());
    p.candidates_ = {primary, primary};
    p.ComputeLoopCandidates();
    assert(p.offline_top2_attempts_ == 2 && p.pending_.size() == 2);
}

void OnlineDoesNotUseBackupAndKeepsPCMGuard() {
    LoopClosingProbe p(true);
    p.Active(p.Candidate(0, 2, 100));
    p.pending_ = {p.Candidate(0, 5)};
    p.candidates_ = {p.Candidate(1, 10, 10, 2), p.Candidate(0, 10)};
    p.ComputeLoopCandidates();
    assert(p.candidates_.empty() && p.offline_top2_attempts_ == 0 && p.pending_.size() == 2);
    LoopClosingProbe guard(true);
    guard.Active(guard.Candidate(0, 2, 100));
    guard.pending_ = {guard.Candidate(0, 5)};
    auto current = guard.Candidate(0, 10);
    current.overlap_ = guard.pending_[0].overlap_ = 0.1;
    guard.candidates_ = {current};
    guard.ComputeLoopCandidates();
    assert(guard.candidates_.empty() && guard.pending_.size() == 2);
    assert(guard.offline_backups_.empty());
}

}  // namespace lightning

int main(int, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    using namespace lightning;
    RescueLowerScoreAndCleanup();
    RescueNoMatchKeepsStableBest();
    RescueDirectSingleTransaction();
    RescueRollbackIsAtomic();
    RescueWindowAndConsumedCleanup();
    RescueExtraTranslationGate();
    Top2PrimaryWins(false);
    Top2PrimaryWins(true);
    Top2BackupWins(false);
    Top2BackupWins(true);
    Top2BothFailAndDeduplicate();
    OnlineDoesNotUseBackupAndKeepsPCMGuard();
    std::cout << "PASS: 12 production loop mechanism scenarios\n";
    google::ShutdownGoogleLogging();
    return 0;
}
