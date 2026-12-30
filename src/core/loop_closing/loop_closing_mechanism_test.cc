#include "core/loop_closing/loop_closing.h"
#include "core/types/vertex_se3.h"

#include <cassert>
#include <iostream>
#include <limits>
#include <string_view>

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

// Exercise the production orchestration while controlling registration outcomes.
class AnchorBEVProbe : public LoopClosingProbe {
 public:
    explicit AnchorBEVProbe(bool online = false, int count = 60, double spacing = 1.0)
        : LoopClosingProbe(online, count, spacing) {
        for (auto& kf : all_keyframes_) {
            PointType point;
            point.x = point.y = point.z = 0;
            kf->GetCloud()->push_back(point);
        }
    }

    LoopCandidate Run(const Vec3d& displacement, bool prior_only = false) {
        const SE3 history(SO3(), Vec3d(4, -5, 6));
        all_keyframes_[0]->SetLIOPose(history);
        const SE3 prior(SO3::exp(Vec3d(-0.2, 0.1, 0.4)), history.translation() + displacement);
        expected_anchor = prior.matrix().cast<float>();
        expected_anchor.block<3, 1>(0, 3) = history.translation().cast<float>();
        LoopCandidate c(0, 60);
        c.Tij_ = history.inverse() * prior;
        ComputeForCandidate(c, prior_only);
        return c;
    }

    void SetQueryPrior(const SE3& prior) { cur_kf_->SetOptPose(prior); }

    LoopCandidate RunCentered(const LoopCandidate& retry, bool final = false) {
        all_keyframes_[retry.idx2_]->SetOptPose(all_keyframes_[retry.idx1_]->GetOptPose());
        auto primary = Candidate(retry.idx1_, retry.idx2_, 0, 1.4);
        primary.Tij_.translation().z() += 7.0;
        // Keep primaries from corroborating each other while the retries can.
        primary.Tij_.so3() = SO3::exp(Vec3d(0.01 * retry.idx2_, 0, 0));
        results.push_back(retry);
        candidates_ = {primary};
        ComputeLoopCandidates(final);
        return primary;
    }

    using LoopClosing::Confirm;
    using LoopClosing::q4b_pending_;

    void DetectWithDistantHistory() {
        for (int i = 0; i <= 60; ++i) {
            auto pose = all_keyframes_[i]->GetOptPose();
            pose.translation() = cur_kf_->GetOptPose().translation() + Vec3d(0.1 * i, 0, 0);
            all_keyframes_[i]->SetOptPose(pose);
        }
        Active(Candidate(0, 5));
        DetectLoopCandidates();
        assert(anchors_.empty() && rescue_gates_ == 0 && rescue_attempts_ == 0);
    }

    using LoopClosing::anchor_bev_fallback_triggers_;
    using LoopClosing::anchor_bev_fallback_replacements_;
    mutable std::vector<Mat4f> bev_seeds;
    std::vector<Mat4f> refine_seeds;
    Mat4f expected_anchor;
    bool invalid_bev = false, shift_regular_bev = false;
    std::vector<LoopCandidate> results;

 protected:
    Mat4f CoarseAlignBEV(const PointCloudType&, const PointCloudType&, const Mat4f& seed) const override {
        bev_seeds.push_back(seed);
        Mat4f result = seed;
        if (invalid_bev) result(0, 0) = std::numeric_limits<float>::quiet_NaN();
        else if (shift_regular_bev && bev_seeds.size() == 1) result(0, 3) += 1;
        return result;
    }

    void RefineCandidate(LoopCandidate& c, const CloudPtr&, const CloudPtr&, Mat4f seed, Rescue*) override {
        const size_t index = refine_seeds.size();
        refine_seeds.push_back(seed);
        if (!results.empty()) {
            assert(index < results.size());
            c = results[index];
        }
    }
};

void AnchorBEVTriggerBoundaries() {
    for (bool online : {false, true}) {
        for (const Vec3d& displacement : {Vec3d(11.9, 0, 100), Vec3d(12, 0, 0),
                                          Vec3d(0, -12, 0), Vec3d(0, 12.01, 0), Vec3d(9, 9, 0)}) {
            for (bool prior_only : {false, true}) {
                AnchorBEVProbe p(online);
                p.Run(displacement, prior_only);
                const bool triggered = !prior_only && displacement.head<2>().norm() > 12;
                assert(p.anchor_bev_fallback_triggers_ == size_t(triggered));
                assert(p.bev_seeds.size() == (prior_only ? 0 : 1 + size_t(triggered)));
                assert(p.refine_seeds.size() == 1 + size_t(triggered));
                if (triggered) {
                    assert((p.bev_seeds.back() - p.expected_anchor).norm() < 1e-6);
                    assert((p.refine_seeds.back() - p.expected_anchor).norm() < 1e-6);
                }
            }
        }
    }
}

void AnchorBEVSelectionAndGates() {
    for (bool online : {false, true}) {
        for (int scenario = 0; scenario < 9; ++scenario) {
            AnchorBEVProbe p(online);
            auto original = p.Candidate(0, 60, 0, 0.8);
            auto anchored = p.Candidate(0, 60, -42, 0.9);  // Exactly 18m is allowed.
            if (scenario == 1) anchored.consistent_ = false;
            if (scenario == 2) anchored.ndt_score_ = 0.6;
            if (scenario == 3) anchored.Tij_.translation().x() = 18.001;
            if (scenario == 4) anchored.ndt_score_ = 0.8;
            if (scenario == 5) { original.consistent_ = false; anchored.ndt_score_ = 0.7; }
            if (scenario == 6) p.invalid_bev = true;
            if (scenario == 7) {
                p.shift_regular_bev = true;
                auto regular = original;
                regular.ndt_score_ = 0.95;
                p.results = {original, regular, anchored};
            } else {
                p.results = {original, anchored};
            }
            if (scenario == 8) {
                p.results[1].Tij_.translation() = Vec3d(0, 0, 18.001);
            }
            const auto selected = p.Run(Vec3d(13, 0, 9));
            const bool replaced = scenario == 0 || scenario == 5;
            assert(p.anchor_bev_fallback_triggers_ == 1);
            assert(p.anchor_bev_fallback_replacements_ == size_t(replaced));
            assert(selected.ndt_score_ == (replaced ? anchored.ndt_score_ : scenario == 7 ? 0.95 : original.ndt_score_));
            assert(p.refine_seeds.size() == (scenario == 6 ? 1 : scenario == 7 ? 3 : 2));
        }
    }
    AnchorBEVProbe production(true, 160);
    production.DetectWithDistantHistory();
}

void AnchorRotationVeto() {
    for (bool consistent : {false, true}) {
        for (double degrees : {44.9, 45.1}) {
            AnchorBEVProbe p;
            auto original = p.Candidate(0, 60);
            original.consistent_ = consistent;
            auto alt = p.Candidate(0, 60, -50, 1.1);
            alt.Tij_.so3() = SO3::exp(Vec3d(degrees * M_PI / 180.0, 0, 0));
            p.results = {original, alt};
            const auto selected = p.Run(Vec3d(13, 0, 0));
            const bool replaced = consistent || degrees < 45;
            assert(p.anchor_bev_fallback_replacements_ == size_t(replaced));
            assert(selected.ndt_score_ == (replaced ? alt.ndt_score_ : original.ndt_score_));
            assert(selected.consistent_ == (replaced || consistent));
        }
    }
}

void CenteredRetry() {
    enum Case { NoActive, Inactive, FarPrior, ShortMatch, LowScore, PrimaryWins, BackupWins,
                Inconsistent, Weak, Translation, Rotation, Reverse, Pair, Direct };
    for (auto test : {NoActive, Inactive, FarPrior, ShortMatch, LowScore, PrimaryWins, BackupWins,
                      Inconsistent, Weak, Translation, Rotation, Reverse, Pair, Direct}) {
        const bool online = test == Reverse || test == Pair;
        AnchorBEVProbe p(online, 60, 0.1);
        const SE3 prior(SO3::exp(Vec3d(0.1, 0, 0.2)), Vec3d(test == FarPrior ? 6.01 : 6, 0, 9));
        p.SetQueryPrior(prior);
        if (test != NoActive) p.Active(p.Candidate(0, 35, online ? 10 : 0));
        if (test == Inactive) p.edge_loops_.front()->SetLevel(1);
        auto primary = p.Candidate(0, 60, 0, test == LowScore ? 1.39 : 1.4);
        primary.Tij_.translation() = Vec3d(0, 0, test == ShortMatch ? 6 : 6.01);
        if (test == PrimaryWins) primary = p.Candidate(0, 60, 0.1, 1.4);
        p.candidates_ = {primary, p.Candidate(1, 60, test == BackupWins ? 0 : 10)};
        auto retry = p.Candidate(0, 60, test == Translation ? 1.21 : 0);
        if (test == Rotation) retry.Tij_.so3() = SO3::exp(Vec3d(3.1 * M_PI / 180.0, 0, 0));
        if (test == Inconsistent) retry.consistent_ = false;
        if (test == Weak) retry.ndt_score_ = 0.6;
        if (online) {
            p.pending_ = {p.Candidate(0, 30)};
            if (test == Reverse) retry.overlap_ = p.pending_.front().overlap_ = 0.1;
        }
        p.results = {retry};
        p.ComputeLoopCandidates();
        assert(p.bev_seeds.empty() && p.refine_seeds.size() == size_t(test >= Inconsistent));
        if (!p.refine_seeds.empty()) {
            const SE3 centered(prior.so3(), Vec3d::Zero());
            assert((p.refine_seeds.front() - centered.matrix().cast<float>()).norm() < 1e-6);
        }
        if (test == Direct || test == Pair || test == PrimaryWins || test == BackupWins) {
            assert(p.pending_.empty() && p.candidates_.size() == (test == Pair ? 2 : 1));
            assert(p.candidates_.back().idx1_ == size_t(test == BackupWins));
            if (test == Direct) assert(p.PoseOptimization() && p.callbacks == 1 && p.edge_loops_.size() == 2);
        } else {
            assert(p.candidates_.empty() && p.pending_.size() == (online ? 2 : 1));
            if (online) assert(p.pending_.front().idx2_ == 30);
            assert(p.pending_.back().ndt_score_ == primary.ndt_score_);
            assert((p.pending_.back().Tij_.matrix() - primary.Tij_.matrix()).norm() == 0);
        }
    }
}

void IsolatedCenteredRetry() {
    // An unmatched retry keeps the full registration in a separate, per-query slot.
    {
        AnchorBEVProbe p(true, 110, 0.1);
        p.Active(p.Candidate(0, 10));
        auto retry = p.Candidate(0, 60, 0, 1.1);
        retry.forward_overlap_ = 0.71;
        retry.overlap_ = retry.reverse_overlap_ = 0.43;
        const auto primary = p.RunCentered(retry);
        p.RunCentered(retry);
        assert(p.candidates_.empty() && p.q4b_pending_.size() == 1);
        const auto& cached = p.q4b_pending_.front();
        assert(cached.ndt_score_ == 1.1 && cached.forward_overlap_ == 0.71 && cached.reverse_overlap_ == 0.43);
        assert(cached.overlap_ == 0.43 && cached.consistent_ && cached.registered_);
        assert(cached.Tij_.matrix() == retry.Tij_.matrix());
        assert(p.pending_.front().Tij_.matrix() == primary.Tij_.matrix());
        assert(!p.Confirm(p.Candidate(0, 81)));
        p.RunCentered(p.Candidate(0, 81), true);
        assert(p.candidates_.empty() && p.q4b_pending_.size() == 1);
    }
    // Test both cycle limits, online overlap, and admission through the existing optimizer.
    {
        for (const auto mode : {0, 1, 2, 3}) {
            AnchorBEVProbe p(true, 110, 0.1);
            p.Active(p.Candidate(0, 10));
            auto prev = p.Candidate(0, 60, 0, 1.15);
            auto next = p.Candidate(0, 81, mode == 1 ? 1.21 : 0);
            if (mode == 2) next.Tij_.so3() = SO3::exp(Vec3d(3.1 * M_PI / 180.0, 0, 0));
            prev.reverse_overlap_ = prev.overlap_ = 0.1;
            next.reverse_overlap_ = next.overlap_ = mode == 3 ? 0.1 : 0.4;
            p.RunCentered(prev);
            p.RunCentered(next);
            if (mode == 0) {
                assert(p.candidates_.size() == 2 && p.candidates_.front().ndt_score_ == 1.15);
                assert(p.candidates_.back().idx2_ == 81 && p.pending_.empty() && p.q4b_pending_.empty());
                assert(p.PoseOptimization() && p.callbacks == 1 && p.edge_loops_.size() == 3);
                assert(p.edge_loops_[1]->Level() == 0 && p.edge_loops_[2]->Level() == 0);
            } else {
                assert(p.candidates_.empty() && p.q4b_pending_.size() == 2);
            }
        }
    }
    // Rejected registrations leave only the original primaries eligible for ordinary confirmation.
    {
        AnchorBEVProbe p(false, 110, 0.1);
        p.Active(p.Candidate(0, 10));
        auto inconsistent = p.Candidate(0, 60);
        inconsistent.consistent_ = false;
        inconsistent.reverse_overlap_ = 0.04;
        auto weak = p.Candidate(0, 81, 0, 0.6);
        weak.registered_ = false;
        weak.reverse_overlap_ = std::numeric_limits<double>::quiet_NaN();
        p.RunCentered(inconsistent);
        p.RunCentered(weak);
        assert(p.q4b_pending_.empty() && p.candidates_.empty() && p.pending_.size() == 2);
    }
    // The ordinary confirmation entry point prunes both caches at the same boundary.
    {
        AnchorBEVProbe p(false, 110, 0.1);
        p.Active(p.Candidate(0, 10));
        p.RunCentered(p.Candidate(0, 60));
        const auto nonmatch = p.Candidate(0, 100, 10);
        assert(!p.Confirm(nonmatch) && p.pending_.size() == 1 && p.q4b_pending_.size() == 1);
        assert(!p.Confirm(p.Candidate(0, 101, 10)) && p.pending_.empty() && p.q4b_pending_.empty());
    }
}

}  // namespace lightning

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    using namespace lightning;
    if (argc == 2 && std::string_view(argv[1]) == "--q4b-only") {
        IsolatedCenteredRetry();
        std::cout << "PASS: 4 isolated Q4b scenarios\n";
        google::ShutdownGoogleLogging();
        return 0;
    }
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
    AnchorBEVTriggerBoundaries();
    AnchorBEVSelectionAndGates();
    AnchorRotationVeto();
    CenteredRetry();
    std::cout << "PASS: 69 production loop mechanism scenarios (51 existing, 4 veto, 14 centered retry)\n";
    IsolatedCenteredRetry();
    std::cout << "PASS: 4 isolated Q4b scenarios\n";
    google::ShutdownGoogleLogging();
    return 0;
}
