#include "core/lio/imu_sync.h"
#include "core/lio/imu_processing.hpp"

#include <cassert>
#include <iostream>
#include <tuple>

using namespace lightning;

static IMUPtr Sample(double stamp) {
    auto imu = std::make_shared<IMU>();
    imu->timestamp = stamp;
    imu->linear_acceleration = Vec3d(0.2 * std::sin(stamp), 0.1, 9.81);
    imu->angular_velocity = Vec3d(0.01, 0.02, 0.1 * std::sin(stamp));
    return imu;
}

struct Result {
    std::vector<std::vector<double>> groups;
    std::vector<NavState> states;
    double coast = 0;
};

static Result Replay(double delay, bool reorder) {
    ImuSync sync;
    ImuProcess process;
    process.SetMotionGuard(true, true, 6, 40);
    process.SetOverlapDeskew(true);
    process.SetAccCov(Vec3d::Constant(0.1));
    process.SetGyrCov(Vec3d::Constant(0.1));
    ESKF state;
    Result result;
    std::deque<std::pair<double, IMUPtr>> arrivals;
    std::deque<double> scans;
    auto pump = [&] {
        while (!scans.empty()) {
            MeasureGroup group;
            group.lidar_begin_time_ = scans.front() - 0.1;
            group.lidar_end_time_ = scans.front();
            auto reason = sync.Take(scans.front(), scans.back(), scans.size(), process.IsIMUInited(), false,
                                    group.imu_);
            if (reason == ImuSync::Reason::Pending) break;
            assert(reason == ImuSync::Reason::Covered);
            std::vector<double> signature{group.lidar_begin_time_, group.lidar_end_time_};
            for (const auto& imu : group.imu_) {
                assert(imu->timestamp <= group.lidar_end_time_);
                signature.push_back(imu->timestamp);
                signature.push_back(imu->angular_velocity.z());
            }
            result.groups.push_back(signature);
            group.scan_.reset(new PointCloudType());
            CloudPtr deskew(new PointCloudType());
            const bool initialized = process.IsIMUInited();
            process.Process(group, state, deskew);
            result.coast += process.CoastTime();
            if (initialized) assert(state.GetX().timestamp_ == group.lidar_end_time_);
            result.states.push_back(state.GetX());
            scans.pop_front();
        }
    };
    for (int step = 0; step <= 1200; ++step) {
        const double now = 10.0 + step * 0.005;
        if (step <= 1000) {
            auto imu = Sample(now);
            const double due = now + delay + (reorder && step % 4 == 0 ? 0.012 : 0.0);
            auto at = std::upper_bound(arrivals.begin(), arrivals.end(), due,
                                      [](double t, const auto& a) { return t < a.first; });
            arrivals.insert(at, {due, imu});
        }
        while (!arrivals.empty() && arrivals.front().first <= now) {
            assert(sync.Push(arrivals.front().second));
            arrivals.pop_front();
            pump();
        }
        if (step > 0 && step <= 980 && step % 20 == 0) { scans.push_back(now); pump(); }
    }
    assert(scans.empty() && !result.groups.empty());
    assert(!reorder || sync.counts.reordered > 0);
    assert(result.coast == 0.0);
    return result;
}

int main(int, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_minloglevel = 2;
    const auto baseline = Replay(0, false);
    for (const auto trial : {std::make_pair(0.08, false), {0.2, false}, {0.5, false}, {0.2, true}}) {
        const auto delayed = Replay(trial.first, trial.second);
        assert(baseline.groups == delayed.groups);
        assert(baseline.states.size() == delayed.states.size());
        double max_position = 0, max_rotation = 0;
        for (size_t i = 0; i < baseline.states.size(); ++i) {
            auto expected = baseline.states[i], actual = delayed.states[i];
            assert((expected.ToState().array() == actual.ToState().array()).all());
            max_position = std::max(max_position, (baseline.states[i].pos_ - delayed.states[i].pos_).norm());
            max_rotation = std::max(max_rotation, (baseline.states[i].rot_.inverse() * delayed.states[i].rot_).log().norm());
        }
        std::cout << "delay=" << trial.first << " reorder=" << trial.second << " groups=" << delayed.groups.size()
                  << " position=" << max_position << " rotation=" << max_rotation << " coast=" << delayed.coast << '\n';
    }
    ImuSync boundary;
    std::deque<IMUPtr> group;
    assert(boundary.Push(Sample(1.0)) && boundary.Push(Sample(1.04)));
    assert(boundary.Take(1.02, 1.1, 1, true, false, group) == ImuSync::Reason::Pending);
    assert(boundary.Push(Sample(1.1)));
    assert(boundary.Take(1.02, 1.1, 1, true, false, group) == ImuSync::Reason::Covered);
    assert(group.size() == 1 && group.front()->timestamp == 1.0);
    assert(boundary.Buffer().front()->timestamp == 1.04);
    assert(boundary.Take(1.04, 1.1, 1, true, false, group) == ImuSync::Reason::Covered);
    assert(group.size() == 1 && group.front()->timestamp == 1.04);
    std::cout << "coverage seal and <=end consumption PASS\n";
    ImuSync sync;
    assert(sync.Push(Sample(20)));
    assert(!sync.Push(Sample(20)) && sync.counts.duplicate == 1);
    assert(sync.Push(Sample(20.1)));
    assert(!sync.Push(Sample(20.01)) && sync.counts.late == 1);
    assert(sync.Take(20.08, 20.18, 2, true, false, group) == ImuSync::Reason::Pending);
    assert(sync.Take(20.2, 22.19, 21, true, false, group) == ImuSync::Reason::Pending);
    assert(sync.Take(20.2, 22.21, 22, true, false, group) == ImuSync::Reason::Missing);
    assert(!sync.Push(Sample(20.15)));
    for (int i = 0; i < 43; ++i) {
        const double end = 20.3 + i * 0.1;
        assert(sync.Take(end, end + 2.01, 22, true, false, group) == ImuSync::Reason::Missing);
    }
    assert(sync.Push(Sample(24.6)) && sync.Push(Sample(24.7)));
    assert(sync.Take(24.6, 24.7, 1, true, false, group) == ImuSync::Reason::Covered);
    std::cout << "missing: bounded progress, recovery, late rejection PASS\n";
    ImuSync tail;
    assert(tail.Take(30, 30, 1, false, false, group) == ImuSync::Reason::Pending);
    assert(tail.Take(30, 30, 1, false, true, group) == ImuSync::Reason::Drain);
    assert(tail.Take(31, 31, 32, false, false, group) == ImuSync::Reason::QueueLimit);
    for (int i = 0; i < 2010; ++i) assert(tail.Push(Sample(32 + i * 0.005)));
    assert(tail.counts.imu_overflow == 10 && tail.Buffer().size() == ImuSync::MaxImu);
    assert(tail.Take(32.2, 32.2, 1, true, false, group) == ImuSync::Reason::QueueLimit);
    std::cout << "EOF/SaveMap drain and queue bounds PASS\n";
    return 0;
}
