// Standalone integration fixture. Build command is recorded with the experiment.
#include "core/lio/laser_mapping.h"
#include "wrapper/bag_io.h"
#include "core/lio/imu_processing.hpp"
#include <tbb/global_control.h>
#include <cassert>
#include <iostream>

using namespace lightning;

namespace lightning {
// Exercise the exact production grouping and IMU integrator without the costly
// local-map correction. This fixture does not qualify corrected raw LIO SE3.
struct LaserMappingSyncTest {
    static void Run(LaserMapping& lio, bool drain) {
        if (!lio.SyncPackages(drain)) return;
        if (lio.input_callback_) lio.input_callback_(lio.measures_);
        // Scan boundaries were computed from the real preprocessed cloud above.
        // Empty only the deskew payload: this fixture qualifies grouping and
        // inertial propagation, not point deskew or the LiDAR correction.
        const auto scan = lio.measures_.scan_;
        lio.measures_.scan_.reset(new PointCloudType());
        lio.p_imu_->Process(lio.measures_, lio.kf_, lio.scan_undistort_);
        lio.measures_.scan_ = scan;
        lio.WriteRawState();
    }
};
}  // namespace lightning

struct Trial {
    LaserMapping lio;
    double delay;
    std::deque<std::pair<double, IMUPtr>> pending;
    std::vector<std::vector<double>> groups;
    explicit Trial(double latency, bool online, const std::string& config, const std::string& output)
        : lio([&] { LaserMapping::Options o; o.online_mode_ = online; return o; }()), delay(latency) {
        setenv("LIGHTNING_RAW_SE3", output.c_str(), 1);
        assert(lio.Init(config));
        lio.SetInputCallback([this](const MeasureGroup& input) {
            std::vector<double> row{input.lidar_begin_time_, input.lidar_end_time_};
            for (const auto& imu : input.imu_) {
                assert(imu->timestamp <= input.lidar_end_time_);
                row.push_back(imu->timestamp);
                for (int k = 0; k < 3; ++k) row.push_back(imu->angular_velocity[k]);
                for (int k = 0; k < 3; ++k) row.push_back(imu->linear_acceleration[k]);
            }
            groups.push_back(std::move(row));
        });
    }
    void Pump(bool drain = false) {
        do {
            const auto count = lio.PendingScans();
            LaserMappingSyncTest::Run(lio, drain);
            if (lio.PendingScans() >= count) break;
        } while (lio.PendingScans());
    }
    void Advance(double now) {
        while (!pending.empty() && pending.front().first <= now) {
            lio.ProcessIMU(pending.front().second);
            pending.pop_front();
            Pump();
        }
    }
};

int main(int argc, char** argv) {
    assert(argc == 5);
    google::InitGoogleLogging(argv[0]);
    FLAGS_minloglevel = 2;
    tbb::global_control threads(tbb::global_control::max_allowed_parallelism, 4);
    const std::string prefix = argv[4];
    std::vector<std::unique_ptr<Trial>> trials;
    for (double delay : {0.0, 0.08, 0.2, 0.5}) {
        if (delay > 0 && std::getenv("LIGHTNING_NATIVE_SINGLE")) break;
        trials.emplace_back(new Trial(delay, delay > 0, argv[2], prefix + "_" + std::to_string(delay) + ".csv"));
    }
    double clock = 0, first = -1;
    const double horizon = std::stod(argv[3]);
    size_t imu_count = 0, lidar_count = 0;
    RosbagIO bag(argv[1]);
    const auto advance = [&](double stamp) {
        clock = std::max(clock, stamp);
        if (first < 0) first = stamp;
        if (clock - first > horizon) { debug::flg_exit = true; return false; }
        for (auto& trial : trials) trial->Advance(clock);
        return true;
    };
    bag.AddImuHandle("/IMU", [&](IMUPtr imu) {
        if (!advance(imu->timestamp)) return false;
        ++imu_count;
        for (auto& trial : trials) {
            trial->pending.push_back({clock + trial->delay, imu});
            trial->Advance(clock);
        }
        return true;
    });
    bag.AddPointCloud2Handle("/LIDAR/POINTS", [&](sensor_msgs::msg::PointCloud2::SharedPtr cloud) {
        if (!advance(ToSec(cloud->header.stamp))) return false;
        ++lidar_count;
        for (auto& trial : trials) { trial->lio.ProcessPointCloud2(cloud); trial->Pump(); }
        return true;
    });
    bag.Go();
    for (auto& trial : trials) {
        trial->Advance(clock + 1);
        trial->Pump(true);
        FLAGS_minloglevel = 0;
        FLAGS_logtostderr = true;
        trial->lio.ReportSync();
        FLAGS_minloglevel = 2;
        assert(trial->lio.PendingScans() == 0);
        assert(trial->groups == trials.front()->groups);
        std::cout << "delay=" << trial->delay << " groups=" << trial->groups.size() << " grouping_exact=1\n";
    }
    std::cout << "input lidar=" << lidar_count << " imu=" << imu_count << " horizon=" << horizon << '\n';
}
