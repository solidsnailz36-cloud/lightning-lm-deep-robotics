#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>

#include "common/imu.h"

namespace lightning {

// Acquisition-time contract: IMUs may arrive up to 50 ms behind the newest
// sample. Only that closed prefix (including the right bracket) is consumable.
// This bounds reordering; it does not assert that the sensor has no sample gaps.
class ImuSync {
 public:
    static constexpr double ReorderWindow = 0.05;
    static constexpr double MissingProgress = 2.0;
    static constexpr size_t MaxImu = 2000, MaxLidar = 32;
    enum class Reason { Pending, Covered, Missing, QueueLimit, Drain };
    struct Counters {
        uint64_t accepted = 0, reordered = 0, duplicate = 0, late = 0, invalid = 0;
        uint64_t imu_overflow = 0, covered = 0, missing = 0, pressure = 0, drained = 0, dropped = 0;
    } counts;

    bool Push(const IMUPtr& imu) {
        const double stamp = imu->timestamp;
        if (!std::isfinite(stamp) || !imu->linear_acceleration.allFinite() ||
            !imu->angular_velocity.allFinite()) { ++counts.invalid; return false; }
        auto it = std::lower_bound(buffer_.begin(), buffer_.end(), stamp,
                                  [](const IMUPtr& a, double t) { return a->timestamp < t; });
        if ((it != buffer_.end() && (*it)->timestamp == stamp) || stamp == last_taken_) {
            ++counts.duplicate; return false;
        }
        if (stamp <= sealed_ || stamp < newest_ - ReorderWindow) { ++counts.late; return false; }
        if (stamp < newest_) ++counts.reordered;
        buffer_.insert(it, imu);
        newest_ = std::max(newest_, stamp);
        ++counts.accepted;
        if (buffer_.size() > MaxImu) {
            lost_until_ = std::max(lost_until_, buffer_.front()->timestamp);
            buffer_.pop_front();
            ++counts.imu_overflow;
        }
        return true;
    }

    Reason Take(double end, double latest_lidar_end, size_t lidar_count, bool can_coast,
                bool drain, std::deque<IMUPtr>& out) {
        out.clear();
        const double watermark = drain ? newest_ : newest_ - ReorderWindow;
        const auto right = std::lower_bound(buffer_.begin(), buffer_.end(), end,
                                           [](const IMUPtr& a, double t) { return a->timestamp < t; });
        const bool covered = right != buffer_.end() && (*right)->timestamp <= watermark;
        Reason reason = covered ? Reason::Covered : Reason::Pending;
        if (!covered) {
            if (drain) reason = Reason::Drain;
            else if (lidar_count >= MaxLidar) reason = Reason::QueueLimit;
            else if (can_coast && latest_lidar_end - end >= MissingProgress) reason = Reason::Missing;
            else return Reason::Pending;
        }
        if (reason == Reason::Covered && lost_until_ > sealed_) reason = Reason::QueueLimit;
        while (!buffer_.empty() && buffer_.front()->timestamp <= end) {
            out.push_back(buffer_.front());
            last_taken_ = buffer_.front()->timestamp;
            buffer_.pop_front();
        }
        // Peek, don't consume: the next scan needs this original right anchor.
        if (!buffer_.empty() && buffer_.front()->timestamp <= watermark) out.push_back(buffer_.front());
        sealed_ = std::max(sealed_, end);
        if (reason == Reason::Covered) ++counts.covered;
        else if (reason == Reason::Missing) ++counts.missing;
        else if (reason == Reason::QueueLimit) ++counts.pressure;
        else ++counts.drained;
        return reason;
    }

    const std::deque<IMUPtr>& Buffer() const { return buffer_; }
    double Newest() const { return newest_; }
    static const char* Name(Reason reason) {
        switch (reason) {
            case Reason::Covered: return "covered";
            case Reason::Missing: return "missing_input_progress";
            case Reason::QueueLimit: return "queue_limit";
            case Reason::Drain: return "drain";
            default: return "pending";
        }
    }

 private:
    std::deque<IMUPtr> buffer_;
    double newest_ = -std::numeric_limits<double>::infinity();
    double sealed_ = -std::numeric_limits<double>::infinity();
    double last_taken_ = -std::numeric_limits<double>::infinity();
    double lost_until_ = -std::numeric_limits<double>::infinity();
};

}  // namespace lightning
