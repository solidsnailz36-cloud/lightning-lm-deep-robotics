#pragma once

#ifndef FASTER_LIO_IMU_PROCESSING_H
#define FASTER_LIO_IMU_PROCESSING_H

#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <vector>

#include "common/eigen_types.h"
#include "common/measure_group.h"
#include "common/point_def.h"
#include "core/lio/eskf.hpp"
#include "core/lio/imu_filter.h"
#include "core/lio/pose6d.h"
#include "utils/timer.h"

namespace lightning {

/// IMU处理类
class ImuProcess {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit ImuProcess(bool online_mode = true);
    ~ImuProcess();

    void Reset();
    void SetExtrinsic(const Vec3d &transl, const Mat3d &rot);
    void SetGyrCov(const Vec3d &scaler);
    void SetAccCov(const Vec3d &scaler);
    void SetGyrBiasCov(const Vec3d &b_g);
    void SetAccBiasCov(const Vec3d &b_a);

    void Process(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &scan);

    void SetLastCorrection(const NavState &state) {
        last_correction_ = state.timestamp_;
        forward_ = std::clamp((state.rot_.inverse() * state.vel_).x(), -3.0, 3.0);
    }
    double MissingImuTime() const { return missing_imu_time_; }
    double CoastTime() const { return coast_time_; }
    const char* CoastReason() const { return coast_reason_; }
    bool Recovering(double stamp) const { return stamp < recovery_until_; }
    void ObserveMotion(const NavState &prev, const NavState &curr) {
        const double dt = curr.timestamp_ - prev.timestamp_;
        if (prev.timestamp_ < sparse_until_ || dt < 0.02 || dt > 0.25) return;
        const Vec3d omega = (prev.rot_.inverse() * curr.rot_).log() / dt;
        const Vec3d velocity = (curr.pos_ - prev.pos_) / dt;
        if (omega.norm() > 3.0 || velocity.norm() > 5.0) return;
        const double gain = motion_stamp_ > prev.timestamp_ - 0.35 ? 0.65 : 1.0;
        scan_omega_ += gain * (omega - scan_omega_);
        scan_velocity_ += gain * (velocity - scan_velocity_);
        motion_stamp_ = curr.timestamp_;
    }
    bool IsIMUInited() const { return imu_need_init_ == false; }
    void SetUseIMUFilter(bool enabled) { use_imu_filter_ = enabled; }
    void SetOverlapDeskew(bool enabled) { overlap_deskew_ = enabled; }
    void SetMotionGuard(bool gap_guard, bool physical, double max_gyro, double max_acc) {
        gap_guard_ = gap_guard;
        physical_filter_ = physical;
        max_gyro_ = max_gyro;
        max_acc_ = max_acc;
    }
    void PredictLatest(ESKF &state, double dt, const IMU &sample) const {
        if (gap_guard_ && dt > 0.1) {
            state.Coast(dt);
            return;
        }
        const IMU clean = use_imu_filter_ && physical_filter_
                              ? IMUFilter::LimitMotion(sample, max_gyro_, max_acc_) : sample;
        state.Predict(dt, Q_, clean.angular_velocity, clean.linear_acceleration);
    }
    bool UseIMUFilter() const { return use_imu_filter_; }

    double GetMeanAccNorm() const { return mean_acc_.norm(); }

    Eigen::Matrix<double, 12, 12> Q_;
    Vec3d cov_acc_;
    Vec3d cov_gyr_;
    Vec3d cov_acc_scale_;
    Vec3d cov_gyr_scale_;
    Vec3d cov_bias_gyr_;
    Vec3d cov_bias_acc_;

   private:
    void IMUInit(const MeasureGroup &meas, ESKF &kf_state, int &N);
    void UndistortPcl(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &pcl_out);

    static inline constexpr int max_init_count_ = 20;

    PointCloudType::Ptr cur_pcl_un_ = nullptr;
    lightning::IMUPtr last_imu_ = nullptr;
    std::deque<lightning::IMUPtr> imu_queue_;

    std::vector<Pose6D> imu_pose_;
    bool overlap_deskew_ = false;
    std::deque<Pose6D> motion_history_;  // absolute interval start, acceleration and angular rate
    Mat3d R_lidar_imu_ = Mat3d ::Identity();
    Vec3d t_lidar_mu_ = Vec3d ::Zero();
    Vec3d mean_acc_ = Vec3d::Zero();
    Vec3d mean_gyr_ = Vec3d::Zero();
    IMUPtr filtered_right_;
    double warned_gap_tail_ = -1.0;
    double coast_time_ = 0.0;
    const char* coast_reason_ = "none";
    double missing_imu_time_ = 0.0;
    double sparse_until_ = -1.0;
    double last_correction_ = -1.0;
    double forward_ = 0.0;
    double recovery_until_ = -1.0;
    double motion_stamp_ = -1.0;
    Vec3d scan_omega_ = Vec3d::Zero();
    Vec3d scan_velocity_ = Vec3d::Zero();
    Vec3d angvel_last_ = Vec3d ::Zero();
    Vec3d acc_s_last_ = Vec3d ::Zero();

    double last_lidar_end_time_ = 0;
    int init_iter_num_ = 1;
    bool b_first_frame_ = true;
    bool imu_need_init_ = true;

    const bool online_mode_;
    bool use_imu_filter_ = true;
    bool gap_guard_ = false;
    bool physical_filter_ = false;
    double max_gyro_ = 6.0;
    double max_acc_ = 40.0;
    IMUFilter filter_;
};

inline ImuProcess::ImuProcess(bool online_mode)
    : b_first_frame_(true), imu_need_init_(true), online_mode_(online_mode) {
    init_iter_num_ = 1;
    Q_.setZero();
    Q_.diagonal() << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5;
    cov_acc_ = Vec3d(0.1, 0.1, 0.1);
    cov_gyr_ = Vec3d(0.1, 0.1, 0.1);
    cov_bias_gyr_ = Vec3d(0.0001, 0.0001, 0.0001);
    cov_bias_acc_ = Vec3d(0.0001, 0.0001, 0.0001);
    mean_acc_ = Vec3d(0, 0, -1.0);
    mean_gyr_ = Vec3d(0, 0, 0);
    last_imu_.reset(new lightning::IMU());
}

inline ImuProcess::~ImuProcess() {}

inline void ImuProcess::Reset() {
    mean_acc_ = Vec3d(0, 0, -1.0);
    mean_gyr_ = Vec3d(0, 0, 0);
    angvel_last_.setZero();

    imu_need_init_ = true;
    init_iter_num_ = 1;
    motion_history_.clear();
    filtered_right_.reset();
    last_lidar_end_time_ = 0;
    imu_queue_.clear();
    imu_pose_.clear();
    last_imu_.reset(new lightning::IMU());
    cur_pcl_un_.reset(new PointCloudType());
}

inline void ImuProcess::SetExtrinsic(const Vec3d &transl, const Mat3d &rot) {
    t_lidar_mu_ = transl;
    R_lidar_imu_ = rot;
}

inline void ImuProcess::SetGyrCov(const Vec3d &scaler) { cov_gyr_scale_ = scaler; }

inline void ImuProcess::SetAccCov(const Vec3d &scaler) { cov_acc_scale_ = scaler; }

inline void ImuProcess::SetGyrBiasCov(const Vec3d &b_g) { cov_bias_gyr_ = b_g; }

inline void ImuProcess::SetAccBiasCov(const Vec3d &b_a) { cov_bias_acc_ = b_a; }

inline void ImuProcess::IMUInit(const MeasureGroup &meas, ESKF &kf_state, int &N) {
    /** 1. initializing the gravity_, gyro bias, acc and gyro covariance
     ** 2. normalize the acceleration measurenments to unit gravity_ **/

    Vec3d cur_acc, cur_gyr;

    if (b_first_frame_) {
        Reset();
        N = 1;
        b_first_frame_ = false;
        const auto &imu_acc = meas.imu_.front()->linear_acceleration;
        const auto &gyr_acc = meas.imu_.front()->angular_velocity;
        mean_acc_ = imu_acc;
        mean_gyr_ = gyr_acc;
    }

    for (const auto &imu : meas.imu_) {
        const auto &imu_acc = imu->linear_acceleration;
        const auto &gyr_acc = imu->angular_velocity;
        cur_acc = imu_acc;
        cur_gyr = gyr_acc;

        mean_acc_ += (cur_acc - mean_acc_) / N;
        mean_gyr_ += (cur_gyr - mean_gyr_) / N;

        cov_acc_ =
            cov_acc_ * (N - 1.0) / N + (cur_acc - mean_acc_).cwiseProduct(cur_acc - mean_acc_) * (N - 1.0) / (N * N);
        cov_gyr_ =
            cov_gyr_ * (N - 1.0) / N + (cur_gyr - mean_gyr_).cwiseProduct(cur_gyr - mean_gyr_) * (N - 1.0) / (N * N);

        N++;
    }

    auto init_state = kf_state.GetX();
    init_state.timestamp_ = meas.imu_.back()->timestamp;
    init_state.grav_ = S2(-mean_acc_ / mean_acc_.norm() * G_m_s2);
    init_state.bg_ = mean_gyr_;
    init_state.offset_t_lidar_ = t_lidar_mu_;
    init_state.offset_R_lidar_ = R_lidar_imu_;
    kf_state.ChangeX(init_state);

    auto init_P = kf_state.GetP();
    init_P.setIdentity();
    init_P(6, 6) = init_P(7, 7) = init_P(8, 8) = 0.00001;
    init_P(9, 9) = init_P(10, 10) = init_P(11, 11) = 0.00001;
    init_P(15, 15) = init_P(16, 16) = init_P(17, 17) = 0.0001;
    init_P(18, 18) = init_P(19, 19) = init_P(20, 20) = 0.001;
    init_P(21, 21) = init_P(22, 22) = 0.00001;
    kf_state.ChangeP(init_P);

    last_imu_ = meas.imu_.back();
}

inline void ImuProcess::UndistortPcl(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &pcl_out) {
    /*** add the imu_ of the last frame-tail to the of current frame-head ***/
    auto v_imu = meas.imu_;
    v_imu.push_front(last_imu_);
    const double imu_end_time = v_imu.back()->timestamp;

    const double &pcl_beg_time = meas.lidar_begin_time_;
    const double &pcl_end_time = meas.lidar_end_time_;

    /*** Initialize IMU pose ***/
    auto imu_state = kf_state.GetX();
    imu_pose_.clear();
    const double anchor = last_lidar_end_time_ > 0 ? last_lidar_end_time_ : last_imu_->timestamp;
    imu_pose_.emplace_back(overlap_deskew_ ? anchor - pcl_beg_time : 0.0, acc_s_last_, angvel_last_,
                           imu_state.vel_, imu_state.pos_, imu_state.rot_.matrix());
    if (overlap_deskew_) {
        // Reconstruct the overlap backwards from the corrected pose, without re-integrating the filter.
        for (auto it = motion_history_.rbegin(); it != motion_history_.rend(); ++it) {
            auto &right = imu_pose_.back();
            if (right.offset_time <= 0) break;
            const double left = std::max(0.0, it->offset_time - pcl_beg_time);
            const double span = right.offset_time - left;
            if (span <= 0) continue;
            right.gyr = it->gyr;
            right.acc = it->acc;
            Pose6D prev = right;
            prev.offset_time = left;
            prev.rot = right.rot * math::exp(-right.gyr, span).matrix();
            prev.pos -= right.vel * span - 0.5 * right.acc * span * span;
            prev.vel -= right.acc * span;
            imu_pose_.push_back(prev);
        }
        std::reverse(imu_pose_.begin(), imu_pose_.end());
    }

    /*** forward propagation at each imu_ point ***/
    Vec3d angvel_avr, acc_avr, acc_imu, vel_imu, pos_imu;
    Mat3d R_imu;

    double dt = 0;
    Vec3d acc = Vec3d::Zero();
    Vec3d gyro = Vec3d::Zero();

    if (use_imu_filter_) {
        // The carry sample is already filtered. Never feed it back into the history.
        for (size_t i = 1; i < v_imu.size(); ++i) {
            if (filtered_right_ && v_imu[i]->timestamp == filtered_right_->timestamp) {
                v_imu[i] = filtered_right_;
                continue;
            }
            if (gap_guard_ && i > 0 && v_imu[i]->timestamp - v_imu[i-1]->timestamp > 0.1)
                filter_ = IMUFilter();
            const IMU clean = physical_filter_ ? IMUFilter::LimitMotion(*v_imu[i], max_gyro_, max_acc_)
                                               : filter_.Filter(*v_imu[i]);
            v_imu[i] = std::make_shared<IMU>(clean);
        }
    }

    // A scan-derived twist is reliable only while scans arrive regularly.
    const double scan_dt = pcl_end_time - anchor;
    if (online_mode_ ? scan_dt >= 1.0 : scan_dt > 0.25) {
        sparse_until_ = pcl_end_time + 0.15;
        motion_stamp_ = -1.0;
    }
    const bool sparse = pcl_end_time < sparse_until_;
    const double limit = last_correction_ + 0.35;
    const bool outage = gap_guard_ && sparse && last_correction_ >= 0 && pcl_end_time > limit;
    if (outage) recovery_until_ = std::max(recovery_until_, pcl_end_time + 0.4);
    auto constrain = [&](double stamp, double step) {
        if (!outage || stamp <= limit) return;
        const double elapsed = std::min(stamp - limit, step);
        auto state = kf_state.GetX();
        Vec3d body = state.rot_.inverse() * state.vel_;
        body.x() = forward_ + (body.x() - forward_) * std::exp(-elapsed);
        body.y() *= std::exp(-5.0 * elapsed);
        body.z() *= std::exp(-8.0 * elapsed);
        if (body.norm() > 3.5) body *= 3.5 / body.norm();
        const Vec3d velocity = state.rot_ * body;
        state.pos_ += 0.5 * elapsed * (velocity - state.vel_);
        state.vel_ = velocity;
        kf_state.ChangeX(state);
    };
    missing_imu_time_ = 0.0;
    double cursor = anchor;
    auto coast_to = [&](double stamp, double last_sample) {
        stamp = std::min(stamp, pcl_end_time);
        const double duration = stamp - cursor;
        if (duration <= 0) return;
        coast_time_ += duration;
        // Measure the full IMU gap across scan boundaries, including empty scans.
        if (stamp - last_sample > 0.15) recovery_until_ = stamp + 1.5;
        const bool recovering = Recovering(stamp);
        if (recovering) missing_imu_time_ += duration;
        if (!recovering || (sparse && !outage)) {
            const Vec3d v0 = kf_state.GetX().vel_;
            kf_state.Coast(duration);
            angvel_last_.setZero();
            acc_s_last_ = (kf_state.GetX().vel_ - v0) / duration;
        } else {
            if (!outage && !sparse && cursor - motion_stamp_ < 0.35) {
                auto start = kf_state.GetX();
                start.vel_ = scan_velocity_;
                kf_state.ChangeX(start);
                imu_pose_.back().vel = scan_velocity_;
                angvel_last_ = scan_omega_;
                const double tilt_rate = angvel_last_.head<2>().norm();
                if (tilt_rate > 0.8) angvel_last_.head<2>() *= 0.8 / tilt_rate;
            }
            // Use the same body rate and world velocity for propagation and deskew.
            acc_s_last_.setZero();
            // Bound extrapolated turns when both sensors are silent.
            if (outage) {
                angvel_last_.head<2>().setZero();
                angvel_last_.z() *= std::min(1.0, 0.12 / duration);
            }
            kf_state.Coast(duration, angvel_last_, outage);
            constrain(stamp, duration);
        }
        const auto &end = kf_state.GetX();
        imu_pose_.emplace_back(stamp - pcl_beg_time, acc_s_last_, angvel_last_, end.vel_, end.pos_, end.rot_.matrix());
        if (overlap_deskew_)
            motion_history_.emplace_back(cursor, acc_s_last_, angvel_last_, Vec3d::Zero(), Vec3d::Zero(), Mat3d::Identity());
        cursor = stamp;
        LOG(INFO) << "IMU coast seconds: " << duration;
    };
    for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++) {
        auto &&head = *(it_imu);
        auto &&tail = *(it_imu + 1);

        if (gap_guard_) {
            if (tail->timestamp <= cursor || cursor >= pcl_end_time) continue;
            const double sample_gap = tail->timestamp - head->timestamp;
            if (sample_gap > 0.1 && tail->timestamp != warned_gap_tail_) {
                warned_gap_tail_ = tail->timestamp;
                LOG(WARNING) << "get abnormal dt: " << sample_gap;
            }
            if (sample_gap > 0.03) {
                coast_reason_ = "sample_gap";
                coast_to(tail->timestamp, head->timestamp);
                gyro = tail->angular_velocity;
                acc = tail->linear_acceleration * (G_m_s2 / mean_acc_.norm());
                continue;
            }
        }
        const double left = std::max(cursor, head->timestamp);
        const double right = std::min(pcl_end_time, tail->timestamp);
        if (right <= left) continue;
        // Linear quadrature over just the unconsumed, scan-clipped interval.
        // The original right sample remains available to the following scan.
        const double head_weight = (tail->timestamp - 0.5 * (left + right)) /
                                   (tail->timestamp - head->timestamp);
        angvel_avr = head_weight * head->angular_velocity + (1.0 - head_weight) * tail->angular_velocity;
        acc_avr = head_weight * head->linear_acceleration + (1.0 - head_weight) * tail->linear_acceleration;
        acc_avr *= G_m_s2 / mean_acc_.norm();
        dt = right - cursor;
        cursor = right;

        acc = acc_avr;
        gyro = angvel_avr;

        if (dt > 0.1) {
            LOG(ERROR) << "get abnormal dt: " << dt;
            kf_state.SetTime((*it_imu)->timestamp);
            break;
        }

        Q_.block<3, 3>(0, 0).diagonal() = cov_gyr_;
        Q_.block<3, 3>(3, 3).diagonal() = cov_acc_;
        Q_.block<3, 3>(6, 6).diagonal() = cov_bias_gyr_;
        Q_.block<3, 3>(9, 9).diagonal() = cov_bias_acc_;
        kf_state.Predict(dt, Q_, gyro, acc);
        constrain(cursor, dt);

        // LOG(INFO) << "gyro: " << gyro.transpose() << ", dt: " << dt;

        // LOG(INFO) << "acc: " << acc.transpose() << " grav: " << kf_state.GetX().grav_.vec_.norm()
        //           << ", vel: " << kf_state.GetX().vel_.transpose() << ", dt: " << dt;

        /* save the poses at each IMU measurements */
        imu_state = kf_state.GetX();
        angvel_last_ = angvel_avr - imu_state.bg_;
        acc_s_last_ = imu_state.rot_ * (acc_avr - imu_state.ba_);
        for (int i = 0; i < 3; i++) {
            acc_s_last_[i] += imu_state.grav_[i];
        }
        if (kf_state.ConstantVelocity()) {
            // Deskew with the same translational model used by prediction.
            acc_s_last_.setZero();
        }

        if (overlap_deskew_ && tail->timestamp > pcl_end_time - 0.25) {
            motion_history_.emplace_back(cursor - dt, acc_s_last_, angvel_last_, Vec3d::Zero(),
                                         Vec3d::Zero(), Mat3d::Identity());
        }
        const double offs_t = cursor - pcl_beg_time;
        imu_pose_.emplace_back(
            Pose6D(offs_t, acc_s_last_, angvel_last_, imu_state.vel_, imu_state.pos_, imu_state.rot_.matrix()));
    }

    /*** calculated the pos and attitude prediction at the frame-end ***/
    dt = pcl_end_time - cursor;
    if (gap_guard_ && (dt > 0.03 || cursor == anchor)) {
        coast_reason_ = "uncovered_tail";
        coast_to(pcl_end_time, std::min(imu_end_time, pcl_end_time));
    } else if (dt > 0) {
        if (gap_guard_) {
            // The latest measured sample is the causal boundary value for this short remainder.
            gyro = v_imu.back()->angular_velocity;
            acc = v_imu.back()->linear_acceleration * (G_m_s2 / mean_acc_.norm());
        }
        kf_state.Predict(dt, Q_, gyro, acc);
        constrain(pcl_end_time, dt);
        if (gap_guard_) {
            const auto &end = kf_state.GetX();
            angvel_last_ = gyro - end.bg_;
            acc_s_last_ = end.rot_ * (acc - end.ba_) + end.grav_.vec_;
            if (kf_state.ConstantVelocity()) acc_s_last_.setZero();
            imu_pose_.emplace_back(pcl_end_time - pcl_beg_time, acc_s_last_, angvel_last_, end.vel_, end.pos_,
                                   end.rot_.matrix());
            if (overlap_deskew_) {
                motion_history_.emplace_back(cursor, acc_s_last_, angvel_last_, Vec3d::Zero(), Vec3d::Zero(),
                                             Mat3d::Identity());
            }
        }
    }
    kf_state.SetTime(pcl_end_time);

    imu_state = kf_state.GetX();
    filtered_right_.reset();
    for (const auto& imu : v_imu) {
        if (imu->timestamp <= pcl_end_time) last_imu_ = imu;
        else { filtered_right_ = imu; break; }
    }
    last_lidar_end_time_ = pcl_end_time;
    while (!motion_history_.empty() && motion_history_.front().offset_time < pcl_end_time - 0.25)
        motion_history_.pop_front();

    /*** sort point clouds by offset time ***/
    pcl_out = meas.scan_;
    auto earlier = [](const PointType &a, const PointType &b) { return a.timestamp < b.timestamp; };
    if (!std::is_sorted(pcl_out->begin(), pcl_out->end(), earlier)) {
        std::sort(pcl_out->begin(), pcl_out->end(), earlier);
    }

    /*** undistort each lidar point (backward propagation) ***/
    if (pcl_out->empty()) {
        return;
    }

    auto it_pcl = pcl_out->points.end() - 1;
    for (auto it_kp = imu_pose_.end() - 1; it_kp != imu_pose_.begin(); it_kp--) {
        auto head = it_kp - 1;
        auto tail = it_kp;
        R_imu = (head->rot);
        vel_imu = (head->vel);
        pos_imu = (head->pos);
        acc_imu = (tail->acc);
        angvel_avr = (tail->gyr);

        for (; it_pcl->timestamp * 1e-3 >= head->offset_time; --it_pcl) {
            dt = it_pcl->timestamp / double(1000) - head->offset_time;

            /* Transform to the 'end' frame, using only the rotation
             * Note: Compensation direction is INVERSE of Frame's moving direction
             * So if we want to compensate a point at timestamp-i to the frame-e
             * p_compensate = R_imu_e ^ T * (R_i * P_i + T_ei) where T_ei is represented in global frame */
            Mat3d R_i(R_imu * math::exp(angvel_avr, dt).matrix());

            Vec3d P_i(it_pcl->x, it_pcl->y, it_pcl->z);
            Vec3d T_ei(pos_imu + vel_imu * dt + 0.5 * acc_imu * dt * dt - imu_state.pos_);
            Vec3d p_compensate = imu_state.offset_R_lidar_.inverse() *
                                 (imu_state.rot_.inverse() *
                                      (R_i * (imu_state.offset_R_lidar_ * P_i + imu_state.offset_t_lidar_) + T_ei) -
                                  imu_state.offset_t_lidar_);  // not accurate!

            // save Undistorted points and their rotation
            it_pcl->x = p_compensate(0);
            it_pcl->y = p_compensate(1);
            it_pcl->z = p_compensate(2);

            if (it_pcl == pcl_out->points.begin()) return;
        }
    }
}

inline void ImuProcess::Process(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &scan) {
    coast_time_ = 0.0;
    coast_reason_ = "none";
    if (meas.imu_.empty() && (imu_need_init_ || !gap_guard_)) {
        scan.reset(new PointCloudType());
        return;
    }

    if (imu_need_init_) {
        /// The very first lidar frame
        auto initial = meas;
        while (!initial.imu_.empty() && initial.imu_.back()->timestamp > meas.lidar_end_time_)
            initial.imu_.pop_back();
        if (initial.imu_.empty()) return;
        IMUInit(initial, kf_state, init_iter_num_);
        last_lidar_end_time_ = meas.lidar_end_time_;
        kf_state.SetTime(meas.lidar_end_time_);

        imu_need_init_ = true;

        last_imu_ = initial.imu_.back();

        auto imu_state = kf_state.GetX();
        if (init_iter_num_ > max_init_count_) {
            cov_acc_ *= pow(G_m_s2 / mean_acc_.norm(), 2);
            imu_need_init_ = false;

            cov_acc_ = cov_acc_scale_;
            cov_gyr_ = cov_gyr_scale_;
            LOG(INFO) << "imu init done, bg: " << imu_state.bg_.transpose() << ", ba: " << imu_state.ba_.transpose();
        } else {
            LOG(INFO) << "waiting for imu init ... " << init_iter_num_;
        }

        return;
    }

    Timer::Evaluate([&, this]() { UndistortPcl(meas, kf_state, scan); }, "Undistort Pcl");
}
}  // namespace lightning

#endif
