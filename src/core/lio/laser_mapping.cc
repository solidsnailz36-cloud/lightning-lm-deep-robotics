#include <pcl/common/transforms.h>
#include <yaml-cpp/yaml.h>
#include <fstream>
#include <cstdlib>

#include "common/options.h"
#include "core/lightning_math.hpp"
#include "laser_mapping.h"
#include "core/lio/imu_processing.hpp"
#include "ui/pangolin_window.h"
#include "wrapper/ros_utils.h"
#include "utils/console.h"
#include "utils/pointcloud_utils.h"

namespace lightning {

NavState LaserMapping::GetIMUState() const {
    if (p_imu_->IsIMUInited() && !flg_first_scan_) {
        return kf_imu_.GetX();
    } else {
        NavState s;
        s.pose_is_ok_ = false;
        return s;
    }
}

bool LaserMapping::Init(const std::string &config_yaml) {
    LOG(INFO) << "init laser mapping from " << config_yaml;
    if (!LoadParamsFromYAML(config_yaml)) {
        return false;
    }

    // localmap init (after LoadParams)
    ivox_ = std::make_shared<IVoxType>(ivox_options_);

    // esekf init
    ESKF::Options eskf_options;
    eskf_options.max_iterations_ = fasterlio::NUM_MAX_ITERATIONS;
    eskf_options.epsi_ = 1e-3 * Eigen::Matrix<double, 23, 1>::Ones();
    eskf_options.lidar_obs_func_ = [this](NavState &s, ESKF::CustomObservationModel &obs) { ObsModel(s, obs); };
    eskf_options.use_aa_ = use_aa_;
    kf_.Init(eskf_options);

    if (const char* path = std::getenv("LIGHTNING_RAW_SE3")) {
        if (*path) {
            raw_states_.open(path, std::ios::out | std::ios::trunc);
            if (!raw_states_) { LOG(ERROR) << "Cannot open LIGHTNING_RAW_SE3: " << path; return false; }
            raw_states_ << "scan_end,x,y,z,qx,qy,qz,qw,sync_reason,coast_seconds,coast_reason\n";
        }
    }
    return true;
}

bool LaserMapping::LoadParamsFromYAML(const std::string &yaml_file) {
    // get params from yaml
    int lidar_type, ivox_nearby_type;
    double gyr_cov, acc_cov, b_gyr_cov, b_acc_cov;
    double filter_size_scan;
    Vec3d lidar_T_wrt_IMU;
    Mat3d lidar_R_wrt_IMU;

    auto yaml = YAML::LoadFile(yaml_file);
    try {
        fasterlio::NUM_MAX_ITERATIONS = yaml["fasterlio"]["max_iteration"].as<int>();
        fasterlio::ESTI_PLANE_THRESHOLD = yaml["fasterlio"]["esti_plane_threshold"].as<float>();

        filter_size_scan = yaml["fasterlio"]["filter_size_scan"].as<float>();
        filter_size_map_min_ = yaml["fasterlio"]["filter_size_map"].as<float>();
        keep_first_imu_estimation_ = yaml["fasterlio"]["keep_first_imu_estimation"].as<bool>();
        gyr_cov = yaml["fasterlio"]["gyr_cov"].as<float>();
        acc_cov = yaml["fasterlio"]["acc_cov"].as<float>();
        b_gyr_cov = yaml["fasterlio"]["b_gyr_cov"].as<float>();
        b_acc_cov = yaml["fasterlio"]["b_acc_cov"].as<float>();
        preprocess_->Blind() = yaml["fasterlio"]["blind"].as<double>();
        preprocess_->TimeScale() = yaml["fasterlio"]["time_scale"].as<double>();
        lidar_type = yaml["fasterlio"]["lidar_type"].as<int>();
        preprocess_->NumScans() = yaml["fasterlio"]["scan_line"].as<int>();
        preprocess_->PointFilterNum() = yaml["fasterlio"]["point_filter_num"].as<int>();
        extrinsic_est_en_ = yaml["fasterlio"]["extrinsic_est_en"].as<bool>();
        extrinT_ = yaml["fasterlio"]["extrinsic_T"].as<std::vector<double>>();
        extrinR_ = yaml["fasterlio"]["extrinsic_R"].as<std::vector<double>>();

        ivox_options_.resolution_ = yaml["fasterlio"]["ivox_grid_resolution"].as<float>();
        ivox_nearby_type = yaml["fasterlio"]["ivox_nearby_type"].as<int>();
        use_aa_ = yaml["fasterlio"]["use_aa"].as<bool>();
        // Preserve the historical default, but honor the Mid360 preset's raw IMU setting.
        const auto lio = yaml["fasterlio"];
        tilt_weight_ = lidar_type == 3 ? lio["imu_tilt_weight"].as<double>(0.0) : 0;
        if (!(tilt_weight_ >= 0 && tilt_weight_ <= 3000)) return false;
        p_imu_->SetUseIMUFilter(lio["imu_filter"].as<bool>(true));
        gap_guard_ = lidar_type == 3 && lio["imu_gap_guard"].as<bool>(true);
        const double max_gyro = lio["max_gyro_rad_s"].as<double>(6.0);
        const double max_acc = lio["max_acc_m_s2"].as<double>(40.0);
        if (!(max_gyro > 0 && max_acc > 0)) return false;
        p_imu_->SetMotionGuard(gap_guard_, lidar_type == 3 && lio["physical_imu_filter"].as<bool>(true),
                               max_gyro, max_acc);
        preprocess_->sanitize_time_ = lidar_type == 3 && lio["sanitize_lidar_time"].as<bool>(true);
        const auto motion_model = yaml["fasterlio"]["motion_model"].as<std::string>("inertial");
        if (motion_model != "inertial" && motion_model != "constant_velocity") {
            LOG(ERROR) << "Unknown motion_model: " << motion_model;
            return false;
        }
        kf_.SetConstantVelocity(motion_model == "constant_velocity");
        options_.kf_dis_th_ = yaml["fasterlio"]["kf_dis_th"].as<double>(options_.kf_dis_th_);
        options_.kf_angle_th_ =
            yaml["fasterlio"]["kf_angle_th"].as<double>(options_.kf_angle_th_ * 180.0 / M_PI) * M_PI / 180.0;
        if (options_.kf_dis_th_ <= 0 || options_.kf_angle_th_ <= 0) {
            LOG(ERROR) << "Keyframe thresholds must be positive";
            return false;
        }

        skip_lidar_num_ = yaml["fasterlio"]["skip_lidar_num"].as<int>();
        enable_skip_lidar_ = skip_lidar_num_ > 0;

    } catch (...) {
        LOG(ERROR) << "bad conversion";
        return false;
    }

    LOG(INFO) << "lidar_type " << lidar_type;
    if (lidar_type == 1) {
        preprocess_->SetLidarType(LidarType::AVIA);
        LOG(INFO) << "Using Livox LiDAR";
    } else if (lidar_type == 2) {
        preprocess_->SetLidarType(LidarType::VELO32);
        LOG(INFO) << "Using Velodyne 32 Lidar";
    } else if (lidar_type == 3) {
        preprocess_->SetLidarType(LidarType::ROBOSENSE);
        p_imu_->SetOverlapDeskew(preprocess_->sanitize_time_);
        LOG(INFO) << "Using RoboSense LiDAR";
    } else {
        LOG(WARNING) << "unknown lidar_type";
        return false;
    }

    if (ivox_nearby_type == 0) {
        ivox_options_.nearby_type_ = IVoxType::NearbyType::CENTER;
    } else if (ivox_nearby_type == 6) {
        ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY6;
    } else if (ivox_nearby_type == 18) {
        ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY18;
    } else if (ivox_nearby_type == 26) {
        ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY26;
    } else {
        LOG(WARNING) << "unknown ivox_nearby_type, use NEARBY18";
        ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY18;
    }

    voxel_scan_.setLeafSize(filter_size_scan, filter_size_scan, filter_size_scan);

    lidar_T_wrt_IMU = math::VecFromArray<double>(extrinT_);
    lidar_R_wrt_IMU = math::MatFromArray<double>(extrinR_);

    p_imu_->SetExtrinsic(lidar_T_wrt_IMU, lidar_R_wrt_IMU);
    p_imu_->SetGyrCov(Vec3d(gyr_cov, gyr_cov, gyr_cov));
    p_imu_->SetAccCov(Vec3d(acc_cov, acc_cov, acc_cov));
    p_imu_->SetGyrBiasCov(Vec3d(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu_->SetAccBiasCov(Vec3d(b_acc_cov, b_acc_cov, b_acc_cov));

    return true;
}

LaserMapping::LaserMapping(Options options) : options_(options) {
    preprocess_.reset(new PointCloudPreprocess());
    p_imu_.reset(new ImuProcess(options_.online_mode_));
}

void LaserMapping::ProcessIMU(const lightning::IMUPtr &imu) {
    publish_count_++;

    double timestamp = imu->timestamp;

    UL lock(mtx_buffer_);
    const auto overflow = imu_sync_.counts.imu_overflow;
    if (!imu_sync_.Push(imu)) {
        LOG_EVERY_N(WARNING, 200) << "Rejected IMU: invalid/duplicate/outside 50 ms reorder boundary";
        return;
    }
    if (imu_sync_.counts.imu_overflow != overflow) {
        LOG_EVERY_N(ERROR, 200) << "IMU synchronization queue overflow";
    }

    if (p_imu_->IsIMUInited() && !flg_first_scan_) {
        /// 更新最新imu状态
        const double dt = timestamp - kf_imu_.GetX().timestamp_;
        if (dt > 0) {
            p_imu_->PredictLatest(kf_imu_, dt, *imu);
            kf_imu_.SetTime(timestamp);
        }

        // LOG(INFO) << "newest wrt lidar: " << timestamp - kf_.GetX().timestamp_;

        /// 更新ui
        if (ui_) {
            ui_->UpdateNavState(kf_imu_.GetX());
        }
    }

    last_timestamp_imu_ = imu_sync_.Newest();
}

bool LaserMapping::Run(bool quiet_sync, bool drain) {
    if (!SyncPackages(drain)) {
        if (!quiet_sync) LOG(INFO) << "Waiting for synchronized LiDAR/IMU input";
        return false;
    }
    const bool updated = RunSynchronized(measures_);
    if (p_imu_->CoastTime() > 0) { ++coast_scans_; coast_seconds_ += p_imu_->CoastTime(); }
    WriteRawState();
    return updated;
}

void LaserMapping::WriteRawState() {
    if (!raw_states_.is_open() || !p_imu_->IsIMUInited()) return;
    const auto state = kf_.GetX();
    const auto q = state.rot_.unit_quaternion();
    raw_states_ << std::setprecision(17) << lidar_end_time_ << ',' << state.pos_.x() << ',' << state.pos_.y()
                << ',' << state.pos_.z() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w()
                << ',' << ImuSync::Name(sync_reason_) << ',' << p_imu_->CoastTime() << ',' << p_imu_->CoastReason() << '\n';
}

void LaserMapping::ReportSync() {
    if (raw_states_.is_open()) raw_states_.flush();
    const auto& c = imu_sync_.counts;
    LOG(INFO) << "LIO sync: accepted=" << c.accepted << " reordered=" << c.reordered
              << " duplicate=" << c.duplicate << " late=" << c.late << " invalid=" << c.invalid
              << " imu_overflow=" << c.imu_overflow << " covered=" << c.covered << " missing=" << c.missing
              << " pressure=" << c.pressure << " drained=" << c.drained << " dropped=" << c.dropped
              << " pending=" << lidar_buffer_.size() << " coast_scans=" << coast_scans_
              << " coast_seconds=" << coast_seconds_;
}

bool LaserMapping::RunSynchronized(const MeasureGroup& input) {
    measures_ = input;
    lidar_end_time_ = measures_.lidar_end_time_;
    // Snapshot before ImuProcess sorts and deskews the shared cloud in place.
    if (input_callback_) input_callback_(measures_);

    /// IMU process, kf prediction, undistortion
    const bool imu_was_initialized = p_imu_->IsIMUInited();
    p_imu_->Process(measures_, kf_, scan_undistort_);

    if (scan_undistort_->empty() || (scan_undistort_ == nullptr)) {
        if (imu_was_initialized) LOG(WARNING) << "No point, skip this scan!";
        else LOG(INFO) << "Initializing IMU; waiting for the first deskewed scan";
        return false;
    }

    /// the first scan
    if (flg_first_scan_) {
        LOG(INFO) << "first scan pts: " << scan_undistort_->size();

        state_point_ = kf_.GetX();
        scan_down_world_->resize(scan_undistort_->size());
        for (int i = 0; i < scan_undistort_->size(); i++) {
            PointBodyToWorld(scan_undistort_->points[i], scan_down_world_->points[i]);
        }
        ivox_->AddPoints(scan_down_world_->points);

        first_lidar_time_ = measures_.lidar_end_time_;
        state_point_.timestamp_ = lidar_end_time_;
        flg_first_scan_ = false;
        UpdateIMUPrediction();
        return true;
    }

    const bool recovering = p_imu_->Recovering(lidar_end_time_);
    if (enable_skip_lidar_ && !recovering) {
        skip_lidar_cnt_++;
        skip_lidar_cnt_ = skip_lidar_cnt_ % skip_lidar_num_;

        if (skip_lidar_cnt_ != 0) {
            /// 更新UI中的内容
            if (ui_) {
                ui_->UpdateNavState(kf_.GetX());
                ui_->UpdateScan(scan_undistort_, kf_.GetX().GetPose());
            }

            return false;
        }
    }

    // LOG(INFO) << "LIO get cloud at beg: " << std::setprecision(14) << measures_.lidar_begin_time_
    //           << ", end: " << measures_.lidar_end_time_;

    if (last_lidar_time_ > 0 && (measures_.lidar_begin_time_ - last_lidar_time_) > 0.5) {
        LOG(ERROR) << "检测到雷达断流，时长：" << (measures_.lidar_begin_time_ - last_lidar_time_);
    }

    last_lidar_time_ = measures_.lidar_begin_time_;

    flg_EKF_inited_ = (measures_.lidar_begin_time_ - first_lidar_time_) >= fasterlio::INIT_TIME;

    /// downsample
    scan_down_body_ = VoxelGrid(scan_undistort_, voxel_scan_.getLeafSize()[0]);

    int cur_pts = scan_down_body_->size();
    if (cur_pts < 5) {
        LOG(WARNING) << "Too few points, skip this scan!" << scan_undistort_->size() << ", " << scan_down_body_->size();
        return false;
    }

    if (cur_pts < (scan_undistort_->size() * 0.1)) {
        /// 降采样太狠了,有效点数不够，用

        scan_down_body_ = VoxelGrid(scan_undistort_, 0.1f);
        cur_pts = scan_down_body_->size();
    }

    const double gap = recovering && last_updated_scan_ ? lidar_end_time_ - last_updated_state_.timestamp_ : 0.0;
    const double missing = p_imu_->MissingImuTime();
    const bool blind_turn = gap > 0.0 && missing > 0.08;
    if (gap >= 0.8 || blind_turn) {
        const bool short_gap = gap < 0.8;
        const int stride = short_gap ? std::max(1, (cur_pts + 127) / 128) : std::max(1, cur_pts / 256);
        auto seed = kf_.GetX();
        const auto score = [&](const NavState& pose) {
            const Mat3f rot = (pose.rot_ * pose.offset_R_lidar_).matrix().cast<float>();
            const Vec3f pos = (pose.rot_ * pose.offset_t_lidar_ + pose.pos_).cast<float>();
            double sum = 0;
            PointType q{};
            PointVector neighbors;
            for (int i = 0; i < cur_pts; i += stride) {
                q.getVector3fMap() = rot * scan_down_body_->points[i].getVector3fMap() + pos;
                if (q.getVector3fMap().allFinite() && ivox_->GetClosestPoint(q, neighbors, 1, 0.4)) {
                    const float d2 = (q.getVector3fMap() - neighbors.front().getVector3fMap()).squaredNorm();
                    sum += std::max(0.0f, 1.0f - d2 / 0.16f);
                }
            }
            return sum;
        };
        const double initial = score(seed);
        double best = initial;
        auto consider = [&](const NavState& trial) {
            const double quality = score(trial);
            if (quality > best) {
                best = quality;
                seed = trial;
            }
        };
        if (short_gap) {
            const int samples = (cur_pts + stride - 1) / stride;
            const bool search = initial < 0.50 * samples;
            if (search) {
                const auto sweep = [&](double degrees, int steps) {
                    const auto center = seed;
                    for (int k = -steps; k <= steps; ++k) {
                        if (k == 0) continue;
                        auto trial = center;
                        trial.rot_ = SO3::exp(Vec3d(0, 0, k * degrees * M_PI / 180.0)) * center.rot_;
                        consider(trial);
                    }
                };
                sweep(6.0, 3);
                sweep(2.0, 2);
                if (best > std::max(0.15 * samples, initial * 1.30)) {
                    kf_.ChangeX(seed);
                }
            }
        } else {
            // A turn during a joint outage may put distant returns outside the local voxel neighborhood.
            if (blind_turn) {
                const auto center = seed;
                const int steps = std::clamp(static_cast<int>(std::ceil(missing * 20)), 3, 12);
                for (int k = -steps; k <= steps; ++k) {
                    auto trial = center;
                    trial.rot_ = SO3::exp(Vec3d(0, 0, k * 0.05)) * center.rot_;
                    consider(trial);
                }
            }
            auto alternate = seed;
            alternate.pos_ = last_updated_state_.pos_ + last_updated_state_.vel_ * gap;
            consider(alternate);
            alternate.pos_.z() = last_updated_state_.pos_.z();
            consider(alternate);
            for (double step : {0.6, 0.25, 0.1}) {
                const auto center = seed;
                for (int i = -3; i <= 3; ++i) {
                    for (int j = -1; j <= 1; ++j) {
                        auto trial = center;
                        trial.pos_ += center.rot_ * Vec3d(i * step, j * step, 0);
                        consider(trial);
                    }
                }
                const auto translated = seed;
                for (int i = -2; i <= 2; ++i) {
                    for (int j = -1; j <= 1; ++j) {
                        auto trial = translated;
                        trial.pos_.z() += j * step;
                        trial.rot_ = SO3::exp(Vec3d(0, 0, i * step * 0.12)) * translated.rot_;
                        consider(trial);
                    }
                }
            }
            if (best > std::max(20.0, initial * 1.15)) kf_.ChangeX(seed);
            auto prior = kf_.GetP();
            prior.diagonal().segment<3>(0).array() += 0.04 * std::min(gap * gap, 25.0);
            prior.diagonal().segment<3>(12).array() += 0.1 * std::min(gap, 5.0);
            kf_.ChangeP(prior);
        }
    }
    bool rejected = false;
    scan_down_world_->resize(cur_pts);
    nearest_points_.resize(cur_pts);

    Timer::Evaluate(
        [&, this]() {
            // 成员变量预分配
            residuals_.resize(cur_pts, 0);
            point_selected_surf_.resize(cur_pts, 1);
            plane_coef_.resize(cur_pts, Vec4f::Zero());

            auto old_state = kf_.GetX();
            const auto old_cov = kf_.GetP();
            if (recovering) {
                // Decouple biases from LiDAR innovations during inertial gaps.
                auto prior = old_cov;
                prior.block<6, 15>(15, 0).setZero();
                prior.block<15, 6>(0, 15).setZero();
                prior.block<6, 2>(15, 21).setZero();
                prior.block<2, 6>(21, 15).setZero();
                kf_.ChangeP(prior);
            }

            scan_up_.setZero();
            if (tilt_weight_ > 0 && !measures_.imu_.empty()) {
                auto sample_it = measures_.imu_.end();
                while (sample_it != measures_.imu_.begin() && (*(sample_it - 1))->timestamp > lidar_end_time_)
                    --sample_it;
                if (sample_it != measures_.imu_.begin()) {
                    const auto& sample = **(sample_it - 1);
                    const double age = lidar_end_time_ - sample.timestamp;
                    if (age >= 0 && age < 0.015 && std::abs(sample.up_body.squaredNorm() - 1.0) < 0.01) {
                        // Rotate body up to scan end using only the last available angular velocity.
                        const Vec3d up = SO3::exp((old_state.bg_ - sample.angular_velocity) * age) * sample.up_body;
                        const Vec3d measured = old_state.rot_ * up;
                        if (up_map_.isZero()) up_map_ = measured;
                        if (measured.dot(up_map_) > 0.98) scan_up_ = up;
                    }
                }
            }
            kf_.Update(ESKF::ObsType::LIDAR, 1e-3);
            state_point_ = kf_.GetX();

            if (gap_guard_ && (effect_feat_num_ < (gap >= 0.8 ? std::clamp(cur_pts / 10, 12, 200) : 12) || !state_point_.ToState().allFinite() ||
                               !kf_.GetP().allFinite() || (state_point_.pos_ - old_state.pos_).norm() > 2.0 ||
                               (state_point_.rot_.inverse() * old_state.rot_).log().norm() > 0.6)) {
                rejected = true;
                old_state.vel_ *= 0.5;
                kf_.ChangeX(old_state);
                kf_.ChangeP(old_cov);
                state_point_ = old_state;
                LOG(WARNING) << "Rejected degraded LiDAR update, matches: " << effect_feat_num_;
            }
            if (keep_first_imu_estimation_ && all_keyframes_.size() < 5 &&
                (old_state.rot_.inverse() * state_point_.rot_).log().norm() > 0.3 * M_PI / 180) {
                kf_.ChangeX(old_state);
                state_point_ = old_state;

                LOG(INFO) << "set state as prediction";
            }

            state_point_.timestamp_ = measures_.lidar_end_time_;
            euler_cur_ = state_point_.rot_;
            pos_lidar_ = state_point_.pos_ + state_point_.rot_ * state_point_.offset_t_lidar_;
        },
        "IEKF Solve and Update");

    // update local map
    if (!rejected) Timer::Evaluate([&, this]() { MapIncremental(); }, "    Incremental Mapping");

    LOG(INFO) << "[ mapping ]: In num: " << scan_undistort_->points.size() << " down " << cur_pts
              << " Map grid num: " << ivox_->NumValidGrids() << " effect num : " << effect_feat_num_;
    console::Odometry(cur_pts, effect_feat_num_, state_point_.pos_.x(), state_point_.pos_.y(), state_point_.pos_.z());

    if (rejected) {
        UpdateIMUPrediction();
        return false;
    }
    if (options_.is_in_slam_mode_) {
        p_imu_->SetLastCorrection(state_point_);
        if (last_updated_scan_ && effect_feat_num_ >= 200) p_imu_->ObserveMotion(last_updated_state_, state_point_);
        last_updated_scan_ = scan_undistort_;
        last_updated_state_ = state_point_;
    }
    /// keyframes
    if (last_kf_ == nullptr) {
        MakeKF();
    } else {
        SE3 last_pose = last_kf_->GetLIOPose();
        SE3 cur_pose = state_point_.GetPose();
        if ((last_pose.translation() - cur_pose.translation()).norm() > options_.kf_dis_th_ ||
            (last_pose.so3().inverse() * cur_pose.so3()).log().norm() > options_.kf_angle_th_) {
            MakeKF();
        } else if (!options_.is_in_slam_mode_ && (state_point_.timestamp_ - last_kf_->GetState().timestamp_) > 2.0) {
            MakeKF();
        }
    }

    UpdateIMUPrediction();

    if (ui_) {
        ui_->UpdateScan(scan_undistort_, state_point_.GetPose());
    }

    return true;
}

void LaserMapping::UpdateIMUPrediction() {
    // Seed prediction from an initialized scan state, including the first scan.
    kf_imu_ = kf_;
    // This pose is at scan end, which can lie between two IMU samples. Starting
    // from the preceding IMU timestamp would integrate that partial span twice.
    kf_imu_.SetTime(lidar_end_time_);
    for (const auto &imu : imu_sync_.Buffer()) {
        const double dt = imu->timestamp - kf_imu_.GetX().timestamp_;
        if (dt > 0) {
            p_imu_->PredictLatest(kf_imu_, dt, *imu);
            kf_imu_.SetTime(imu->timestamp);
        }
    }
}

void LaserMapping::MakeKF() {
    MakeKF(scan_undistort_, state_point_);
}

bool LaserMapping::FlushLastScan() {
    if (!last_updated_scan_ || !last_kf_ || last_updated_state_.timestamp_ <= last_kf_->GetState().timestamp_)
        return false;
    MakeKF(last_updated_scan_, last_updated_state_);
    return true;
}

void LaserMapping::MakeKF(const CloudPtr& scan, const NavState& state) {
    Keyframe::Ptr kf = std::make_shared<Keyframe>(kf_id_++, scan, state);

    if (last_kf_) {
        // LOG(INFO) << "last kf lio: " << last_kf_->GetLIOPose().translation().transpose()
        //           << ", opt: " << last_kf_->GetOptPose().translation().transpose();

        /// opt pose 用之前的递推
        SE3 delta = last_kf_->GetLIOPose().inverse() * kf->GetLIOPose();
        kf->SetOptPose(last_kf_->GetOptPose() * delta);
    } else {
        kf->SetOptPose(kf->GetLIOPose());
    }

    kf->SetState(state);
    console::Keyframe();

    LOG(INFO) << "LIO: create kf " << kf->GetID() << ", state: " << state.pos_.transpose()
              << ", kf opt pose: " << kf->GetOptPose().translation().transpose()
              << ", lio pose: " << kf->GetLIOPose().translation().transpose() << ", time: " << std::setprecision(14)
              << state.timestamp_;

    if (options_.is_in_slam_mode_) {
        all_keyframes_.emplace_back(kf);
    }

    last_kf_ = kf;
}

void LaserMapping::ProcessPointCloud2(const sensor_msgs::msg::PointCloud2::SharedPtr &msg) {
    UL preprocess_lock(mtx_preprocess_);
    Timer::Evaluate(
        [&, this]() {
            scan_count_++;
            double timestamp = ToSec(msg->header.stamp);
            const bool timed = preprocess_->sanitize_time_;
            if (timestamp < last_timestamp_lidar_ - (timed ? 0.02 : 0.0)) {
                LOG(ERROR) << "lidar loop back, dt: " << timestamp - last_timestamp_lidar_;
                return;
            }

            CloudPtr cloud(new PointCloudType());
            preprocess_->Process(msg, cloud);
            double begin = timestamp;
            if (timed) {
                if (cloud->size() < 2 || cloud->back().timestamp <= cloud->front().timestamp) {
                    LOG(WARNING) << "No usable scan time interval";
                    return;
                }
                const double end = timestamp + cloud->back().timestamp * 1e-3;
                if (end <= last_accepted_end_) {
                    LOG(WARNING) << "Discard stale scan end, dt: " << end - last_accepted_end_;
                    return;
                }
                if (timestamp < last_timestamp_lidar_) LOG(INFO) << "Accepted interleaved header";
                last_accepted_end_ = end;
                const double first_ms = cloud->front().timestamp;
                begin += first_ms * 1e-3;
                for (auto &pt : *cloud) pt.timestamp -= first_ms;
            }
            UL lock(mtx_buffer_);
            lidar_buffer_.push_back(cloud);
            time_buffer_.push_back(begin);
            const double latest_imu = last_timestamp_imu_;
            last_timestamp_lidar_ = std::max(last_timestamp_lidar_, timestamp);
            lock.unlock();
            LOG(INFO) << "get cloud at " << std::setprecision(14) << timestamp << ", latest imu: " << latest_imu;
        },
        "Preprocess (Standard)");
}

void LaserMapping::ProcessPointCloud2(const livox_ros_driver2::msg::CustomMsg::SharedPtr &msg) {
    UL preprocess_lock(mtx_preprocess_);
    Timer::Evaluate(
        [&, this]() {
            scan_count_++;
            double timestamp = ToSec(msg->header.stamp);
            if (timestamp < last_timestamp_lidar_) {
                LOG(WARNING) << "Discard out-of-order LiDAR scan, dt: " << timestamp - last_timestamp_lidar_;
                return;
            }

            // LOG(INFO) << "get cloud at " << std::setprecision(14) << timestamp
            //           << ", latest imu: " << last_timestamp_imu_;

            CloudPtr cloud(new PointCloudType());
            preprocess_->Process(msg, cloud);

            UL lock(mtx_buffer_);
            lidar_buffer_.push_back(cloud);
            time_buffer_.push_back(timestamp);
            last_timestamp_lidar_ = timestamp;
        },
        "Preprocess (Standard)");
}

void LaserMapping::ProcessPointCloud2(CloudPtr cloud) {
    UL preprocess_lock(mtx_preprocess_);
    Timer::Evaluate(
        [&, this]() {
            scan_count_++;

            double timestamp = math::ToSec(cloud->header.stamp);
            if (timestamp < last_timestamp_lidar_) {
                // Match the raw PointCloud2 path: retaining an older scan can
                // integrate backwards and separate clouds from their time queue.
                LOG(WARNING) << "Discard out-of-order LiDAR scan, dt: " << timestamp - last_timestamp_lidar_;
                return;
            }

            UL lock(mtx_buffer_);
            lidar_buffer_.push_back(cloud);
            time_buffer_.push_back(timestamp);
            last_timestamp_lidar_ = timestamp;
        },
        "Preprocess (Standard)");
}

bool LaserMapping::SyncPackages(bool drain) {
    if (lidar_buffer_.empty()) return false;

    /*** push a lidar scan ***/
    if (!lidar_pushed_) {
        measures_.scan_ = lidar_buffer_.front();
        measures_.lidar_begin_time_ = time_buffer_.front();

        if (measures_.scan_->points.size() <= 1) {
            LOG(WARNING) << "Too few input point cloud!";
            lidar_end_time_ = measures_.lidar_begin_time_ + lidar_mean_scantime_;
        } else if (!preprocess_->sanitize_time_ &&
                   measures_.scan_->points.back().timestamp / double(1000) < 0.5 * lidar_mean_scantime_) {
            lidar_end_time_ = measures_.lidar_begin_time_ + lidar_mean_scantime_;
        } else {
            scan_num_++;
            lidar_end_time_ = measures_.lidar_begin_time_ + measures_.scan_->points.back().timestamp / double(1000);
            lidar_mean_scantime_ +=
                (measures_.scan_->points.back().timestamp / double(1000) - lidar_mean_scantime_) / scan_num_;
        }

        lo::lidar_time_interval = lidar_mean_scantime_;

        measures_.lidar_end_time_ = lidar_end_time_;
        lidar_pushed_ = true;
    }

    const auto& latest = lidar_buffer_.back();
    const double latest_end = time_buffer_.back() + (latest->empty() ? lidar_mean_scantime_ :
                                                   latest->back().timestamp * 1e-3);
    sync_reason_ = imu_sync_.Take(lidar_end_time_, latest_end, lidar_buffer_.size(),
                                 gap_guard_ && p_imu_->IsIMUInited(), drain, measures_.imu_);
    if (sync_reason_ == ImuSync::Reason::Pending) return false;

    lidar_buffer_.pop_front();
    time_buffer_.pop_front();
    lidar_pushed_ = false;
    if (sync_reason_ != ImuSync::Reason::Covered) {
        LOG_EVERY_N(WARNING, 20) << "Degraded LIO sync: " << ImuSync::Name(sync_reason_)
                                << " scan_end=" << std::setprecision(17) << lidar_end_time_;
        if (!p_imu_->IsIMUInited() || !gap_guard_) {
            ++imu_sync_.counts.dropped;
            LOG_EVERY_N(WARNING, 20) << "Discard uncovered scan: IMU coast unavailable";
            return false;
        }
    }
    return true;
}

void LaserMapping::MapIncremental() {
    PointVector points_to_add;
    PointVector point_no_need_downsample;

    size_t cur_pts = scan_down_body_->size();
    points_to_add.reserve(cur_pts);
    point_no_need_downsample.reserve(cur_pts);

    std::vector<size_t> index(cur_pts);
    for (size_t i = 0; i < cur_pts; ++i) {
        index[i] = i;
    }

    std::for_each(index.begin(), index.end(), [&](const size_t &i) {
        /* transform to world frame */
        PointBodyToWorld(scan_down_body_->points[i], scan_down_world_->points[i]);

        /* decide if need add to map */
        PointType &point_world = scan_down_world_->points[i];
        if (!nearest_points_[i].empty() && flg_EKF_inited_) {
            const PointVector &points_near = nearest_points_[i];

            Eigen::Vector3f center =
                ((point_world.getVector3fMap() / filter_size_map_min_).array().floor() + 0.5) * filter_size_map_min_;

            Eigen::Vector3f dis_2_center = points_near[0].getVector3fMap() - center;

            if (fabs(dis_2_center.x()) > 0.5 * filter_size_map_min_ &&
                fabs(dis_2_center.y()) > 0.5 * filter_size_map_min_ &&
                fabs(dis_2_center.z()) > 0.5 * filter_size_map_min_) {
                point_no_need_downsample.emplace_back(point_world);
                return;
            }

            bool need_add = true;
            float dist = math::calc_dist(point_world.getVector3fMap(), center);
            if (points_near.size() >= fasterlio::NUM_MATCH_POINTS) {
                for (int readd_i = 0; readd_i < fasterlio::NUM_MATCH_POINTS; readd_i++) {
                    if (math::calc_dist(points_near[readd_i].getVector3fMap(), center) < dist + 1e-6) {
                        need_add = false;
                        break;
                    }
                }
            }

            if (need_add) {
                points_to_add.emplace_back(point_world);  // FIXME 这并发可能有点问题
            }
        } else {
            points_to_add.emplace_back(point_world);
        }
    });

    Timer::Evaluate(
        [&, this]() {
            ivox_->AddPoints(points_to_add);
            ivox_->AddPoints(point_no_need_downsample);
        },
        "    IVox Add Points");
}

/**
 * Lidar point cloud registration
 * will be called by the eskf custom observation model
 * compute point-to-plane residual here
 * @param s kf state
 * @param ekfom_data H matrix
 */
void LaserMapping::ObsModel(NavState &s, ESKF::CustomObservationModel &obs) {
    int cnt_pts = scan_down_body_->size();

    std::vector<size_t> index(cnt_pts);
    for (size_t i = 0; i < index.size(); ++i) {
        index[i] = i;
    }

    Timer::Evaluate(
        [&, this]() {
            Mat3f R_wl = (s.rot_ * s.offset_R_lidar_).matrix().cast<float>();
            Vec3f t_wl = (s.rot_ * s.offset_t_lidar_ + s.pos_).cast<float>();

            std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&](const size_t &i) {
                PointType &point_body = scan_down_body_->points[i];
                PointType &point_world = scan_down_world_->points[i];

                /* transform to world frame */
                Vec3f p_body = point_body.getVector3fMap();
                point_world.getVector3fMap() = R_wl * p_body + t_wl;
                point_world.intensity = point_body.intensity;

                auto &points_near = nearest_points_[i];
                points_near.clear();

                /** Find the closest surfaces in the map **/
                // if (obs.converge_) {
                ivox_->GetClosestPoint(point_world, points_near, fasterlio::NUM_MATCH_POINTS);
                point_selected_surf_[i] = points_near.size() >= fasterlio::MIN_NUM_MATCH_POINTS;
                if (point_selected_surf_[i]) {
                    point_selected_surf_[i] =
                        math::esti_plane(plane_coef_[i], points_near, fasterlio::ESTI_PLANE_THRESHOLD);
                }

                if (point_selected_surf_[i]) {
                    auto temp = point_world.getVector4fMap();
                    temp[3] = 1.0;
                    float pd2 = plane_coef_[i].dot(temp);

                    bool valid_corr = p_body.norm() > 81 * pd2 * pd2;
                    if (valid_corr) {
                        point_selected_surf_[i] = true;
                        residuals_[i] = pd2;
                    } else {
                        point_selected_surf_[i] = false;
                    }
                }
            });
        },
        "    ObsModel (Lidar Match)");

    effect_feat_num_ = 0;

    corr_pts_.resize(cnt_pts);
    corr_norm_.resize(cnt_pts);
    for (int i = 0; i < cnt_pts; i++) {
        if (point_selected_surf_[i]) {
            corr_norm_[effect_feat_num_] = plane_coef_[i];
            corr_pts_[effect_feat_num_] = scan_down_body_->points[i].getVector4fMap();
            corr_pts_[effect_feat_num_][3] = residuals_[i];

            effect_feat_num_++;
        }
    }
    corr_pts_.resize(effect_feat_num_);
    corr_norm_.resize(effect_feat_num_);

    if (effect_feat_num_ < 1) {
        obs.valid_ = false;
        LOG(WARNING) << "No Effective Points!";
        return;
    }

    Timer::Evaluate(
        [&, this]() {
            /*** Computation of Measurement Jacobian matrix H and measurements vector ***/
            obs.h_x_ = Eigen::MatrixXd::Zero(effect_feat_num_, 12);  // 23
            obs.residual_.resize(effect_feat_num_);

            index.resize(effect_feat_num_);
            const Mat3f off_R = s.offset_R_lidar_.matrix().cast<float>();
            const Vec3f off_t = s.offset_t_lidar_.cast<float>();
            const Mat3f Rt = s.rot_.matrix().transpose().cast<float>();

            std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&](const size_t &i) {
                Vec3f point_this_be = corr_pts_[i].head<3>();
                Mat3f point_be_crossmat = math::SKEW_SYM_MATRIX(point_this_be);
                Vec3f point_this = off_R * point_this_be + off_t;
                Mat3f point_crossmat = math::SKEW_SYM_MATRIX(point_this);

                /*** get the normal vector of closest surface/corner ***/
                Vec3f norm_vec = corr_norm_[i].head<3>();

                /*** calculate the Measurement Jacobian matrix H ***/
                Vec3f C(Rt * norm_vec);
                Vec3f A(point_crossmat * C);

                if (extrinsic_est_en_) {
                    Vec3f B(point_be_crossmat * off_R.transpose() * C);
                    obs.h_x_.block<1, 12>(i, 0) << norm_vec[0], norm_vec[1], norm_vec[2], A[0], A[1], A[2], B[0], B[1],
                        B[2], C[0], C[1], C[2];
                } else {
                    obs.h_x_.block<1, 12>(i, 0) << norm_vec[0], norm_vec[1], norm_vec[2], A[0], A[1], A[2], 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0;
                }

                /// 增加了cauchy's robust kernel
                float res = -corr_pts_[i][3];
                float rho, drho;

                const float delta = 2.0;
                const float dsqr = delta * delta;
                const float dsqr_inv = 1.0 / dsqr;

                if (res >= 0) {
                    rho = dsqr * std::log(1 + res * dsqr_inv);
                    drho = 1.0 / (1 + res * dsqr_inv);
                } else {
                    rho = -dsqr * std::log(1 - res * dsqr_inv);
                    drho = 1.0 / (1 - res * dsqr_inv);
                }

                obs.residual_(i) = rho;
                obs.h_x_.block<1, 12>(i, 0) = obs.h_x_.block<1, 12>(i, 0).eval() * drho;

                // obs.residual_(i) = res;
            });
        },
        "    ObsModel (IEKF Build Jacobian)");

    /// 填入中位数平方误差
    if (!scan_up_.isZero() && effect_feat_num_ >= 12) {
        // R^T up has rank two. Yaw about gravity and all translations remain free.
        const Vec3d predicted = s.rot_.inverse() * up_map_;
        const Vec3d error = scan_up_ - predicted;
        const double scale = tilt_weight_ * std::min(1.0, 0.035 / std::max(1e-9, error.norm()));
        obs.h_x_.conservativeResize(effect_feat_num_ + 3, 12);
        obs.h_x_.bottomRows(3).setZero();
        obs.h_x_.block<3, 3>(effect_feat_num_, 3) = scale * SO3::hat(predicted);
        obs.residual_.conservativeResize(effect_feat_num_ + 3);
        obs.residual_.tail<3>() = scale * error;
    }
    std::vector<double> res_sq2;
    for (size_t i = 0; i < cnt_pts; ++i) {
        if (point_selected_surf_[i]) {
            double r = residuals_[i];
            res_sq2.emplace_back(r * r);
        }
    }

    if (!res_sq2.empty()) {
        std::sort(res_sq2.begin(), res_sq2.end());
        obs.lidar_residual_mean_ = res_sq2[res_sq2.size() / 2];
        obs.lidar_residual_max_ = res_sq2[res_sq2.size() - 1];
        // LOG(INFO) << "residual mean: " << obs.lidar_residual_mean_ << ", max: " << obs.lidar_residual_max_
        //           << ", 85%: " << res_sq2[res_sq2.size() * 0.85];
    }
}

///////////////////////////  private method /////////////////////////////////////////////////////////////////////

CloudPtr LaserMapping::GetGlobalMap(bool use_lio_pose, bool use_voxel, float res) {
    CloudPtr global_map(new PointCloudType);

    for (auto &kf : all_keyframes_) {
        CloudPtr cloud = kf->GetCloud();

        CloudPtr cloud_filter(new PointCloudType);

        if (use_voxel) {
            cloud_filter = VoxelGrid(cloud, res);

        } else {
            cloud_filter = cloud;
        }

        CloudPtr cloud_trans(new PointCloudType);

        if (use_lio_pose) {
            pcl::transformPointCloud(*cloud_filter, *cloud_trans, kf->GetLIOPose().matrix());
        } else {
            pcl::transformPointCloud(*cloud_filter, *cloud_trans, kf->GetOptPose().matrix());
        }

        *global_map += *cloud_trans;

        LOG(INFO) << "kf " << kf->GetID() << ", pose: " << kf->GetOptPose().translation().transpose();
    }

    CloudPtr global_map_filtered(new PointCloudType);
    if (use_voxel) {
        global_map_filtered = VoxelGrid(global_map, res);
    } else {
        global_map_filtered = global_map;
    }

    global_map_filtered->is_dense = false;
    global_map_filtered->height = 1;
    global_map_filtered->width = global_map_filtered->size();

    LOG(INFO) << "global map: " << global_map_filtered->size();

    return global_map_filtered;
}

void LaserMapping::SaveMap() {
    /// 保存地图
    auto global_map = GetGlobalMap(true);

    pcl::io::savePCDFileBinaryCompressed("./data/lio.pcd", *global_map);

    LOG(INFO) << "lio map is saved to ./data/lio.pcd";
}

CloudPtr LaserMapping::GetRecentCloud() {
    if (lidar_buffer_.empty()) {
        return nullptr;
    }

    return lidar_buffer_.front();
}

}  // namespace lightning
