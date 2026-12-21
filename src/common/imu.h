//
// Created by xiang on 25-3-12.
//

#ifndef LIGHTNING_IMU_H
#define LIGHTNING_IMU_H

#include "common/eigen_types.h"

namespace lightning {

/// 内部定义的里程计观测，如果需要ROS，则从sensor_msg/Imu 的消息转换过来
struct IMU {
    double timestamp = 0;
    Vec3d up_body = Vec3d::Zero();  // Zero means no attitude measurement.

    void SetAttitude(const Quatd& q, double variance) {
        if (variance >= 0 && variance < 0.1 && std::abs(q.squaredNorm() - 1.0) < 0.02) {
            up_body = q.normalized().conjugate() * Vec3d::UnitZ();
        }
    }
    Vec3d angular_velocity = Vec3d::Zero();
    Vec3d linear_acceleration = Vec3d::Zero();
};

using IMUPtr = std::shared_ptr<IMU>;

}  // namespace lightning

#endif  // LIGHTNING_IMU_H
