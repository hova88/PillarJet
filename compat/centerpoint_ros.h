#pragma once
// headers in STL
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdio.h>
#include <string>
// header of 3rd-part
#include <boost/bind.hpp>
#include <yaml-cpp/yaml.h>
// header of ros stuff
#include "ros/ros.h"
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_listener.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
// #include <jsk_recognition_msgs/BoundingBoxArray.h>

// header of centerpoint
#include "centerpoint.h"
#include "short_range.h"
#include <condition_variable>
#include <limits>
#include <mutex>
#include <thread>

class CenterPointRos {
private:
  ros::NodeHandle nh_;
  tf::TransformListener tf_listener_;

  ros::Subscriber sub_points_l_;
  ros::Subscriber sub_points_r_;
  ros::Subscriber sub_points_m_;
  ros::Subscriber sub_points_f_;
  ros::Subscriber sub_points_bp_l_;
  ros::Subscriber sub_points_bp_r_;

  ros::Publisher pub_objects_;
  ros::Publisher pub_wireframe_;
  float input_z_offset_ = 0.20f;
  float intensity_scale_ = 1.0f;
  ros::Publisher pub_small_box_diagnostics_;
  bool publisher_valid_ = true;

  bool dirty_l_ = false;
  bool dirty_r_ = false;
  bool dirty_m_ = false;
  bool dirty_f_ = false;

  bool aligned_l_ = false, aligned_r_ = false, aligned_m_ = false,
       aligned_f_ = false;
  bool support_alignment_ok_ = false;

  std::vector<float> host_points_l_, host_points_r_;
  std::vector<float> host_points_m_, host_points_f_;
  std::vector<float> host_points_bp_l_, host_points_bp_r_;
  std::vector<float> host_points_;

  ros::Time stamp_l_, stamp_r_, stamp_m_, stamp_f_;
  ros::Time stamp_bp_l_, stamp_bp_r_;

  struct MidSweep {
    std::vector<float> points;
    ros::Time stamp;
  };
  static const int kMidNsweeps = 1;
  std::deque<MidSweep> mid_sweeps_;

  std::unique_ptr<CenterPoint> centerpoint_ptr_;
  std::unique_ptr<ShortRange> short_range_;
  std::vector<float4> short_sensors_[4], short_raw_;
  bool keep_legacy_classes_ = true;
  bool auto_height_ = true;

  // Each complete four-sensor acquisition owns its data until publication.
  // ROS ingestion, GPU inference and geometry run concurrently, in that order.
  struct Scan {
    std::vector<float> cloud, reference[4];
    std::vector<float4> raw;
    std::vector<Bndbox> boxes;
    ros::Time stamp, sensors[4];
    bool extrinsics = false, aligned = false, clear = false;
    float dz = 0;
  };
  using Work = std::unique_ptr<Scan>;
  std::mutex queue_lock_;
  std::condition_variable changed_;
  std::vector<Work> reusable_;
  Work pending_, processed_;
  std::thread device_worker_, publish_worker_;
  bool stopping_ = false;
  void StartWorkers();
  void StopWorkers();
  Work GetBuffer();
  void Submit(Work next);
  bool RunNetwork(Scan &scan);
  void PublishScan(Scan &scan);

  float *dev_points_;
  cudaStream_t stream_;
  size_t max_points_ = 80000;
  size_t max_all_points_ = 270000;

  static int FieldOffset(const sensor_msgs::PointCloud2::ConstPtr &msg,
                         const char *name) {
    for (size_t i = 0; i < msg->fields.size(); ++i) {
      if (msg->fields[i].name == name) {
        const sensor_msgs::PointField &field = msg->fields[i];
        if (field.datatype != sensor_msgs::PointField::FLOAT32 ||
            field.count != 1 || msg->point_step < sizeof(float) ||
            field.offset > msg->point_step - sizeof(float) ||
            field.offset >
                static_cast<uint32_t>(std::numeric_limits<int>::max()))
          return -2;
        return static_cast<int>(field.offset);
      }
    }
    return -1;
  }

  static float ReadFloat32(const uint8_t *base, int offset) {
    float v = 0.0f;
    std::memcpy(&v, base + offset, sizeof(float));
    return v;
  }

  static void FillTimeLag(std::vector<float> &pts, float time_lag) {
    for (size_t i = 4; i < pts.size(); i += 5) {
      pts[i] = time_lag;
    }
  }

  static float SweepTimeLag(const ros::Time &t_ref, const ros::Time &t_sweep) {
    if (t_ref.isZero() || t_sweep.isZero())
      return 0.0f;
    const double dt = (t_ref - t_sweep).toSec();
    return dt > 0.0 ? static_cast<float>(dt) : 0.0f;
  }

public:
  void PointsCallbackL(const sensor_msgs::PointCloud2::ConstPtr &msg) {

    dirty_l_ = false;
    if (!ExtractPoints(msg, host_points_l_, &aligned_l_))
      return;
    stamp_l_ = msg->header.stamp;
    dirty_l_ = true;
    MergePointClouds();
  }

  void PointsCallbackR(const sensor_msgs::PointCloud2::ConstPtr &msg) {
    dirty_r_ = false;
    if (!ExtractPoints(msg, host_points_r_, &aligned_r_))
      return;
    stamp_r_ = msg->header.stamp;
    dirty_r_ = true;
    MergePointClouds();
  }

  void PointsCallbackM(const sensor_msgs::PointCloud2::ConstPtr &msg) {
    dirty_m_ = false;
    if (!ExtractPoints(msg, host_points_m_, &aligned_m_)) {
      mid_sweeps_.clear();
      return;
    }
    stamp_m_ = msg->header.stamp;
    dirty_m_ = true;
    if (kMidNsweeps > 1 && !host_points_m_.empty()) {
      PushMidSweep();
    }
    MergePointClouds();
  }

  void PointsCallbackF(const sensor_msgs::PointCloud2::ConstPtr &msg) {
    dirty_f_ = false;
    if (!ExtractPoints(msg, host_points_f_, &aligned_f_))
      return;
    stamp_f_ = msg->header.stamp;
    dirty_f_ = true;
    MergePointClouds();
  }

  void PushMidSweep() {
    MidSweep sw;
    sw.points = host_points_m_;
    sw.stamp = stamp_m_;
    mid_sweeps_.push_back(std::move(sw));
    while (static_cast<int>(mid_sweeps_.size()) > kMidNsweeps) {
      mid_sweeps_.pop_front();
    }
  }

  void PointsCallbackBPL(const sensor_msgs::PointCloud2::ConstPtr &msg) {
    if (!ExtractPoints(msg, host_points_bp_l_))
      return;
    stamp_bp_l_ = msg->header.stamp;
    MergePointClouds();
  }

  void PointsCallbackBPR(const sensor_msgs::PointCloud2::ConstPtr &msg) {
    if (!ExtractPoints(msg, host_points_bp_r_))
      return;
    stamp_bp_r_ = msg->header.stamp;
    MergePointClouds();
  }

  bool ExtractPoints(const sensor_msgs::PointCloud2::ConstPtr &msg,
                     std::vector<float> &host_points, bool *tAligned = nullptr);
  bool LookupSensorToTarget(const std::string &src_frame,
                            const ros::Time &stamp, tf::Transform *out,
                            bool *tExact = nullptr);
  bool LookupMotionCompensate(const ros::Time &t_src, const ros::Time &t_ref,
                              tf::Transform *out);
  static void ApplyTransform(std::vector<float> &pts,
                             const tf::Transform &xform);
  void CompensateCloud(std::vector<float> &pts, const ros::Time &t_src,
                       const ros::Time &t_ref);
  bool AppendWholeIfFits(const std::vector<float> &pts);
  void AppendCapped(const std::vector<float> &pts);
  bool AppendCompensated(const std::vector<float> &pts, const ros::Time &t_src,
                         const ros::Time &t_ref, bool whole_sweep);

  // CenterPoint: time_lag = t_keyframe - t_sweep ≥ 0

  void ApplyLidarTimeLags() {
    ros::Time t_ref = stamp_m_;
    if (t_ref.isZero()) {
      t_ref = stamp_l_;
      if (stamp_r_ > t_ref)
        t_ref = stamp_r_;
      if (stamp_f_ > t_ref)
        t_ref = stamp_f_;
    }

    FillTimeLag(host_points_l_, SweepTimeLag(t_ref, stamp_l_));
    FillTimeLag(host_points_r_, SweepTimeLag(t_ref, stamp_r_));
    FillTimeLag(host_points_f_, SweepTimeLag(t_ref, stamp_f_));
    FillTimeLag(host_points_m_, SweepTimeLag(t_ref, stamp_m_));
    for (size_t i = 0; i < mid_sweeps_.size(); ++i) {
      FillTimeLag(mid_sweeps_[i].points,
                  SweepTimeLag(t_ref, mid_sweeps_[i].stamp));
    }
  }

  void MergePointClouds();
  void PubDetectedMarker(const std::vector<Bndbox> &boxes);
  void EgoVehicleFilter(std::vector<float> &points);
  void ShutdownPublisher();
  void RestorePublisher();

public:
  CenterPointRos();
  ~CenterPointRos();

  void CreateRosPubSub();
};
