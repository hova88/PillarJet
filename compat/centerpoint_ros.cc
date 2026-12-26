/**

 * centerpoint_ros.cc  —  Optimized CenterPoint ROS wrapper

 *

 * Changes vs. original:

 *   1. [Config]  All tunables live in the "PARAMETERS" section below.

 *   2. [Pre-proc] EgoVehicleFilter() removes points inside configurable AABB

 *                 exclusion zones before they reach the inference engine.

 *   3. [Post-proc] PubDetectedMarker() now also emits a TEXT_VIEW_FACING

 *                  Marker that shows "<class> <score>" next to every box.

 */

#include "centerpoint_ros.h"
#include "cuda_runtime.h"
#include "obstacle_box_fusion.h"
#include "small_box_support_filter.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <std_msgs/String.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_listener.h>

#include <stdio.h>

#include <iostream>

#include <fstream>

#include <string>

// ============================================================

//  PARAMETERS — edit only this section to tune the detector

// ============================================================

namespace kParams {

static const float kFrontXMin = 0.0f;
static const float kFrontXMax = 20.0f;
static const float kFrontY = 3.0f;
static const float kMinZ = 0.6f;

static const int kMinPoints = 200;

// ── Model ──────────────────────────────────────────────────

static const std::string kModelFile = "../model/legacy_80.plan";
static const bool kVerbose = false;

// ── Point-cloud capacities ─────────────────────────────────

static const int kMaxPointsPerLidar = 40000; // per-sensor ring buffer
static const int kMaxAllPoints = 400000;

static const int kMinPointsPerLidar = 100;
static const int kMinTotalPoints = 500;

// ── TF ────────────────────────────────────────────────────

static const std::string kTfFixedFrame = "odom";
static const std::string kTfFixedFrameFallback = "map";

// ── Ego-vehicle exclusion zones (axis-aligned boxes in sensor frame)
//    Each entry: { x_min, x_max, y_min, y_max, z_min, z_max }
//    Points whose (x,y,z) fall inside ANY zone are dropped.

struct AABB {
  float x_min, x_max, y_min, y_max, z_min, z_max;
};

static const std::vector<AABB> kEgoZones = {

    // main vehicle body (front bumper ~ rear bumper)
    {-1.0f, 2.0f, -1.0f, 1.0f, -2.0f, 3.0f}, // ziche
    // optional extra zone, e.g. roof sensor blind-spot – uncomment to use:
    {-1.0f, 1.5f, -2.0f, 2.0f, 2.1f, 3.0f}, // shensuogan
    {0.5f, 1.0f, -1.5f, 1.5f, 1.0f, 1.7f},  // houshijing
};

// ── Per-class score thresholds & colours  ──────────────────
//    index matches NuScenes order:
//    0=car  1=truck  2=construction_vehicle  3=bus  4=trailer
//    5=barrier  6=motorcycle  7=bicycle  8=pedestrian  9=traffic_cone
//

//

static const float kZoneXMin = -32.0f;
static const float kZoneXMax = 51.0f;
static const float kZoneYMin = -30.0f;
static const float kZoneYMax = 31.0f;

static const int kMaxClassZones = 8;

struct ClassZone {
  float x_min, x_max;
  float y_min, y_max;
  float score_thresh;
};

struct ClassCfg {
  const char *label;
  float r, g, b; // marker RGB
  ClassZone zones[kMaxClassZones];
};

// Z(x1,x2,y1,y2,th) = {x1,x2,y1,y2,th}
#define Z(x1, x2, y1, y2, th) {x1, x2, y1, y2, th}

static const ClassCfg kClassCfg[] = {

    /* 0 car               */ {
        "Car",
        1.0f,
        0.0f,
        0.0f,
        {
            Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.30f),
            Z(0.0f, 10.0f, kZoneYMin, kZoneYMax, 0.24f),
            Z(10.0f, 20.0f, kZoneYMin, kZoneYMax, 0.30f),
            Z(20.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.42f),
        }},

    /* 1 truck             */
    {"Truck",
     1.0f,
     0.0f,
     0.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.50f),
         Z(0.0f, 15.0f, kZoneYMin, kZoneYMax, 0.70f),
         Z(15.0f, 20.0f, kZoneYMin, kZoneYMax, 0.80f),
         Z(20.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.90f),
     }},

    /* 2 construction_veh  */
    {"ConstrVeh",
     1.0f,
     0.0f,
     0.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.35f),
         Z(0.0f, 20.0f, kZoneYMin, kZoneYMax, 0.35f),
         Z(20.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.50f),
     }},

    /* 3 bus               */
    {"Bus",
     1.0f,
     0.0f,
     0.0f,
     {
         Z(kZoneXMin, kZoneXMax, kZoneYMin, kZoneYMax, 0.88f),
     }},

    /* 4 trailer           */
    {"Trailer",
     1.0f,
     0.0f,
     0.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.40f),
         Z(0.0f, 20.0f, kZoneYMin, kZoneYMax, 0.40f),
         Z(20.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.85f),
     }},

    /* 5 barrier           */
    {"Barrier",
     0.5f,
     0.5f,
     0.5f,
     {
         Z(kZoneXMin, kZoneXMax, kZoneYMin, kZoneYMax, 0.99f),
     }},

    /* 6 motorcycle        */
    {"Motorcycle",
     0.0f,
     0.0f,
     1.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.86f),
         Z(0.0f, 10.0f, kZoneYMin, kZoneYMax, 0.85f),
         Z(10.0f, 20.0f, kZoneYMin, kZoneYMax, 0.85f),
         Z(20.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.86f),
     }},

    /* 7 bicycle           */
    {"Bicycle",
     0.0f,
     0.0f,
     1.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.60f),
         Z(0.0f, 15.0f, kZoneYMin, kZoneYMax, 0.70f),
         Z(15.0f, 25.0f, kZoneYMin, kZoneYMax, 0.75f),
         Z(25.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.80f),
     }},

    /* 8 pedestrian        */
    {"Pedestrian",
     0.0f,
     1.0f,
     0.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.45f),
         Z(0.0f, 8.0f, kZoneYMin, -6.0f, 0.30f),
         Z(0.0f, 8.0f, -6.0f, 6.0f, 0.45f),
         Z(0.0f, 8.0f, 6.0f, kZoneYMax, 0.30f),
         Z(8.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.45f),
     }},

    /* 9 traffic_cone      */
    {"Cone",
     0.0f,
     0.0f,
     1.0f,
     {
         Z(kZoneXMin, 0.0f, kZoneYMin, kZoneYMax, 0.94f),
         Z(0.0f, 10.0f, kZoneYMin, kZoneYMax, 0.50f),
         Z(10.0f, 20.0f, kZoneYMin, kZoneYMax, 0.53f),
         Z(20.0f, kZoneXMax, kZoneYMin, kZoneYMax, 0.94f),
     }},

};

#undef Z

static const int kNumClasses =
    static_cast<int>(sizeof(kClassCfg) / sizeof(kClassCfg[0]));

static inline bool ZoneConfigured(const ClassZone &z) {
  return z.x_max > z.x_min && z.y_max > z.y_min;
}

static inline bool ZoneContains(const ClassZone &z, float x, float y) {
  return x >= z.x_min && x < z.x_max && y >= z.y_min && y < z.y_max;
}

static float near_truck_score = 0.35f;
static float near_car_score = 0.35f;
// Shared by the support, fusion and publish gates.
static inline bool GetThresholdForBox(int class_id, float x, float y,
                                      float *thresh) {
  if (class_id < 0 || class_id >= kNumClasses || thresh == nullptr)
    return false;
  const ClassCfg &cfg = kClassCfg[class_id];
  for (int i = 0; i < kMaxClassZones; ++i) {
    const ClassZone &z = cfg.zones[i];
    if (!ZoneConfigured(z))
      continue;
    if (ZoneContains(z, x, y)) {
      const bool sr = class_id == 0 || class_id == 1 || class_id == 3 ||
                      class_id == 7 || class_id == 8;
      *thresh = sr ? 0.35f : z.score_thresh;
      if (class_id == 1 && x >= 0 && x < 15)
        *thresh = near_truck_score;
      if (class_id == 0 && x >= 0 && x < 10)
        *thresh = near_car_score;
      return true;
    }
  }
  return false;
}

// ── Text label (post-proc) ─────────────────────────────────

static const float kTextOffsetZ = 0.8f; // metres above box centre
static const float kTextScale = 0.4f;   // Marker text height (m)
static const float kTextColorR = 1.0f;
static const float kTextColorG = 1.0f;
static const float kTextColorB = 1.0f;
static const float kTextColorA = 1.0f;
static const float kMarkerLifetime = 0.15f; // seconds (0 = infinite)

// ── ROS topics ─────────────────────────────────────────────

static const std::string kTopicLidarLeft = "rslidar_points_left";
static const std::string kTopicLidarRight = "rslidar_points_right";
static const std::string kTopicLidarMid = "rslidar_points_mid";
static const std::string kTopicLidarFront = "rslidar_points_front";

static const std::string kTopicObjects = "box";

static const std::string kFrameId = "rslidar";

static const int kSmallBoxSupportModeDefault = 2;

static const uint64_t kSmallBoxFallbackSpanNs = 120000000ULL;

static const double kTemporalMaxGapSec = 0.25;
static const float kTemporalBaseGate = 0.30f; // m
static const float kTemporalMaxEgoSpeed = 7.0f;
static const float kTemporalMaxObjectSpeed = 2.0f; // m/s
static const float kTemporalMaxYawRate = 0.35f;    // rad/s
static const int kTemporalHistoryCapacity = 32;
static const float kTemporalHistoryMargin = 2.0f;

} // namespace kParams

// ============================================================

//  END OF PARAMETERS

// ============================================================

#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

static obstacle_box_fusion::ObstacleBoxFusion &SharedObstacleBoxFusion() {
  static obstacle_box_fusion::ObstacleBoxFusion fusion;
  return fusion;
}

bool ExtractFrontObstacleBoxes(const std::vector<float> &pts,
                               std::vector<Bndbox> &out_boxes) {
  SharedObstacleBoxFusion().BuildGridAndExtractGeom(
      pts.data(), static_cast<int>(pts.size() / 5), 5, out_boxes);
  return !out_boxes.empty();
}

// ── Helper: is point (x,y,z) inside any ego exclusion zone? ─

static inline bool IsEgoPoint(float x, float y, float z) {
  for (const auto &zone : kParams::kEgoZones) {
    if (x >= zone.x_min && x <= zone.x_max && y >= zone.y_min &&
        y <= zone.y_max && z >= zone.z_min && z <= zone.z_max) {
      return true;
    }
  }
  return false;
}

static void RemoveEgoPointsInPlace(std::vector<float> &points) {
  const int stride = 5;
  const int num_in = static_cast<int>(points.size()) / stride;
  int write = 0;
  for (int i = 0; i < num_in; ++i) {
    if (IsEgoPoint(points[i * stride + 0], points[i * stride + 1],
                   points[i * stride + 2]))
      continue;
    if (write != i) {
      // compact in-place: copy only if write head lags behind read head
      std::copy(points.begin() + i * stride, points.begin() + (i + 1) * stride,
                points.begin() + write * stride);
    }
    ++write;
  }
  points.resize(write * stride);
}

static inline bool IntervalsOverlap(float a0, float a1, float b0, float b1) {
  return a0 <= b1 && b0 <= a1;
}

static inline void ProjectMinMax(const float pts[][2], int n, float ax,
                                 float ay, float *mn, float *mx) {
  *mn = *mx = pts[0][0] * ax + pts[0][1] * ay;
  for (int i = 1; i < n; ++i) {
    const float p = pts[i][0] * ax + pts[i][1] * ay;
    if (p < *mn)
      *mn = p;
    if (p > *mx)
      *mx = p;
  }
}

// Oriented detection box vs ego AABB (same yaw as RViz: -box.rt).
static inline bool BoxOverlapsEgo(const Bndbox &box) {
  const float z0 = box.z - 0.5f * box.h;
  const float z1 = box.z + 0.5f * box.h;
  const float yaw = -box.rt;
  const float c = std::cos(yaw);
  const float s = std::sin(yaw);
  const float hx = 0.5f * box.w;
  const float hy = 0.5f * box.l;
  const float dx[4] = {hx, hx, -hx, -hx};
  const float dy[4] = {hy, -hy, -hy, hy};
  float bc[4][2];
  for (int i = 0; i < 4; ++i) {
    bc[i][0] = box.x + c * dx[i] - s * dy[i];
    bc[i][1] = box.y + s * dx[i] + c * dy[i];
  }

  for (const auto &zone : kParams::kEgoZones) {
    if (!IntervalsOverlap(z0, z1, zone.z_min, zone.z_max))
      continue;

    const float ac[4][2] = {{zone.x_min, zone.y_min},
                            {zone.x_max, zone.y_min},
                            {zone.x_max, zone.y_max},
                            {zone.x_min, zone.y_max}};
    const float axes[4][2] = {{1.0f, 0.0f}, {0.0f, 1.0f}, {c, s}, {-s, c}};

    bool separated = false;
    for (int a = 0; a < 4; ++a) {
      float bmin, bmax, amin, amax;
      ProjectMinMax(bc, 4, axes[a][0], axes[a][1], &bmin, &bmax);
      ProjectMinMax(ac, 4, axes[a][0], axes[a][1], &amin, &amax);
      if (!IntervalsOverlap(bmin, bmax, amin, amax)) {
        separated = true;
        break;
      }
    }
    if (!separated)
      return true;
  }
  return false;
}

// ── Helper: char buffer for "ClassName 0.87" ────────────────

static std::string MakeLabelText(int class_id, float score)

{

  char buf[64];

  const char *label = (class_id >= 0 && class_id < kParams::kNumClasses)

                          ? kParams::kClassCfg[class_id].label

                          : "Unknown";

  snprintf(buf, sizeof(buf), "%s %.2f", label, score);

  return std::string(buf);
}

// ── 2026-10-27 O1: remove small model boxes standing on visibly flat ground ──

static int SmallBoxSupportMode() {
  static int mode = -1;
  if (mode < 0) {
    int value = kParams::kSmallBoxSupportModeDefault;
    ros::param::param<int>("~small_box_support_mode", value,
                           kParams::kSmallBoxSupportModeDefault);
    mode = (value >= 0 && value <= 2) ? value : 0;
    printf("[CenterPoint] small-box support filter mode=%d (0=off 1=diagnose "
           "2=enforce)%s\n",
           mode, mode == value ? "" : " [invalid param, disabled]");
  }
  return mode;
}

struct SmallBoxFrameContext {
  ros::Time reference;
  ros::Time lidar_stamps[4];
  bool aligned;
  bool extrinsics_ok;
  size_t geometric_boxes;
  bool reference_check;
  double stamp_span;

  std::vector<float> *reference_points[4];
};

static const char *const kReferenceNames[4] = {"mid", "front", "right", "left"};

enum TEMPORAL_E {
  TEMPORAL_NONE = 0,
  TEMPORAL_PENDING,
  TEMPORAL_WOULD_PEND,
  TEMPORAL_CONFIRMED
};

enum REMOVAL_RULE_E { RULE_NONE = 0, RULE_O1, RULE_STRICT, RULE_PENDING };

static const char *RuleName(int tRule) {
  switch (tRule) {
  case RULE_O1:
    return "o1";
  case RULE_STRICT:
    return "strict";
  case RULE_PENDING:
    return "pending";
  default:
    return "none";
  }
}

static const char *TemporalName(int tTemporal) {
  switch (tTemporal) {
  case TEMPORAL_PENDING:
    return "pending";
  case TEMPORAL_WOULD_PEND:
    return "would_pend";
  case TEMPORAL_CONFIRMED:
    return "confirmed";
  default:
    return "none";
  }
}

struct SupportEntry {
  size_t index;
  int group; // 0=small, 1=large
  small_box_support::RESULT_S result;
  const char *reference_decision;
  const char *reference_source;
  int temporal; // TEMPORAL_E
  int rule;     // REMOVAL_RULE_E
};

static_assert(small_box_support::SmallBoxSupportFilter::kMaxCandidates ==
                  small_box_support::LargeBoxSupportFilter::kMaxCandidates,
              "support groups share fixed capacity");
static const int kSupportGroupCapacity =
    small_box_support::SmallBoxSupportFilter::kMaxCandidates + 1;
static const int kSupportEntryCapacity = 2 * kSupportGroupCapacity;

struct TemporalHistory {
  float x[kParams::kTemporalHistoryCapacity];
  float y[kParams::kTemporalHistoryCapacity];
  int count;
  bool overflow;
  bool valid;
  ros::Time stamp;
};

static bool SupportPrefilter(const Bndbox &b, small_box_support::BOX_S *tBox) {
  if (b.id < 0 || b.id >= kParams::kNumClasses || !std::isfinite(b.score) ||
      b.score < 0.1f)
    return false;
  if (!std::isfinite(b.z) || !std::isfinite(b.h) || b.h <= 0.0f ||
      !std::isfinite(b.vx) || !std::isfinite(b.vy) || b.score > 1.0f)
    return false;
  float thresh = 0.0f;
  if (!kParams::GetThresholdForBox(b.id, b.x, b.y, &thresh) || thresh > 0.99f ||
      b.score < thresh)
    return false;
  tBox->x = b.x;
  tBox->y = b.y;
  tBox->w = b.w;
  tBox->l = b.l;
  tBox->yaw = -b.rt;
  return true;
}

static bool TemporalEligible(const SmallBoxFrameContext &frame,
                             const small_box_support::RESULT_S &r) {
  using namespace small_box_support;
  if (!frame.extrinsics_ok)
    return false;
  if (r.support_points != 0 || r.guard_support_points != 0)
    return false;
  return r.decision == KEEP_GROUND_COVERAGE || r.decision == KEEP_UNOBSERVED ||
         r.decision == KEEP_REFERENCE || r.decision == KEEP_UNALIGNED;
}

static bool TemporalMatch(const TemporalHistory &history, float x, float y,
                          double dt) {
  if (history.overflow)
    return true;
  const float t = static_cast<float>(dt);
  const float gate_x =
      kParams::kTemporalBaseGate +
      (kParams::kTemporalMaxEgoSpeed + kParams::kTemporalMaxObjectSpeed) * t;
  const float gate_y = kParams::kTemporalBaseGate +
                       (kParams::kTemporalMaxYawRate * std::fabs(x) +
                        kParams::kTemporalMaxObjectSpeed) *
                           t;
  for (int i = 0; i < history.count; ++i) {
    if (std::fabs(x - history.x[i]) <= gate_x &&
        std::fabs(y - history.y[i]) <= gate_y)
      return true;
  }
  return false;
}

static void PublishSmallBoxDiagnostics(ros::Publisher &publisher,
                                       const SmallBoxFrameContext &frame,
                                       int mode,
                                       const std::vector<Bndbox> &boxes,
                                       const SupportEntry *entries, int n,
                                       double temporal_dt) {
  if (publisher.getNumSubscribers() == 0)
    return;
  static char buffer[16384];
  static std_msgs::String message;
  if (message.data.capacity() < sizeof(buffer))
    message.data.reserve(sizeof(buffer));
  int used = std::snprintf(
      buffer, sizeof(buffer),
      "{\"version\":3,\"source\":\"model\",\"reference_stamp\":%.9f,\"publish_"
      "stamp\":%.9f,"
      "\"lidar_stamps\":[%.9f,%.9f,%.9f,%.9f],\"aligned\":%s,\"extrinsics_ok\":"
      "%s,\"mode\":%d,"
      "\"model_boxes\":%zu,\"geometric_boxes\":%zu,\"reference_check\":%s,"
      "\"stamp_span\":%.9f,"
      "\"temporal_dt\":%.6f,\"objects\":[",
      frame.reference.toSec(), ros::Time::now().toSec(),
      frame.lidar_stamps[0].toSec(), frame.lidar_stamps[1].toSec(),
      frame.lidar_stamps[2].toSec(), frame.lidar_stamps[3].toSec(),
      frame.aligned ? "true" : "false", frame.extrinsics_ok ? "true" : "false",
      mode, boxes.size(), frame.geometric_boxes,
      frame.reference_check ? "true" : "false", frame.stamp_span, temporal_dt);
  if (used < 0 || static_cast<size_t>(used) >= sizeof(buffer))
    return;
  for (int c = 0; c < n; ++c) {
    const SupportEntry &e = entries[c];
    const Bndbox &b = boxes[e.index];
    const small_box_support::RESULT_S &r = e.result;
    const bool removed = mode == 2 && e.rule != RULE_NONE;
    const int written = std::snprintf(
        buffer + used, sizeof(buffer) - used,
        "%s{\"index\":%zu,\"group\":\"%s\",\"class\":%d,\"score\":%.6f,\"x\":%."
        "4f,\"y\":%.4f,"
        "\"w\":%.4f,\"l\":%.4f,\"yaw\":%.6f,\"decision\":\"%s\",\"removed\":%s,"
        "\"ground\":%.4f,\"observed\":%d,\"support\":%d,\"guard\":%d,\"ground_"
        "cells\":%d,\"flat\":%d,\"ring\":%d,"
        "\"plane_used\":%s,\"ground_slope_u\":%.6f,\"ground_slope_v\":%.6f,"
        "\"reference_decision\":\"%s\","
        "\"reference_source\":\"%s\",\"temporal\":\"%s\",\"o1_reject\":%s,"
        "\"rule\":\"%s\"}",
        c ? "," : "", e.index, e.group ? "large" : "small", b.id, b.score, b.x,
        b.y, b.w, b.l, -b.rt, small_box_support::DecisionName(r.decision),
        removed ? "true" : "false", r.ground, r.observed_points,
        r.support_points, r.guard_support_points, r.ground_cells, r.flat_points,
        r.ring_points, r.plane_used ? "true" : "false", r.ground_slope_u,
        r.ground_slope_v,
        e.reference_decision ? e.reference_decision : "not_checked",
        e.reference_source ? e.reference_source : "none",
        TemporalName(e.temporal),
        (e.group == 0 && r.legacy_reject) ? "true" : "false", RuleName(e.rule));
    if (written < 0 || static_cast<size_t>(written) >= sizeof(buffer) - used)
      return;
    used += written;
  }
  if (static_cast<size_t>(used) + 3 > sizeof(buffer))
    return;
  buffer[used++] = ']';
  buffer[used++] = '}';
  buffer[used] = '\0';
  message.data.assign(buffer, static_cast<size_t>(used));
  publisher.publish(message);
}

template <class FilterT>
static int EvaluateSupportGroup(FilterT &filter, int group,
                                const std::vector<float> &points,
                                const std::vector<Bndbox> &boxes,
                                const SmallBoxFrameContext &frame,
                                bool *reference_ego_filtered, long *budget,
                                SupportEntry *entries) {
  using namespace small_box_support;
  BOX_S cand[kSupportGroupCapacity];
  RESULT_S result[kSupportGroupCapacity];
  int n = 0;
  for (size_t i = 0; i < boxes.size() && n < kSupportGroupCapacity; ++i) {
    BOX_S box;
    if (!SupportPrefilter(boxes[i], &box) || !filter.IsCandidate(box))
      continue;
    cand[n] = box;
    entries[n].index = i;
    ++n;
  }
  if (n == 0)
    return 0;

  filter.Evaluate(points.data(), static_cast<int>(points.size() / 5), 5, cand,
                  n, result, *budget);
  *budget -= filter.PairTests();
  for (int c = 0; c < n; ++c) {
    entries[c].group = group;
    entries[c].result = result[c];
    entries[c].reference_decision = nullptr;
    entries[c].reference_source = nullptr;
    entries[c].temporal = TEMPORAL_NONE;
    entries[c].rule = RULE_NONE;
  }
  if (frame.aligned || !frame.reference_check)
    return n;

  int pending[kSupportGroupCapacity];
  int count = 0;
  for (int c = 0; c < n; ++c) {
    if (IsRejected(entries[c].result.decision))
      pending[count++] = c;
  }
  BOX_S reference_cand[kSupportGroupCapacity];
  RESULT_S reference_result[kSupportGroupCapacity];
  for (int r = 0; r < 4 && count > 0; ++r) {
    std::vector<float> *reference = frame.reference_points[r];
    if (!reference || reference->size() < 5)
      continue;
    if (!reference_ego_filtered[r]) {

      RemoveEgoPointsInPlace(*reference);
      reference_ego_filtered[r] = true;
    }
    for (int k = 0; k < count; ++k)
      reference_cand[k] = cand[pending[k]];
    filter.Evaluate(reference->data(), static_cast<int>(reference->size() / 5),
                    5, reference_cand, count, reference_result, *budget);
    *budget -= filter.PairTests();
    int next = 0;
    for (int k = 0; k < count; ++k) {
      SupportEntry &e = entries[pending[k]];
      e.reference_decision = DecisionName(reference_result[k].decision);
      if (IsRejected(reference_result[k].decision)) {
        e.reference_source = kReferenceNames[r];
      } else if (reference_result[k].decision == KEEP_OVER_BUDGET) {
        e.result.decision = KEEP_OVER_BUDGET;
      } else {
        pending[next++] = pending[k];
      }
    }
    count = next;
  }
  for (int k = 0; k < count; ++k)
    entries[pending[k]].result.decision = KEEP_REFERENCE;
  return n;
}

static void FilterFlatSmallBoxes(const std::vector<float> &points,
                                 std::vector<Bndbox> &boxes,
                                 const SmallBoxFrameContext &frame,
                                 ros::Publisher &diagnostics) {
  using namespace small_box_support;
  static SmallBoxSupportFilter small_filter;
  static LargeBoxSupportFilter large_filter(LargeBoxConfig());
  static SupportEntry entries[kSupportEntryCapacity];
  static size_t remove_index[kSupportEntryCapacity];
  static size_t reject_index[kSupportEntryCapacity];
  static TemporalHistory history = {};
  static unsigned long evaluated = 0, rejected = 0, pended = 0, confirmed = 0,
                       o1_removed = 0;
  static unsigned long reasons[KEEP_REFERENCE + 1] = {};

  const int mode = SmallBoxSupportMode();
  if (mode == 0 || !small_filter.Valid() || points.size() < 5) {
    history.valid = false;
    PublishSmallBoxDiagnostics(diagnostics, frame, mode, boxes, entries, 0,
                               -1.0);
    return;
  }

  bool reference_ego_filtered[4] = {false, false, false, false};
  long budget = SmallBoxSupportFilter::kMaxPairTests;
  int n = EvaluateSupportGroup(small_filter, 0, points, boxes, frame,
                               reference_ego_filtered, &budget, entries);
  if (large_filter.Valid()) {
    n += EvaluateSupportGroup(large_filter, 1, points, boxes, frame,
                              reference_ego_filtered, &budget, entries + n);
  }

  const double dt = (history.valid && !frame.reference.isZero())
                        ? (frame.reference - history.stamp).toSec()
                        : -1.0;
  const bool history_usable = dt > 0.0 && dt <= kParams::kTemporalMaxGapSec;

  int removals = 0, rejections = 0;
  for (int c = 0; c < n; ++c) {
    SupportEntry &e = entries[c];
    RESULT_S &r = e.result;
    if (!frame.aligned && !frame.reference_check && IsRejected(r.decision))
      r.decision = KEEP_UNALIGNED;
    ++reasons[r.decision];

    const bool o1_reject =
        e.group == 0 && frame.extrinsics_ok && r.legacy_reject;
    if (r.decision == KEEP_OVER_BUDGET && !o1_reject) {
      ROS_WARN_THROTTLE(5.0, "[CenterPoint] small-box support check over "
                             "budget, affected candidates kept this frame");
      continue;
    }
    if (r.decision == KEEP_NOT_CANDIDATE || r.decision == KEEP_OVER_CAPACITY)
      continue;
    ++evaluated;
    const Bndbox &b = boxes[e.index];
    if (o1_reject || IsRejected(r.decision)) {
      ++rejected;
      if (o1_reject)
        ++o1_removed;
      e.rule = o1_reject ? RULE_O1 : RULE_STRICT;
      reject_index[rejections++] = e.index;
      ROS_INFO_THROTTLE(
          1.0,
          "[CenterPoint] %s-box %s (%s): %s x=%.1f y=%.1f %.2fx%.2f obs=%d "
          "support=%d flat=%d/%d "
          "guard=%d ground_cells=%d/9 reference=%s (rejected %lu / evaluated "
          "%lu)",
          e.group ? "large" : "small", mode == 2 ? "removed" : "would remove",
          RuleName(e.rule), kParams::kClassCfg[b.id].label, b.x, b.y, b.w, b.l,
          r.observed_points, r.support_points, r.flat_points, r.ring_points,
          r.guard_support_points, r.ground_cells,
          e.reference_source ? e.reference_source : "fused", rejected,
          evaluated);
      if (mode == 2)
        remove_index[removals++] = e.index;
      continue;
    }
    if (!TemporalEligible(frame, r))
      continue;
    if (history_usable && TemporalMatch(history, b.x, b.y, dt)) {
      e.temporal = TEMPORAL_CONFIRMED;
      ++confirmed;
      continue;
    }
    e.temporal = mode == 2 ? TEMPORAL_PENDING : TEMPORAL_WOULD_PEND;
    e.rule = RULE_PENDING;
    ++pended;
    ROS_INFO_THROTTLE(1.0,
                      "[CenterPoint] %s-box %s: %s x=%.1f y=%.1f reason=%s (no "
                      "above-ground return within 0.50 m)",
                      e.group ? "large" : "small",
                      mode == 2 ? "pending next frame" : "would pend",
                      kParams::kClassCfg[b.id].label, b.x, b.y,
                      DecisionName(r.decision));
    if (mode == 2)
      remove_index[removals++] = e.index;
  }

  const CONFIG_S &area = small_filter.Config();
  history.count = 0;
  history.overflow = false;
  for (size_t i = 0; i < boxes.size(); ++i) {
    BOX_S box;
    if (!SupportPrefilter(boxes[i], &box))
      continue;
    if (box.x < area.roi_x_min - kParams::kTemporalHistoryMargin ||
        box.x > area.roi_x_max + kParams::kTemporalHistoryMargin ||
        std::fabs(box.y) > area.roi_y_abs + kParams::kTemporalHistoryMargin)
      continue;
    bool flat = false;
    for (int k = 0; k < rejections && !flat; ++k)
      flat = reject_index[k] == i;
    if (flat)
      continue;
    if (history.count >= kParams::kTemporalHistoryCapacity) {
      history.overflow = true;
      break;
    }
    history.x[history.count] = box.x;
    history.y[history.count] = box.y;
    ++history.count;
  }
  history.stamp = frame.reference;
  history.valid = !frame.reference.isZero();

  ROS_INFO_THROTTLE(5.0,
                    "[CenterPoint] support cumulative: no_ground=%lu "
                    "uneven=%lu unobserved=%lu "
                    "supported=%lu incomplete_ground=%lu unaligned=%lu "
                    "capacity=%lu budget=%lu flat=%lu "
                    "separated_kept=%lu reference_unconfirmed=%lu pending=%lu "
                    "confirmed=%lu o1_rule=%lu",
                    reasons[KEEP_NO_GROUND], reasons[KEEP_GROUND_UNEVEN],
                    reasons[KEEP_UNOBSERVED], reasons[KEEP_SUPPORTED],
                    reasons[KEEP_GROUND_COVERAGE], reasons[KEEP_UNALIGNED],
                    reasons[KEEP_OVER_CAPACITY], reasons[KEEP_OVER_BUDGET],
                    reasons[REJECT_FLAT], reasons[KEEP_SEPARATED],
                    reasons[KEEP_REFERENCE], pended, confirmed, o1_removed);
  PublishSmallBoxDiagnostics(diagnostics, frame, mode, boxes, entries, n,
                             history_usable ? dt : -1.0);
  if (removals == 0)
    return;

  for (int i = 1; i < removals; ++i) {
    const size_t key = remove_index[i];
    int j = i - 1;
    while (j >= 0 && remove_index[j] > key) {
      remove_index[j + 1] = remove_index[j];
      --j;
    }
    remove_index[j + 1] = key;
  }
  size_t write = 0;
  int next = 0;
  for (size_t i = 0; i < boxes.size(); ++i) {
    if (next < removals && remove_index[next] == i) {
      ++next;
      continue;
    }
    if (write != i)
      boxes[write] = boxes[i];
    ++write;
  }
  boxes.resize(write);
}

// ─────────────────────────────────────────────────────────────

//  Constructor / Destructor

// ─────────────────────────────────────────────────────────────

CenterPointRos::CenterPointRos()

    : max_points_(kParams::kMaxPointsPerLidar),

      max_all_points_(std::min(
          static_cast<unsigned int>(kParams::kMaxAllPoints), MAX_POINTS_NUM))

{

  stream_ = nullptr;
  dev_points_ = nullptr;

  checkCudaErrors(cudaStreamCreate(&stream_));

  ros::NodeHandle priv("~");
  priv.param("keep_legacy_classes", keep_legacy_classes_, true);
  priv.param("auto_height", auto_height_, !priv.hasParam("input_z_offset"));
  if (keep_legacy_classes_) {
    centerpoint_ptr_.reset(
        new CenterPoint(kParams::kModelFile,
                        kParams::kVerbose || std::getenv("CP_STAGE_TIMES")));
    centerpoint_ptr_->prepare();
  }
  short_range_.reset(new ShortRange("../model"));

  host_points_l_.resize(max_points_ * 5 + 1);
  host_points_r_.resize(max_points_ * 5 + 1);
  host_points_m_.resize(max_points_ * 5 + 1);
  host_points_f_.resize(max_points_ * 5 + 1);
  host_points_bp_l_.resize(max_points_ * 5 + 1);
  host_points_bp_r_.resize(max_points_ * 5 + 1);

  host_points_.reserve(max_all_points_ * 5);

  checkCudaErrors(cudaMalloc(

      reinterpret_cast<void **>(&dev_points_),

      max_all_points_ * 5 * sizeof(float)));
}

CenterPointRos::~CenterPointRos() {
  StopWorkers();
  if (dev_points_) {
    checkCudaErrors(cudaFree(dev_points_));
    dev_points_ = nullptr;
  }
  if (stream_) {
    checkCudaErrors(cudaStreamDestroy(stream_));
    stream_ = nullptr;
  }
}

// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────

void CenterPointRos::ShutdownPublisher() {
  if (publisher_valid_) {
    pub_objects_.shutdown();
    publisher_valid_ = false;
    printf("[CenterPoint]  Disabled /box publisher\n");
  }
}

void CenterPointRos::RestorePublisher() {
  if (!publisher_valid_) {
    pub_objects_ = nh_.advertise<visualization_msgs::MarkerArray>(
        kParams::kTopicObjects, 1);
    publisher_valid_ = true;
    printf("[CenterPoint]  Restored /box publisher\n");
  }
}

// ─────────────────────────────────────────────────────────────

//  ROS pub/sub

// ─────────────────────────────────────────────────────────────

void CenterPointRos::CreateRosPubSub()

{
  ros::NodeHandle("~").getParam("input_z_offset", input_z_offset_);
  ros::NodeHandle priv("~");
  priv.getParam("near_truck_score", kParams::near_truck_score);
  priv.getParam("near_car_score", kParams::near_car_score);
  priv.getParam("intensity_scale", intensity_scale_);
  if (!(kParams::near_truck_score >= 0.1 && kParams::near_truck_score <= 1 &&
        kParams::near_car_score >= 0.1 && kParams::near_car_score <= 1 &&
        intensity_scale_ > 0 && intensity_scale_ <= 4 &&
        std::isfinite(input_z_offset_)))
    throw std::invalid_argument("Invalid CenterPoint input or score parameter");
  ROS_INFO("near truck %.3f car %.3f intensity scale %.3f",
           kParams::near_truck_score, kParams::near_car_score,
           intensity_scale_);
  ROS_INFO("Short Range FP16, automatic height=%d, legacy classes=%d, legacy Z "
           "offset %.3f m",
           auto_height_, keep_legacy_classes_, input_z_offset_);

  sub_points_l_ = nh_.subscribe(kParams::kTopicLidarLeft, 1,
                                &CenterPointRos::PointsCallbackL, this);
  sub_points_r_ = nh_.subscribe(kParams::kTopicLidarRight, 1,
                                &CenterPointRos::PointsCallbackR, this);

  sub_points_m_ = nh_.subscribe(kParams::kTopicLidarMid, 1,
                                &CenterPointRos::PointsCallbackM, this);
  sub_points_f_ = nh_.subscribe(kParams::kTopicLidarFront, 1,
                                &CenterPointRos::PointsCallbackF, this);

  pub_objects_ =
      nh_.advertise<visualization_msgs::MarkerArray>(kParams::kTopicObjects, 1);
  pub_wireframe_ =
      nh_.advertise<visualization_msgs::MarkerArray>("box_wireframe", 1);
  pub_small_box_diagnostics_ = nh_.advertise<std_msgs::String>(
      "/centerpoint/small_box_diagnostics", 1, false);
  StartWorkers();
}

// ─────────────────────────────────────────────────────────────

//  PRE-PROCESSING: ego-vehicle point-cloud filter

//  Input  : raw flat float buffer [x,y,z,i,r, x,y,z,i,r, ...]  (stride=5)

//  Output : filtered flat buffer  (points inside kEgoZones removed)

// ─────────────────────────────────────────────────────────────

void CenterPointRos::EgoVehicleFilter(std::vector<float> &points)

{

  RemoveEgoPointsInPlace(points);
}

// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────

bool CenterPointRos::ExtractPoints(
    const sensor_msgs::PointCloud2::ConstPtr &msg,
    std::vector<float> &host_points, bool *tAligned) {
  if (tAligned)
    *tAligned = false;
  if (!msg || msg->point_step < 4 * sizeof(float) || msg->data.empty() ||
      msg->is_bigendian || msg->width == 0 || msg->height == 0 ||
      msg->row_step == 0) {
    return false;
  }

  int off_x = FieldOffset(msg, "x");
  int off_y = FieldOffset(msg, "y");
  int off_z = FieldOffset(msg, "z");
  int off_i = FieldOffset(msg, "intensity");
  if (off_i == -1)
    off_i = FieldOffset(msg, "i");
  if (off_i == -1)
    off_i = FieldOffset(msg, "reflectivity");
  if (off_x < 0 || off_y < 0 || off_z < 0 || off_i < 0) {
    ROS_WARN_THROTTLE(1.0, "CenterPoint: invalid XYZI FLOAT32 point fields");
    return false;
  }

  size_t point_count =
      static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
  if (static_cast<size_t>(msg->width) * msg->point_step > msg->row_step ||
      msg->height > msg->data.size() / msg->row_step) {
    ROS_WARN_THROTTLE(
        1.0, "CenterPoint: truncated or inconsistent PointCloud2 rows");
    return false;
  }

  tf::Transform sensor_tf;
  bool have_tf = false;
  bool exact_tf = false;
  const std::string &src_frame = msg->header.frame_id;
  if (!src_frame.empty() && src_frame != kParams::kFrameId) {
    have_tf = LookupSensorToTarget(src_frame, msg->header.stamp, &sensor_tf,
                                   &exact_tf);
  }
  const bool aligned =
      !msg->header.stamp.isZero() &&
      (src_frame == kParams::kFrameId || (have_tf && exact_tf));
  if (tAligned)
    *tAligned = aligned;
  if (!aligned) {
    ROS_WARN_THROTTLE(5.0,
                      "[CenterPoint] small-box removal disabled for unaligned "
                      "input: frame=%s stamp=%.9f tf=%d exact=%d",
                      src_frame.c_str(), msg->header.stamp.toSec(), have_tf,
                      exact_tf);
  }

  const size_t side = &host_points == &host_points_m_   ? 0
                      : &host_points == &host_points_l_ ? 1
                      : &host_points == &host_points_r_ ? 2
                                                        : 3;
  auto &sr = short_sensors_[side];
  sr.assign(point_count, make_float4(NAN, NAN, NAN, 0));
  host_points.resize((point_count < max_points_ ? point_count : max_points_) *
                     5);
  size_t num_valid_points = 0;
  for (size_t row = 0; row < msg->height; ++row) {
    const uint8_t *row_data = &msg->data[row * msg->row_step];
    for (size_t col = 0; col < msg->width; ++col) {
      const uint8_t *p = row_data + col * msg->point_step;
      float x = ReadFloat32(p, off_x);
      float y = ReadFloat32(p, off_y);
      float z = ReadFloat32(p, off_z);
      float intensity = ReadFloat32(p, off_i);

      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
          !std::isfinite(intensity) || (x == 0.0f && y == 0.0f && z == 0.0f)) {
        continue;
      }

      if (have_tf) {
        const tf::Vector3 q = sensor_tf * tf::Vector3(x, y, z);
        x = static_cast<float>(q.x());
        y = static_cast<float>(q.y());
        z = static_cast<float>(q.z());
      }

      sr[row * msg->width + col] = make_float4(x, y, z, intensity);
      if (num_valid_points >= max_points_ || !std::isfinite(x) ||
          !std::isfinite(y) || !std::isfinite(z) || x > 30.0f || x < -12.0f ||
          (std::abs(y) > 20.0f) || (z < -2.0f) || (z > 3.0f)) {
        continue;
      }

      host_points[num_valid_points * 5 + 0] = x;
      host_points[num_valid_points * 5 + 1] = y;
      host_points[num_valid_points * 5 + 2] = z + input_z_offset_;
      host_points[num_valid_points * 5 + 3] = intensity * intensity_scale_;
      host_points[num_valid_points * 5 + 4] = 0.0f;
      num_valid_points++;
    }
  }
  host_points.resize(num_valid_points * 5);
  return true;
}

bool CenterPointRos::LookupSensorToTarget(const std::string &src_frame,
                                          const ros::Time &stamp,
                                          tf::Transform *out, bool *tExact) {
  if (tExact)
    *tExact = false;
  if (!out)
    return false;
  tf::StampedTransform st;
  try {
    tf_listener_.lookupTransform(kParams::kFrameId, src_frame, stamp, st);
    *out = st;
    if (tExact)
      *tExact = !stamp.isZero();
    return true;
  } catch (const tf::TransformException &) {
  }
  try {
    tf_listener_.lookupTransform(kParams::kFrameId, src_frame, ros::Time(0),
                                 st);
    *out = st;
    return true;
  } catch (const tf::TransformException &) {
    return false;
  }
}

bool CenterPointRos::LookupMotionCompensate(const ros::Time &t_src,
                                            const ros::Time &t_ref,
                                            tf::Transform *out) {
  if (!out || t_src.isZero() || t_ref.isZero() || t_src == t_ref)
    return false;

  const std::string *fixed_frames[] = {
      &kParams::kTfFixedFrame,
      &kParams::kTfFixedFrameFallback,
  };
  tf::StampedTransform st;
  for (const std::string *fixed : fixed_frames) {

    if (!tf_listener_.canTransform(*fixed, kParams::kFrameId, t_src) ||
        !tf_listener_.canTransform(*fixed, kParams::kFrameId, t_ref))
      continue;
    try {
      tf_listener_.lookupTransform(kParams::kFrameId, t_ref, kParams::kFrameId,
                                   t_src, *fixed, st);
      *out = st;
      return true;
    } catch (const tf::TransformException &) {
    }
  }
  return false;
}

void CenterPointRos::ApplyTransform(std::vector<float> &pts,
                                    const tf::Transform &xform) {
  for (size_t i = 0; i + 4 < pts.size(); i += 5) {
    const tf::Vector3 p = xform * tf::Vector3(pts[i], pts[i + 1], pts[i + 2]);
    pts[i] = static_cast<float>(p.x());
    pts[i + 1] = static_cast<float>(p.y());
    pts[i + 2] = static_cast<float>(p.z());
  }
}

void CenterPointRos::CompensateCloud(std::vector<float> &pts,
                                     const ros::Time &t_src,
                                     const ros::Time &t_ref) {
  if (pts.empty())
    return;
  tf::Transform xform;
  if (!LookupMotionCompensate(t_src, t_ref, &xform))
    return;
  ApplyTransform(pts, xform);
}

bool CenterPointRos::AppendWholeIfFits(const std::vector<float> &pts) {
  const size_t cap = max_all_points_ * 5;
  if (host_points_.size() + pts.size() > cap)
    return false;
  host_points_.insert(host_points_.end(), pts.begin(), pts.end());
  return true;
}

void CenterPointRos::AppendCapped(const std::vector<float> &pts) {
  const size_t cap = max_all_points_ * 5;
  if (host_points_.size() >= cap || pts.empty())
    return;
  size_t n = std::min(cap - host_points_.size(), pts.size());
  n -= n % 5;
  if (n == 0)
    return;
  host_points_.insert(host_points_.end(), pts.begin(),
                      pts.begin() + static_cast<std::ptrdiff_t>(n));
}

bool CenterPointRos::AppendCompensated(const std::vector<float> &pts,
                                       const ros::Time &t_src,
                                       const ros::Time &t_ref,
                                       bool whole_sweep) {
  const size_t begin = host_points_.size();
  if (whole_sweep) {
    if (!AppendWholeIfFits(pts))
      return false;
  } else {
    AppendCapped(pts);
  }
  if (host_points_.size() == begin)
    return true;

  if (!t_src.isZero() && t_src == t_ref)
    return true;
  tf::Transform xform;
  if (!LookupMotionCompensate(t_src, t_ref, &xform)) {
    support_alignment_ok_ = false;
    ROS_WARN_THROTTLE(
        60.0,
        "[CenterPoint] motion TF unavailable: source=%.9f reference=%.9f; "
        "small-box removal requires independent reference evidence",
        t_src.toSec(), t_ref.toSec());
    return true;
  }

  for (size_t i = begin; i + 4 < host_points_.size(); i += 5) {
    const tf::Vector3 p =
        xform *
        tf::Vector3(host_points_[i], host_points_[i + 1], host_points_[i + 2]);
    host_points_[i] = static_cast<float>(p.x());
    host_points_[i + 1] = static_cast<float>(p.y());
    host_points_[i + 2] = static_cast<float>(p.z());
  }
  return true;
}

// ─────────────────────────────────────────────────────────────

//  Merge + infer

// ─────────────────────────────────────────────────────────────

void CenterPointRos::MergePointClouds()

{

  // Guard: skip until every subscribed lidar has delivered at least one cloud.
  // Constructor sentinel is size == max_points_*5+1; ExtractPoints always
  // writes size <= max_points_*5.

  if (host_points_l_.size() > max_points_ * 5 ||
      host_points_r_.size() > max_points_ * 5 ||
      host_points_m_.size() > max_points_ * 5 ||
      host_points_f_.size() > max_points_ * 5)
    return;

  if (!dirty_l_ || !dirty_r_ || !dirty_m_ || !dirty_f_)
    return;
  dirty_l_ = dirty_r_ = dirty_m_ = dirty_f_ = false;

  int pts_l = static_cast<int>(host_points_l_.size()) / 5;
  int pts_r = static_cast<int>(host_points_r_.size()) / 5;
  int pts_m = static_cast<int>(host_points_m_.size()) / 5;
  int pts_f = static_cast<int>(host_points_f_.size()) / 5;

  bool lidar_ok = true;
  std::string lidar_issue;

  if (pts_l < kParams::kMinPointsPerLidar) {
    lidar_ok = false;
    lidar_issue = "Left lidar too few points: " + std::to_string(pts_l);
  }
  if (pts_r < kParams::kMinPointsPerLidar) {
    lidar_ok = false;
    lidar_issue = "Right lidar too few points: " + std::to_string(pts_r);
  }
  if (pts_m < kParams::kMinPointsPerLidar) {
    lidar_ok = false;
    lidar_issue = "Mid lidar too few points: " + std::to_string(pts_m);
  }
  if (pts_f < kParams::kMinPointsPerLidar) {
    lidar_ok = false;
    lidar_issue = "Front lidar too few points: " + std::to_string(pts_f);
  }

  if (!lidar_ok) {
    printf(
        "[CenterPoint]  LiDAR health check failed: %s, publishing empty /box\n",
        lidar_issue.c_str());
    auto clear = GetBuffer();
    clear->clear = true;
    Submit(std::move(clear));
    return;
  }

  ApplyLidarTimeLags();

  host_points_.clear();
  support_alignment_ok_ = aligned_l_ && aligned_r_ && aligned_m_ && aligned_f_;

  ros::Time t_ref = stamp_m_;
  if (t_ref.isZero()) {
    t_ref = stamp_l_;
    if (stamp_r_ > t_ref)
      t_ref = stamp_r_;
    if (stamp_f_ > t_ref)
      t_ref = stamp_f_;
  }

  if (!mid_sweeps_.empty()) {
    for (int i = static_cast<int>(mid_sweeps_.size()) - 1; i >= 0; --i) {
      const MidSweep &sweep = mid_sweeps_[static_cast<size_t>(i)];
      if (!AppendCompensated(sweep.points, sweep.stamp, t_ref, true))
        break;
    }
  } else {
    AppendCompensated(host_points_m_, stamp_m_, t_ref, true);
  }

  AppendCompensated(host_points_l_, stamp_l_, t_ref, false);
  AppendCompensated(host_points_r_, stamp_r_, t_ref, false);
  AppendCompensated(host_points_f_, stamp_f_, t_ref, false);

  int total_pts = static_cast<int>(host_points_.size()) / 5;
  if (total_pts < kParams::kMinTotalPoints) {
    printf(
        "[CenterPoint] Too few total points: %d < %d, publishing empty /box\n",
        total_pts, kParams::kMinTotalPoints);
    auto clear = GetBuffer();
    clear->clear = true;
    Submit(std::move(clear));
    return;
  }

  const int raw_pts = static_cast<int>(host_points_.size()) / 5;

  // ── PRE-PROCESSING: remove ego-vehicle points ───────────────

  EgoVehicleFilter(host_points_);

  const int filtered_pts = static_cast<int>(host_points_.size()) / 5;

  ROS_INFO_THROTTLE(
      1.0, "[CenterPoint] raw=%d  after_ego_filter=%d  (removed %d pts)",

      raw_pts, filtered_pts, raw_pts - filtered_pts);

  if (filtered_pts <= 0) {
    auto clear = GetBuffer();
    clear->clear = true;
    Submit(std::move(clear));
    return;
  }

  // Hard cap

  if (host_points_.size() > max_all_points_ * 5)

    host_points_.resize(max_all_points_ * 5);

  short_raw_.clear();
  const ros::Time stamps[] = {stamp_m_, stamp_l_, stamp_r_, stamp_f_};
  size_t capacity = 0;
  for (const auto &s : short_sensors_)
    capacity += s.size();
  short_raw_.reserve(capacity);
  for (int k = 0; k < 4; k++) {
    auto &s = short_sensors_[k];
    tf::Transform motion;
    if (stamps[k] != t_ref &&
        LookupMotionCompensate(stamps[k], t_ref, &motion)) {
      for (auto p : s) {
        if (std::isfinite(p.z)) {
          const auto q = motion * tf::Vector3(p.x, p.y, p.z);
          p.x = q.x();
          p.y = q.y();
          p.z = q.z();
        }
        short_raw_.push_back(p);
      }
    } else
      short_raw_.insert(short_raw_.end(), s.begin(), s.end());
  }
  auto p = GetBuffer();
  p->dz = auto_height_ ? short_range_->estimate(short_raw_, t_ref.toSec(),
                                                input_z_offset_)
                       : input_z_offset_;
  p->raw.swap(short_raw_);
  p->cloud.swap(host_points_);
  p->reference[0].swap(host_points_m_);
  p->reference[1].swap(host_points_f_);
  p->reference[2].swap(host_points_r_);
  p->reference[3].swap(host_points_l_);
  p->sensors[0] = stamp_l_;
  p->sensors[1] = stamp_r_;
  p->sensors[2] = stamp_m_;
  p->sensors[3] = stamp_f_;
  p->stamp = t_ref;
  p->aligned = support_alignment_ok_;
  p->extrinsics = aligned_l_ && aligned_r_ && aligned_m_ && aligned_f_;
  Submit(std::move(p));
}

CenterPointRos::Work CenterPointRos::GetBuffer() {
  std::lock_guard<std::mutex> g(queue_lock_);
  if (reusable_.empty())
    return Work(new Scan);
  auto p = std::move(reusable_.back());
  reusable_.pop_back();
  p->boxes.clear();
  p->clear = false;
  return p;
}

void CenterPointRos::Submit(Work next) {
  std::unique_lock<std::mutex> lock(queue_lock_);
  // Keep one latest input. Never overwrite a pending health-check clear.
  changed_.wait(lock,
                [this] { return stopping_ || !pending_ || !pending_->clear; });
  if (stopping_)
    return;
  if (pending_) {
    ROS_WARN_THROTTLE(1.0,
                      "CenterPoint overloaded, superseding a pending scan");
    reusable_.push_back(std::move(pending_));
  }
  pending_ = std::move(next);
  lock.unlock();
  changed_.notify_all();
}

void CenterPointRos::StartWorkers() {
  device_worker_ = std::thread([this] {
    checkCudaErrors(cudaSetDevice(0));
    for (;;) {
      std::unique_lock<std::mutex> lock(queue_lock_);
      changed_.wait(lock, [this] { return stopping_ || pending_; });
      if (stopping_)
        return;
      auto p = std::move(pending_);
      lock.unlock();
      changed_.notify_all();
      auto start = ros::WallTime::now();
      bool ok = p->clear || RunNetwork(*p);
      if (std::getenv("CP_STAGE_TIMES"))
        fprintf(stderr, "worker %.3f ms\n",
                (ros::WallTime::now() - start).toSec() * 1000);
      lock.lock();
      if (!ok) {
        reusable_.push_back(std::move(p));
        continue;
      }
      changed_.wait(lock, [this] { return stopping_ || !processed_; });
      if (stopping_)
        return;
      processed_ = std::move(p);
      lock.unlock();
      changed_.notify_all();
    }
  });
  publish_worker_ = std::thread([this] {
    for (;;) {
      std::unique_lock<std::mutex> lock(queue_lock_);
      changed_.wait(lock, [this] { return stopping_ || processed_; });
      if (stopping_)
        return;
      auto p = std::move(processed_);
      lock.unlock();
      changed_.notify_all();
      if (p->clear)
        PubDetectedMarker({});
      else
        PublishScan(*p);
      lock.lock();
      reusable_.push_back(std::move(p));
    }
  });
}
void CenterPointRos::StopWorkers() {
  {
    std::lock_guard<std::mutex> g(queue_lock_);
    stopping_ = true;
  }
  changed_.notify_all();
  if (device_worker_.joinable())
    device_worker_.join();
  if (publish_worker_.joinable())
    publish_worker_.join();
}

bool CenterPointRos::RunNetwork(Scan &scan) {
  auto &boxes = scan.boxes;
  if (keep_legacy_classes_) {
    checkCudaErrors(cudaMemcpyAsync(dev_points_, scan.cloud.data(),
                                    scan.cloud.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_));
    int rc = centerpoint_ptr_->doinfer(
        dev_points_, static_cast<int>(scan.cloud.size() / 5), stream_);
    if (rc != 0) {
      ROS_ERROR_THROTTLE(
          1.0, "CenterPoint auxiliary inference rejected frame, status=%d", rc);
      return false;
    }
  }
  try {
    boxes = short_range_->infer(scan.raw, input_z_offset_, scan.dz);
    ROS_INFO_THROTTLE(2.0, "Short Range dZ %+.4f, proposals %zu", scan.dz,
                      boxes.size());
  } catch (const std::exception &e) {
    ROS_ERROR_THROTTLE(1.0, "Short Range invalid inference, suppress frame: %s",
                       e.what());
    return false;
  }
  if (keep_legacy_classes_) {
    for (const auto &old : centerpoint_ptr_->nms_pred_)
      if (old.id == 2 || old.id == 4 || old.id == 5 || old.id == 6 ||
          old.id == 9)
        boxes.push_back(old);
  }
  return true;
}

void CenterPointRos::PublishScan(Scan &scan) {
  auto &boxes = scan.boxes;
  auto &points = scan.cloud;

  obstacle_box_fusion::ObstacleBoxFusion &fusion = SharedObstacleBoxFusion();
  const int geom_box_count =
      fusion.PrepareGrid(points.data(), static_cast<int>(points.size() / 5), 5);

  // All classes are now in the legacy coordinate and ID convention.

  SmallBoxFrameContext frame = {};
  frame.reference = scan.stamp;
  frame.lidar_stamps[0] = scan.sensors[0];
  frame.lidar_stamps[1] = scan.sensors[1];
  frame.lidar_stamps[2] = scan.sensors[2];
  frame.lidar_stamps[3] = scan.sensors[3];
  frame.aligned = scan.aligned;
  frame.geometric_boxes = static_cast<size_t>(geom_box_count);
  ros::Time earliest = scan.sensors[2], latest = scan.sensors[2];
  for (int i = 0; i < 4; ++i) {
    if (frame.lidar_stamps[i] < earliest)
      earliest = frame.lidar_stamps[i];
    if (frame.lidar_stamps[i] > latest)
      latest = frame.lidar_stamps[i];
  }
  const uint64_t span_ns = latest.toNSec() - earliest.toNSec();
  frame.stamp_span = static_cast<double>(span_ns) * 1e-9;

  frame.extrinsics_ok = scan.extrinsics;
  frame.reference_check = !frame.aligned && frame.extrinsics_ok &&
                          kMidNsweeps == 1 && scan.stamp == scan.sensors[2] &&
                          span_ns <= kParams::kSmallBoxFallbackSpanNs;
  frame.reference_points[0] = &scan.reference[0];
  frame.reference_points[1] = &scan.reference[1];
  frame.reference_points[2] = &scan.reference[2];
  frame.reference_points[3] = &scan.reference[3];
  FilterFlatSmallBoxes(points, boxes, frame, pub_small_box_diagnostics_);

  obstacle_box_fusion::STATS_S fusion_stats = {};
  const auto publish_gate = [](const Bndbox &b) -> bool {
    if (b.id < 0 || b.id >= kParams::kNumClasses || b.score < 0.1f)
      return false;
    float thresh = 0.0f;
    if (!kParams::GetThresholdForBox(b.id, b.x, b.y, &thresh))
      return false;
    if (thresh > 0.99f || b.score < thresh)
      return false;
    if (BoxOverlapsEgo(b))
      return false;
    return true;
  };
  if (fusion.FusePrepared(boxes, publish_gate, &fusion_stats) &&
      (fusion_stats.model_yaw_corrected > 0 ||
       fusion_stats.model_overhang_trimmed > 0 ||
       fusion_stats.vehicle_deduped > 0 ||
       fusion_stats.parasitic_small_absorbed > 0 ||
       fusion_stats.geom_merged_into_model > 0)) {
    ROS_INFO_THROTTLE(
        2.0,
        "[CenterPoint] box fusion: yaw_fix=%d trim=%d veh_dedup=%d "
        "small_abs=%d geom_merge=%d out=%d",
        fusion_stats.model_yaw_corrected, fusion_stats.model_overhang_trimmed,
        fusion_stats.vehicle_deduped, fusion_stats.parasitic_small_absorbed,
        fusion_stats.geom_merged_into_model, fusion_stats.output_boxes);
  }
  PubDetectedMarker(boxes);
  // PubDetectedMarker(centerpoint_ptr_->nms_pred_);
}

// ─────────────────────────────────────────────────────────────

//  POST-PROCESSING: publish box markers + text labels

// ─────────────────────────────────────────────────────────────

void CenterPointRos::PubDetectedMarker(const std::vector<Bndbox> &boxes)

{

  visualization_msgs::MarkerArray marker_array;
  marker_array.markers.reserve(2 + boxes.size() * 2);

  const ros::Time publish_stamp = ros::Time::now();

  visualization_msgs::Marker del;
  del.header.frame_id = kParams::kFrameId;
  del.header.stamp = publish_stamp;
  del.action = visualization_msgs::Marker::DELETEALL;
  del.ns = "objects";
  marker_array.markers.push_back(del);
  del.ns = "labels";
  marker_array.markers.push_back(del);

  // ── Template marker (shared fields) ─────────────────────────

  visualization_msgs::Marker box_marker;

  box_marker.header.frame_id = kParams::kFrameId;

  box_marker.header.stamp = publish_stamp;

  box_marker.ns = "objects";

  box_marker.type = visualization_msgs::Marker::CUBE;

  box_marker.action = visualization_msgs::Marker::ADD;

  box_marker.lifetime = ros::Duration(kParams::kMarkerLifetime);

  // ── Template text label ─────────────────────────────────────

  visualization_msgs::Marker text_marker;

  text_marker.header = box_marker.header;

  text_marker.ns = "labels";

  text_marker.type = visualization_msgs::Marker::TEXT_VIEW_FACING;

  text_marker.action = visualization_msgs::Marker::ADD;

  text_marker.lifetime = box_marker.lifetime;

  text_marker.scale.z = kParams::kTextScale; // only z controls text height

  text_marker.color.r = kParams::kTextColorR;

  text_marker.color.g = kParams::kTextColorG;

  text_marker.color.b = kParams::kTextColorB;

  text_marker.color.a = kParams::kTextColorA;

  int marker_id = 0;

  for (const auto &box : boxes) {

    // ── Resolve class config ──────────────────────────────────

    if (box.id < 0 || box.id >= kParams::kNumClasses)
      continue;

    if (!std::isfinite(box.x) || !std::isfinite(box.y) ||
        !std::isfinite(box.z) || !std::isfinite(box.w) ||
        !std::isfinite(box.l) || !std::isfinite(box.h) ||
        !std::isfinite(box.vx) || !std::isfinite(box.vy) ||
        !std::isfinite(box.rt) || !std::isfinite(box.score) || box.w <= 0.0f ||
        box.l <= 0.0f || box.h <= 0.0f || box.score < 0.0f ||
        box.score > 1.0f) {
      ROS_ERROR_THROTTLE(
          1.0,
          "CenterPoint: invalid box numeric value, skip frame publication");
      return;
    }

    const kParams::ClassCfg &cfg = kParams::kClassCfg[box.id];

    // ── Global minimum score gate ─────────────────────────────

    if (box.score < 0.1f)
      continue;

    // ── Per-class + per-region score threshold ─────────────────

    float thresh = 0.0f;
    if (!kParams::GetThresholdForBox(box.id, box.x, box.y, &thresh))
      continue;
    if (thresh > 0.99f)
      continue;
    if (box.score < thresh)
      continue;

    if (BoxOverlapsEgo(box))
      continue;

    // ── BOX MARKER ────────────────────────────────────────────

    box_marker.id = marker_id;

    box_marker.pose.position.x = box.x;

    box_marker.pose.position.y = box.y;

    box_marker.pose.position.z = box.z;

    box_marker.scale.x = box.w;

    box_marker.scale.y = box.l;

    box_marker.scale.z = box.h;

    box_marker.color.r = cfg.r;

    box_marker.color.g = cfg.g;

    box_marker.color.b = cfg.b;

    box_marker.color.a = box.score; // alpha = confidence

    box_marker.pose.orientation = tf::createQuaternionMsgFromYaw(-box.rt);

    marker_array.markers.push_back(box_marker);

    // ── TEXT LABEL MARKER ─────────────────────────────────────

    text_marker.id = marker_id + 10000; // offset to avoid ID clash

    text_marker.text = MakeLabelText(box.id, box.score);

    text_marker.pose.position.x = box.x;

    text_marker.pose.position.y = box.y;

    // Float text above the top face of the box

    text_marker.pose.position.z = box.z + box.h * 0.5f + kParams::kTextOffsetZ;

    text_marker.pose.orientation.w = 1.0;

    marker_array.markers.push_back(text_marker);

    ++marker_id;
  }

  pub_objects_.publish(marker_array);
  if (!pub_wireframe_.getNumSubscribers())
    return;
  // Keep /box dimensions intact for consumers. RViz rotates local edges via
  // pose.
  auto wire = marker_array;
  using Marker = visualization_msgs::Marker;
  for (auto &m : wire.markers) {
    if (m.action != Marker::ADD || m.type != Marker::CUBE)
      continue;
    geometry_msgs::Point corners[8];
    for (int i = 0; i < 8; ++i) {
      corners[i].x = (i & 1 ? 0.5 : -0.5) * m.scale.x;
      corners[i].y = (i & 2 ? 0.5 : -0.5) * m.scale.y;
      corners[i].z = (i & 4 ? 0.5 : -0.5) * m.scale.z;
    }
    m.type = Marker::LINE_LIST;
    m.scale.x = 0.045;
    m.scale.y = m.scale.z = 0;
    m.color.a = 1.0;
    m.points.reserve(24);
    for (int i = 0; i < 8; ++i) {
      for (int bit = 1; bit <= 4; bit <<= 1) {
        if (i & bit)
          continue;
        m.points.push_back(corners[i]);
        m.points.push_back(corners[i | bit]);
      }
    }
  }
  pub_wireframe_.publish(wire);
}
