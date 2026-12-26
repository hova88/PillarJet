#ifndef CUDA_CENTERPOINT_OBSTACLE_BOX_FUSION_H_
#define CUDA_CENTERPOINT_OBSTACLE_BOX_FUSION_H_

//

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "postprocess.h"

namespace obstacle_box_fusion {

struct CONFIG_S {

  float grid_size;
  float x_min;
  float x_max;
  float y_min;
  float y_max;
  float z_min;

  int min_cells;
  int min_points;
  int bridge_radius_cells;
  float min_short_dim;
  float min_long_dim;
  float max_short_dim;
  float max_long_dim;
  float min_dz;
  float max_dz;

  float model_sanitize_max_score;
  float model_min_long_dim;
  int model_min_support_points;
  float yaw_flip_min_aspect;
  float yaw_flip_angle_rad;
  float visible_overhang_thresh;
  float sanitize_padding;

  float vehicle_overlap_ratio;
  float parasitic_small_max_score;
  float parasitic_small_max_dim;
  float parasitic_in_vehicle_ratio;
  float parasitic_in_geom_ratio;
  float geom_model_overlap_ratio;
};

inline CONFIG_S DefaultConfig() {
  CONFIG_S c;
  c.grid_size = 0.20f;
  c.x_min = -6.0f;
  c.x_max = 20.0f;
  c.y_min = -10.0f;
  c.y_max = 10.0f;
  c.z_min = 0.60f;

  c.min_cells = 6;
  c.min_points = 80;
  c.bridge_radius_cells = 2;
  c.min_short_dim = 0.50f;
  c.min_long_dim = 1.00f;
  c.max_short_dim = 4.50f;
  c.max_long_dim = 5.50f;
  c.min_dz = 0.40f;
  c.max_dz = 6.50f;

  c.model_sanitize_max_score = 0.70f;
  c.model_min_long_dim = 1.80f;
  c.model_min_support_points = 30;
  c.yaw_flip_min_aspect = 1.18f;
  c.yaw_flip_angle_rad = 30.0f * 3.14159265358979323846f / 180.0f;
  c.visible_overhang_thresh = 0.45f;
  c.sanitize_padding = 0.12f;

  c.vehicle_overlap_ratio = 0.35f;
  c.parasitic_small_max_score = 0.70f;
  c.parasitic_small_max_dim = 1.20f;
  c.parasitic_in_vehicle_ratio = 0.75f;
  c.parasitic_in_geom_ratio = 0.70f;
  c.geom_model_overlap_ratio = 0.25f;
  return c;
}

struct STATS_S {
  int active_cells;
  int raw_clusters;
  int geom_boxes;
  int model_yaw_corrected;
  int model_overhang_trimmed;
  int vehicle_deduped;
  int parasitic_small_absorbed;
  int geom_merged_into_model;
  int output_boxes;
};

struct PT2_S {
  float x;
  float y;
};

struct OBB2_S {
  float cx;
  float cy;
  float hw;
  float hl;
  float yaw;
  float c; // cos(yaw)
  float s; // sin(yaw)
  float min_x;
  float max_x;
  float min_y;
  float max_y;
};

struct CLUSTER_INFO_S {
  int cell_count;
  int point_count;
  float min_x;
  float max_x;
  float min_y;
  float max_y;
  float min_z;
  float max_z;
  OBB2_S obb;
  bool valid_geom;
  bool valid_support;
  bool truncated_boundary;
  float priority_score;
  Bndbox geom_box;
};

namespace detail {

const float kPi = 3.14159265358979323846f;
const float kHalfPi = 1.57079632679489661923f;

inline bool IsFiniteBox(const Bndbox &tBox) {
  return std::isfinite(tBox.x) && std::isfinite(tBox.y) &&
         std::isfinite(tBox.z) && std::isfinite(tBox.w) &&
         std::isfinite(tBox.l) && std::isfinite(tBox.h) &&
         std::isfinite(tBox.vx) && std::isfinite(tBox.vy) &&
         std::isfinite(tBox.rt) && std::isfinite(tBox.score) && tBox.w > 0.0f &&
         tBox.l > 0.0f && tBox.h > 0.0f && tBox.score >= 0.0f &&
         tBox.score <= 1.0f;
}

inline bool IsVehicleClass(int tClassId) {
  // NuScenes: 0=car, 1=truck, 2=construction_vehicle, 3=bus, 4=trailer
  return tClassId >= 0 && tClassId <= 4;
}

inline bool IsSmallClass(int tClassId) {
  // 6=motorcycle, 7=bicycle, 8=pedestrian, 9=traffic_cone
  return tClassId >= 6 && tClassId <= 9;
}

inline float WrapAnglePi(float tAngle) {
  float a = std::fmod(tAngle + kPi, 2.0f * kPi);
  if (a < 0.0f)
    a += 2.0f * kPi;
  return a - kPi;
}

inline float AxisDiff180(float tA, float tB) {
  float d = std::fabs(WrapAnglePi(tA - tB));
  if (d > kHalfPi)
    d = kPi - d;
  return d;
}

inline OBB2_S MakeObb(float tCx, float tCy, float tW, float tL, float tYaw) {
  OBB2_S o;
  o.cx = tCx;
  o.cy = tCy;
  o.hw = 0.5f * tW;
  o.hl = 0.5f * tL;
  o.yaw = WrapAnglePi(tYaw);
  o.c = std::cos(o.yaw);
  o.s = std::sin(o.yaw);
  const float ex = std::fabs(o.c) * o.hw + std::fabs(o.s) * o.hl;
  const float ey = std::fabs(o.s) * o.hw + std::fabs(o.c) * o.hl;
  o.min_x = o.cx - ex;
  o.max_x = o.cx + ex;
  o.min_y = o.cy - ey;
  o.max_y = o.cy + ey;
  return o;
}

inline OBB2_S BoxToObb(const Bndbox &tBox) {
  return MakeObb(tBox.x, tBox.y, tBox.w, tBox.l, -tBox.rt);
}

inline float ObbArea(const OBB2_S &tObb) { return 4.0f * tObb.hw * tObb.hl; }

inline float LongAxisYaw(const OBB2_S &tObb) {
  return (tObb.hl > tObb.hw) ? WrapAnglePi(tObb.yaw + kHalfPi) : tObb.yaw;
}

inline void ObbCornersCCW(const OBB2_S &tObb, PT2_S tOut[4]) {
  const float ux = tObb.c * tObb.hw;
  const float uy = tObb.s * tObb.hw;
  const float vx = -tObb.s * tObb.hl;
  const float vy = tObb.c * tObb.hl;
  tOut[0].x = tObb.cx - ux - vx;
  tOut[0].y = tObb.cy - uy - vy;
  tOut[1].x = tObb.cx + ux - vx;
  tOut[1].y = tObb.cy + uy - vy;
  tOut[2].x = tObb.cx + ux + vx;
  tOut[2].y = tObb.cy + uy + vy;
  tOut[3].x = tObb.cx - ux + vx;
  tOut[3].y = tObb.cy - uy + vy;
}

inline bool PointInObb(float tX, float tY, const OBB2_S &tObb, float tPad) {
  const float dx = tX - tObb.cx;
  const float dy = tY - tObb.cy;
  const float lu = dx * tObb.c + dy * tObb.s;
  const float lv = -dx * tObb.s + dy * tObb.c;
  return std::fabs(lu) <= tObb.hw + tPad && std::fabs(lv) <= tObb.hl + tPad;
}

inline float Cross2(const PT2_S &tO, const PT2_S &tA, const PT2_S &tB) {
  return (tA.x - tO.x) * (tB.y - tO.y) - (tA.y - tO.y) * (tB.x - tO.x);
}

inline float ObbIntersectionArea(const OBB2_S &tA, const OBB2_S &tB) {
  if (tA.max_x <= tB.min_x || tB.max_x <= tA.min_x || tA.max_y <= tB.min_y ||
      tB.max_y <= tA.min_y) {
    return 0.0f;
  }
  PT2_S poly[12];
  PT2_S next[12];
  ObbCornersCCW(tA, poly);
  int count = 4;

  PT2_S clip[4];
  ObbCornersCCW(tB, clip);

  for (int edge = 0; edge < 4 && count > 0; ++edge) {
    const PT2_S p1 = clip[edge];
    const PT2_S p2 = clip[(edge + 1) & 3];
    const float ex = p2.x - p1.x;
    const float ey = p2.y - p1.y;
    int out_count = 0;
    PT2_S s_pt = poly[count - 1];
    float s_val = ex * (s_pt.y - p1.y) - ey * (s_pt.x - p1.x);
    for (int i = 0; i < count; ++i) {
      const PT2_S e_pt = poly[i];
      const float e_val = ex * (e_pt.y - p1.y) - ey * (e_pt.x - p1.x);
      if (e_val >= 0.0f) {
        if (s_val < 0.0f && out_count < 12) {
          const float denom = s_val - e_val;
          const float t = (std::fabs(denom) > 1e-12f) ? (s_val / denom) : 0.0f;
          next[out_count].x = s_pt.x + t * (e_pt.x - s_pt.x);
          next[out_count].y = s_pt.y + t * (e_pt.y - s_pt.y);
          ++out_count;
        }
        if (out_count < 12) {
          next[out_count++] = e_pt;
        }
      } else if (s_val >= 0.0f && out_count < 12) {
        const float denom = s_val - e_val;
        const float t = (std::fabs(denom) > 1e-12f) ? (s_val / denom) : 0.0f;
        next[out_count].x = s_pt.x + t * (e_pt.x - s_pt.x);
        next[out_count].y = s_pt.y + t * (e_pt.y - s_pt.y);
        ++out_count;
      }
      s_pt = e_pt;
      s_val = e_val;
    }
    count = out_count;
    for (int i = 0; i < count; ++i) {
      poly[i] = next[i];
    }
  }
  if (count < 3)
    return 0.0f;
  float area2 = 0.0f;
  for (int i = 0; i < count; ++i) {
    const PT2_S &p = poly[i];
    const PT2_S &q = poly[(i + 1) % count];
    area2 += p.x * q.y - q.x * p.y;
  }
  return std::fabs(area2) * 0.5f;
}

inline void ExpandBoxToCoverObb(Bndbox &tHost, const OBB2_S &tExtra) {
  const OBB2_S host_obb = BoxToObb(tHost);
  float u_min = -host_obb.hw;
  float u_max = host_obb.hw;
  float v_min = -host_obb.hl;
  float v_max = host_obb.hl;
  PT2_S corners[4];
  ObbCornersCCW(tExtra, corners);
  for (int i = 0; i < 4; ++i) {
    const float dx = corners[i].x - host_obb.cx;
    const float dy = corners[i].y - host_obb.cy;
    const float lu = dx * host_obb.c + dy * host_obb.s;
    const float lv = -dx * host_obb.s + dy * host_obb.c;
    if (lu < u_min)
      u_min = lu;
    if (lu > u_max)
      u_max = lu;
    if (lv < v_min)
      v_min = lv;
    if (lv > v_max)
      v_max = lv;
  }
  const float du = 0.5f * (u_min + u_max);
  const float dv = 0.5f * (v_min + v_max);
  tHost.x = host_obb.cx + du * host_obb.c - dv * host_obb.s;
  tHost.y = host_obb.cy + du * host_obb.s + dv * host_obb.c;
  tHost.w = std::max(0.05f, u_max - u_min);
  tHost.l = std::max(0.05f, v_max - v_min);
}

inline int ComputeConvexHull(PT2_S *tPts, int tCount, PT2_S *tHull,
                             int tMaxHull) {
  if (tCount <= 0 || tMaxHull <= 0)
    return 0;
  std::sort(tPts, tPts + tCount, [](const PT2_S &a, const PT2_S &b) {
    if (a.x != b.x)
      return a.x < b.x;
    return a.y < b.y;
  });
  int unique_n = 0;
  for (int i = 0; i < tCount; ++i) {
    if (unique_n == 0 || std::fabs(tPts[i].x - tPts[unique_n - 1].x) > 1e-4f ||
        std::fabs(tPts[i].y - tPts[unique_n - 1].y) > 1e-4f) {
      tPts[unique_n++] = tPts[i];
    }
  }
  if (unique_n <= 2) {
    const int n = std::min(unique_n, tMaxHull);
    for (int i = 0; i < n; ++i)
      tHull[i] = tPts[i];
    return n;
  }
  int k = 0;
  for (int i = 0; i < unique_n; ++i) {
    while (k >= 2 && Cross2(tHull[k - 2], tHull[k - 1], tPts[i]) <= 0.0f) {
      --k;
    }
    if (k < tMaxHull)
      tHull[k++] = tPts[i];
  }
  const int lower = k + 1;
  for (int i = unique_n - 2; i >= 0; --i) {
    while (k >= lower && Cross2(tHull[k - 2], tHull[k - 1], tPts[i]) <= 0.0f) {
      --k;
    }
    if (k < tMaxHull)
      tHull[k++] = tPts[i];
  }
  return k > 1 ? (k - 1) : k;
}

inline OBB2_S ComputeMinAreaObb(const PT2_S *tHull, int tHullCount) {
  if (tHullCount <= 0)
    return MakeObb(0.0f, 0.0f, 0.2f, 0.2f, 0.0f);
  if (tHullCount == 1)
    return MakeObb(tHull[0].x, tHull[0].y, 0.2f, 0.2f, 0.0f);
  if (tHullCount == 2) {
    const float dx = tHull[1].x - tHull[0].x;
    const float dy = tHull[1].y - tHull[0].y;
    const float len = std::max(0.2f, std::hypot(dx, dy));
    const float yaw = std::atan2(dy, dx);
    return MakeObb(0.5f * (tHull[0].x + tHull[1].x),
                   0.5f * (tHull[0].y + tHull[1].y), len, 0.2f, yaw);
  }

  float best_area = std::numeric_limits<float>::max();
  float best_cx = 0.0f;
  float best_cy = 0.0f;
  float best_du = 0.2f;
  float best_dv = 0.2f;
  float best_yaw = 0.0f;

  for (int i = 0; i < tHullCount; ++i) {
    const PT2_S &p0 = tHull[i];
    const PT2_S &p1 = tHull[(i + 1) % tHullCount];
    const float ex = p1.x - p0.x;
    const float ey = p1.y - p0.y;
    const float elen = std::hypot(ex, ey);
    if (elen < 1e-5f)
      continue;
    const float c = ex / elen;
    const float s = ey / elen;
    float u_min = std::numeric_limits<float>::max();
    float u_max = -std::numeric_limits<float>::max();
    float v_min = std::numeric_limits<float>::max();
    float v_max = -std::numeric_limits<float>::max();
    for (int j = 0; j < tHullCount; ++j) {
      const float u = tHull[j].x * c + tHull[j].y * s;
      const float v = -tHull[j].x * s + tHull[j].y * c;
      if (u < u_min)
        u_min = u;
      if (u > u_max)
        u_max = u;
      if (v < v_min)
        v_min = v;
      if (v > v_max)
        v_max = v;
    }
    const float du = std::max(0.05f, u_max - u_min);
    const float dv = std::max(0.05f, v_max - v_min);
    const float area = du * dv;
    if (area < best_area) {
      best_area = area;
      const float uc = 0.5f * (u_min + u_max);
      const float vc = 0.5f * (v_min + v_max);
      best_cx = uc * c - vc * s;
      best_cy = uc * s + vc * c;
      best_du = du;
      best_dv = dv;
      best_yaw = std::atan2(s, c);
    }
  }

  float out_w = best_du;
  float out_l = best_dv;
  float out_yaw = best_yaw;
  if (out_w > out_l) {
    std::swap(out_w, out_l);
    out_yaw = WrapAnglePi(out_yaw - kHalfPi);
  }
  if (out_yaw <= -kHalfPi)
    out_yaw += kPi;
  if (out_yaw > kHalfPi)
    out_yaw -= kPi;
  return MakeObb(best_cx, best_cy, out_w, out_l, out_yaw);
}

} // namespace detail

class ObstacleBoxFusion {
public:
  static const int kGridX = 130;                 // [-6.0, 20.0] m @ 0.20 m
  static const int kGridY = 100;                 // [-10.0, 10.0] m @ 0.20 m
  static const int kGridCells = kGridX * kGridY; // 13,000 cells (~416 KB)
  static const int kMaxClusters = 256;
  static const int kMaxClusterPts = 4096;
  static const int kMaxHullPts = 256;
  static const int kMaxWorkingBoxes = 256;

  explicit ObstacleBoxFusion(const CONFIG_S &tConfig = DefaultConfig())
      : mConfig(tConfig), mGeneration(0), mActiveCount(0), mClusterCount(0) {
    for (int i = 0; i < kGridCells; ++i) {
      mCells[i].gen = 0;
      mCells[i].count = 0;
      mCells[i].cluster_id = -1;
    }
  }

  const CONFIG_S &Config() const { return mConfig; }

  int PrepareGrid(const float *tPoints, int tNumPoints, int tStride) {
    BuildGrid(tPoints, tNumPoints, tStride);
    ExtractClusters();
    int geom_count = 0;
    for (int c = 0; c < mClusterCount; ++c) {
      if (mClusters[c].valid_geom)
        ++geom_count;
    }
    return geom_count;
  }

  void BuildGridAndExtractGeom(const float *tPoints, int tNumPoints,
                               int tStride, std::vector<Bndbox> &tOutGeomBoxes,
                               STATS_S *tStats = nullptr) {
    tOutGeomBoxes.clear();
    STATS_S stats = {};
    PrepareGrid(tPoints, tNumPoints, tStride);
    stats.active_cells = mActiveCount;
    stats.raw_clusters = mClusterCount;
    for (int c = 0; c < mClusterCount; ++c) {
      if (mClusters[c].valid_geom) {
        tOutGeomBoxes.push_back(mClusters[c].geom_box);
        ++stats.geom_boxes;
      }
    }
    if (tStats)
      *tStats = stats;
  }

  template <class GateFn>
  bool ProcessFrame(const float *tPoints, int tNumPoints, int tStride,
                    std::vector<Bndbox> &tModelBoxes, GateFn tShouldPublish,
                    STATS_S *tStats = nullptr) {
    for (std::size_t i = 0; i < tModelBoxes.size(); ++i) {
      if (!detail::IsFiniteBox(tModelBoxes[i])) {
        if (tStats)
          *tStats = STATS_S();
        return false;
      }
    }
    PrepareGrid(tPoints, tNumPoints, tStride);
    return FusePrepared(tModelBoxes, tShouldPublish, tStats);
  }

  template <class GateFn>
  bool FusePrepared(std::vector<Bndbox> &tModelBoxes, GateFn tShouldPublish,
                    STATS_S *tStats = nullptr) {
    STATS_S stats = {};
    for (std::size_t i = 0; i < tModelBoxes.size(); ++i) {
      if (!detail::IsFiniteBox(tModelBoxes[i])) {
        if (tStats)
          *tStats = stats;
        return false;
      }
    }
    stats.active_cells = mActiveCount;
    stats.raw_clusters = mClusterCount;

    int work_count = 0;
    bool overflow = false;
    for (std::size_t i = 0; i < tModelBoxes.size(); ++i) {
      const Bndbox &b = tModelBoxes[i];
      if (!tShouldPublish(b))
        continue;
      if (work_count >= kMaxWorkingBoxes) {
        overflow = true;
        break;
      }
      WORK_BOX_S &wb = mWorkBoxes[work_count++];
      wb.box = b;
      wb.obb = detail::BoxToObb(b);
      wb.is_geom = false;
      wb.suppressed = false;
      wb.cluster_id = -1;
      wb.support_pts = 0;
      wb.support_cells = 0;
    }
    if (overflow) {

      for (int c = 0; c < mClusterCount; ++c) {
        if (mClusters[c].valid_geom && tShouldPublish(mClusters[c].geom_box)) {
          tModelBoxes.push_back(mClusters[c].geom_box);
          ++stats.geom_boxes;
        }
      }
      stats.output_boxes = static_cast<int>(tModelBoxes.size());
      if (tStats)
        *tStats = stats;
      return true;
    }

    for (int i = 0; i < work_count; ++i) {
      AssignBoxClusterSupport(mWorkBoxes[i]);
    }

    for (int i = 0; i < work_count; ++i) {
      WORK_BOX_S &wb = mWorkBoxes[i];
      if (detail::IsVehicleClass(wb.box.id)) {
        SanitizeModelVehicleBox(wb, tShouldPublish, stats);
      }
    }

    for (int i = 0; i < work_count; ++i) {
      mOrder[i] = i;
    }
    std::sort(mOrder, mOrder + work_count, [this](int a, int b) {
      if (mWorkBoxes[a].box.score != mWorkBoxes[b].box.score) {
        return mWorkBoxes[a].box.score > mWorkBoxes[b].box.score;
      }
      return a < b;
    });
    for (int oi = 0; oi < work_count; ++oi) {
      const int i = mOrder[oi];
      WORK_BOX_S &keep = mWorkBoxes[i];
      if (keep.suppressed || !detail::IsVehicleClass(keep.box.id))
        continue;
      for (int oj = oi + 1; oj < work_count; ++oj) {
        const int j = mOrder[oj];
        WORK_BOX_S &other = mWorkBoxes[j];
        if (other.suppressed || !detail::IsVehicleClass(other.box.id))
          continue;

        if (keep.cluster_id >= 0 && other.cluster_id >= 0 &&
            keep.cluster_id != other.cluster_id) {
          continue;
        }
        const float area_keep = detail::ObbArea(keep.obb);
        const float area_other = detail::ObbArea(other.obb);
        const float inter = detail::ObbIntersectionArea(keep.obb, other.obb);
        if (inter <= 0.0f)
          continue;
        const float min_area = std::min(area_keep, area_other);
        if (min_area > 1e-4f &&
            (inter / min_area) >= mConfig.vehicle_overlap_ratio) {
          const float cov_other = inter / std::max(1e-4f, area_other);
          const float d_axis = detail::AxisDiff180(
              detail::LongAxisYaw(keep.obb), detail::LongAxisYaw(other.obb));
          if (d_axis <= 25.0f * detail::kPi / 180.0f) {
            const bool same_cluster =
                (keep.cluster_id >= 0 && other.cluster_id == keep.cluster_id);
            Bndbox merged = keep.box;
            detail::ExpandBoxToCoverObb(merged, other.obb);
            const float m_short = std::min(merged.w, merged.l);
            const float m_long = std::max(merged.w, merged.l);
            const bool size_ok = same_cluster
                                     ? (m_long <= 12.0f)
                                     : (m_short <= 2.8f && m_long <= 7.0f);
            if (size_ok && tShouldPublish(merged)) {
              keep.box = merged;
              keep.obb = detail::BoxToObb(merged);
              other.suppressed = true;
              ++stats.vehicle_deduped;
            } else if (cov_other >= 0.85f) {

              other.suppressed = true;
              ++stats.vehicle_deduped;
            }
          } else {

            const float center_dist = std::hypot(other.obb.cx - keep.obb.cx,
                                                 other.obb.cy - keep.obb.cy);
            const bool proven_empty_air_dup =
                (other.box.score < mConfig.model_sanitize_max_score) &&
                (center_dist <= 0.80f) && BoxInsideGrid(other.obb) &&
                (keep.support_pts >= mConfig.min_points) &&
                ProtrudesTowardEgo(other.obb, keep.obb, 0.20f) &&
                (CountPointsInBoxOutsideHost(other.obb, keep.obb, 0.15f) == 0);
            if (cov_other >= 0.85f || proven_empty_air_dup) {
              other.suppressed = true;
              ++stats.vehicle_deduped;
            }
          }
        }
      }
    }

    int geom_work_start = work_count;
    for (int c = 0; c < mClusterCount; ++c) {
      if (!mClusters[c].valid_geom)
        continue;
      const Bndbox &gb = mClusters[c].geom_box;
      if (!tShouldPublish(gb))
        continue;
      ++stats.geom_boxes;
      const OBB2_S gobb = mClusters[c].obb;
      const float garea = detail::ObbArea(gobb);

      int best_veh = -1;
      float best_ratio = 0.0f;
      for (int i = 0; i < geom_work_start; ++i) {
        const WORK_BOX_S &wb = mWorkBoxes[i];
        if (wb.suppressed || !detail::IsVehicleClass(wb.box.id))
          continue;
        const float inter = detail::ObbIntersectionArea(wb.obb, gobb);
        if (inter <= 0.0f)
          continue;
        const float ratio =
            inter / std::max(1e-4f, std::min(garea, detail::ObbArea(wb.obb)));
        if (ratio >= mConfig.geom_model_overlap_ratio && ratio > best_ratio) {
          best_ratio = ratio;
          best_veh = i;
        } else if (wb.cluster_id == c && best_veh < 0) {
          best_veh = i;
          best_ratio = std::max(best_ratio, ratio);
        }
      }

      bool merged_ok = false;
      if (best_veh >= 0) {
        Bndbox merged = mWorkBoxes[best_veh].box;
        detail::ExpandBoxToCoverObb(merged, gobb);
        if (tShouldPublish(merged)) {
          mWorkBoxes[best_veh].box = merged;
          mWorkBoxes[best_veh].obb = detail::BoxToObb(merged);
          if (mWorkBoxes[best_veh].cluster_id < 0) {
            mWorkBoxes[best_veh].cluster_id = c;
          }
          mWorkBoxes[best_veh].support_pts = std::max(
              mWorkBoxes[best_veh].support_pts, mClusters[c].point_count);
          mWorkBoxes[best_veh].support_cells = std::max(
              mWorkBoxes[best_veh].support_cells, mClusters[c].cell_count);
          ++stats.geom_merged_into_model;
          merged_ok = true;
        }
      }
      if (!merged_ok && work_count < kMaxWorkingBoxes) {
        WORK_BOX_S &wb = mWorkBoxes[work_count++];
        wb.box = gb;
        wb.obb = gobb;
        wb.is_geom = true;
        wb.suppressed = false;
        wb.cluster_id = c;
        wb.support_pts = mClusters[c].point_count;
        wb.support_cells = mClusters[c].cell_count;
      }
    }

    for (int i = 0; i < geom_work_start; ++i) {
      WORK_BOX_S &small_wb = mWorkBoxes[i];
      if (small_wb.suppressed)
        continue;
      const float sm_max = std::max(small_wb.box.w, small_wb.box.l);
      if (sm_max > mConfig.parasitic_small_max_dim ||
          small_wb.box.score >= mConfig.parasitic_small_max_score) {
        continue;
      }
      if (!detail::IsSmallClass(small_wb.box.id) && small_wb.box.id != 5) {
        continue;
      }
      const float sm_area = std::max(1e-4f, detail::ObbArea(small_wb.obb));
      int parent_idx = -1;
      float best_cov = 0.0f;
      for (int j = 0; j < work_count; ++j) {
        if (j == i)
          continue;
        const WORK_BOX_S &host = mWorkBoxes[j];
        if (host.suppressed)
          continue;
        if (!host.is_geom && !detail::IsVehicleClass(host.box.id))
          continue;
        if (small_wb.cluster_id >= 0 && host.cluster_id >= 0 &&
            small_wb.cluster_id != host.cluster_id) {
          continue;
        }
        const float inter = detail::ObbIntersectionArea(host.obb, small_wb.obb);
        if (inter <= 0.0f)
          continue;
        const float cov = inter / sm_area;
        float thresh = host.is_geom ? mConfig.parasitic_in_geom_ratio
                                    : mConfig.parasitic_in_vehicle_ratio;
        if (small_wb.box.id == 8) {

          if (host.cluster_id < 0 || small_wb.cluster_id != host.cluster_id)
            continue;
          if (cov < 0.90f)
            continue;
          if (CountPointsInBoxOutsideHost(small_wb.obb, host.obb, 0.05f) > 0)
            continue;
          if (ProtrudesTowardEgo(small_wb.obb, host.obb, 0.15f))
            continue;
          thresh = 0.90f;
        }
        if (cov >= thresh && cov > best_cov) {
          best_cov = cov;
          parent_idx = j;
        }
      }
      if (parent_idx >= 0) {
        Bndbox merged = mWorkBoxes[parent_idx].box;
        detail::ExpandBoxToCoverObb(merged, small_wb.obb);
        if (tShouldPublish(merged)) {
          mWorkBoxes[parent_idx].box = merged;
          mWorkBoxes[parent_idx].obb = detail::BoxToObb(merged);
          small_wb.suppressed = true;
          ++stats.parasitic_small_absorbed;
        }
      }
    }

    tModelBoxes.clear();
    for (int i = 0; i < work_count; ++i) {
      if (!mWorkBoxes[i].suppressed) {
        tModelBoxes.push_back(mWorkBoxes[i].box);
      }
    }
    stats.output_boxes = static_cast<int>(tModelBoxes.size());
    if (tStats)
      *tStats = stats;
    return true;
  }

private:
  struct CELL_S {
    uint32_t gen;
    int count;
    int cluster_id;
    float min_x;
    float max_x;
    float min_y;
    float max_y;
    float min_z;
    float max_z;
  };

  struct WORK_BOX_S {
    Bndbox box;
    OBB2_S obb;
    bool is_geom;
    bool suppressed;
    int cluster_id;
    int support_pts;
    int support_cells;
  };

  bool BoxInsideGrid(const OBB2_S &tObb) const {
    return tObb.min_x >= mConfig.x_min + 0.30f &&
           tObb.max_x <= mConfig.x_max - 0.30f &&
           tObb.min_y >= mConfig.y_min + 0.30f &&
           tObb.max_y <= mConfig.y_max - 0.30f;
  }

  static bool ProtrudesTowardEgo(const OBB2_S &tSmall, const OBB2_S &tHost,
                                 float tTol) {
    PT2_S sc[4];
    PT2_S hc[4];
    detail::ObbCornersCCW(tSmall, sc);
    detail::ObbCornersCCW(tHost, hc);
    float min_s = std::numeric_limits<float>::max();
    float min_h = std::numeric_limits<float>::max();
    for (int k = 0; k < 4; ++k) {
      min_s = std::min(min_s, std::hypot(sc[k].x, sc[k].y));
      min_h = std::min(min_h, std::hypot(hc[k].x, hc[k].y));
    }
    return min_s + tTol < min_h;
  }

  void AssignBoxClusterSupport(WORK_BOX_S &tWb) {
    tWb.cluster_id = -1;
    tWb.support_pts = 0;
    tWb.support_cells = 0;
    if (mActiveCount <= 0 || mClusterCount <= 0)
      return;
    if (tWb.obb.max_x < mConfig.x_min || tWb.obb.min_x > mConfig.x_max ||
        tWb.obb.max_y < mConfig.y_min || tWb.obb.min_y > mConfig.y_max) {
      return;
    }
    const float inv_grid = 1.0f / mConfig.grid_size;
    const int gx0 =
        std::max(0, static_cast<int>(std::floor(
                        (tWb.obb.min_x - 0.25f - mConfig.x_min) * inv_grid)));
    const int gx1 = std::min(
        kGridX - 1, static_cast<int>(std::floor(
                        (tWb.obb.max_x + 0.25f - mConfig.x_min) * inv_grid)));
    const int gy0 =
        std::max(0, static_cast<int>(std::floor(
                        (tWb.obb.min_y - 0.25f - mConfig.y_min) * inv_grid)));
    const int gy1 = std::min(
        kGridY - 1, static_cast<int>(std::floor(
                        (tWb.obb.max_y + 0.25f - mConfig.y_min) * inv_grid)));
    for (int c = 0; c < mClusterCount; ++c) {
      mClusterOverlapPts[c] = 0;
    }
    for (int gx = gx0; gx <= gx1; ++gx) {
      const int row_base = gx * kGridY;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const CELL_S &cell = mCells[row_base + gy];
        if (cell.gen != mGeneration)
          continue;
        const float cx = 0.5f * (cell.min_x + cell.max_x);
        const float cy = 0.5f * (cell.min_y + cell.max_y);
        if (!detail::PointInObb(cx, cy, tWb.obb, 0.25f))
          continue;
        tWb.support_pts += cell.count;
        ++tWb.support_cells;
        if (cell.cluster_id >= 0 && cell.cluster_id < mClusterCount) {
          mClusterOverlapPts[cell.cluster_id] += cell.count;
        }
      }
    }
    int best_cid = -1;
    int best_pts = 0;
    for (int c = 0; c < mClusterCount; ++c) {
      if (mClusterOverlapPts[c] > best_pts) {
        best_pts = mClusterOverlapPts[c];
        best_cid = c;
      }
    }
    tWb.cluster_id = best_cid;
  }

  int CountPointsInBoxOutsideHost(const OBB2_S &tTarget, const OBB2_S &tHost,
                                  float tHostPad) const {
    if (mActiveCount <= 0)
      return 0;
    if (tTarget.max_x < mConfig.x_min || tTarget.min_x > mConfig.x_max ||
        tTarget.max_y < mConfig.y_min || tTarget.min_y > mConfig.y_max) {
      return 0;
    }
    const float inv_grid = 1.0f / mConfig.grid_size;
    const int gx0 =
        std::max(0, static_cast<int>(std::floor(
                        (tTarget.min_x - 0.10f - mConfig.x_min) * inv_grid)));
    const int gx1 = std::min(
        kGridX - 1, static_cast<int>(std::floor(
                        (tTarget.max_x + 0.10f - mConfig.x_min) * inv_grid)));
    const int gy0 =
        std::max(0, static_cast<int>(std::floor(
                        (tTarget.min_y - 0.10f - mConfig.y_min) * inv_grid)));
    const int gy1 = std::min(
        kGridY - 1, static_cast<int>(std::floor(
                        (tTarget.max_y + 0.10f - mConfig.y_min) * inv_grid)));
    int pts = 0;
    for (int gx = gx0; gx <= gx1; ++gx) {
      const int row_base = gx * kGridY;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const CELL_S &cell = mCells[row_base + gy];
        if (cell.gen != mGeneration)
          continue;
        const float cx = 0.5f * (cell.min_x + cell.max_x);
        const float cy = 0.5f * (cell.min_y + cell.max_y);
        if (!detail::PointInObb(cx, cy, tTarget, 0.10f))
          continue;
        if (detail::PointInObb(cx, cy, tHost, tHostPad))
          continue;
        pts += cell.count;
      }
    }
    return pts;
  }

  void BuildGrid(const float *tPoints, int tNumPoints, int tStride) {
    ++mGeneration;
    if (mGeneration == 0) {
      for (int i = 0; i < kGridCells; ++i) {
        mCells[i].gen = 0;
      }
      mGeneration = 1;
    }
    mActiveCount = 0;
    if (!tPoints || tNumPoints <= 0 || tStride < 3)
      return;

    const float inv_grid = 1.0f / mConfig.grid_size;
    for (int i = 0; i < tNumPoints; ++i) {
      const float x = tPoints[i * tStride + 0];
      const float y = tPoints[i * tStride + 1];
      const float z = tPoints[i * tStride + 2];
      if (x < mConfig.x_min || x >= mConfig.x_max)
        continue;
      if (y < mConfig.y_min || y >= mConfig.y_max)
        continue;
      if (z < mConfig.z_min)
        continue;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
        continue;

      if (x < 0.0f && std::fabs(y) < 1.35f)
        continue;

      const int ix = static_cast<int>((x - mConfig.x_min) * inv_grid);
      const int iy = static_cast<int>((y - mConfig.y_min) * inv_grid);
      if (ix < 0 || ix >= kGridX || iy < 0 || iy >= kGridY)
        continue;
      const int idx = ix * kGridY + iy;
      CELL_S &cell = mCells[idx];
      if (cell.gen != mGeneration) {
        cell.gen = mGeneration;
        cell.count = 1;
        cell.cluster_id = -1;
        cell.min_x = cell.max_x = x;
        cell.min_y = cell.max_y = y;
        cell.min_z = cell.max_z = z;
        if (mActiveCount < kGridCells) {
          mActiveCells[mActiveCount++] = idx;
        }
      } else {
        ++cell.count;
        if (x < cell.min_x)
          cell.min_x = x;
        if (x > cell.max_x)
          cell.max_x = x;
        if (y < cell.min_y)
          cell.min_y = y;
        if (y > cell.max_y)
          cell.max_y = y;
        if (z < cell.min_z)
          cell.min_z = z;
        if (z > cell.max_z)
          cell.max_z = z;
      }
    }
  }

  void ExtractClusters() {
    mClusterCount = 0;
    const int kUnvisited = -1;
    const int kNoiseVisited = -2;
    const int kVisiting = -3;
    const int radius = std::max(1, std::min(3, mConfig.bridge_radius_cells));

    for (int ai = 0; ai < mActiveCount; ++ai) {
      const int start_idx = mActiveCells[ai];
      if (mCells[start_idx].cluster_id != kUnvisited)
        continue;

      int q_head = 0;
      int q_tail = 0;
      mBfsQueue[q_tail++] = start_idx;
      mCells[start_idx].cluster_id = kVisiting;

      int cell_count = 0;
      int point_count = 0;
      float min_x = std::numeric_limits<float>::max();
      float max_x = -std::numeric_limits<float>::max();
      float min_y = std::numeric_limits<float>::max();
      float max_y = -std::numeric_limits<float>::max();
      float min_z = std::numeric_limits<float>::max();
      float max_z = -std::numeric_limits<float>::max();
      int pt_count = 0;

      while (q_head < q_tail) {
        const int cur = mBfsQueue[q_head++];
        const CELL_S &cell = mCells[cur];
        ++cell_count;
        point_count += cell.count;
        if (cell.min_x < min_x)
          min_x = cell.min_x;
        if (cell.max_x > max_x)
          max_x = cell.max_x;
        if (cell.min_y < min_y)
          min_y = cell.min_y;
        if (cell.max_y > max_y)
          max_y = cell.max_y;
        if (cell.min_z < min_z)
          min_z = cell.min_z;
        if (cell.max_z > max_z)
          max_z = cell.max_z;

        const int cx = cur / kGridY;
        const int cy = cur % kGridY;

        const bool interior =
            (cx > 0 && mCells[(cx - 1) * kGridY + cy].gen == mGeneration) &&
            (cx + 1 < kGridX &&
             mCells[(cx + 1) * kGridY + cy].gen == mGeneration) &&
            (cy > 0 && mCells[cx * kGridY + (cy - 1)].gen == mGeneration) &&
            (cy + 1 < kGridY &&
             mCells[cx * kGridY + (cy + 1)].gen == mGeneration);
        if (!interior && pt_count + 4 <= kMaxClusterPts) {
          mClusterPts[pt_count++] = PT2_S{cell.min_x, cell.min_y};
          mClusterPts[pt_count++] = PT2_S{cell.max_x, cell.min_y};
          mClusterPts[pt_count++] = PT2_S{cell.max_x, cell.max_y};
          mClusterPts[pt_count++] = PT2_S{cell.min_x, cell.max_y};
        }

        const int x0 = std::max(0, cx - radius);
        const int x1 = std::min(kGridX - 1, cx + radius);
        const int y0 = std::max(0, cy - radius);
        const int y1 = std::min(kGridY - 1, cy + radius);
        for (int nx = x0; nx <= x1; ++nx) {
          const int row_base = nx * kGridY;
          for (int ny = y0; ny <= y1; ++ny) {
            const int nidx = row_base + ny;
            CELL_S &nc = mCells[nidx];
            if (nc.gen == mGeneration && nc.cluster_id == kUnvisited) {
              nc.cluster_id = kVisiting;
              if (q_tail < kGridCells) {
                mBfsQueue[q_tail++] = nidx;
              }
            }
          }
        }
      }

      if (cell_count < 2 || point_count < mConfig.model_min_support_points) {
        for (int k = 0; k < q_tail; ++k) {
          mCells[mBfsQueue[k]].cluster_id = kNoiseVisited;
        }
        continue;
      }

      CLUSTER_INFO_S cand;
      cand.cell_count = cell_count;
      cand.point_count = point_count;
      cand.min_x = min_x;
      cand.max_x = max_x;
      cand.min_y = min_y;
      cand.max_y = max_y;
      cand.min_z = min_z;
      cand.max_z = max_z;
      cand.valid_geom = false;
      cand.valid_support = true;
      cand.truncated_boundary =
          (min_x <= mConfig.x_min + 0.30f) ||
          (max_x >= mConfig.x_max - 0.30f) ||
          (min_y <= mConfig.y_min + 0.30f) ||
          (max_y >= mConfig.y_max - 0.30f) ||
          (min_x < 0.20f && min_y < 1.55f && max_y > -1.55f);

      const int hull_n = detail::ComputeConvexHull(mClusterPts, pt_count,
                                                   mHullPts, kMaxHullPts);
      cand.obb = detail::ComputeMinAreaObb(mHullPts, hull_n);

      const float dz = max_z - min_z;
      const float short_d = std::min(2.0f * cand.obb.hw, 2.0f * cand.obb.hl);
      const float long_d = std::max(2.0f * cand.obb.hw, 2.0f * cand.obb.hl);

      if (max_x >= -0.50f && cell_count >= mConfig.min_cells &&
          point_count >= mConfig.min_points && dz >= mConfig.min_dz &&
          dz <= mConfig.max_dz && short_d >= mConfig.min_short_dim &&
          short_d <= mConfig.max_short_dim && long_d >= mConfig.min_long_dim &&
          long_d <= mConfig.max_long_dim) {
        cand.valid_geom = true;
        const float geom_score = cand.truncated_boundary ? 0.65f : 0.85f;
        Bndbox gb(cand.obb.cx, cand.obb.cy, 0.5f * (min_z + max_z),
                  2.0f * cand.obb.hw, 2.0f * cand.obb.hl, dz, 0.0f, 0.0f,
                  -cand.obb.yaw, 2, geom_score);
        cand.geom_box = gb;
      }
      const float dist_sq =
          cand.obb.cx * cand.obb.cx + cand.obb.cy * cand.obb.cy;
      cand.priority_score = (cand.valid_geom ? 1e6f : 0.0f) +
                            static_cast<float>(point_count) * 10.0f - dist_sq;

      int assigned_cid = -1;
      if (mClusterCount < kMaxClusters) {
        assigned_cid = mClusterCount++;
        mClusters[assigned_cid] = cand;
      } else {
        int worst = 0;
        for (int c = 1; c < kMaxClusters; ++c) {
          if (mClusters[c].priority_score < mClusters[worst].priority_score) {
            worst = c;
          }
        }
        if (cand.priority_score > mClusters[worst].priority_score) {
          const float inv_grid = 1.0f / mConfig.grid_size;
          const int ex0 = std::max(
              0, static_cast<int>(std::floor(
                     (mClusters[worst].min_x - mConfig.x_min) * inv_grid)));
          const int ex1 = std::min(
              kGridX - 1,
              static_cast<int>(std::floor(
                  (mClusters[worst].max_x - mConfig.x_min) * inv_grid)));
          const int ey0 = std::max(
              0, static_cast<int>(std::floor(
                     (mClusters[worst].min_y - mConfig.y_min) * inv_grid)));
          const int ey1 = std::min(
              kGridY - 1,
              static_cast<int>(std::floor(
                  (mClusters[worst].max_y - mConfig.y_min) * inv_grid)));
          for (int gx = ex0; gx <= ex1; ++gx) {
            const int rb = gx * kGridY;
            for (int gy = ey0; gy <= ey1; ++gy) {
              if (mCells[rb + gy].gen == mGeneration &&
                  mCells[rb + gy].cluster_id == worst) {
                mCells[rb + gy].cluster_id = kNoiseVisited;
              }
            }
          }
          assigned_cid = worst;
          mClusters[assigned_cid] = cand;
        }
      }
      const int final_id = (assigned_cid >= 0) ? assigned_cid : kNoiseVisited;
      for (int k = 0; k < q_tail; ++k) {
        mCells[mBfsQueue[k]].cluster_id = final_id;
      }
    }
  }

  template <class GateFn>
  void SanitizeModelVehicleBox(WORK_BOX_S &tWb, GateFn &tShouldPublish,
                               STATS_S &tStats) {
    const float long_d = std::max(tWb.box.w, tWb.box.l);
    if (tWb.box.score >= mConfig.model_sanitize_max_score ||
        long_d < mConfig.model_min_long_dim) {
      return;
    }
    if (tWb.box.x < mConfig.x_min + 0.5f || tWb.box.x > mConfig.x_max - 0.5f ||
        tWb.box.y < mConfig.y_min + 0.5f || tWb.box.y > mConfig.y_max - 0.5f) {
      return;
    }

    const float inv_grid = 1.0f / mConfig.grid_size;
    const int gx0 =
        std::max(0, static_cast<int>(std::floor(
                        (tWb.obb.min_x - 0.35f - mConfig.x_min) * inv_grid)));
    const int gx1 = std::min(
        kGridX - 1, static_cast<int>(std::floor(
                        (tWb.obb.max_x + 0.35f - mConfig.x_min) * inv_grid)));
    const int gy0 =
        std::max(0, static_cast<int>(std::floor(
                        (tWb.obb.min_y - 0.35f - mConfig.y_min) * inv_grid)));
    const int gy1 = std::min(
        kGridY - 1, static_cast<int>(std::floor(
                        (tWb.obb.max_y + 0.35f - mConfig.y_min) * inv_grid)));

    for (int c = 0; c < mClusterCount; ++c) {
      mClusterOverlapPts[c] = 0;
    }
    int total_support_pts = 0;
    int local_cell_count = 0;
    int local_pt_count = 0;
    float u_min = std::numeric_limits<float>::max();
    float u_max = -std::numeric_limits<float>::max();
    float v_min = std::numeric_limits<float>::max();
    float v_max = -std::numeric_limits<float>::max();

    for (int gx = gx0; gx <= gx1; ++gx) {
      const int row_base = gx * kGridY;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const CELL_S &cell = mCells[row_base + gy];
        if (cell.gen != mGeneration || cell.cluster_id < 0)
          continue;
        const float cx = 0.5f * (cell.min_x + cell.max_x);
        const float cy = 0.5f * (cell.min_y + cell.max_y);
        if (!detail::PointInObb(cx, cy, tWb.obb, 0.35f))
          continue;

        mClusterOverlapPts[cell.cluster_id] += cell.count;
        total_support_pts += cell.count;
        ++local_cell_count;

        if (local_pt_count + 4 <= kMaxClusterPts) {
          mClusterPts[local_pt_count++] = PT2_S{cell.min_x, cell.min_y};
          mClusterPts[local_pt_count++] = PT2_S{cell.max_x, cell.min_y};
          mClusterPts[local_pt_count++] = PT2_S{cell.max_x, cell.max_y};
          mClusterPts[local_pt_count++] = PT2_S{cell.min_x, cell.max_y};
        }

        const float xs[2] = {cell.min_x, cell.max_x};
        const float ys[2] = {cell.min_y, cell.max_y};
        for (int ix = 0; ix < 2; ++ix) {
          for (int iy = 0; iy < 2; ++iy) {
            const float dx = xs[ix] - tWb.obb.cx;
            const float dy = ys[iy] - tWb.obb.cy;
            const float lu = dx * tWb.obb.c + dy * tWb.obb.s;
            const float lv = -dx * tWb.obb.s + dy * tWb.obb.c;
            if (lu < u_min)
              u_min = lu;
            if (lu > u_max)
              u_max = lu;
            if (lv < v_min)
              v_min = lv;
            if (lv > v_max)
              v_max = lv;
          }
        }
      }
    }
    if (total_support_pts < mConfig.min_points ||
        local_cell_count < mConfig.min_cells || local_pt_count < 4) {
      return;
    }

    int best_cid = -1;
    int best_pts = 0;
    for (int c = 0; c < mClusterCount; ++c) {
      if (mClusterOverlapPts[c] > best_pts) {
        best_pts = mClusterOverlapPts[c];
        best_cid = c;
      }
    }
    if (best_cid < 0 || !mClusters[best_cid].valid_support)
      return;
    tWb.cluster_id = best_cid;

    const bool box_truncated =
        (tWb.obb.min_x <= mConfig.x_min + 0.40f) ||
        (tWb.obb.max_x >= mConfig.x_max - 0.40f) ||
        (tWb.obb.min_y <= mConfig.y_min + 0.40f) ||
        (tWb.obb.max_y >= mConfig.y_max - 0.40f) ||
        (tWb.obb.min_x < 0.25f && tWb.obb.min_y < 1.55f &&
         tWb.obb.max_y > -1.55f);
    if (box_truncated)
      return;

    const CLUSTER_INFO_S &cluster = mClusters[best_cid];
    const float g_short =
        std::min(2.0f * cluster.obb.hw, 2.0f * cluster.obb.hl);
    const float g_long = std::max(2.0f * cluster.obb.hw, 2.0f * cluster.obb.hl);
    OBB2_S cobb = cluster.obb;
    if (g_long > mConfig.max_long_dim || g_short > mConfig.max_short_dim ||
        std::hypot(cluster.obb.cx - tWb.obb.cx, cluster.obb.cy - tWb.obb.cy) >
            1.25f) {
      const int hull_n = detail::ComputeConvexHull(mClusterPts, local_pt_count,
                                                   mHullPts, kMaxHullPts);
      cobb = detail::ComputeMinAreaObb(mHullPts, hull_n);
    }
    const float c_short = std::min(2.0f * cobb.hw, 2.0f * cobb.hl);
    const float c_long = std::max(2.0f * cobb.hw, 2.0f * cobb.hl);
    const float c_aspect = c_long / std::max(0.05f, c_short);

    const float ego_u = (-tWb.obb.cx) * tWb.obb.c + (-tWb.obb.cy) * tWb.obb.s;
    const float ego_v = -(-tWb.obb.cx) * tWb.obb.s + (-tWb.obb.cy) * tWb.obb.c;

    float vis_overhang_u = 0.0f;
    if (ego_u >= 0.0f) {
      vis_overhang_u = std::max(0.0f, tWb.obb.hw - u_max);
    } else {
      vis_overhang_u = std::max(0.0f, u_min - (-tWb.obb.hw));
    }
    float vis_overhang_v = 0.0f;
    if (ego_v >= 0.0f) {
      vis_overhang_v = std::max(0.0f, tWb.obb.hl - v_max);
    } else {
      vis_overhang_v = std::max(0.0f, v_min - (-tWb.obb.hl));
    }
    const float max_vis_overhang = std::max(vis_overhang_u, vis_overhang_v);

    const float axis_err = detail::AxisDiff180(detail::LongAxisYaw(tWb.obb),
                                               detail::LongAxisYaw(cobb));
    const bool yaw_flipped =
        !cluster.truncated_boundary && (c_short >= 0.80f) &&
        (c_short <= mConfig.max_short_dim) && (c_long >= 1.50f) &&
        (c_long <= std::max(mConfig.max_long_dim, long_d * 1.15f)) &&
        (std::hypot(cobb.cx - tWb.obb.cx, cobb.cy - tWb.obb.cy) <= 1.25f) &&
        (c_aspect >= mConfig.yaw_flip_min_aspect) &&
        (axis_err >= mConfig.yaw_flip_angle_rad) &&
        (max_vis_overhang >= mConfig.visible_overhang_thresh * 0.80f);
    if (yaw_flipped) {
      const float pad = mConfig.sanitize_padding;
      Bndbox cand = tWb.box;
      cand.x = cobb.cx;
      cand.y = cobb.cy;
      cand.w = std::max(0.50f, 2.0f * cobb.hw + 2.0f * pad);
      cand.l = std::max(0.50f, 2.0f * cobb.hl + 2.0f * pad);
      cand.rt = -cobb.yaw;
      if (tShouldPublish(cand)) {
        tWb.box = cand;
        tWb.obb = detail::BoxToObb(cand);
        AssignBoxClusterSupport(tWb);
        ++tStats.model_yaw_corrected;
        return;
      }
    }

    if (local_cell_count < 8 ||
        (vis_overhang_u <= mConfig.visible_overhang_thresh &&
         vis_overhang_v <= mConfig.visible_overhang_thresh)) {
      return;
    }
    int u_edge_cells = 0, u_edge_pts = 0;
    float u_edge_vmin = std::numeric_limits<float>::max();
    float u_edge_vmax = -std::numeric_limits<float>::max();
    int v_edge_cells = 0, v_edge_pts = 0;
    float v_edge_umin = std::numeric_limits<float>::max();
    float v_edge_umax = -std::numeric_limits<float>::max();
    const float u_face_ref = (ego_u >= 0.0f) ? u_max : u_min;
    const float v_face_ref = (ego_v >= 0.0f) ? v_max : v_min;
    for (int gx = gx0; gx <= gx1; ++gx) {
      const int row_base = gx * kGridY;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const CELL_S &cell = mCells[row_base + gy];
        if (cell.gen != mGeneration || cell.cluster_id < 0)
          continue;
        const float cx = 0.5f * (cell.min_x + cell.max_x);
        const float cy = 0.5f * (cell.min_y + cell.max_y);
        if (!detail::PointInObb(cx, cy, tWb.obb, 0.35f))
          continue;
        const float dx = cx - tWb.obb.cx;
        const float dy = cy - tWb.obb.cy;
        const float lu = dx * tWb.obb.c + dy * tWb.obb.s;
        const float lv = -dx * tWb.obb.s + dy * tWb.obb.c;
        if (std::fabs(lu - u_face_ref) <= 0.40f) {
          ++u_edge_cells;
          u_edge_pts += cell.count;
          if (lv < u_edge_vmin)
            u_edge_vmin = lv;
          if (lv > u_edge_vmax)
            u_edge_vmax = lv;
        }
        if (std::fabs(lv - v_face_ref) <= 0.40f) {
          ++v_edge_cells;
          v_edge_pts += cell.count;
          if (lu < v_edge_umin)
            v_edge_umin = lu;
          if (lu > v_edge_umax)
            v_edge_umax = lu;
        }
      }
    }
    const bool u_face_supported = (u_edge_cells >= 3) && (u_edge_pts >= 25) &&
                                  ((u_edge_vmax - u_edge_vmin) >= 0.55f);
    const bool v_face_supported = (v_edge_cells >= 3) && (v_edge_pts >= 25) &&
                                  ((v_edge_umax - v_edge_umin) >= 0.55f);

    float new_u_min = -tWb.obb.hw;
    float new_u_max = tWb.obb.hw;
    float new_v_min = -tWb.obb.hl;
    float new_v_max = tWb.obb.hl;
    bool trimmed = false;
    const float pad = mConfig.sanitize_padding;

    if (vis_overhang_u > mConfig.visible_overhang_thresh && u_face_supported) {
      if (ego_u >= 0.0f) {
        new_u_max = std::min(new_u_max, u_max + pad);
      } else {
        new_u_min = std::max(new_u_min, u_min - pad);
      }
      trimmed = true;
    }
    if (vis_overhang_v > mConfig.visible_overhang_thresh && v_face_supported) {
      if (ego_v >= 0.0f) {
        new_v_max = std::min(new_v_max, v_max + pad);
      } else {
        new_v_min = std::max(new_v_min, v_min - pad);
      }
      trimmed = true;
    }
    const float new_w = new_u_max - new_u_min;
    const float new_l = new_v_max - new_v_min;
    if (trimmed && std::min(new_w, new_l) >= 0.70f &&
        std::max(new_w, new_l) >= 1.20f) {
      const float du = 0.5f * (new_u_min + new_u_max);
      const float dv = 0.5f * (new_v_min + new_v_max);
      Bndbox cand = tWb.box;
      cand.x = tWb.obb.cx + du * tWb.obb.c - dv * tWb.obb.s;
      cand.y = tWb.obb.cy + du * tWb.obb.s + dv * tWb.obb.c;
      cand.w = new_w;
      cand.l = new_l;
      if (tShouldPublish(cand)) {
        tWb.box = cand;
        tWb.obb = detail::BoxToObb(cand);
        AssignBoxClusterSupport(tWb);
        ++tStats.model_overhang_trimmed;
      }
    }
  }

  CONFIG_S mConfig;
  uint32_t mGeneration;
  int mActiveCount;
  int mClusterCount;
  CELL_S mCells[kGridCells];
  int mActiveCells[kGridCells];
  int mBfsQueue[kGridCells];
  PT2_S mClusterPts[kMaxClusterPts];
  PT2_S mHullPts[kMaxHullPts];
  CLUSTER_INFO_S mClusters[kMaxClusters];
  int mClusterOverlapPts[kMaxClusters];
  WORK_BOX_S mWorkBoxes[kMaxWorkingBoxes];
  int mOrder[kMaxWorkingBoxes];
};

} // namespace obstacle_box_fusion

#endif // CUDA_CENTERPOINT_OBSTACLE_BOX_FUSION_H_
