
//

//

//

//

//

#ifndef SMALL_BOX_SUPPORT_FILTER_H
#define SMALL_BOX_SUPPORT_FILTER_H

#include <cmath>
#include <cstdint>
#include <cstring>

namespace small_box_support {

enum DECISION_E {
  KEEP_NOT_CANDIDATE = 0,
  KEEP_OVER_CAPACITY,
  KEEP_OVER_BUDGET,
  KEEP_NO_GROUND,
  KEEP_GROUND_UNEVEN,
  KEEP_UNOBSERVED,
  KEEP_SUPPORTED,
  REJECT_FLAT,
  KEEP_GROUND_COVERAGE,
  REJECT_SEPARATED,
  KEEP_UNALIGNED,
  KEEP_SEPARATED = REJECT_SEPARATED,
  KEEP_REFERENCE = KEEP_UNALIGNED + 1
};

inline bool IsRejected(DECISION_E tDecision) {
  return tDecision == REJECT_FLAT;
}

inline const char *DecisionName(DECISION_E tDecision) {
  switch (tDecision) {
  case KEEP_NOT_CANDIDATE:
    return "not_candidate";
  case KEEP_OVER_CAPACITY:
    return "over_capacity";
  case KEEP_OVER_BUDGET:
    return "over_budget";
  case KEEP_NO_GROUND:
    return "no_ground";
  case KEEP_GROUND_UNEVEN:
    return "uneven_ground";
  case KEEP_UNOBSERVED:
    return "unobserved";
  case KEEP_SUPPORTED:
    return "supported";
  case REJECT_FLAT:
    return "reject_flat";
  case KEEP_GROUND_COVERAGE:
    return "incomplete_ground";
  case KEEP_SEPARATED:
    return "keep_separated";
  case KEEP_UNALIGNED:
    return "unaligned";
  case KEEP_REFERENCE:
    return "reference_unconfirmed";
  }
  return "unknown";
}

static const float kBinSize = 0.02f;
static const float kZMin = -3.0f;
static const float kCell = 0.5f;

struct CONFIG_S {
  float max_footprint = 0.80f;
  float roi_x_min = 2.0f;
  float roi_x_max = 20.0f;
  float roi_y_abs = 4.0f;
  float box_margin = 0.10f;
  float support_margin = 0.50f;
  float ring_margin = 1.00f;
  float height_min = 0.15f;
  float height_max = 2.50f;
  int support_points_max = 2;
  int observed_points_min = 10;
  int ground_points_min = 40;
  float flat_fraction_min = 0.60f;
  float ground_percentile = 0.05f;
  float guard_margin = 0.30f;
  int ground_cell_points_min = 2;
  float plane_slope_max = 0.15f;
  float plane_residual_max = 0.04f;
  float min_footprint = 0.0f;
};

struct BOX_S {
  float x, y, w, l, yaw; // yaw = -rt
};

struct RESULT_S {
  DECISION_E decision;
  float ground;
  int ring_points, flat_points, observed_points, support_points;
  int guard_support_points, ground_cells;
  bool plane_used;
  bool legacy_reject;
  float ground_slope_u, ground_slope_v;
};

template <int GridX, int GridY, int FootprintLimitCm> class SupportFilterT {
public:
  static const int kMaxCandidates = 8;
  static const long kMaxPairTests = 500000;
  static const int kBins = 400;

  explicit SupportFilterT(const CONFIG_S &tConfig = CONFIG_S())
      : mConfig(tConfig) {

    const float reach = Reach();
    mValid =
        std::isfinite(reach) && mConfig.max_footprint > 0.0f &&
        mConfig.max_footprint <=
            static_cast<float>(FootprintLimitCm) / 100.0f &&
        mConfig.min_footprint >= 0.0f &&
        mConfig.min_footprint < mConfig.max_footprint &&
        mConfig.box_margin >= 0.0f &&
        mConfig.box_margin <= mConfig.support_margin &&
        mConfig.support_margin <= mConfig.ring_margin &&
        mConfig.ring_margin <= 2.0f && mConfig.roi_x_max > mConfig.roi_x_min &&
        mConfig.roi_y_abs > 0.0f &&
        (mConfig.roi_x_max - mConfig.roi_x_min + 2.0f * reach) / kCell <
            static_cast<float>(kGridX) - 1.0f &&
        2.0f * (mConfig.roi_y_abs + reach) / kCell <
            static_cast<float>(kGridY) - 1.0f &&
        mConfig.height_min > 0.0f && mConfig.height_max > mConfig.height_min &&
        mConfig.support_points_max >= 0 && mConfig.observed_points_min > 0 &&
        mConfig.ground_points_min > 0 && mConfig.flat_fraction_min > 0.0f &&
        mConfig.flat_fraction_min <= 1.0f &&
        mConfig.ground_percentile >= 0.0f && mConfig.ground_percentile < 0.5f &&
        mConfig.guard_margin >= mConfig.box_margin &&
        mConfig.guard_margin <= mConfig.support_margin &&
        mConfig.ground_cell_points_min > 0 && mConfig.plane_slope_max >= 0.0f &&
        mConfig.plane_slope_max <= 0.15f && mConfig.plane_residual_max > 0.0f &&
        mConfig.plane_residual_max <= 0.04f;
  }

  const CONFIG_S &Config() const { return mConfig; }
  bool Valid() const { return mValid; }
  long PairTests() const { return mPairTests; }

  bool IsCandidate(const BOX_S &tBox) const {
    const float fp = tBox.w > tBox.l ? tBox.w : tBox.l;
    return mValid && std::isfinite(tBox.x) && std::isfinite(tBox.y) &&
           std::isfinite(tBox.yaw) && tBox.w > 0.0f && tBox.l > 0.0f &&
           fp >= mConfig.min_footprint && fp < mConfig.max_footprint &&
           tBox.x >= mConfig.roi_x_min && tBox.x <= mConfig.roi_x_max &&
           std::fabs(tBox.y) <= mConfig.roi_y_abs;
  }

  void Evaluate(const float *tPoints, int tCount, int tStride,
                const BOX_S *tBoxes, int tBoxCount, RESULT_S *tResults,
                long tPairBudget = kMaxPairTests) {
    mPairTests = 0;
    mPairBudget = tPairBudget < 0 ? 0
                                  : (tPairBudget > kMaxPairTests ? kMaxPairTests
                                                                 : tPairBudget);
    int candidates = 0;
    for (int i = 0; i < tBoxCount; ++i) {
      tResults[i].decision = KEEP_NOT_CANDIDATE;
      tResults[i].ground = 0.0f;
      tResults[i].ring_points = tResults[i].flat_points = 0;
      tResults[i].observed_points = tResults[i].support_points = 0;
      tResults[i].guard_support_points = tResults[i].ground_cells = 0;
      tResults[i].plane_used = false;
      tResults[i].legacy_reject = false;
      tResults[i].ground_slope_u = tResults[i].ground_slope_v = 0.0f;
      if (!IsCandidate(tBoxes[i]))
        continue;
      if (candidates >= kMaxCandidates) {
        tResults[i].decision = KEEP_OVER_CAPACITY;
        continue;
      }
      mIndex[candidates++] = i;
    }
    if (candidates == 0)
      return;
    Prepare(tBoxes, candidates);
    if (!Accumulate(tPoints, tCount, tStride, candidates,
                    (1u << candidates) - 1u, true)) {
      for (int c = 0; c < candidates; ++c)
        tResults[mIndex[c]].decision = KEEP_OVER_BUDGET;
      return;
    }
    for (int c = 0; c < candidates; ++c)
      Decide(c, tResults[mIndex[c]], true);
    uint32_t plane_mask = 0;
    for (int c = 0; c < candidates; ++c) {
      const DECISION_E decision = tResults[mIndex[c]].decision;
      if (decision == REJECT_FLAT || decision == KEEP_NO_GROUND ||
          decision == KEEP_UNOBSERVED)
        continue;
      if (PreparePlane(mCand[c])) {
        plane_mask |= 1u << c;
        ClearEvidence(mCand[c]);
      }
    }
    if (plane_mask == 0)
      return;

    if (!Accumulate(tPoints, tCount, tStride, candidates, plane_mask, false)) {
      for (int c = 0; c < candidates; ++c)
        tResults[mIndex[c]].decision = KEEP_OVER_BUDGET;
      return;
    }
    for (int c = 0; c < candidates; ++c) {

      if ((plane_mask & (1u << c)) && ValidatePlane(mCand[c]))
        Decide(c, tResults[mIndex[c]], false);
    }
  }

private:
  struct CAND_S {
    float x, y, c, s, hu, hv;
    int observed;
    uint32_t ring[kBins];
    uint32_t support[kBins];
    uint32_t guard[kBins];
    uint32_t legacy_support[kBins];
    int cell_points[9];
    float cell_min_z[9], cell_max_z[9];
    float cell_min_u[9], cell_min_v[9];
    float cell_u_scale, cell_v_scale;
    int seed_points[9];
    float seed_z[9];
    float seed_u_scale, seed_v_scale;
    float plane_u, plane_v, plane_z;
  };

  static const int kGridX = GridX;
  static const int kGridY = GridY;

  CONFIG_S mConfig;
  bool mValid = false;
  long mPairTests = 0, mPairBudget = kMaxPairTests;
  int mIndex[kMaxCandidates];
  CAND_S mCand[kMaxCandidates];
  uint8_t mMask[kGridX * kGridY];
  float mGridX0 = 0.0f, mGridY0 = 0.0f;

  float Reach() const {
    return 0.5f * mConfig.max_footprint * 1.4143f + mConfig.ring_margin + 0.01f;
  }

  static int Bin(float tZ) {

    if (tZ <= kZMin)
      return 0;
    if (tZ >= kZMin + kBinSize * kBins)
      return kBins - 1;
    const int b = static_cast<int>(std::floor((tZ - kZMin) / kBinSize));
    return b < 0 ? 0 : (b >= kBins ? kBins - 1 : b);
  }

  static void ClearEvidence(CAND_S &tCand) {
    tCand.observed = 0;
    std::memset(tCand.ring, 0, sizeof(tCand.ring));
    std::memset(tCand.support, 0, sizeof(tCand.support));
    std::memset(tCand.guard, 0, sizeof(tCand.guard));
    std::memset(tCand.legacy_support, 0, sizeof(tCand.legacy_support));
    std::memset(tCand.cell_points, 0, sizeof(tCand.cell_points));
    for (int i = 0; i < 9; ++i) {
      tCand.cell_min_z[i] = kZMin + kBinSize * kBins;
      tCand.cell_max_z[i] = kZMin;
      tCand.cell_min_u[i] = tCand.cell_min_v[i] = 0.0f;
    }
  }

  bool PreparePlane(CAND_S &tCand) const {
    if (mConfig.plane_slope_max < 0.02f)
      return false;
    double u = 0, v = 0, z = 0;
    for (int i = 0; i < 9; ++i) {
      if (tCand.cell_points[i] < mConfig.ground_cell_points_min)
        return false;
      u += tCand.cell_min_u[i];
      v += tCand.cell_min_v[i];
      z += tCand.cell_min_z[i];
    }
    u /= 9.0;
    v /= 9.0;
    z /= 9.0;
    double uu = 0, uv = 0, vv = 0, uz = 0, vz = 0;
    for (int i = 0; i < 9; ++i) {
      const double du = tCand.cell_min_u[i] - u, dv = tCand.cell_min_v[i] - v,
                   dz = tCand.cell_min_z[i] - z;
      uu += du * du;
      uv += du * dv;
      vv += dv * dv;
      uz += du * dz;
      vz += dv * dz;
    }
    const double det = uu * vv - uv * uv;
    if (!std::isfinite(det) || det <= 1e-8)
      return false;
    const double a = (uz * vv - vz * uv) / det, b = (vz * uu - uz * uv) / det;
    const double slope2 = a * a + b * b;
    if (!std::isfinite(slope2) || slope2 < 0.02 * 0.02 ||
        slope2 > static_cast<double>(mConfig.plane_slope_max) *
                     mConfig.plane_slope_max)
      return false;
    for (int i = 0; i < 9; ++i) {
      const double residual = tCand.cell_min_z[i] - z -
                              a * (tCand.cell_min_u[i] - u) -
                              b * (tCand.cell_min_v[i] - v);
      if (std::fabs(residual) > mConfig.plane_residual_max)
        return false;
    }
    tCand.plane_u = static_cast<float>(a);
    tCand.plane_v = static_cast<float>(b);
    tCand.plane_z = static_cast<float>(z - a * u - b * v);
    return true;
  }

  bool ValidatePlane(const CAND_S &tCand) const {
    for (int i = 0; i < 9; ++i) {
      if (tCand.seed_points[i] < mConfig.ground_cell_points_min ||
          std::fabs(tCand.seed_z[i] - tCand.plane_z) >
              mConfig.plane_residual_max)
        return false;
    }
    return true;
  }

  void Prepare(const BOX_S *tBoxes, int tCandidates) {
    const float reach = Reach();
    mGridX0 = mConfig.roi_x_min - reach;
    mGridY0 = -mConfig.roi_y_abs - reach;
    std::memset(mMask, 0, sizeof(mMask));
    for (int c = 0; c < tCandidates; ++c) {
      const BOX_S &b = tBoxes[mIndex[c]];
      CAND_S &k = mCand[c];
      k.x = b.x;
      k.y = b.y;
      k.c = std::cos(b.yaw);
      k.s = std::sin(b.yaw);
      k.hu = 0.5f * b.w;
      k.hv = 0.5f * b.l;
      ClearEvidence(k);
      k.plane_u = k.plane_v = k.plane_z = 0.0f;
      std::memset(k.seed_points, 0, sizeof(k.seed_points));
      for (int i = 0; i < 9; ++i) {
        k.seed_z[i] = kZMin + kBinSize * kBins;
      }
      k.cell_u_scale = 3.0f / (2.0f * (k.hu + mConfig.box_margin));
      k.cell_v_scale = 3.0f / (2.0f * (k.hv + mConfig.box_margin));

      const float ru = k.hu + mConfig.ring_margin,
                  rv = k.hv + mConfig.ring_margin;
      k.seed_u_scale = 3.0f / (2.0f * ru);
      k.seed_v_scale = 3.0f / (2.0f * rv);
      const float ex = std::fabs(k.c) * ru + std::fabs(k.s) * rv;
      const float ey = std::fabs(k.s) * ru + std::fabs(k.c) * rv;
      const int x0 = Clamp(
          static_cast<int>(std::floor((b.x - ex - mGridX0) / kCell)), kGridX);
      const int x1 = Clamp(
          static_cast<int>(std::floor((b.x + ex - mGridX0) / kCell)), kGridX);
      const int y0 = Clamp(
          static_cast<int>(std::floor((b.y - ey - mGridY0) / kCell)), kGridY);
      const int y1 = Clamp(
          static_cast<int>(std::floor((b.y + ey - mGridY0) / kCell)), kGridY);
      for (int gx = x0; gx <= x1; ++gx) {
        for (int gy = y0; gy <= y1; ++gy)
          mMask[gx * kGridY + gy] |= static_cast<uint8_t>(1u << c);
      }
    }
  }

  static int Clamp(int tValue, int tSize) {
    return tValue < 0 ? 0 : (tValue >= tSize ? tSize - 1 : tValue);
  }

  bool Accumulate(const float *tPoints, int tCount, int tStride,
                  int tCandidates, uint32_t tMask, bool tSeeds) {
    const float gx1 = mGridX0 + kCell * kGridX, gy1 = mGridY0 + kCell * kGridY;
    const float inv = 1.0f / kCell;
    const float sm = mConfig.support_margin, bm = mConfig.box_margin,
                rm = mConfig.ring_margin;
    for (int i = 0; i < tCount; ++i) {
      const float *p = tPoints + static_cast<long>(i) * tStride;
      const float x = p[0], y = p[1];
      if (!(x >= mGridX0 && x < gx1 && y >= mGridY0 && y < gy1))
        continue;
      const int gx = static_cast<int>((x - mGridX0) * inv),
                gy = static_cast<int>((y - mGridY0) * inv);
      if (gx >= kGridX || gy >= kGridY)
        continue;
      uint32_t mask = mMask[gx * kGridY + gy] & tMask;
      if (mask == 0)
        continue;
      const float z = p[2];
      if (!std::isfinite(z))
        continue;
      const int raw_bin = tSeeds ? Bin(z) : 0;
      while (mask) {
        int c = 0;
        while (!(mask & (1u << c)))
          ++c;
        mask &= ~(1u << c);
        if (c >= tCandidates)
          continue;
        if (mPairTests >= mPairBudget)
          return false;
        ++mPairTests;
        CAND_S &k = mCand[c];
        const float dx = x - k.x, dy = y - k.y;
        const float signed_u = dx * k.c + dy * k.s,
                    signed_v = -dx * k.s + dy * k.c;
        const float u = std::fabs(signed_u);
        const float v = std::fabs(signed_v);
        if (u > k.hu + rm || v > k.hv + rm)
          continue;
        const float height =
            tSeeds ? z : z - k.plane_u * signed_u - k.plane_v * signed_v;
        if (!std::isfinite(height))
          return false;
        const int bin = tSeeds ? raw_bin : Bin(height);
        if (!tSeeds) {
          const int su = Clamp(
              static_cast<int>((signed_u + k.hu + rm) * k.seed_u_scale), 3);
          const int sv = Clamp(
              static_cast<int>((signed_v + k.hv + rm) * k.seed_v_scale), 3);
          const int seed = su * 3 + sv;
          if (k.seed_points[seed] < mConfig.ground_cell_points_min)
            ++k.seed_points[seed];
          if (height < k.seed_z[seed])
            k.seed_z[seed] = height;
        }
        ++k.ring[bin];
        if (u <= k.hu + sm + 0.0001f && v <= k.hv + sm + 0.0001f)
          ++k.support[bin];
        if (tSeeds && u <= k.hu + sm && v <= k.hv + sm)
          ++k.legacy_support[bin];

        if (u <= k.hu + mConfig.guard_margin + 0.0001f &&
            v <= k.hv + mConfig.guard_margin + 0.0001f)
          ++k.guard[bin];
        if (u <= k.hu + bm && v <= k.hv + bm) {
          ++k.observed;
          const int cu = Clamp(
              static_cast<int>((signed_u + k.hu + bm) * k.cell_u_scale), 3);
          const int cv = Clamp(
              static_cast<int>((signed_v + k.hv + bm) * k.cell_v_scale), 3);
          const int cell = cu * 3 + cv;
          ++k.cell_points[cell];
          if (height < k.cell_min_z[cell]) {
            k.cell_min_z[cell] = height;
            k.cell_min_u[cell] = signed_u;
            k.cell_min_v[cell] = signed_v;
          }
          if (height > k.cell_max_z[cell])
            k.cell_max_z[cell] = height;
        }
      }
    }
    return true;
  }

  void Decide(int tC, RESULT_S &tResult, bool tLegacy) const {
    const CAND_S &k = mCand[tC];
    tResult.ground_cells = 0;
    tResult.plane_used = k.plane_u != 0.0f || k.plane_v != 0.0f;
    tResult.ground_slope_u = k.plane_u;
    tResult.ground_slope_v = k.plane_v;
    int total = 0;
    for (int b = 0; b < kBins; ++b)
      total += static_cast<int>(k.ring[b]);
    tResult.ring_points = total;
    tResult.observed_points = k.observed;
    if (total < mConfig.ground_points_min) {
      tResult.decision = KEEP_NO_GROUND;
      return;
    }

    const int rank =
        static_cast<int>(mConfig.ground_percentile * static_cast<float>(total));
    int acc = 0, gbin = 0;
    for (int b = 0; b < kBins; ++b) {
      acc += static_cast<int>(k.ring[b]);
      if (acc > rank) {
        gbin = b;
        break;
      }
    }
    const float ground = kZMin + kBinSize * static_cast<float>(gbin);
    tResult.ground = ground;
    float ground_lower = ground, ground_upper = ground;
    if (tResult.plane_used) {

      const float fitted_lower = k.plane_z - mConfig.plane_residual_max;
      const float fitted_upper = k.plane_z + mConfig.plane_residual_max;
      if (fitted_lower < ground_lower)
        ground_lower = fitted_lower;
      if (fitted_upper > ground_upper)
        ground_upper = fitted_upper;
    }
    const int lo = Bin(ground_lower + mConfig.height_min);
    const int hi = Bin(ground_upper + mConfig.height_max);
    int flat = 0, support = 0, guard = 0;
    for (int b = 0; b < lo; ++b)
      flat += static_cast<int>(k.ring[b]);
    for (int b = lo; b <= hi; ++b) {
      support += static_cast<int>(k.support[b]);
      guard += static_cast<int>(k.guard[b]);
    }
    tResult.flat_points = flat;
    tResult.support_points = support;
    if (tLegacy) {

      int legacy_support = 0;
      for (int b = lo; b <= hi; ++b)
        legacy_support += static_cast<int>(k.legacy_support[b]);
      tResult.legacy_reject =
          !tResult.plane_used &&
          static_cast<float>(flat) >=
              mConfig.flat_fraction_min * static_cast<float>(total) &&
          k.observed >= mConfig.observed_points_min &&
          legacy_support <= mConfig.support_points_max;
    }
    tResult.guard_support_points = guard;

    const float flat_top = kZMin + kBinSize * static_cast<float>(lo);
    for (int cell = 0; cell < 9; ++cell) {
      if (k.cell_points[cell] >= mConfig.ground_cell_points_min &&
          k.cell_min_z[cell] >= ground - 2.0f * kBinSize &&
          k.cell_max_z[cell] < flat_top) {
        ++tResult.ground_cells;
      }
    }
    if (static_cast<float>(flat) <
        mConfig.flat_fraction_min * static_cast<float>(total)) {
      tResult.decision = KEEP_GROUND_UNEVEN;
    } else if (k.observed < mConfig.observed_points_min) {
      tResult.decision = KEEP_UNOBSERVED;
    } else if (guard > 0) {
      tResult.decision = KEEP_SUPPORTED;
    } else if (tResult.ground_cells != 9) {
      tResult.decision = KEEP_GROUND_COVERAGE;
    } else if (support > 0) {

      tResult.decision = KEEP_SEPARATED;
    } else {
      tResult.decision = REJECT_FLAT;
    }
  }
};

template <int GridX, int GridY, int FootprintLimitCm>
const int SupportFilterT<GridX, GridY, FootprintLimitCm>::kMaxCandidates;
template <int GridX, int GridY, int FootprintLimitCm>
const long SupportFilterT<GridX, GridY, FootprintLimitCm>::kMaxPairTests;
template <int GridX, int GridY, int FootprintLimitCm>
const int SupportFilterT<GridX, GridY, FootprintLimitCm>::kBins;
template <int GridX, int GridY, int FootprintLimitCm>
const int SupportFilterT<GridX, GridY, FootprintLimitCm>::kGridX;
template <int GridX, int GridY, int FootprintLimitCm>
const int SupportFilterT<GridX, GridY, FootprintLimitCm>::kGridY;

typedef SupportFilterT<48, 28, 150> SmallBoxSupportFilter;

typedef SupportFilterT<64, 40, 600> LargeBoxSupportFilter;

inline CONFIG_S LargeBoxConfig() {
  CONFIG_S config;
  config.min_footprint = 0.80f;
  config.max_footprint = 6.0f;
  return config;
}

} // namespace small_box_support

#endif // SMALL_BOX_SUPPORT_FILTER_H
