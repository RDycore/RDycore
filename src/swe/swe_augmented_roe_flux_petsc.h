#ifndef SWE_AUGMENTED_ROE_FLUX_PETSC_H
#define SWE_AUGMENTED_ROE_FLUX_PETSC_H

#include "swe_types_petsc.h"

// silence unused function warnings
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"

// Augmented Roe solver with an edge-based bed-source term, ported from
// SERGHEI's Solver::roe (src/Solvers.h). The CEED twin of this file is
// swe_augmented_roe_flux_ceed.h; the two must stay in sync (see
// src/tests/test_augmented_roe.c).
//
// Differences from SERGHEI:
//   * friction is not folded into the bed-source wave strength beta
//   * the bed-source wave strength is limited according to `positivity`
//     (0 none, 1 SERGHEI's dt clamp, 2 dt-free clamp; see the CEED twin)
//   * divisions by lambda_1 and lambda_3 in the intermediate depths are guarded
//   * with a sonic band (implicit methods), the switches that depend on the sign of a wave
//     speed are blended continuously (see the CEED twin)

// fluctuations with a magnitude below this value are zeroed
#define AUGMENTED_ROE_ROUNDOFF 1e-14
// relative (to c~) eigenvalue magnitude below which an intermediate state is
// treated as admissible
#define AUGMENTED_ROE_EIG_EPS 1e-12

/// C^1 smoothstep 3 s^2 - 2 s^3 of s clipped to [0, 1]
static inline PetscReal AugmentedRoeSmoothstep(const PetscReal s) {
  if (s <= 0.0) return 0.0;
  if (s >= 1.0) return 1.0;
  return s * s * (3.0 - 2.0 * s);
}

/// Computes the augmented Roe fluctuations D- (into the left cell) and D+
/// (into the right cell) across an edge with unit normal (cn, sn) pointing
/// from left to right. The left and right states are given in terms of depth
/// h and velocities (u, v); the conserved momenta used are h*u and h*v.
/// At least one of hl, hr must be positive.
/// @param [in]  gravity gravitational acceleration
/// @param [in]  tol     depth below which a cell is considered dry
/// @param [in]  hl, ul, vl, zl left depth, velocities, and bed elevation
/// @param [in]  hr, ur, vr, zr right depth, velocities, and bed elevation
/// @param [in]  sn, cn  sine and cosine of the edge normal angle
/// @param [in]  positivity bed-source limiting: 0 none, 1 SERGHEI's dt clamp, 2 dt-free clamp
/// @param [in]  clamp_l, clamp_r coefficients A/(2 L dt) of SERGHEI's clamp for the left and
///                      right cells (SERGHEI's dx/(2 dt)); used only when positivity == 1
/// @param [in]  sonic_band width of the sonic band relative to c~ (0: hard switches)
/// @param [out] dm      fluctuation D- sent to the left cell
/// @param [out] dp      fluctuation D+ sent to the right cell
/// @param [out] amax    maximum wave speed |u~n| + c~
static void ComputeSWEAugmentedRoeFluctuationsPointwise(const PetscReal gravity, const PetscReal tol, const PetscReal hl, const PetscReal ul,
                                                        const PetscReal vl, const PetscReal zl, const PetscReal hr, const PetscReal ur,
                                                        const PetscReal vr, const PetscReal zr, const PetscReal sn, const PetscReal cn,
                                                        const PetscInt positivity, const PetscReal clamp_l, const PetscReal clamp_r,
                                                        const PetscReal sonic_band, PetscReal dm[3], PetscReal dp[3], PetscReal *amax) {
  const PetscReal nx = cn, ny = sn;
  const PetscReal sqrt_gravity = PetscSqrtReal(gravity);

  // Roe averages
  const PetscReal sl     = PetscSqrtReal(hl);
  const PetscReal sr     = PetscSqrtReal(hr);
  const PetscReal htilde = 0.5 * (hl + hr);
  const PetscReal utilde = (sl * ul + sr * ur) / (sl + sr);
  const PetscReal vtilde = (sl * vl + sr * vr) / (sl + sr);
  const PetscReal ctilde = PetscSqrtReal(gravity * htilde);
  const PetscReal un     = utilde * nx + vtilde * ny;
  const PetscReal band   = sonic_band * ctilde;

  // eigenvalues
  PetscReal lambda[3]  = {un - ctilde, un, un + ctilde};
  PetscReal lambdaE[3] = {0.0, 0.0, 0.0};

  // Harten-Hyman entropy fix: split a transonic rarefaction wave into left-
  // and right-going parts
  const PetscReal unl = ul * nx + vl * ny;
  const PetscReal unr = ur * nx + vr * ny;
  {
    const PetscReal e1 = unl - sqrt_gravity * sl;
    const PetscReal e2 = unr - sqrt_gravity * sr;
    if (e1 < 0.0 && e2 > 0.0) {
      PetscReal lambda_new = e1 * (e2 - lambda[0]) / (e2 - e1);
      // lambda_new -> 0 as e1 -> 0 while the unfixed lambda_1 does not: blend the fix in
      if (band > 0.0) lambda_new = lambda[0] + AugmentedRoeSmoothstep(-e1 / band) * (lambda_new - lambda[0]);
      lambdaE[0] = lambda[0] - lambda_new;
      lambda[0]  = lambda_new;
    }
  }
  {
    const PetscReal e1 = unl + sqrt_gravity * sl;
    const PetscReal e2 = unr + sqrt_gravity * sr;
    if (e1 < 0.0 && e2 > 0.0) {
      PetscReal lambda_new = e2 * (lambda[2] - e1) / (e2 - e1);
      // lambda_new -> 0 as e2 -> 0 while the unfixed lambda_3 does not: blend the fix in
      if (band > 0.0) lambda_new = lambda[2] + AugmentedRoeSmoothstep(e2 / band) * (lambda_new - lambda[2]);
      lambdaE[2] = lambda[2] - lambda_new;
      lambda[2]  = lambda_new;
    }
  }

  // right eigenvectors (row k is the k-th eigenvector)
  const PetscReal eigv[3][3] = {
      {1.0, utilde - ctilde * nx, vtilde - ctilde * ny},
      {0.0, -ctilde * ny,         ctilde * nx         },
      {1.0, utilde + ctilde * nx, vtilde + ctilde * ny},
  };

  // wave strengths from jumps in the conserved variables
  const PetscReal dh  = hr - hl;
  const PetscReal dqx = hr * ur - hl * ul;
  const PetscReal dqy = hr * vr - hl * vl;
  const PetscReal dqn = (dqx * nx + dqy * ny) - un * dh;
  PetscReal       alpha[3];
  alpha[0] = 0.5 * (dh - dqn / ctilde);
  alpha[1] = ((dqy - vtilde * dh) * nx - (dqx - utilde * dh) * ny) / ctilde;
  alpha[2] = 0.5 * (dh + dqn / ctilde);

  // bed-source wave strength, clipped where the water lies below a step
  const PetscReal dz  = zr - zl;
  PetscReal       dzp = dz, hp;
  if (dz >= 0.0) {
    hp = hl;
    if (zl + hl < zr) dzp = hl;
  } else {
    hp = hr;
    if (zr + hr < zl) dzp = -hr;
  }
  PetscReal beta_b = 0.5 / ctilde * gravity * (hp - 0.5 * PetscAbsReal(dzp)) * dzp;

  // Regular and bed-source contributions (see the CEED twin). theta_k is the share of wave k
  // (k = 1, 3) sent to the right cell, and w_star the weight of the clamp's h* > 0 gate; without a
  // sonic band they are 0 or 1 and this is SERGHEI's scheme with the wet-wet subcritical correction.
  const PetscReal hstar  = hl + alpha[0];
  const PetscReal eig_lo = AUGMENTED_ROE_EIG_EPS * ctilde;
  PetscReal       theta[3];
  for (PetscInt k = 0; k < 3; k += 2) {
    theta[k] = (band > 0.0) ? AugmentedRoeSmoothstep((lambda[k] + band) / (2.0 * band)) : ((lambda[k] > 0.0) ? 1.0 : 0.0);
  }
  PetscReal w_star = (hstar > 0.0) ? 1.0 : 0.0;
  if (band > 0.0 && hstar <= 0.0) w_star = AugmentedRoeSmoothstep(1.0 + hstar / (sonic_band * htilde));

  for (PetscInt j = 0; j < 3; j++) dm[j] = dp[j] = 0.0;
  for (PetscInt s0 = 0; s0 < 2; s0++) {  // s0 = 1: wave 1 goes right
    const PetscReal w0 = s0 ? theta[0] : 1.0 - theta[0];
    if (w0 == 0.0) continue;
    for (PetscInt s2 = 0; s2 < 2; s2++) {  // s2 = 1: wave 3 goes right
      const PetscReal wt = w0 * (s2 ? theta[2] : 1.0 - theta[2]);
      if (wt == 0.0) continue;

      // wet-wet subcritical correction (wave 1 left-going, wave 3 right-going)
      PetscReal beta_c = beta_b;
      if (positivity > 0 && !s0 && s2 && w_star > 0.0 && hl > 0.0 && hr > 0.0) {
        PetscReal cl, cr;
        PetscBool apply;
        if (band > 0.0) {
          cl    = (positivity == 1) ? clamp_l : PetscMax(-lambda[0], 0.0);
          cr    = (positivity == 1) ? clamp_r : PetscMax(lambda[2], 0.0);
          apply = PETSC_TRUE;
        } else {
          cl    = (positivity == 1) ? clamp_l : -lambda[0];
          cr    = (positivity == 1) ? clamp_r : lambda[2];
          apply = (PetscBool)(lambda[0] * lambda[2] < 0.0 && cl > 0.0 && cr > 0.0);
        }
        if (apply) {
          PetscReal bc = PetscMax(beta_b, alpha[0] * lambda[0] - hl * cl);
          bc           = PetscMin(bc, -alpha[2] * lambda[2] + hr * cr);
          beta_c       = (w_star == 1.0) ? bc : w_star * bc + (1.0 - w_star) * beta_b;
        }
      }
      const PetscReal beta[3] = {beta_c, 0.0, -beta_c};

      // intermediate depths, guarding against vanishing eigenvalues
      const PetscBool l1_neg = (PetscBool)((PetscAbsReal(lambda[0]) > eig_lo) && (hstar - beta[0] / lambda[0] < -tol));
      const PetscBool l2_neg = (PetscBool)((PetscAbsReal(lambda[2]) > eig_lo) && (hstar + beta[2] / lambda[2] < -tol));

      if (l2_neg && hr < tol) {
        // wet/dry front: all mass goes to the left, no momentum fluctuation
        dm[0] += wt * ((lambda[0] * alpha[0] - beta[0]) + (lambda[2] * alpha[2] - beta[2]));
      } else if (l1_neg && hl < tol) {
        // wet/dry front: all mass goes to the right, no momentum fluctuation
        dp[0] += wt * ((lambda[0] * alpha[0] - beta[0]) + (lambda[2] * alpha[2] - beta[2]));
      } else {
        // regular upwind contributions
        for (PetscInt k = 0; k < 3; k++) {
          const PetscReal w     = wt * (lambda[k] * alpha[k] - beta[k]);
          const PetscBool right = (k == 0) ? (PetscBool)s0 : ((k == 2) ? (PetscBool)s2 : (PetscBool)(lambda[1] > 0.0));
          if (right) {
            for (PetscInt j = 0; j < 3; j++) dp[j] += w * eigv[k][j];
          } else {
            for (PetscInt j = 0; j < 3; j++) dm[j] += w * eigv[k][j];
          }
        }
      }
    }
  }

  // entropy-fix contributions (carry no source term)
  for (PetscInt k = 0; k < 3; k++) {
    const PetscReal w = lambdaE[k] * alpha[k];
    if (lambdaE[k] > 0.0) {
      for (PetscInt j = 0; j < 3; j++) dp[j] += w * eigv[k][j];
    } else {
      for (PetscInt j = 0; j < 3; j++) dm[j] += w * eigv[k][j];
    }
  }

  // remove round-off
  for (PetscInt j = 0; j < 3; j++) {
    if (PetscAbsReal(dm[j]) < AUGMENTED_ROE_ROUNDOFF) dm[j] = 0.0;
    if (PetscAbsReal(dp[j]) < AUGMENTED_ROE_ROUNDOFF) dp[j] = 0.0;
  }

  *amax = PetscAbsReal(un) + ctilde;
}

/// Computes the augmented Roe fluxes seen by the left and right cells of an
/// edge: flux_l = F_n(U_L) + D- and flux_r = F_n(U_R) - D+. A cell's update is
/// -(L/A_L) flux_l for the left cell and +(L/A_R) flux_r for the right cell.
/// The mass components are identical (flux_r[0] is set to flux_l[0]), so mass
/// is conserved exactly; a mass flux below round-off is zeroed so that
/// round-off velocities next to a wall or shoreline don't drain dry cells.
/// Depths at or below tol (including negative round-off depths) are treated
/// as exactly dry, consistent with their velocities being zero; otherwise a
/// film thinner than tol could still trigger the entropy fix and receive
/// momentum through it on a wet/dry edge. At least one of hl, hr must exceed
/// tol. positivity, clamp_l and clamp_r select the bed-source limiting; pass
/// positivity = 0 to disable it. sonic_band > 0 blends the wave-sign switches.
static void ComputeSWEAugmentedRoeFluxPointwise(const PetscReal gravity, const PetscReal tol, const PetscReal hl_in, const PetscReal ul,
                                                const PetscReal vl, const PetscReal zl, const PetscReal hr_in, const PetscReal ur, const PetscReal vr,
                                                const PetscReal zr, const PetscReal sn, const PetscReal cn, const PetscInt positivity,
                                                const PetscReal clamp_l, const PetscReal clamp_r, const PetscReal sonic_band, PetscReal flux_l[3],
                                                PetscReal flux_r[3], PetscReal *amax) {
  const PetscReal hl = (hl_in > tol) ? hl_in : 0.0, hr = (hr_in > tol) ? hr_in : 0.0;

  PetscReal dm[3], dp[3];
  ComputeSWEAugmentedRoeFluctuationsPointwise(gravity, tol, hl, ul, vl, zl, hr, ur, vr, zr, sn, cn, positivity, clamp_l, clamp_r, sonic_band, dm, dp,
                                              amax);

  const PetscReal unl = ul * cn + vl * sn;
  const PetscReal unr = ur * cn + vr * sn;

  flux_l[0] = hl * unl + dm[0];
  if (PetscAbsReal(flux_l[0]) < AUGMENTED_ROE_ROUNDOFF) flux_l[0] = 0.0;
  flux_l[1] = hl * ul * unl + 0.5 * gravity * hl * hl * cn + dm[1];
  flux_l[2] = hl * vl * unl + 0.5 * gravity * hl * hl * sn + dm[2];

  flux_r[0] = flux_l[0];
  flux_r[1] = hr * ur * unr + 0.5 * gravity * hr * hr * cn - dp[1];
  flux_r[2] = hr * vr * unr + 0.5 * gravity * hr * hr * sn - dp[2];

  // EXPERIMENTAL (off unless RDY_WALL_BAND is set, PETSc backend only, no analytic Jacobian): a dry
  // side whose bed lies above the wet side's surface acts as a reflecting wall for the wet side (mass
  // flux 0, normal momentum flux g h^2/2 + h u_n (u_n -/+ c) from Roe against the mirror state, nothing
  // into the dry cell), blended in over a gap of RDY_WALL_BAND wet depths below the brim
  static PetscReal wall_band = -1.0;
  if (wall_band < 0.0) {
    const char *ev = getenv("RDY_WALL_BAND");
    wall_band      = ev ? atof(ev) : 0.0;
  }
  if (wall_band > 0.0 && (hl == 0.0) != (hr == 0.0)) {
    const PetscInt  left_dry = (hl == 0.0);
    const PetscReal hw = left_dry ? hr : hl, zw = left_dry ? zr : zl, zd = left_dry ? zl : zr, unw = left_dry ? unr : unl;
    const PetscReal gap = zd - (zw + hw);
    if (gap > 0.0) {
      const PetscReal omega = AugmentedRoeSmoothstep(gap / (wall_band * hw));
      const PetscReal c     = PetscSqrtReal(gravity * hw);
      const PetscReal P     = 0.5 * gravity * hw * hw + hw * unw * (left_dry ? (unw - c) : (unw + c));
      PetscReal       wl[3] = {0.0, 0.0, 0.0}, wr[3] = {0.0, 0.0, 0.0};
      if (left_dry) {
        wr[1] = P * cn;
        wr[2] = P * sn;
      } else {
        wl[1] = P * cn;
        wl[2] = P * sn;
      }
      for (PetscInt j = 0; j < 3; j++) {
        flux_l[j] = omega * wl[j] + (1.0 - omega) * flux_l[j];
        flux_r[j] = omega * wr[j] + (1.0 - omega) * flux_r[j];
      }
    }
  }
}

/// Wetness weight of the blended flux (see SWEAugmentedRoeWetness in the CEED twin): 0 at or
/// below tol, 1 at or above h_wet, C^1 smoothstep in between.
static PetscReal AugmentedRoeWetness(const PetscReal h, const PetscReal tol, const PetscReal h_wet) {
  if (h <= tol) return 0.0;
  if (h >= h_wet) return 1.0;
  const PetscReal s = (h - tol) / (h_wet - tol);
  return s * s * (3.0 - 2.0 * s);
}

/// Augmented Roe fluxes with a continuous dry switch (see SWERiemannFlux_AugmentedRoeBlended in
/// the CEED twin): sides with depths in (tol, h_wet) are evaluated both as they are and as dry,
/// and the fluxes are combined with the wetness weights. For h_wet <= tol this is
/// ComputeSWEAugmentedRoeFluxPointwise.
static void ComputeSWEAugmentedRoeFluxBlendedPointwise(const PetscReal gravity, const PetscReal tol, const PetscReal hl, const PetscReal ul,
                                                       const PetscReal vl, const PetscReal zl, const PetscReal hr, const PetscReal ur,
                                                       const PetscReal vr, const PetscReal zr, const PetscReal sn, const PetscReal cn,
                                                       const PetscInt positivity, const PetscReal clamp_l, const PetscReal clamp_r,
                                                       const PetscReal sonic_band, const PetscReal h_wet, PetscReal flux_l[3], PetscReal flux_r[3],
                                                       PetscReal *amax) {
  if (!(h_wet > tol)) {
    ComputeSWEAugmentedRoeFluxPointwise(gravity, tol, hl, ul, vl, zl, hr, ur, vr, zr, sn, cn, positivity, clamp_l, clamp_r, sonic_band, flux_l,
                                        flux_r, amax);
    return;
  }
  const PetscReal wl = AugmentedRoeWetness(hl, tol, h_wet), wr = AugmentedRoeWetness(hr, tol, h_wet);
  for (PetscInt j = 0; j < 3; j++) flux_l[j] = flux_r[j] = 0.0;
  *amax = 0.0;
  for (PetscInt a = 0; a < 2; a++) {  // a = 0: left as it is, a = 1: left dry
    const PetscReal weight_l = a ? 1.0 - wl : wl;
    if (weight_l == 0.0) continue;
    for (PetscInt b = 0; b < 2; b++) {  // b = 0: right as it is, b = 1: right dry
      const PetscReal weight = weight_l * (b ? 1.0 - wr : wr);
      if (weight == 0.0 || (a && b)) continue;
      const PetscReal h1 = a ? 0.0 : hl, u1 = a ? 0.0 : ul, v1 = a ? 0.0 : vl;
      const PetscReal h2 = b ? 0.0 : hr, u2 = b ? 0.0 : ur, v2 = b ? 0.0 : vr;
      if (!(h1 > tol || h2 > tol)) continue;
      PetscReal fl[3], fr[3], am;
      ComputeSWEAugmentedRoeFluxPointwise(gravity, tol, h1, u1, v1, zl, h2, u2, v2, zr, sn, cn, positivity, clamp_l, clamp_r, sonic_band, fl, fr,
                                          &am);
      for (PetscInt j = 0; j < 3; j++) {
        flux_l[j] += weight * fl[j];
        flux_r[j] += weight * fr[j];
      }
      if (am > *amax) *amax = am;
    }
  }
}

/// Computes augmented Roe fluxes on a set of edges.
/// @param [in]  datal    left states (h, u, v) on the edges
/// @param [in]  datar    right states (h, u, v) on the edges
/// @param [in]  zl, zr   left and right cell bed elevations on the edges
/// @param [in]  sn, cn   sines and cosines of the edge normal angles
/// @param [in]  tiny_h   depth below which a cell is considered dry
/// @param [in]  positivity bed-source limiting: 0 none, 1 SERGHEI's dt clamp, 2 dt-free clamp
/// @param [in]  clamp_l, clamp_r per-edge coefficients A/(2 L dt) of SERGHEI's clamp (positivity 1)
/// @param [in]  sonic_band width of the sonic band relative to c~ (0: hard wave-sign switches)
/// @param [in]  h_wet    upper end of the dry band of the blended flux (<= tiny_h: no blending)
/// @param [out] fluxes_l fluxes seen by the left cells (length 3*N)
/// @param [out] fluxes_r fluxes seen by the right cells (length 3*N)
/// @param [out] amax     maximum wave speeds on the edges (length N)
/// @return 0 on success, or a non-zero error code on failure
static PetscErrorCode ComputeSWEAugmentedRoeFlux(RiemannStateData *datal, RiemannStateData *datar, const PetscReal *zl, const PetscReal *zr,
                                                 const PetscReal *sn, const PetscReal *cn, const PetscReal tiny_h, const PetscInt positivity,
                                                 const PetscReal *clamp_l, const PetscReal *clamp_r, const PetscReal sonic_band,
                                                 const PetscReal h_wet, PetscReal *fluxes_l, PetscReal *fluxes_r, PetscReal *amax) {
  PetscFunctionBeginUser;

  PetscAssert(datal->num_states == datar->num_states, PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ, "Size of data left and right of edges is not the same!");

  for (PetscInt i = 0; i < datal->num_states; ++i) {
    if (datal->h[i] > tiny_h || datar->h[i] > tiny_h) {
      ComputeSWEAugmentedRoeFluxBlendedPointwise(GRAVITY, tiny_h, datal->h[i], datal->u[i], datal->v[i], zl[i], datar->h[i], datar->u[i], datar->v[i],
                                                 zr[i], sn[i], cn[i], positivity, clamp_l ? clamp_l[i] : 0.0, clamp_r ? clamp_r[i] : 0.0, sonic_band,
                                                 h_wet, &fluxes_l[3 * i], &fluxes_r[3 * i], &amax[i]);
    } else {
      for (PetscInt j = 0; j < 3; j++) fluxes_l[3 * i + j] = fluxes_r[3 * i + j] = 0.0;
      amax[i] = 0.0;
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop
#endif  // SWE_AUGMENTED_ROE_FLUX_PETSC_H
