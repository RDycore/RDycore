#ifndef SWE_AUGMENTED_ROE_FLUX_CEED_H
#define SWE_AUGMENTED_ROE_FLUX_CEED_H

#include <ceed/types.h>

#include "swe_types_ceed.h"
// clang-format off
#include "swe_roe_flux_ceed.h"  // needs SWEState from swe_types_ceed.h
// clang-format on

// disable compiler warnings for implicitly-declared math functions known to
// the JIT compiler
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wimplicit-function-declaration"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wimplicit-function-declaration"

// Augmented Roe solver with an edge-based bed-source term, ported from
// SERGHEI's Solver::roe (src/Solvers.h). The PETSc twin of this file is
// swe_augmented_roe_flux_petsc.h; the two must stay in sync (see
// src/tests/test_augmented_roe.c).
//
// Differences from SERGHEI:
//   * friction is not folded into the bed-source wave strength beta
//   * the bed-source wave strength is limited according to `positivity`:
//       AUGROE_POSITIVITY_DT (1): SERGHEI's dt-dependent wet-wet subcritical
//         clamp, with SERGHEI's dx replaced on each side by A/L (cell area over
//         edge length), which gives the same update dt/dx*flux on an
//         unstructured mesh (explicit time stepping only)
//       AUGROE_POSITIVITY_SPEED (2): the dt-free limit of that clamp, in which
//         dx/(2 dt) is replaced by the local wave speed; it keeps both
//         intermediate depths non-negative (used by the implicit solver)
//       0: no limiting
//   * divisions by lambda_1 and lambda_3 in the intermediate depths are guarded

// fluctuations with a magnitude below this value are zeroed
#define AUGMENTED_ROE_ROUNDOFF_CEED 1e-14
// relative (to c~) eigenvalue magnitude below which an intermediate state is
// treated as admissible
#define AUGMENTED_ROE_EIG_EPS_CEED 1e-12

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
/// @param [out] dm      fluctuation D- sent to the left cell
/// @param [out] dp      fluctuation D+ sent to the right cell
/// @param [out] amax    maximum wave speed |u~n| + c~
CEED_QFUNCTION_HELPER void SWEAugmentedRoeFluctuations(const CeedScalar gravity, const CeedScalar tol, const CeedScalar hl, const CeedScalar ul,
                                                       const CeedScalar vl, const CeedScalar zl, const CeedScalar hr, const CeedScalar ur,
                                                       const CeedScalar vr, const CeedScalar zr, const CeedScalar sn, const CeedScalar cn,
                                                       const CeedInt positivity, const CeedScalar clamp_l, const CeedScalar clamp_r, CeedScalar dm[3],
                                                       CeedScalar dp[3], CeedScalar *amax) {
  const CeedScalar nx = cn, ny = sn;
  const CeedScalar sqrt_gravity = sqrt(gravity);

  // Roe averages
  const CeedScalar sl     = sqrt(hl);
  const CeedScalar sr     = sqrt(hr);
  const CeedScalar htilde = 0.5 * (hl + hr);
  const CeedScalar utilde = (sl * ul + sr * ur) / (sl + sr);
  const CeedScalar vtilde = (sl * vl + sr * vr) / (sl + sr);
  const CeedScalar ctilde = sqrt(gravity * htilde);
  const CeedScalar un     = utilde * nx + vtilde * ny;

  // eigenvalues
  CeedScalar lambda[3]  = {un - ctilde, un, un + ctilde};
  CeedScalar lambdaE[3] = {0.0, 0.0, 0.0};

  // Harten-Hyman entropy fix: split a transonic rarefaction wave into left-
  // and right-going parts
  const CeedScalar unl = ul * nx + vl * ny;
  const CeedScalar unr = ur * nx + vr * ny;
  {
    const CeedScalar e1 = unl - sqrt_gravity * sl;
    const CeedScalar e2 = unr - sqrt_gravity * sr;
    if (e1 < 0.0 && e2 > 0.0) {
      const CeedScalar lambda_new = e1 * (e2 - lambda[0]) / (e2 - e1);
      lambdaE[0]                  = lambda[0] - lambda_new;
      lambda[0]                   = lambda_new;
    }
  }
  {
    const CeedScalar e1 = unl + sqrt_gravity * sl;
    const CeedScalar e2 = unr + sqrt_gravity * sr;
    if (e1 < 0.0 && e2 > 0.0) {
      const CeedScalar lambda_new = e2 * (lambda[2] - e1) / (e2 - e1);
      lambdaE[2]                  = lambda[2] - lambda_new;
      lambda[2]                   = lambda_new;
    }
  }

  // right eigenvectors (row k is the k-th eigenvector)
  const CeedScalar eigv[3][3] = {
      {1.0, utilde - ctilde * nx, vtilde - ctilde * ny},
      {0.0, -ctilde * ny,         ctilde * nx         },
      {1.0, utilde + ctilde * nx, vtilde + ctilde * ny},
  };

  // wave strengths from jumps in the conserved variables
  const CeedScalar dh  = hr - hl;
  const CeedScalar dqx = hr * ur - hl * ul;
  const CeedScalar dqy = hr * vr - hl * vl;
  const CeedScalar dqn = (dqx * nx + dqy * ny) - un * dh;
  CeedScalar       alpha[3];
  alpha[0] = 0.5 * (dh - dqn / ctilde);
  alpha[1] = ((dqy - vtilde * dh) * nx - (dqx - utilde * dh) * ny) / ctilde;
  alpha[2] = 0.5 * (dh + dqn / ctilde);

  // bed-source wave strength, clipped where the water lies below a step
  const CeedScalar dz  = zr - zl;
  CeedScalar       dzp = dz, hp;
  if (dz >= 0.0) {
    hp = hl;
    if (zl + hl < zr) dzp = hl;
  } else {
    hp = hr;
    if (zr + hr < zl) dzp = -hr;
  }
  CeedScalar beta_b = 0.5 / ctilde * gravity * (hp - 0.5 * fabs(dzp)) * dzp;

  // Wet-wet subcritical correction. Without it, the linearized solution can
  // drain a shallow cell on a bed step at a rate that does not vanish as its
  // depth goes to zero (its intermediate depth hstar - beta/lambda_1 is
  // negative). SERGHEI (positivity 1) bounds the bed-source wave so that neither
  // cell loses more than half its water in one step:
  //   lambda_1 alpha_1 - h_L A_L/(2 L dt) <= beta <= -lambda_3 alpha_3 + h_R A_R/(2 L dt).
  // The dt-free version (positivity 2) replaces A/(2 L dt) by the wave speeds
  // |lambda_1| and lambda_3, which reduces to lambda_1 hstar <= beta <= lambda_3 hstar,
  // i.e. both intermediate depths hstar - beta/lambda_1 and hstar - beta/lambda_3
  // are non-negative.
  const CeedScalar hstar = hl + alpha[0];
  if (positivity > 0 && lambda[0] * lambda[2] < 0.0 && hstar > 0.0 && hl > 0.0 && hr > 0.0) {
    const CeedScalar cl = (positivity == 1) ? clamp_l : -lambda[0];
    const CeedScalar cr = (positivity == 1) ? clamp_r : lambda[2];
    if (cl > 0.0 && cr > 0.0) {
      beta_b = fmax(beta_b, alpha[0] * lambda[0] - hl * cl);
      beta_b = fmin(beta_b, -alpha[2] * lambda[2] + hr * cr);
    }
  }
  const CeedScalar beta[3] = {beta_b, 0.0, -beta_b};

  // intermediate depths, guarding against vanishing eigenvalues
  const CeedScalar eig_lo = AUGMENTED_ROE_EIG_EPS_CEED * ctilde;
  int              l1_neg = (fabs(lambda[0]) > eig_lo) && (hstar - beta[0] / lambda[0] < -tol);
  int              l2_neg = (fabs(lambda[2]) > eig_lo) && (hstar + beta[2] / lambda[2] < -tol);

  for (CeedInt j = 0; j < 3; j++) dm[j] = dp[j] = 0.0;

  if (l2_neg && hr < tol) {
    // wet/dry front: all mass goes to the left, no momentum fluctuation
    dm[0] = (lambda[0] * alpha[0] - beta[0]) + (lambda[2] * alpha[2] - beta[2]);
  } else if (l1_neg && hl < tol) {
    // wet/dry front: all mass goes to the right, no momentum fluctuation
    dp[0] = (lambda[0] * alpha[0] - beta[0]) + (lambda[2] * alpha[2] - beta[2]);
  } else {
    // regular upwind contributions
    for (CeedInt k = 0; k < 3; k++) {
      const CeedScalar w = lambda[k] * alpha[k] - beta[k];
      if (lambda[k] > 0.0) {
        for (CeedInt j = 0; j < 3; j++) dp[j] += w * eigv[k][j];
      } else {
        for (CeedInt j = 0; j < 3; j++) dm[j] += w * eigv[k][j];
      }
    }
  }

  // entropy-fix contributions (carry no source term)
  for (CeedInt k = 0; k < 3; k++) {
    const CeedScalar w = lambdaE[k] * alpha[k];
    if (lambdaE[k] > 0.0) {
      for (CeedInt j = 0; j < 3; j++) dp[j] += w * eigv[k][j];
    } else {
      for (CeedInt j = 0; j < 3; j++) dm[j] += w * eigv[k][j];
    }
  }

  // remove round-off
  for (CeedInt j = 0; j < 3; j++) {
    if (fabs(dm[j]) < AUGMENTED_ROE_ROUNDOFF_CEED) dm[j] = 0.0;
    if (fabs(dp[j]) < AUGMENTED_ROE_ROUNDOFF_CEED) dp[j] = 0.0;
  }

  *amax = fabs(un) + ctilde;
}

/// Computes the augmented Roe fluxes seen by the left and right cells of an
/// edge: flux_L = F_n(U_L) + D- and flux_R = F_n(U_R) - D+. A cell's update is
/// -(L/A_L) flux_L for the left cell and +(L/A_R) flux_R for the right cell.
/// The mass components are identical (flux_R[0] is set to flux_L[0]), so mass
/// is conserved exactly; a mass flux below round-off is zeroed so that
/// round-off velocities next to a wall or shoreline don't drain dry cells.
/// Depths at or below tiny_h (including negative round-off depths) are
/// treated as exactly dry, consistent with their velocities being zero;
/// otherwise a film thinner than tiny_h could still trigger the entropy fix
/// and receive momentum through it on a wet/dry edge. Velocities use the same ANUGA regularization as
/// SWERiemannFlux_Roe, and the momenta h*u, h*v formed from them are used
/// consistently in F_n and in the jumps. At least one of qL.h, qR.h must exceed
/// tiny_h. positivity, clamp_l and clamp_r select the bed-source limiting (see
/// SWEAugmentedRoeFluctuations); pass positivity = 0 to disable it.
CEED_QFUNCTION_HELPER void SWERiemannFlux_AugmentedRoe(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga, SWEState qL,
                                                       SWEState qR, CeedScalar zL, CeedScalar zR, CeedScalar sn, CeedScalar cn, CeedInt positivity,
                                                       CeedScalar clamp_l, CeedScalar clamp_r, CeedScalar flux_L[3], CeedScalar flux_R[3],
                                                       CeedScalar *amax) {
  const CeedScalar hl = (qL.h > tiny_h) ? qL.h : 0.0, hr = (qR.h > tiny_h) ? qR.h : 0.0;

  const CeedScalar denom_l = hl * hl + h_anuga * h_anuga;
  const CeedScalar denom_r = hr * hr + h_anuga * h_anuga;

  const CeedScalar ul = (hl > tiny_h) ? qL.hu * hl / denom_l : 0.0;
  const CeedScalar vl = (hl > tiny_h) ? qL.hv * hl / denom_l : 0.0;
  const CeedScalar ur = (hr > tiny_h) ? qR.hu * hr / denom_r : 0.0;
  const CeedScalar vr = (hr > tiny_h) ? qR.hv * hr / denom_r : 0.0;

  CeedScalar dm[3], dp[3];
  SWEAugmentedRoeFluctuations(gravity, tiny_h, hl, ul, vl, zL, hr, ur, vr, zR, sn, cn, positivity, clamp_l, clamp_r, dm, dp, amax);

  const CeedScalar unl = ul * cn + vl * sn;
  const CeedScalar unr = ur * cn + vr * sn;

  flux_L[0] = hl * unl + dm[0];
  if (fabs(flux_L[0]) < AUGMENTED_ROE_ROUNDOFF_CEED) flux_L[0] = 0.0;
  flux_L[1] = hl * ul * unl + 0.5 * gravity * hl * hl * cn + dm[1];
  flux_L[2] = hl * vl * unl + 0.5 * gravity * hl * hl * sn + dm[2];

  flux_R[0] = flux_L[0];
  flux_R[1] = hr * ur * unr + 0.5 * gravity * hr * hr * cn - dp[1];
  flux_R[2] = hr * vr * unr + 0.5 * gravity * hr * hr * sn - dp[2];
}

/// Wetness weight of a cell with depth h for the blended augmented Roe flux: 0 at or below
/// tiny_h (where the solver treats the cell as dry), 1 at or above h_wet, and the C^1
/// smoothstep 3 s^2 - 2 s^3, s = (h - tiny_h) / (h_wet - tiny_h), in between.
/// @param [out] dw_dh derivative of the weight with respect to h
CEED_QFUNCTION_HELPER CeedScalar SWEAugmentedRoeWetness(const CeedScalar h, const CeedScalar tiny_h, const CeedScalar h_wet, CeedScalar *dw_dh) {
  *dw_dh = 0.0;
  if (h <= tiny_h) return 0.0;
  if (h >= h_wet) return 1.0;
  const CeedScalar width = h_wet - tiny_h, s = (h - tiny_h) / width;
  *dw_dh = 6.0 * s * (1.0 - s) / width;
  return s * s * (3.0 - 2.0 * s);
}

/// Roe flux with a continuous dry switch (implicit methods). The Roe averages contain sqrt(h), so
/// the flux has an infinite slope as a depth goes to zero. Under hydrostatic reconstruction a wet
/// cell whose surface reaches a higher neighbour's bed has h* -> 0 on that edge, and Newton's
/// method stalls at that corner. A side whose depth lies in (tiny_h, h_wet) is evaluated both as it
/// is and as exactly dry, and the fluxes are combined with the wetness weights w_L, w_R:
///   F = w_L w_R F(L, R) + w_L (1 - w_R) F(L, 0) + (1 - w_L) w_R F(0, R),   F(0, 0) = 0.
/// For h_wet <= tiny_h this is SWERiemannFlux_Roe.
CEED_QFUNCTION_HELPER void SWERiemannFlux_RoeBlended(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga, SWEState qL,
                                                     SWEState qR, CeedScalar sn, CeedScalar cn, CeedScalar dhv, CeedScalar h_wet, CeedScalar flux[3],
                                                     CeedScalar *amax) {
  CeedScalar       dw;
  const CeedScalar wl = (h_wet > tiny_h) ? SWEAugmentedRoeWetness(qL.h, tiny_h, h_wet, &dw) : 1.0;
  const CeedScalar wr = (h_wet > tiny_h) ? SWEAugmentedRoeWetness(qR.h, tiny_h, h_wet, &dw) : 1.0;
  const SWEState   dry = {0.0, 0.0, 0.0};
  for (CeedInt j = 0; j < 3; j++) flux[j] = 0.0;
  *amax = 0.0;
  for (CeedInt a = 0; a < 2; a++) {    // a = 0: left as it is, a = 1: left dry
    for (CeedInt b = 0; b < 2; b++) {  // b = 0: right as it is, b = 1: right dry
      const CeedScalar weight = (a ? 1.0 - wl : wl) * (b ? 1.0 - wr : wr);
      if ((a && b) || weight == 0.0) continue;
      const SWEState ql = a ? dry : qL, qr = b ? dry : qR;
      if (!(ql.h > tiny_h || qr.h > tiny_h)) continue;
      CeedScalar f[3], am;
      SWERiemannFlux_Roe(gravity, tiny_h, h_anuga, ql, qr, sn, cn, dhv, f, &am);
      for (CeedInt j = 0; j < 3; j++) flux[j] += weight * f[j];
      *amax = fmax(*amax, am);
    }
  }
}

/// Augmented Roe fluxes with a continuous dry switch. SWERiemannFlux_AugmentedRoe treats a cell
/// as exactly dry at depth tiny_h, where its wet/dry branches change abruptly (e.g. a deep cell
/// below a bed step loses the wall reaction of a drying upper neighbour); Newton's method cannot
/// converge across that jump. Here each side of the edge whose depth lies in (tiny_h, h_wet) is
/// evaluated both as it is and as exactly dry, and the (up to four) fluxes are combined with the
/// wetness weights w_L, w_R:
///   G = w_L w_R G(U_L, U_R) + w_L (1 - w_R) G(U_L, 0) + (1 - w_L) w_R G(0, U_R),
/// with G(0, 0) = 0. Each evaluation is conservative, so the blend is too; since w = 0 at
/// tiny_h, the jump inside G never shows. For h_wet <= tiny_h this is SWERiemannFlux_AugmentedRoe.
CEED_QFUNCTION_HELPER void SWERiemannFlux_AugmentedRoeBlended(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga,
                                                              SWEState qL, SWEState qR, CeedScalar zL, CeedScalar zR, CeedScalar sn, CeedScalar cn,
                                                              CeedInt positivity, CeedScalar clamp_l, CeedScalar clamp_r, CeedScalar h_wet,
                                                              CeedScalar flux_L[3], CeedScalar flux_R[3], CeedScalar *amax) {
  if (!(h_wet > tiny_h)) {
    SWERiemannFlux_AugmentedRoe(gravity, tiny_h, h_anuga, qL, qR, zL, zR, sn, cn, positivity, clamp_l, clamp_r, flux_L, flux_R, amax);
    return;
  }
  CeedScalar       dw;
  const CeedScalar wl = SWEAugmentedRoeWetness(qL.h, tiny_h, h_wet, &dw), wr = SWEAugmentedRoeWetness(qR.h, tiny_h, h_wet, &dw);
  const SWEState   dry = {0.0, 0.0, 0.0};
  for (CeedInt j = 0; j < 3; j++) flux_L[j] = flux_R[j] = 0.0;
  *amax = 0.0;
  for (CeedInt a = 0; a < 2; a++) {  // a = 0: left as it is, a = 1: left dry
    const CeedScalar weight_l = a ? 1.0 - wl : wl;
    if (weight_l == 0.0) continue;
    for (CeedInt b = 0; b < 2; b++) {  // b = 0: right as it is, b = 1: right dry
      const CeedScalar weight = weight_l * (b ? 1.0 - wr : wr);
      if (weight == 0.0 || (a && b)) continue;
      const SWEState ql = a ? dry : qL, qr = b ? dry : qR;
      if (!(ql.h > tiny_h || qr.h > tiny_h)) continue;
      CeedScalar fl[3], fr[3], am;
      SWERiemannFlux_AugmentedRoe(gravity, tiny_h, h_anuga, ql, qr, zL, zR, sn, cn, positivity, clamp_l, clamp_r, fl, fr, &am);
      for (CeedInt j = 0; j < 3; j++) {
        flux_L[j] += weight * fl[j];
        flux_R[j] += weight * fr[j];
      }
      if (am > *amax) *amax = am;
    }
  }
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop
#endif  // SWE_AUGMENTED_ROE_FLUX_CEED_H
