#ifndef SWE_HLLC_FLUX_CEED_H
#define SWE_HLLC_FLUX_CEED_H

// HLLC flux for the shallow water equations (Toro, Shock-Capturing Methods for
// Free-Surface Shallow Flows, 2001, Section 10.4). In the frame of the edge
// normal n = (cn, sn), with normal and tangential velocities u_n and u_t,
//
//   S_L = min(u_nL - c_L, u_nR - c_R),   S_R = max(u_nL + c_L, u_nR + c_R),
//   S_* = (p_R - p_L + q_L u_nL - q_R u_nR) / (q_L - q_R),   q_K = h_K (S_K - u_nK),   p = g h^2 / 2,
//
//   F = F_L                               0 <= S_L
//       F_K + S_K (U_*K - U_K)            S_L < 0 < S_R,  K = L if S_* >= 0, R otherwise
//       F_R                               S_R <= 0
//
// with U_*K = h_*K (1, S_*, u_tK) and h_*K = q_K / (S_K - S_*). Between the outer waves
// q_L < 0 or q_R > 0 whenever a side is wet, and S_K and S_* have opposite signs, so no
// denominator vanishes and h_*K >= 0. A side may have zero depth.
//
// Shared by the PETSc and CEED backends; GPU-JIT safe.

#include <ceed/types.h>

#include "swe_types_ceed.h"

#pragma GCC diagnostic   push
#pragma GCC diagnostic   ignored "-Wimplicit-function-declaration"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wimplicit-function-declaration"

/// HLLC flux for given depths and velocities. At least one depth must be positive.
/// @param [in]  gravity     acceleration due to gravity
/// @param [in]  hl, ul, vl  left depth and velocity
/// @param [in]  hr, ur, vr  right depth and velocity
/// @param [in]  sn, cn      sine and cosine of the edge normal angle
/// @param [out] flux        the HLLC flux (3 components)
/// @param [out] amax        maximum wave speed
CEED_QFUNCTION_HELPER void SWERiemannFlux_HLLCPrimitive(const CeedScalar gravity, CeedScalar hl, CeedScalar ul, CeedScalar vl, CeedScalar hr,
                                                        CeedScalar ur, CeedScalar vr, CeedScalar sn, CeedScalar cn, CeedScalar flux[3],
                                                        CeedScalar *amax) {
  // normal and tangential velocities, and outer wave speeds
  const CeedScalar unl = ul * cn + vl * sn, utl = vl * cn - ul * sn;
  const CeedScalar unr = ur * cn + vr * sn, utr = vr * cn - ur * sn;
  const CeedScalar cl = sqrt(gravity * hl), cr = sqrt(gravity * hr);
  const CeedScalar SL = fmin(unl - cl, unr - cr), SR = fmax(unl + cl, unr + cr);

  // upwind side of the contact wave
  const CeedScalar pl = 0.5 * gravity * hl * hl, pr = 0.5 * gravity * hr * hr;
  CeedScalar       Sm = 0.0;
  CeedInt          left;
  const CeedInt    star = SL < 0.0 && SR > 0.0;
  const CeedScalar ql = hl * (SL - unl), qr = hr * (SR - unr);
  if (star) {
    Sm   = (pr - pl + ql * unl - qr * unr) / (ql - qr);
    left = Sm >= 0.0;
  } else {
    left = SL >= 0.0;
  }
  const CeedScalar h = left ? hl : hr, un = left ? unl : unr, ut = left ? utl : utr, p = left ? pl : pr;

  // normal, tangential components of the flux
  CeedScalar f0 = h * un, fn = h * un * un + p, ft = h * un * ut;
  if (star) {
    const CeedScalar S = left ? SL : SR, hs = (left ? ql : qr) / (S - Sm);
    f0 += S * (hs - h);
    fn += S * (hs * Sm - h * un);
    ft += S * (hs - h) * ut;
  }

  flux[0] = f0;
  flux[1] = fn * cn - ft * sn;
  flux[2] = fn * sn + ft * cn;
  *amax   = fmax(fabs(SL), fabs(SR));
}

/// HLLC flux for conservative states, with ANUGA-regularized velocities (as SWERiemannFlux_Roe).
/// At least one depth must exceed tiny_h.
CEED_QFUNCTION_HELPER void SWERiemannFlux_HLLC(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga, SWEState qL, SWEState qR,
                                               CeedScalar sn, CeedScalar cn, CeedScalar flux[3], CeedScalar *amax) {
  const CeedScalar denom_l = qL.h * qL.h + h_anuga * h_anuga, denom_r = qR.h * qR.h + h_anuga * h_anuga;
  const CeedScalar ul = (qL.h > tiny_h) ? qL.hu * qL.h / denom_l : 0.0, vl = (qL.h > tiny_h) ? qL.hv * qL.h / denom_l : 0.0;
  const CeedScalar ur = (qR.h > tiny_h) ? qR.hu * qR.h / denom_r : 0.0, vr = (qR.h > tiny_h) ? qR.hv * qR.h / denom_r : 0.0;
  SWERiemannFlux_HLLCPrimitive(gravity, qL.h, ul, vl, qR.h, ur, vr, sn, cn, flux, amax);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop

#endif
