#ifndef SWE_FLUXES_HYDRO_RECON_CEED_H
#define SWE_FLUXES_HYDRO_RECON_CEED_H

#include "swe_interior_geom_ceed.h"
#include "swe_types_ceed.h"

#ifndef Square
#define Square(x) ((x) * (x))
#endif
#ifndef SafeDiv
#define SafeDiv(a, b, c, tiny) ((c) > (tiny) ? (a) / (b) : 0.0)
#endif

// we disable compiler warnings for implicitly-declared math functions known to
// the JIT compiler
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wimplicit-function-declaration"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wimplicit-function-declaration"

// The following Q functions use C99 VLA features for shaping multidimensional
// arrays, which don't have the same drawbacks as VLA allocations.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvla"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wvla"

// supported Riemann solver types
#include "swe_augmented_roe_flux_ceed.h"  // SWEAugmentedRoeWetness
#include "swe_hllc_flux_ceed.h"
#include "swe_riemann_flux_type_ceed.h"
#include "swe_roe_flux_ceed.h"

/// Riemann flux (Roe or HLLC) of the reconstructed HR states (cell velocities with reconstructed depths, as in the
/// PETSc residual ApplyInteriorFluxHR) with a continuous dry switch for implicit methods. Both
/// solvers contain sqrt(h*), so the flux has an infinite slope as h* -> 0, which happens wherever a
/// cell's surface reaches a higher neighbour's bed. A side whose h* lies below h_wet is evaluated both
/// as it is and with zero depth (keeping its velocity, which the entropy fix uses even at h = 0), and
/// the fluxes are combined with the wetness weights w_L, w_R (SWEAugmentedRoeWetness, 0 at tiny_h):
///   F = w_L w_R F(L, R) + w_L (1 - w_R) F(L, 0) + (1 - w_L) w_R F(0, R),   F(0, 0) = 0.
/// For h_wet <= tiny_h this is SWERiemannFlux_RoePrimitive or SWERiemannFlux_HLLCPrimitive.
CEED_QFUNCTION_HELPER void SWEHydroReconRiemannFlux(RiemannFluxType flux_type, const CeedScalar gravity, const CeedScalar tiny_h, CeedScalar hl,
                                                    CeedScalar ul, CeedScalar vl, CeedScalar hr, CeedScalar ur, CeedScalar vr, CeedScalar sn,
                                                    CeedScalar cn, CeedScalar h_wet, CeedScalar flux[3], CeedScalar *amax) {
  CeedScalar       dw;
  const CeedScalar wl = (h_wet > tiny_h) ? SWEAugmentedRoeWetness(hl, tiny_h, h_wet, &dw) : 1.0;
  const CeedScalar wr = (h_wet > tiny_h) ? SWEAugmentedRoeWetness(hr, tiny_h, h_wet, &dw) : 1.0;
  for (CeedInt j = 0; j < 3; j++) flux[j] = 0.0;
  *amax = 0.0;
  for (CeedInt a = 0; a < 2; a++) {    // a = 0: left as it is, a = 1: left with zero depth
    for (CeedInt b = 0; b < 2; b++) {  // b = 0: right as it is, b = 1: right with zero depth
      const CeedScalar weight = (a ? 1.0 - wl : wl) * (b ? 1.0 - wr : wr);
      if ((a && b) || weight == 0.0) continue;
      const CeedScalar h_l = a ? 0.0 : hl, h_r = b ? 0.0 : hr;
      if (!(h_l > tiny_h || h_r > tiny_h)) continue;
      CeedScalar f[3], am;
      if (flux_type == RIEMANN_FLUX_HLLC) SWERiemannFlux_HLLCPrimitive(gravity, h_l, ul, vl, h_r, ur, vr, sn, cn, f, &am);
      else SWERiemannFlux_RoePrimitive(gravity, h_l, ul, vl, h_r, ur, vr, sn, cn, 0.0, f, &am);
      for (CeedInt j = 0; j < 3; j++) flux[j] += weight * f[j];
      *amax = fmax(*amax, am);
    }
  }
}

// SWE interior flux Q-function with hydrostatic reconstruction
//
// Input fields (order determines indexing):
//   in[0]: geom[num_interior_edges][HR_NUM_COMP_INTERIOR_GEOM]
//     see HRInteriorGeomIndex for component layout
//   in[1]: q_left[num_interior_edges][3]
//   in[2]: q_right[num_interior_edges][3]
//
// Output fields:
//   out[0]: cell_left[num_interior_edges][3]
//   out[1]: cell_right[num_interior_edges][3]
//   out[2]: flux[num_interior_edges][3]
//   out[3]: courant_number[num_interior_edges][2]
CEED_QFUNCTION_HELPER int SWEFlux_HydroRecon(void *ctx, CeedInt Q, const CeedScalar *const in[], CeedScalar *const out[], RiemannFluxType flux_type) {
  const CeedScalar(*geom)[CEED_Q_VLA]  = (const CeedScalar(*)[CEED_Q_VLA])in[0];
  const CeedScalar(*q_L)[CEED_Q_VLA]   = (const CeedScalar(*)[CEED_Q_VLA])in[1];
  const CeedScalar(*q_R)[CEED_Q_VLA]   = (const CeedScalar(*)[CEED_Q_VLA])in[2];
  CeedScalar(*cell_L)[CEED_Q_VLA]      = (CeedScalar(*)[CEED_Q_VLA])out[0];
  CeedScalar(*cell_R)[CEED_Q_VLA]      = (CeedScalar(*)[CEED_Q_VLA])out[1];
  CeedScalar(*flux_out)[CEED_Q_VLA]    = (CeedScalar(*)[CEED_Q_VLA])out[2];
  CeedScalar(*courant_num)[CEED_Q_VLA] = (CeedScalar(*)[CEED_Q_VLA])out[3];
  const SWEContext context             = (SWEContext)ctx;

  const CeedScalar dt      = context->dtime;
  const CeedScalar tiny_h  = context->tiny_h;
  const CeedScalar h_anuga = context->h_anuga_regular;
  const CeedScalar gravity = context->gravity;

  for (CeedInt i = 0; i < Q; i++) {
    SWEState qL = {q_L[0][i], q_L[1][i], q_L[2][i]};
    SWEState qR = {q_R[0][i], q_R[1][i], q_R[2][i]};

    CeedScalar zc_L = geom[HR_INTERIOR_ZC_LEFT][i];
    CeedScalar zc_R = geom[HR_INTERIOR_ZC_RIGHT][i];

    // hydrostatic reconstruction:
    //   eta_L = h_L + z_L,  eta_R = h_R + z_R
    //   z_max = max(z_L, z_R)
    //   h_L*  = max(0, eta_L - z_max)
    //   h_R*  = max(0, eta_R - z_max)
    CeedScalar eta_L  = qL.h + zc_L;
    CeedScalar eta_R  = qR.h + zc_R;
    CeedScalar z_max  = fmax(zc_L, zc_R);
    CeedScalar hL_rec = fmax(0.0, eta_L - z_max);
    CeedScalar hR_rec = fmax(0.0, eta_R - z_max);

    // preserve velocities: the Riemann solver gets the (desingularized) cell velocities with the
    // reconstructed depths. Re-forming velocities from h* (h*u) would desingularize them a second
    // time at the scale h* ~ h_anuga, making the flux non-monotone in the depth of the lower cell.
    CeedScalar denom_L = Square(qL.h) + Square(h_anuga);
    CeedScalar denom_R = Square(qR.h) + Square(h_anuga);
    CeedScalar uL      = SafeDiv(qL.hu * qL.h, denom_L, qL.h, tiny_h);
    CeedScalar vL      = SafeDiv(qL.hv * qL.h, denom_L, qL.h, tiny_h);
    CeedScalar uR      = SafeDiv(qR.hu * qR.h, denom_R, qR.h, tiny_h);
    CeedScalar vR      = SafeDiv(qR.hv * qR.h, denom_R, qR.h, tiny_h);

    if (qL.h > tiny_h || qR.h > tiny_h) {
      CeedScalar flux[3] = {0.0, 0.0, 0.0};
      CeedScalar amax    = 0.0;

      // Guard the Riemann solver on the RECONSTRUCTED heights: HR can drive
      // both hL_rec and hR_rec to zero even when the original h is positive
      // (e.g. water surface below the neighbor's bed elevation).  Calling the
      // Riemann solver with both heights == 0 causes 0/0 = NaN (e.g. in the
      // Roe averages).
      if (hL_rec > tiny_h || hR_rec > tiny_h) {
        SWEHydroReconRiemannFlux(flux_type, gravity, tiny_h, hL_rec, uL, vL, hR_rec, uR, vR, geom[HR_INTERIOR_SN][i], geom[HR_INTERIOR_CN][i],
                                 context->hr_h_wet, flux, &amax);
      }

      for (CeedInt j = 0; j < 3; j++) {
        cell_L[j][i]   = flux[j] * geom[HR_INTERIOR_NEG_L_OVER_AL][i];
        cell_R[j][i]   = flux[j] * geom[HR_INTERIOR_L_OVER_AR][i];
        flux_out[j][i] = flux[j];
      }

      // hydrostatic pressure correction applied separately to each cell:
      //   corr_L = g/2 * (h_L^2 - h_L*^2)  added to left cell only
      //   corr_R = g/2 * (h_R^2 - h_R*^2)  added to right cell only
      CeedScalar corr_L = 0.5 * gravity * (Square(qL.h) - Square(hL_rec));
      CeedScalar corr_R = 0.5 * gravity * (Square(qR.h) - Square(hR_rec));
      cell_L[1][i] += corr_L * geom[HR_INTERIOR_CN][i] * geom[HR_INTERIOR_NEG_L_OVER_AL][i];
      cell_L[2][i] += corr_L * geom[HR_INTERIOR_SN][i] * geom[HR_INTERIOR_NEG_L_OVER_AL][i];
      cell_R[1][i] += corr_R * geom[HR_INTERIOR_CN][i] * geom[HR_INTERIOR_L_OVER_AR][i];
      cell_R[2][i] += corr_R * geom[HR_INTERIOR_SN][i] * geom[HR_INTERIOR_L_OVER_AR][i];
      courant_num[0][i] = -amax * geom[HR_INTERIOR_NEG_L_OVER_AL][i] * dt;
      courant_num[1][i] = amax * geom[HR_INTERIOR_L_OVER_AR][i] * dt;
    } else {
      for (CeedInt j = 0; j < 3; j++) {
        cell_L[j][i]   = 0.0;
        cell_R[j][i]   = 0.0;
        flux_out[j][i] = 0.0;
      }
      courant_num[0][i] = 0.0;
      courant_num[1][i] = 0.0;
    }
  }
  return 0;
}

CEED_QFUNCTION(SWEFlux_HydroRecon_Roe)(void *ctx, CeedInt Q, const CeedScalar *const in[], CeedScalar *const out[]) {
  return SWEFlux_HydroRecon(ctx, Q, in, out, RIEMANN_FLUX_ROE);
}

CEED_QFUNCTION(SWEFlux_HydroRecon_HLLC)(void *ctx, CeedInt Q, const CeedScalar *const in[], CeedScalar *const out[]) {
  return SWEFlux_HydroRecon(ctx, Q, in, out, RIEMANN_FLUX_HLLC);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop

#endif
