#ifndef SWE_HLLC_FLUX_JACOBIAN_CEED_H
#define SWE_HLLC_FLUX_JACOBIAN_CEED_H

// Analytic Jacobian of the HLLC flux computed by SWERiemannFlux_HLLC (swe_hllc_flux_ceed.h):
// the exact derivative of the flux as coded, carried out with dual numbers as for the Roe flux
// (swe_roe_flux_jacobian_ceed.h). At the switches of the wave speeds and of the upwind side the
// derivative of the active branch is used. Also dispatches between the Roe and HLLC Jacobians.
// Shared by the PETSc and CEED backends; GPU-JIT safe.

#include "swe_riemann_flux_type_ceed.h"
#include "swe_roe_flux_jacobian_ceed.h"

#pragma GCC diagnostic   push
#pragma GCC diagnostic   ignored "-Wimplicit-function-declaration"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wimplicit-function-declaration"

/// Dual-number twin of SWERiemannFlux_HLLCPrimitive.
CEED_QFUNCTION_HELPER void SWEDualHLLCFluxPrimitive(const CeedScalar gravity, SWEDual hl, SWEDual ul, SWEDual vl, SWEDual hr, SWEDual ur, SWEDual vr,
                                                    CeedScalar sn, CeedScalar cn, SWEDual F[3], CeedScalar *amax) {
  // normal and tangential velocities, and outer wave speeds
  const SWEDual unl = SWEDualAdd(SWEDualScale(cn, ul), SWEDualScale(sn, vl)), utl = SWEDualSub(SWEDualScale(cn, vl), SWEDualScale(sn, ul));
  const SWEDual unr = SWEDualAdd(SWEDualScale(cn, ur), SWEDualScale(sn, vr)), utr = SWEDualSub(SWEDualScale(cn, vr), SWEDualScale(sn, ur));
  const SWEDual cl = SWEDualSqrt(SWEDualScale(gravity, hl)), cr = SWEDualSqrt(SWEDualScale(gravity, hr));
  const SWEDual SLl = SWEDualSub(unl, cl), SLr = SWEDualSub(unr, cr);
  const SWEDual SRl = SWEDualAdd(unl, cl), SRr = SWEDualAdd(unr, cr);
  const SWEDual SL = (SLl.v < SLr.v) ? SLl : SLr, SR = (SRl.v > SRr.v) ? SRl : SRr;

  // upwind side of the contact wave
  const SWEDual pl = SWEDualScale(0.5 * gravity, SWEDualMul(hl, hl)), pr = SWEDualScale(0.5 * gravity, SWEDualMul(hr, hr));
  SWEDual       Sm = SWEDualConst(0.0);
  CeedInt       left;
  const CeedInt star = SL.v < 0.0 && SR.v > 0.0;
  const SWEDual ql = SWEDualMul(hl, SWEDualSub(SL, unl)), qr = SWEDualMul(hr, SWEDualSub(SR, unr));
  if (star) {
    const SWEDual num = SWEDualAdd(SWEDualSub(pr, pl), SWEDualSub(SWEDualMul(ql, unl), SWEDualMul(qr, unr)));
    Sm                = SWEDualDiv(num, SWEDualSub(ql, qr));
    left              = Sm.v >= 0.0;
  } else {
    left = SL.v >= 0.0;
  }
  const SWEDual h = left ? hl : hr, un = left ? unl : unr, ut = left ? utl : utr, p = left ? pl : pr;

  // normal, tangential components of the flux
  const SWEDual hun = SWEDualMul(h, un);
  SWEDual       f0 = hun, fn = SWEDualAdd(SWEDualMul(hun, un), p), ft = SWEDualMul(hun, ut);
  if (star) {
    const SWEDual S = left ? SL : SR, hs = SWEDualDiv(left ? ql : qr, SWEDualSub(S, Sm));
    const SWEDual Sdh = SWEDualMul(S, SWEDualSub(hs, h));
    f0                = SWEDualAdd(f0, Sdh);
    fn                = SWEDualAdd(fn, SWEDualMul(S, SWEDualSub(SWEDualMul(hs, Sm), hun)));
    ft                = SWEDualAdd(ft, SWEDualMul(Sdh, ut));
  }

  F[0]  = f0;
  F[1]  = SWEDualSub(SWEDualScale(cn, fn), SWEDualScale(sn, ft));
  F[2]  = SWEDualAdd(SWEDualScale(sn, fn), SWEDualScale(cn, ft));
  *amax = fmax(fabs(SL.v), fabs(SR.v));
}

/// Dual-number Riemann flux for given depths and velocities: HLLC for RIEMANN_FLUX_HLLC, Roe otherwise.
CEED_QFUNCTION_HELPER void SWEDualRiemannFluxPrimitive(RiemannFluxType flux_type, const CeedScalar gravity, SWEDual hl, SWEDual ul, SWEDual vl,
                                                       SWEDual hr, SWEDual ur, SWEDual vr, CeedScalar sn, CeedScalar cn, SWEDual F[3],
                                                       CeedScalar *amax) {
  if (flux_type == RIEMANN_FLUX_HLLC) SWEDualHLLCFluxPrimitive(gravity, hl, ul, vl, hr, ur, vr, sn, cn, F, amax);
  else SWEDualRoeFluxPrimitive(gravity, hl, ul, vl, hr, ur, vr, sn, cn, F, amax);
}

/// Computes the flux of SWERiemannFlux_HLLC (RIEMANN_FLUX_HLLC) or SWERiemannFlux_Roe (otherwise) and
/// its Jacobians with respect to the left and right conservative states; see SWERiemannFluxJacobian_Roe
/// for the remaining arguments.
CEED_QFUNCTION_HELPER void SWERiemannFluxJacobian(RiemannFluxType flux_type, const CeedScalar gravity, const CeedScalar tiny_h,
                                                  const CeedScalar h_anuga, SWEState qL, SWEState qR, CeedScalar sn, CeedScalar cn,
                                                  CeedScalar flux[3], CeedScalar dF_dqL[3][3], CeedScalar dF_dqR[3][3], CeedScalar *amax) {
  const SWEDual hl = SWEDualVar(qL.h, 0), hr = SWEDualVar(qR.h, 3);
  const SWEDual ul = SWEDualVelocity(hl, SWEDualVar(qL.hu, 1), tiny_h, h_anuga), vl = SWEDualVelocity(hl, SWEDualVar(qL.hv, 2), tiny_h, h_anuga);
  const SWEDual ur = SWEDualVelocity(hr, SWEDualVar(qR.hu, 4), tiny_h, h_anuga), vr = SWEDualVelocity(hr, SWEDualVar(qR.hv, 5), tiny_h, h_anuga);
  SWEDual       F[3];
  SWEDualRiemannFluxPrimitive(flux_type, gravity, hl, ul, vl, hr, ur, vr, sn, cn, F, amax);
  for (CeedInt i = 0; i < 3; i++) {
    flux[i] = F[i].v;
    for (CeedInt j = 0; j < 3; j++) {
      dF_dqL[i][j] = F[i].d[j];
      dF_dqR[i][j] = F[i].d[3 + j];
    }
  }
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop

#endif
