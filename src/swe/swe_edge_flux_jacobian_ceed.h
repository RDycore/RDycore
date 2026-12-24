#ifndef SWE_EDGE_FLUX_JACOBIAN_CEED_H
#define SWE_EDGE_FLUX_JACOBIAN_CEED_H

// Analytic Jacobians of the interior-edge fluxes of the three Roe-type flux
// schemes, written in a common two-flux form: an edge contributes
//
//   cell_L += w_L G_L(U_L, U_R),   cell_R += w_R G_R(U_L, U_R),
//
// with w_L = -L/A_L and w_R = L/A_R. Plain Roe has G_L = G_R = F; hydrostatic
// reconstruction (HR) adds a different pressure correction to each side; the
// augmented Roe solver has G_L = F_n(U_L) + D^- and G_R = F_n(U_R) - D^+. The
// four 3x3 Jacobian blocks of an edge are
//
//   J[0] = dG_L/dU_L,  J[1] = dG_L/dU_R,  J[2] = dG_R/dU_L,  J[3] = dG_R/dU_R.
//
// Each function is the exact derivative of the corresponding residual kernel
// as coded (forward-mode chain rule with SWEDual, derivative of the active
// branch at non-differentiable points). Shared by the PETSc and CEED backends;
// GPU-JIT safe.

#include "swe_augmented_roe_flux_ceed.h"
#include "swe_hllc_flux_jacobian_ceed.h"
#include "swe_riemann_flux_type_ceed.h"
#include "swe_roe_flux_jacobian_ceed.h"

#pragma GCC diagnostic   push
#pragma GCC diagnostic   ignored "-Wimplicit-function-declaration"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wimplicit-function-declaration"

// copies the value and the left/right derivative blocks of G (3 dual components)
CEED_QFUNCTION_HELPER void SWEDualToBlocks(const SWEDual G[3], CeedScalar g[3], CeedScalar dG_dqL[3][3], CeedScalar dG_dqR[3][3]) {
  for (CeedInt i = 0; i < 3; i++) {
    g[i] = G[i].v;
    for (CeedInt j = 0; j < 3; j++) {
      dG_dqL[i][j] = G[i].d[j];
      dG_dqR[i][j] = G[i].d[3 + j];
    }
  }
}

CEED_QFUNCTION_HELPER void SWEEdgeJacobianZero(CeedScalar GL[3], CeedScalar GR[3], CeedScalar J[4][3][3]) {
  for (CeedInt i = 0; i < 3; i++) {
    GL[i] = GR[i] = 0.0;
    for (CeedInt k = 0; k < 4; k++)
      for (CeedInt j = 0; j < 3; j++) J[k][i][j] = 0.0;
  }
}

/// Plain Roe edge (well_balancing: none): G_L = G_R = F_Roe(U_L, U_R).
/// Matches SWEFlux (swe_fluxes_ceed.h) with dhv = 0.
CEED_QFUNCTION_HELPER void SWEEdgeFluxJacobian_Roe(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga, SWEState qL,
                                                   SWEState qR, CeedScalar sn, CeedScalar cn, CeedScalar GL[3], CeedScalar GR[3],
                                                   CeedScalar J[4][3][3]) {
  SWEEdgeJacobianZero(GL, GR, J);
  if (!(qL.h > tiny_h || qR.h > tiny_h)) return;
  CeedScalar amax;
  SWERiemannFluxJacobian_Roe(gravity, tiny_h, h_anuga, qL, qR, sn, cn, GL, J[0], J[1], &amax);
  for (CeedInt i = 0; i < 3; i++) {
    GR[i] = GL[i];
    for (CeedInt j = 0; j < 3; j++) {
      J[2][i][j] = J[0][i][j];
      J[3][i][j] = J[1][i][j];
    }
  }
}

/// Hydrostatic reconstruction edge (well_balancing: hydrostatic_reconstruction), matching
/// SWEFlux_HydroRecon (swe_fluxes_hydro_recon_ceed.h) and ApplyInteriorFluxHR (swe_petsc.c):
///   h*_K = max(0, h_K + z_K - max(z_L, z_R))   (K = L, R)
///   F    = F_Riemann(h*_L, u_L, v_L; h*_R, u_R, v_R)   (cell velocities, blended over the dry band h_wet)
///   G_K  = F + (g/2)(h_K^2 - h*_K^2) (0, cn, sn)
/// F_Riemann is the HLLC flux for flux_type = RIEMANN_FLUX_HLLC and the Roe flux otherwise.
CEED_QFUNCTION_HELPER void SWEEdgeFluxJacobian_HydroRecon(RiemannFluxType flux_type, const CeedScalar gravity, const CeedScalar tiny_h,
                                                          const CeedScalar h_anuga, SWEState qL, SWEState qR, CeedScalar zL, CeedScalar zR,
                                                          CeedScalar sn, CeedScalar cn, CeedScalar h_wet, CeedScalar GL[3], CeedScalar GR[3],
                                                          CeedScalar J[4][3][3]) {
  SWEEdgeJacobianZero(GL, GR, J);
  if (!(qL.h > tiny_h || qR.h > tiny_h)) return;

  const SWEDual hl = SWEDualVar(qL.h, 0), hul = SWEDualVar(qL.hu, 1), hvl = SWEDualVar(qL.hv, 2);
  const SWEDual hr = SWEDualVar(qR.h, 3), hur = SWEDualVar(qR.hu, 4), hvr = SWEDualVar(qR.hv, 5);

  // reconstructed depths and velocity-preserving momenta
  const CeedScalar z_max  = fmax(zL, zR);
  const SWEDual    hL_rec = SWEDualMax0(SWEDualAdd(hl, SWEDualConst(zL - z_max)));
  const SWEDual    hR_rec = SWEDualMax0(SWEDualAdd(hr, SWEDualConst(zR - z_max)));
  const SWEDual    uL = SWEDualVelocity(hl, hul, tiny_h, h_anuga), vL = SWEDualVelocity(hl, hvl, tiny_h, h_anuga);
  const SWEDual    uR = SWEDualVelocity(hr, hur, tiny_h, h_anuga), vR = SWEDualVelocity(hr, hvr, tiny_h, h_anuga);

  // Riemann flux of the reconstructed states; with a dry band (h_wet > tiny_h) a side whose h* lies below
  // h_wet is blended with its zero-depth counterpart (SWEHydroReconRiemannFlux,
  // ComputeSWEFluxBlendedPointwise), and the wetness weights w(h*) carry their derivatives
  // (dh*/dh = 1 inside the band)
  SWEDual F[3] = {SWEDualConst(0.0), SWEDualConst(0.0), SWEDualConst(0.0)};
  SWEDual wl = SWEDualConst(1.0), wr = SWEDualConst(1.0);
  if (h_wet > tiny_h) {
    CeedScalar dwl, dwr;
    wl.v = SWEAugmentedRoeWetness(hL_rec.v, tiny_h, h_wet, &dwl);
    wr.v = SWEAugmentedRoeWetness(hR_rec.v, tiny_h, h_wet, &dwr);
    for (CeedInt k = 0; k < SWE_JAC_NDIR; k++) {
      wl.d[k] = dwl * hL_rec.d[k];
      wr.d[k] = dwr * hR_rec.d[k];
    }
  }
  const SWEDual zero = SWEDualConst(0.0);
  for (CeedInt a = 0; a < 2; a++) {    // a = 0: left as it is, a = 1: left with zero depth
    for (CeedInt b = 0; b < 2; b++) {  // b = 0: right as it is, b = 1: right with zero depth
      const SWEDual weight = SWEDualMul(a ? SWEDualSub(SWEDualConst(1.0), wl) : wl, b ? SWEDualSub(SWEDualConst(1.0), wr) : wr);
      if ((a && b) || weight.v == 0.0) continue;  // smoothstep: w' = 0 wherever w is 0 or 1
      // a side with zero depth keeps its velocity (the Riemann solver uses it even at h = 0)
      const SWEDual h_l = a ? zero : hL_rec, u_l = uL, v_l = vL;
      const SWEDual h_r = b ? zero : hR_rec, u_r = uR, v_r = vR;
      if (!(h_l.v > tiny_h || h_r.v > tiny_h)) continue;
      SWEDual    Fab[3];
      CeedScalar amax;
      SWEDualRiemannFluxPrimitive(flux_type, gravity, h_l, u_l, v_l, h_r, u_r, v_r, sn, cn, Fab, &amax);
      for (CeedInt j = 0; j < 3; j++) F[j] = SWEDualAdd(F[j], SWEDualMul(weight, Fab[j]));
    }
  }

  // hydrostatic pressure corrections, one per side
  const SWEDual corr_L = SWEDualScale(0.5 * gravity, SWEDualSub(SWEDualMul(hl, hl), SWEDualMul(hL_rec, hL_rec)));
  const SWEDual corr_R = SWEDualScale(0.5 * gravity, SWEDualSub(SWEDualMul(hr, hr), SWEDualMul(hR_rec, hR_rec)));

  SWEDual G_L[3], G_R[3];
  G_L[0] = F[0];
  G_L[1] = SWEDualAdd(F[1], SWEDualScale(cn, corr_L));
  G_L[2] = SWEDualAdd(F[2], SWEDualScale(sn, corr_L));
  G_R[0] = F[0];
  G_R[1] = SWEDualAdd(F[1], SWEDualScale(cn, corr_R));
  G_R[2] = SWEDualAdd(F[2], SWEDualScale(sn, corr_R));
  SWEDualToBlocks(G_L, GL, J[0], J[1]);
  SWEDualToBlocks(G_R, GR, J[2], J[3]);
}

// zeroes a dual whose value is below the augmented Roe round-off threshold (the kernel
// sets such values to exactly zero, so their derivative is zero too)
CEED_QFUNCTION_HELPER SWEDual SWEDualRoundoff(SWEDual a) { return (fabs(a.v) < AUGMENTED_ROE_ROUNDOFF_CEED) ? SWEDualConst(0.0) : a; }

// dual-number twin of SWEAugmentedRoeSmoothstep: 3 s^2 - 2 s^3 of s clipped to [0, 1]
CEED_QFUNCTION_HELPER SWEDual SWEDualSmoothstep(SWEDual s) {
  if (s.v <= 0.0) return SWEDualConst(0.0);
  if (s.v >= 1.0) return SWEDualConst(1.0);
  SWEDual r = SWEDualScale(6.0 * s.v * (1.0 - s.v), s);
  r.v       = s.v * s.v * (3.0 - 2.0 * s.v);
  return r;
}

/// Augmented Roe edge (well_balancing: augmented_roe), matching SWERiemannFlux_AugmentedRoe and
/// SWEAugmentedRoeFluctuations (swe_augmented_roe_flux_ceed.h) line by line:
///   G_L = F_n(U_L) + D^-,  G_R = F_n(U_R) - D^+  (mass components identical)
///   D^- = sum_{lambda_k <= 0} (lambda_k alpha_k - beta_k) r_k + entropy-fix terms, D^+ likewise.
/// positivity = 2 applies the dt-free bed-source clamp lambda_1 h* <= beta <= lambda_3 h*
/// (differentiated on its active branch); SERGHEI's dt clamp (positivity = 1) is explicit-only and is
/// not differentiated here. sonic_band > 0 blends the wave-sign switches as in
/// SWEAugmentedRoeFluctuations; the blending weights are duals.
/// Dual-number augmented Roe edge fluxes G_L, G_R (derivatives with respect to U_L, U_R). A side
/// with dry_l (dry_r) set is evaluated as an exactly dry state, with zero derivatives.
CEED_QFUNCTION_HELPER void SWEDualAugmentedRoeEdge(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga, SWEState qL,
                                                   SWEState qR, CeedInt dry_l, CeedInt dry_r, CeedScalar zl, CeedScalar zr, CeedScalar sn,
                                                   CeedScalar cn, CeedInt positivity, CeedScalar sonic_band, SWEDual G_L[3], SWEDual G_R[3]) {
  for (CeedInt j = 0; j < 3; j++) G_L[j] = G_R[j] = SWEDualConst(0.0);
  const int wet_l = !dry_l && qL.h > tiny_h, wet_r = !dry_r && qR.h > tiny_h;
  if (!wet_l && !wet_r) return;

  const CeedScalar tol = tiny_h, nx = cn, ny = sn, sqrt_gravity = sqrt(gravity);

  // depths at or below tiny_h are exactly dry; ANUGA-regularized velocities
  const SWEDual hl = wet_l ? SWEDualVar(qL.h, 0) : SWEDualConst(0.0);
  const SWEDual hr = wet_r ? SWEDualVar(qR.h, 3) : SWEDualConst(0.0);
  const SWEDual ul = SWEDualVelocity(hl, SWEDualVar(qL.hu, 1), tiny_h, h_anuga), vl = SWEDualVelocity(hl, SWEDualVar(qL.hv, 2), tiny_h, h_anuga);
  const SWEDual ur = SWEDualVelocity(hr, SWEDualVar(qR.hu, 4), tiny_h, h_anuga), vr = SWEDualVelocity(hr, SWEDualVar(qR.hv, 5), tiny_h, h_anuga);

  // Roe averages
  const SWEDual sl     = SWEDualSqrt(hl);
  const SWEDual sr     = SWEDualSqrt(hr);
  const SWEDual htilde = SWEDualScale(0.5, SWEDualAdd(hl, hr));
  const SWEDual ssum   = SWEDualAdd(sl, sr);
  const SWEDual utilde = SWEDualDiv(SWEDualAdd(SWEDualMul(sl, ul), SWEDualMul(sr, ur)), ssum);
  const SWEDual vtilde = SWEDualDiv(SWEDualAdd(SWEDualMul(sl, vl), SWEDualMul(sr, vr)), ssum);
  const SWEDual ctilde = SWEDualSqrt(SWEDualScale(gravity, htilde));
  const SWEDual un     = SWEDualAdd(SWEDualScale(nx, utilde), SWEDualScale(ny, vtilde));
  const SWEDual band   = SWEDualScale(sonic_band, ctilde);

  // eigenvalues and Harten-Hyman entropy fix
  SWEDual       lambda[3]  = {SWEDualSub(un, ctilde), un, SWEDualAdd(un, ctilde)};
  SWEDual       lambdaE[3] = {SWEDualConst(0.0), SWEDualConst(0.0), SWEDualConst(0.0)};
  const SWEDual unl        = SWEDualAdd(SWEDualScale(nx, ul), SWEDualScale(ny, vl));
  const SWEDual unr        = SWEDualAdd(SWEDualScale(nx, ur), SWEDualScale(ny, vr));
  {
    const SWEDual e1 = SWEDualSub(unl, SWEDualScale(sqrt_gravity, sl));
    const SWEDual e2 = SWEDualSub(unr, SWEDualScale(sqrt_gravity, sr));
    if (e1.v < 0.0 && e2.v > 0.0) {
      SWEDual lambda_new = SWEDualDiv(SWEDualMul(e1, SWEDualSub(e2, lambda[0])), SWEDualSub(e2, e1));
      if (band.v > 0.0) {
        const SWEDual phi = SWEDualSmoothstep(SWEDualDiv(SWEDualScale(-1.0, e1), band));
        lambda_new        = SWEDualAdd(lambda[0], SWEDualMul(phi, SWEDualSub(lambda_new, lambda[0])));
      }
      lambdaE[0] = SWEDualSub(lambda[0], lambda_new);
      lambda[0]  = lambda_new;
    }
  }
  {
    const SWEDual e1 = SWEDualAdd(unl, SWEDualScale(sqrt_gravity, sl));
    const SWEDual e2 = SWEDualAdd(unr, SWEDualScale(sqrt_gravity, sr));
    if (e1.v < 0.0 && e2.v > 0.0) {
      SWEDual lambda_new = SWEDualDiv(SWEDualMul(e2, SWEDualSub(lambda[2], e1)), SWEDualSub(e2, e1));
      if (band.v > 0.0) {
        const SWEDual phi = SWEDualSmoothstep(SWEDualDiv(e2, band));
        lambda_new        = SWEDualAdd(lambda[2], SWEDualMul(phi, SWEDualSub(lambda_new, lambda[2])));
      }
      lambdaE[2] = SWEDualSub(lambda[2], lambda_new);
      lambda[2]  = lambda_new;
    }
  }

  // right eigenvectors (row k is the k-th eigenvector)
  const SWEDual eigv[3][3] = {
      {SWEDualConst(1.0), SWEDualSub(utilde, SWEDualScale(nx,   ctilde)),        SWEDualSub(vtilde, SWEDualScale(ny, ctilde))},
      {SWEDualConst(0.0), SWEDualScale(-ny,  ctilde),           SWEDualScale(nx, ctilde)          },
      {SWEDualConst(1.0),  SWEDualAdd(utilde,           SWEDualScale(nx, ctilde)), SWEDualAdd(vtilde,          SWEDualScale(ny,                ctilde))       },
  };

  // wave strengths
  const SWEDual dh  = SWEDualSub(hr, hl);
  const SWEDual dqx = SWEDualSub(SWEDualMul(hr, ur), SWEDualMul(hl, ul));
  const SWEDual dqy = SWEDualSub(SWEDualMul(hr, vr), SWEDualMul(hl, vl));
  const SWEDual dqn = SWEDualSub(SWEDualAdd(SWEDualScale(nx, dqx), SWEDualScale(ny, dqy)), SWEDualMul(un, dh));
  SWEDual       alpha[3];
  alpha[0] = SWEDualScale(0.5, SWEDualSub(dh, SWEDualDiv(dqn, ctilde)));
  alpha[1] = SWEDualDiv(
      SWEDualSub(SWEDualScale(nx, SWEDualSub(dqy, SWEDualMul(vtilde, dh))), SWEDualScale(ny, SWEDualSub(dqx, SWEDualMul(utilde, dh)))), ctilde);
  alpha[2] = SWEDualScale(0.5, SWEDualAdd(dh, SWEDualDiv(dqn, ctilde)));

  // bed-source wave strength, clipped where the water lies below a step
  const CeedScalar dz  = zr - zl;
  SWEDual          dzp = SWEDualConst(dz), hp;
  if (dz >= 0.0) {
    hp = hl;
    if (zl + hl.v < zr) dzp = hl;
  } else {
    hp = hr;
    if (zr + hr.v < zl) dzp = SWEDualScale(-1.0, hr);
  }
  // beta_b = 0.5 / c~ * g * (hp - 0.5 |dzp|) * dzp
  SWEDual beta_b = SWEDualScale(0.5 * gravity, SWEDualDiv(SWEDualMul(SWEDualSub(hp, SWEDualScale(0.5, SWEDualAbs(dzp))), dzp), ctilde));

  // sign weights theta_k (share of wave k = 1, 3 sent right) and the weight of the clamp's h* > 0 gate
  const SWEDual    hstar_d = SWEDualAdd(hl, alpha[0]);
  const CeedScalar hstar   = hstar_d.v;
  SWEDual          theta[3];
  for (CeedInt k = 0; k < 3; k += 2) {
    if (band.v > 0.0) {
      theta[k] = SWEDualSmoothstep(SWEDualDiv(SWEDualAdd(lambda[k], band), SWEDualScale(2.0, band)));
    } else {
      theta[k] = SWEDualConst((lambda[k].v > 0.0) ? 1.0 : 0.0);
    }
  }
  SWEDual w_star = SWEDualConst((hstar > 0.0) ? 1.0 : 0.0);
  if (band.v > 0.0 && hstar <= 0.0) {
    w_star = SWEDualSmoothstep(SWEDualAdd(SWEDualConst(1.0), SWEDualDiv(hstar_d, SWEDualScale(sonic_band, htilde))));
  }

  const CeedScalar eig_lo = AUGMENTED_ROE_EIG_EPS_CEED * ctilde.v;
  SWEDual          dm[3], dp[3];
  for (CeedInt j = 0; j < 3; j++) dm[j] = dp[j] = SWEDualConst(0.0);
  for (CeedInt s0 = 0; s0 < 2; s0++) {
    const SWEDual w0 = s0 ? theta[0] : SWEDualSub(SWEDualConst(1.0), theta[0]);
    if (w0.v == 0.0) continue;
    for (CeedInt s2 = 0; s2 < 2; s2++) {
      const SWEDual wt = SWEDualMul(w0, s2 ? theta[2] : SWEDualSub(SWEDualConst(1.0), theta[2]));
      if (wt.v == 0.0) continue;

      // dt-free wet-wet subcritical clamp: lambda_1 h* <= beta <= lambda_3 h*, with h* = h_L + alpha_1
      // (with a sonic band, the speeds are max(-lambda_1, 0) and max(lambda_3, 0))
      SWEDual beta_c = beta_b;
      if (positivity == 2 && !s0 && s2 && w_star.v > 0.0 && hl.v > 0.0 && hr.v > 0.0) {
        // lo = alpha_1 lambda_1 - h_L cl, hi = -alpha_3 lambda_3 + h_R cr with cl = -lambda_1, cr = lambda_3
        // (= lambda_1 h*, lambda_3 h*); with a sonic band cl = max(-lambda_1, 0), cr = max(lambda_3, 0)
        int     apply;
        SWEDual cl = SWEDualScale(-1.0, lambda[0]), cr = lambda[2];
        if (band.v > 0.0) {
          cl    = SWEDualMax0(cl);
          cr    = SWEDualMax0(cr);
          apply = 1;
        } else {
          apply = (lambda[0].v * lambda[2].v < 0.0 && cl.v > 0.0 && cr.v > 0.0);
        }
        if (apply) {
          const SWEDual lo = SWEDualSub(SWEDualMul(alpha[0], lambda[0]), SWEDualMul(hl, cl));
          const SWEDual hi = SWEDualAdd(SWEDualScale(-1.0, SWEDualMul(alpha[2], lambda[2])), SWEDualMul(hr, cr));
          SWEDual       bc = beta_b;
          if (bc.v < lo.v) bc = lo;
          if (bc.v > hi.v) bc = hi;
          beta_c = (w_star.v == 1.0) ? bc : SWEDualAdd(SWEDualMul(w_star, bc), SWEDualMul(SWEDualSub(SWEDualConst(1.0), w_star), beta_b));
        }
      }
      const SWEDual beta[3] = {beta_c, SWEDualConst(0.0), SWEDualScale(-1.0, beta_c)};

      // intermediate depths, guarding against vanishing eigenvalues (branch selection on values)
      const int l1_neg = (fabs(lambda[0].v) > eig_lo) && (hstar - beta[0].v / lambda[0].v < -tol);
      const int l2_neg = (fabs(lambda[2].v) > eig_lo) && (hstar + beta[2].v / lambda[2].v < -tol);

      if (l2_neg && hr.v < tol) {
        const SWEDual w = SWEDualAdd(SWEDualSub(SWEDualMul(lambda[0], alpha[0]), beta[0]), SWEDualSub(SWEDualMul(lambda[2], alpha[2]), beta[2]));
        dm[0]           = SWEDualAdd(dm[0], SWEDualMul(wt, w));
      } else if (l1_neg && hl.v < tol) {
        const SWEDual w = SWEDualAdd(SWEDualSub(SWEDualMul(lambda[0], alpha[0]), beta[0]), SWEDualSub(SWEDualMul(lambda[2], alpha[2]), beta[2]));
        dp[0]           = SWEDualAdd(dp[0], SWEDualMul(wt, w));
      } else {
        for (CeedInt k = 0; k < 3; k++) {
          const SWEDual w     = SWEDualMul(wt, SWEDualSub(SWEDualMul(lambda[k], alpha[k]), beta[k]));
          const int     right = (k == 0) ? s0 : ((k == 2) ? s2 : (lambda[1].v > 0.0));
          if (right) {
            for (CeedInt j = 0; j < 3; j++) dp[j] = SWEDualAdd(dp[j], SWEDualMul(w, eigv[k][j]));
          } else {
            for (CeedInt j = 0; j < 3; j++) dm[j] = SWEDualAdd(dm[j], SWEDualMul(w, eigv[k][j]));
          }
        }
      }
    }
  }

  // entropy-fix contributions (no source term)
  for (CeedInt k = 0; k < 3; k++) {
    const SWEDual w = SWEDualMul(lambdaE[k], alpha[k]);
    if (lambdaE[k].v > 0.0) {
      for (CeedInt j = 0; j < 3; j++) dp[j] = SWEDualAdd(dp[j], SWEDualMul(w, eigv[k][j]));
    } else {
      for (CeedInt j = 0; j < 3; j++) dm[j] = SWEDualAdd(dm[j], SWEDualMul(w, eigv[k][j]));
    }
  }
  for (CeedInt j = 0; j < 3; j++) {
    dm[j] = SWEDualRoundoff(dm[j]);
    dp[j] = SWEDualRoundoff(dp[j]);
  }

  // left and right fluxes
  const SWEDual pl = SWEDualScale(0.5 * gravity, SWEDualMul(hl, hl));
  const SWEDual pr = SWEDualScale(0.5 * gravity, SWEDualMul(hr, hr));
  G_L[0]           = SWEDualRoundoff(SWEDualAdd(SWEDualMul(hl, unl), dm[0]));
  G_L[1]           = SWEDualAdd(SWEDualAdd(SWEDualMul(SWEDualMul(hl, ul), unl), SWEDualScale(cn, pl)), dm[1]);
  G_L[2]           = SWEDualAdd(SWEDualAdd(SWEDualMul(SWEDualMul(hl, vl), unl), SWEDualScale(sn, pl)), dm[2]);
  G_R[0]           = G_L[0];
  G_R[1]           = SWEDualSub(SWEDualAdd(SWEDualMul(SWEDualMul(hr, ur), unr), SWEDualScale(cn, pr)), dp[1]);
  G_R[2]           = SWEDualSub(SWEDualAdd(SWEDualMul(SWEDualMul(hr, vr), unr), SWEDualScale(sn, pr)), dp[2]);
}

/// Augmented Roe edge (well_balancing: augmented_roe) with the continuous dry switch of
/// SWERiemannFlux_AugmentedRoeBlended: G = sum over (left, right) in {as is, dry}^2 of
/// w_L^(a) w_R^(b) G(a, b), with w^(as is) = w(h), w^(dry) = 1 - w(h). The weights are duals
/// (dw/dh from the smoothstep), so the Jacobian includes w'(h) (G(as is) - G(dry)). For
/// h_wet <= tiny_h this is the plain augmented Roe edge.
CEED_QFUNCTION_HELPER void SWEEdgeFluxJacobian_AugmentedRoe(const CeedScalar gravity, const CeedScalar tiny_h, const CeedScalar h_anuga, SWEState qL,
                                                            SWEState qR, CeedScalar zl, CeedScalar zr, CeedScalar sn, CeedScalar cn,
                                                            CeedInt positivity, CeedScalar sonic_band, CeedScalar h_wet, CeedScalar GL[3],
                                                            CeedScalar GR[3], CeedScalar J[4][3][3]) {
  SWEEdgeJacobianZero(GL, GR, J);
  if (!(qL.h > tiny_h || qR.h > tiny_h)) return;

  SWEDual G_L[3], G_R[3];
  if (!(h_wet > tiny_h)) {
    SWEDualAugmentedRoeEdge(gravity, tiny_h, h_anuga, qL, qR, 0, 0, zl, zr, sn, cn, positivity, sonic_band, G_L, G_R);
  } else {
    CeedScalar dwl, dwr;
    SWEDual    wl = SWEDualConst(SWEAugmentedRoeWetness(qL.h, tiny_h, h_wet, &dwl));
    SWEDual    wr = SWEDualConst(SWEAugmentedRoeWetness(qR.h, tiny_h, h_wet, &dwr));
    wl.d[0]       = dwl;
    wr.d[3]       = dwr;
    for (CeedInt j = 0; j < 3; j++) G_L[j] = G_R[j] = SWEDualConst(0.0);
    for (CeedInt a = 0; a < 2; a++) {
      const SWEDual weight_l = a ? SWEDualSub(SWEDualConst(1.0), wl) : wl;
      if (weight_l.v == 0.0 && dwl == 0.0) continue;
      for (CeedInt b = 0; b < 2; b++) {
        if (a && b) continue;
        const SWEDual weight = SWEDualMul(weight_l, b ? SWEDualSub(SWEDualConst(1.0), wr) : wr);
        if (weight.v == 0.0 && dwl == 0.0 && dwr == 0.0) continue;
        SWEDual gl[3], gr[3];
        SWEDualAugmentedRoeEdge(gravity, tiny_h, h_anuga, qL, qR, a, b, zl, zr, sn, cn, positivity, sonic_band, gl, gr);
        for (CeedInt j = 0; j < 3; j++) {
          G_L[j] = SWEDualAdd(G_L[j], SWEDualMul(weight, gl[j]));
          G_R[j] = SWEDualAdd(G_R[j], SWEDualMul(weight, gr[j]));
        }
      }
    }
  }
  SWEDualToBlocks(G_L, GL, J[0], J[1]);
  SWEDualToBlocks(G_R, GR, J[2], J[3]);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop

#endif
