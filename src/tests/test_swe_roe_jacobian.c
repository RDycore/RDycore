// Unit tests for the analytic Jacobians used by the fully implicit SWE solver:
//   - SWERiemannFluxJacobian_Roe (src/swe/swe_roe_flux_jacobian_ceed.h)
//   - SWERiemannFluxJacobian with the HLLC flux (src/swe/swe_hllc_flux_jacobian_ceed.h), checked
//     against SWERiemannFlux_HLLC and the HLLC boundary Q-functions
//   - SWEEdgeFluxJacobian_HydroRecon / _AugmentedRoe (src/swe/swe_edge_flux_jacobian_ceed.h),
//     checked against the residual Q-functions SWEFlux_HydroRecon_Roe / _HLLC / SWEFlux_AugmentedRoe
//   - SWESourceJacobian, SWEReflectingStateJacobian, SWECriticalOutflowStateJacobian
//     (src/swe/swe_sources_jacobian_ceed.h)
// The references are (a) the residual kernels themselves (flux values must match
// SWERiemannFlux_Roe exactly), (b) central finite differences of those kernels on
// states away from the non-smooth points of the Roe flux, and (c) the closed-form
// physical flux Jacobian of paper Section 6.1 in the consistent case U_L = U_R.
// See https://cmocka.org for details about the CMocka testing framework.

#include <math.h>
#include <rdycore.h>

#ifndef Square
#define Square(x) ((x) * (x))
#endif
#ifndef SafeDiv
#define SafeDiv(a, b, c, tiny) ((c) > (tiny) ? (a) / (b) : 0.0)
#endif

#include "../swe/swe_types_ceed.h"
// clang-format off
#include "../swe/swe_roe_flux_ceed.h"
// clang-format on
#include "../swe/swe_edge_flux_jacobian_ceed.h"
#include "../swe/swe_fluxes_augmented_roe_ceed.h"
#include "../swe/swe_fluxes_ceed.h"
#include "../swe/swe_fluxes_hydro_recon_ceed.h"
#include "../swe/swe_jacobian_ceed.h"
#include "../swe/swe_roe_flux_petsc.h"
#include "../swe/swe_sources_jacobian_ceed.h"
#include "rdycore_tests.h"

static const PetscReal G      = 9.806;
static const PetscReal TINY_H = 1e-7;

// deterministic pseudo-random numbers in [0, 1)
static unsigned long long rng_state = 12345ULL;
static PetscReal          Rand01(void) {
           rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
           return (PetscReal)((rng_state >> 11) * (1.0 / 9007199254740992.0));
}
static PetscReal RandRange(PetscReal a, PetscReal b) { return a + (b - a) * Rand01(); }

static void SetComp(SWEState *q, PetscInt k, PetscReal val) {
  if (k == 0) q->h = val;
  else if (k == 1) q->hu = val;
  else q->hv = val;
}
static PetscReal GetComp(SWEState q, PetscInt k) { return (k == 0) ? q.h : ((k == 1) ? q.hu : q.hv); }

static void RoeFlux(PetscReal h_anuga, SWEState qL, SWEState qR, PetscReal sn, PetscReal cn, PetscReal flux[3]) {
  PetscReal amax;
  SWERiemannFlux_Roe(G, TINY_H, h_anuga, qL, qR, sn, cn, 0.0, flux, &amax);
}

// Checks one column of the flux Jacobian (derivative w.r.t. component k of side
// 0=left/1=right) against central differences. Columns whose one-sided differences
// disagree (a kink of |.|, max(0,.) or the entropy fix lies inside the stencil) are
// skipped; returns 1 if the column was checked, 0 if skipped.
static int CheckFluxColumn(PetscReal h_anuga, SWEState qL, SWEState qR, PetscReal sn, PetscReal cn, PetscInt side, PetscInt k, PetscReal dF[3][3]) {
  SWEState  q   = side ? qR : qL;
  PetscReal x   = GetComp(q, k);
  PetscReal eps = 1e-6 * fmax(1.0, fabs(x)) * (k == 0 ? fmax(q.h, 1e-3) : 1.0);
  PetscReal fp[3], fm[3], f0[3];

  SWEState qp = q, qm = q;
  SetComp(&qp, k, x + eps);
  SetComp(&qm, k, x - eps);
  RoeFlux(h_anuga, side ? qL : qp, side ? qp : qR, sn, cn, fp);
  RoeFlux(h_anuga, side ? qL : qm, side ? qm : qR, sn, cn, fm);
  RoeFlux(h_anuga, qL, qR, sn, cn, f0);

  for (PetscInt i = 0; i < 3; i++) {
    PetscReal fwd = (fp[i] - f0[i]) / eps, bwd = (f0[i] - fm[i]) / eps;
    if (fabs(fwd - bwd) > 1e-4 * fmax(1.0, fabs(fwd))) return 0;  // kink inside the stencil
  }
  for (PetscInt i = 0; i < 3; i++) {
    PetscReal fd    = (fp[i] - fm[i]) / (2.0 * eps);
    PetscReal scale = fmax(1.0, fabs(fd));
    if (fabs(fd - dF[i][k]) > 1e-6 * scale) {
      print_message("flux Jacobian mismatch: side %d, row %d, col %d: analytic %.12e, FD %.12e\n", (int)side, (int)i, (int)k, dF[i][k], fd);
      fail();
    }
  }
  return 1;
}

static void RandomWetState(SWEState *q) {
  q->h  = RandRange(0.01, 3.0);
  q->hu = q->h * RandRange(-3.0, 3.0);
  q->hv = q->h * RandRange(-3.0, 3.0);
}

// the Jacobian routine returns the same flux as the residual kernel, and its
// derivatives agree with central differences of that kernel
static void TestRoeFluxJacobianVsFD(void **state) {
  PetscReal h_anugas[2] = {0.0, 0.05};
  int       checked = 0, total = 0;
  for (int a = 0; a < 2; a++) {
    for (int trial = 0; trial < 400; trial++) {
      SWEState qL, qR;
      RandomWetState(&qL);
      RandomWetState(&qR);
      if (trial % 5 == 0) {  // nearby states (smooth, small jumps)
        qR.h  = qL.h * RandRange(0.9, 1.1);
        qR.hu = qL.hu + RandRange(-0.1, 0.1);
        qR.hv = qL.hv + RandRange(-0.1, 0.1);
      }
      PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI);
      PetscReal sn = sin(theta), cn = cos(theta);

      PetscReal flux[3], flux_ref[3], dFL[3][3], dFR[3][3], amax;
      SWERiemannFluxJacobian_Roe(G, TINY_H, h_anugas[a], qL, qR, sn, cn, flux, dFL, dFR, &amax);
      RoeFlux(h_anugas[a], qL, qR, sn, cn, flux_ref);
      for (int i = 0; i < 3; i++) assert_true(fabs(flux[i] - flux_ref[i]) <= 1e-13 * fmax(1.0, fabs(flux_ref[i])));

      for (PetscInt k = 0; k < 3; k++) {
        checked += CheckFluxColumn(h_anugas[a], qL, qR, sn, cn, 0, k, dFL);
        checked += CheckFluxColumn(h_anugas[a], qL, qR, sn, cn, 1, k, dFR);
        total += 2;
      }
    }
  }
  print_message("Roe flux Jacobian: %d of %d columns checked against FD (rest straddle a kink)\n", checked, total);
  assert_true(checked > total / 2);
}

// in the consistent case U_L = U_R the dissipation vanishes to first order... but not
// its derivative; the sum dF/dU_L + dF/dU_R must equal the physical flux Jacobian of
// paper Section 6.1, because d/dU F(U, U) = dF_perp/dU for a consistent flux
static void TestRoeFluxJacobianConsistency(void **state) {
  for (int trial = 0; trial < 100; trial++) {
    SWEState q;
    RandomWetState(&q);
    PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI);
    PetscReal sn = sin(theta), cn = cos(theta);

    PetscReal flux[3], dFL[3][3], dFR[3][3], amax;
    SWERiemannFluxJacobian_Roe(G, TINY_H, 0.0, q, q, sn, cn, flux, dFL, dFR, &amax);

    PetscReal q1 = q.h, q2 = q.hu, q3 = q.hv;
    PetscReal J[3][3] = {
        {0.0,                                                                cn,                                sn                               },
        {-q2 * q2 * cn / (q1 * q1) - q2 * q3 * sn / (q1 * q1) + G * q1 * cn, 2.0 * q2 * cn / q1 + q3 * sn / q1, q2 * sn / q1                     },
        {-q2 * q3 * cn / (q1 * q1) - q3 * q3 * sn / (q1 * q1) + G * q1 * sn, q3 * cn / q1,                      q2 * cn / q1 + 2.0 * q3 * sn / q1},
    };
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        PetscReal sum = dFL[i][j] + dFR[i][j];
        if (fabs(sum - J[i][j]) > 1e-10 * fmax(1.0, fabs(J[i][j]))) {
          print_message("consistency mismatch (%d,%d): dF/dUL + dF/dUR = %.12e, paper 6.1 = %.12e\n", i, j, sum, J[i][j]);
          fail();
        }
      }
    }
  }
}

// cell source S(U) = [0, -g h zx - tbx, -g h zy - tby], friction as in SWEFullyImplicitBedFrictionRoughness
static void Source(PetscReal h_anuga, SWEState q, PetscReal zx, PetscReal zy, PetscReal n, PetscReal S[3]) {
  PetscReal tbx = 0.0, tby = 0.0;
  if (q.h > TINY_H) {
    PetscReal denom = q.h * q.h + h_anuga * h_anuga;
    PetscReal u = q.hu * q.h / denom, v = q.hv * q.h / denom;
    PetscReal tb = G * n * n * pow(q.h, -1.0 / 3.0) * sqrt(u * u + v * v) / q.h;
    tbx          = q.hu * tb;
    tby          = q.hv * tb;
  }
  S[0] = 0.0;
  S[1] = -G * q.h * zx - tbx;
  S[2] = -G * q.h * zy - tby;
}

static void TestSourceJacobianVsFD(void **state) {
  PetscReal h_anugas[2] = {0.0, 0.05};
  for (int a = 0; a < 2; a++) {
    for (int trial = 0; trial < 200; trial++) {
      SWEState q;
      RandomWetState(&q);
      PetscReal zx = RandRange(-0.1, 0.1), zy = RandRange(-0.1, 0.1), n = RandRange(0.0, 0.1);
      PetscReal dS[3][3];
      SWESourceJacobian(G, TINY_H, h_anugas[a], q, zx, zy, n, dS);
      for (PetscInt k = 0; k < 3; k++) {
        PetscReal x   = GetComp(q, k);
        PetscReal eps = 1e-7 * fmax(1.0, fabs(x));
        SWEState  qp = q, qm = q;
        SetComp(&qp, k, x + eps);
        SetComp(&qm, k, x - eps);
        PetscReal Sp[3], Sm[3];
        Source(h_anugas[a], qp, zx, zy, n, Sp);
        Source(h_anugas[a], qm, zx, zy, n, Sm);
        for (int i = 0; i < 3; i++) {
          PetscReal fd = (Sp[i] - Sm[i]) / (2.0 * eps);
          if (fabs(fd - dS[i][k]) > 1e-6 * fmax(1.0, fabs(fd))) {
            print_message("source Jacobian mismatch (%d,%d): analytic %.12e, FD %.12e\n", i, (int)k, dS[i][k], fd);
            fail();
          }
        }
      }
    }
  }

  // at rest (|q| = 0) the momentum columns of the friction Jacobian vanish
  SWEState  q0 = {1.0, 0.0, 0.0};
  PetscReal dS[3][3];
  SWESourceJacobian(G, TINY_H, 0.0, q0, 0.0, 0.0, 0.05, dS);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) assert_true(dS[i][j] == 0.0);
}

// boundary state maps U_R(U_L) and the chain rule dF/dU_L + dF/dU_R dU_R/dU_L
static void BoundaryFlux(int type, SWEState qL, PetscReal sn, PetscReal cn, PetscReal F[3]) {
  SWEState qR;
  if (type == 0) {  // reflecting
    PetscReal dum1 = sn * sn - cn * cn, dum2 = 2.0 * sn * cn;
    qR = (SWEState){qL.h, qL.hu * dum1 - qL.hv * dum2, -qL.hu * dum2 - qL.hv * dum1};
  } else {  // critical outflow
    PetscReal q = qL.hu * cn + qL.hv * sn, hR = pow(q * q / G, 1.0 / 3.0), s = sqrt(G * hR);
    qR = (SWEState){hR, hR * s * cn, hR * s * sn};
  }
  RoeFlux(0.0, qL, qR, sn, cn, F);
}

static void TestBoundaryJacobianVsFD(void **state) {
  int checked = 0;
  for (int type = 0; type < 2; type++) {
    for (int trial = 0; trial < 200; trial++) {
      SWEState  qL;
      PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI);
      PetscReal sn = sin(theta), cn = cos(theta);
      RandomWetState(&qL);
      if (type == 1) {  // outflow: flow toward the boundary (q > 0) and away from q = 0
        PetscReal q = qL.hu * cn + qL.hv * sn;
        if (q < 0.05) {
          qL.hu += (0.05 - q + RandRange(0.0, 1.0)) * cn;
          qL.hv += (0.05 - q + RandRange(0.0, 1.0)) * sn;
        }
      }
      SWEState  qR;
      PetscReal M[3][3];
      if (type == 0) {
        PetscReal dum1 = sn * sn - cn * cn, dum2 = 2.0 * sn * cn;
        qR = (SWEState){qL.h, qL.hu * dum1 - qL.hv * dum2, -qL.hu * dum2 - qL.hv * dum1};
        SWEReflectingStateJacobian(sn, cn, M);
      } else {
        PetscReal q = qL.hu * cn + qL.hv * sn, hR = pow(q * q / G, 1.0 / 3.0), s = sqrt(G * hR);
        qR = (SWEState){hR, hR * s * cn, hR * s * sn};
        SWECriticalOutflowStateJacobian(G, qL, sn, cn, M);
      }
      PetscReal flux[3], dFL[3][3], dFR[3][3], dF[3][3], amax;
      SWERiemannFluxJacobian_Roe(G, TINY_H, 0.0, qL, qR, sn, cn, flux, dFL, dFR, &amax);
      SWEBoundaryFluxTotalJacobian(dFL, dFR, M, dF);

      for (PetscInt k = 0; k < 3; k++) {
        PetscReal x   = GetComp(qL, k);
        PetscReal eps = 1e-6 * fmax(1.0, fabs(x));
        SWEState  qp = qL, qm = qL;
        SetComp(&qp, k, x + eps);
        SetComp(&qm, k, x - eps);
        PetscReal Fp[3], Fm[3], F0[3];
        BoundaryFlux(type, qp, sn, cn, Fp);
        BoundaryFlux(type, qm, sn, cn, Fm);
        BoundaryFlux(type, qL, sn, cn, F0);
        PetscBool kink = PETSC_FALSE;
        for (int i = 0; i < 3; i++) {
          PetscReal fwd = (Fp[i] - F0[i]) / eps, bwd = (F0[i] - Fm[i]) / eps;
          if (fabs(fwd - bwd) > 1e-4 * fmax(1.0, fabs(fwd))) kink = PETSC_TRUE;
        }
        if (kink) continue;
        checked++;
        for (int i = 0; i < 3; i++) {
          PetscReal fd = (Fp[i] - Fm[i]) / (2.0 * eps);
          if (fabs(fd - dF[i][k]) > 1e-6 * fmax(1.0, fabs(fd))) {
            print_message("boundary (%s) Jacobian mismatch (%d,%d): analytic %.12e, FD %.12e\n", type ? "outflow" : "reflecting", i, (int)k, dF[i][k],
                          fd);
            fail();
          }
        }
      }
    }
  }
  print_message("boundary Jacobians: %d columns checked against FD\n", checked);
  assert_true(checked > 600);
}

// Evaluates the left/right edge fluxes G_L, G_R of the HR (scheme 1) or augmented Roe (scheme 2)
// residual Q-function for one edge, using weights w_L = -1, w_R = +1 so that
// cell_L = -G_L and cell_R = G_R.
// augmented Roe bed-source limiting used by the edge-scheme tests (0 none, 2 dt-free clamp)
static CeedInt    augroe_positivity = 0;
static CeedScalar augroe_h_wet      = 0.0;  // dry band of the blended augmented Roe flux (0: off)
static CeedScalar augroe_sonic_band = 0.0;  // sonic band of the augmented Roe flux (0: off)
static CeedScalar hr_h_wet          = 0.0;  // dry band of the blended HR flux (0: off)

// Riemann solver of the HR edge (scheme 1)
static RiemannFluxType hr_flux_type = RIEMANN_FLUX_ROE;

static void EdgeFluxesFromQFunction(int scheme, SWEState qL, SWEState qR, PetscReal zL, PetscReal zR, PetscReal sn, PetscReal cn, PetscReal h_anuga,
                                    PetscReal GL[3], PetscReal GR[3]) {
  struct SWEContext_ ctx     = {.dtime             = 1.0,
                                .tiny_h            = TINY_H,
                                .h_anuga_regular   = h_anuga,
                                .gravity           = G,
                                .xq2018_threshold  = 0.0,
                                .augroe_positivity = augroe_positivity,
                                .augroe_h_wet      = augroe_h_wet,
                                .augroe_sonic_band = augroe_sonic_band,
                                .hr_h_wet          = hr_h_wet};
  CeedScalar         geom[6] = {sn, cn, -1.0, 1.0, zL, zR};
  CeedScalar         ql[3] = {qL.h, qL.hu, qL.hv}, qr[3] = {qR.h, qR.hu, qR.hv};
  CeedScalar         cl[3], cr[3], fl[3], cnum[2];
  const CeedScalar  *in[3]  = {geom, ql, qr};
  CeedScalar        *out[4] = {cl, cr, fl, cnum};
  if (scheme == 1 && hr_flux_type == RIEMANN_FLUX_HLLC) SWEFlux_HydroRecon_HLLC(&ctx, 1, in, out);
  else if (scheme == 1) SWEFlux_HydroRecon_Roe(&ctx, 1, in, out);
  else SWEFlux_AugmentedRoe(&ctx, 1, in, out);
  for (int i = 0; i < 3; i++) {
    GL[i] = -cl[i];
    GR[i] = cr[i];
  }
}

static void EdgeJacobian(int scheme, SWEState qL, SWEState qR, PetscReal zL, PetscReal zR, PetscReal sn, PetscReal cn, PetscReal h_anuga,
                         PetscReal GL[3], PetscReal GR[3], PetscReal J[4][3][3]) {
  if (scheme == 1) SWEEdgeFluxJacobian_HydroRecon(hr_flux_type, G, TINY_H, h_anuga, qL, qR, zL, zR, sn, cn, hr_h_wet, GL, GR, J);
  else SWEEdgeFluxJacobian_AugmentedRoe(G, TINY_H, h_anuga, qL, qR, zL, zR, sn, cn, augroe_positivity, augroe_sonic_band, augroe_h_wet, GL, GR, J);
}

// HR and augmented Roe: the Jacobian routine reproduces the residual Q-function's fluxes, and its
// four blocks agree with central differences of that Q-function away from kinks
static void TestEdgeSchemeJacobianVsFD(int scheme) {
  const char *name    = scheme == 1 ? "hydrostatic reconstruction" : "augmented Roe";
  int         checked = 0, total = 0;
  for (int a = 0; a < 2; a++) {
    PetscReal h_anuga = a ? 0.05 : 0.0;
    for (int trial = 0; trial < 400; trial++) {
      SWEState qL, qR;
      RandomWetState(&qL);
      RandomWetState(&qR);
      PetscReal zL = RandRange(-0.5, 0.5), zR = RandRange(-0.5, 0.5);
      if (trial % 4 == 0) zR = zL;                               // flat edge
      if (trial % 7 == 0) zR = zL + qL.h + RandRange(0.1, 1.0);  // step above the left surface
      if (trial % 9 == 0) qR = (SWEState){0.0, 0.0, 0.0};        // dry right neighbor (wet/dry front)
      if (trial % 11 == 0) qL = (SWEState){0.0, 0.0, 0.0};       // dry left neighbor
      PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI), sn = sin(theta), cn = cos(theta);

      PetscReal GL[3], GR[3], GLref[3], GRref[3], J[4][3][3];
      EdgeJacobian(scheme, qL, qR, zL, zR, sn, cn, h_anuga, GL, GR, J);
      EdgeFluxesFromQFunction(scheme, qL, qR, zL, zR, sn, cn, h_anuga, GLref, GRref);
      for (int i = 0; i < 3; i++) {
        if (fabs(GL[i] - GLref[i]) > 1e-12 * fmax(1.0, fabs(GLref[i])) || fabs(GR[i] - GRref[i]) > 1e-12 * fmax(1.0, fabs(GRref[i]))) {
          print_message("%s flux value mismatch, component %d: G_L %.15e vs %.15e, G_R %.15e vs %.15e\n", name, i, GL[i], GLref[i], GR[i], GRref[i]);
          fail();
        }
      }

      for (PetscInt side = 0; side < 2; side++) {
        for (PetscInt k = 0; k < 3; k++) {
          total++;
          SWEState  q = side ? qR : qL;
          PetscReal x = GetComp(q, k);
          // at a dry side the HLLC flux can grow like h^(3/2), so differences are only O(sqrt(eps)) accurate
          if (scheme == 1 && hr_flux_type == RIEMANN_FLUX_HLLC && k == 0 && x == 0.0) continue;
          PetscReal eps = 1e-6 * fmax(1.0, fabs(x)) * (k == 0 ? fmax(q.h, 1e-3) : 1.0);
          SWEState  qp = q, qm = q;
          SetComp(&qp, k, x + eps);
          SetComp(&qm, k, x - eps);
          PetscReal GLp[3], GRp[3], GLm[3], GRm[3];
          EdgeFluxesFromQFunction(scheme, side ? qL : qp, side ? qp : qR, zL, zR, sn, cn, h_anuga, GLp, GRp);
          EdgeFluxesFromQFunction(scheme, side ? qL : qm, side ? qm : qR, zL, zR, sn, cn, h_anuga, GLm, GRm);
          PetscBool kink = PETSC_FALSE;
          for (int i = 0; i < 3; i++) {
            PetscReal f[2] = {(GLp[i] - GLref[i]) / eps, (GRp[i] - GRref[i]) / eps}, b[2] = {(GLref[i] - GLm[i]) / eps, (GRref[i] - GRm[i]) / eps};
            for (int t = 0; t < 2; t++)
              if (fabs(f[t] - b[t]) > 1e-4 * fmax(1.0, fabs(f[t]))) kink = PETSC_TRUE;
          }
          if (kink) continue;
          checked++;
          for (int i = 0; i < 3; i++) {
            PetscReal fdL = (GLp[i] - GLm[i]) / (2.0 * eps), fdR = (GRp[i] - GRm[i]) / (2.0 * eps);
            PetscReal aL = J[side][i][k], aR = J[2 + side][i][k];
            if (fabs(fdL - aL) > 1e-6 * fmax(1.0, fabs(fdL)) || fabs(fdR - aR) > 1e-6 * fmax(1.0, fabs(fdR))) {
              print_message("%s Jacobian mismatch: side %d, row %d, col %d: dG_L analytic %.12e FD %.12e; dG_R analytic %.12e FD %.12e\n", name,
                            (int)side, i, (int)k, aL, fdL, aR, fdR);
              fail();
            }
          }
        }
      }
    }
  }
  print_message("%s Jacobian: %d of %d columns checked against FD (rest straddle a kink)\n", name, checked, total);
  assert_true(checked > total / 2);
}

static void TestHydroReconJacobianVsFD(void **state) { TestEdgeSchemeJacobianVsFD(1); }
static void TestAugmentedRoeJacobianVsFD(void **state) { TestEdgeSchemeJacobianVsFD(2); }

// augmented Roe with the dt-free bed-source clamp used by the implicit solver: random states, plus
// the Houston1km edge (a shallow cell on a 0.27 m bed step), where the clamp is active and changes
// the flux
// augmented Roe with the dt-free clamp and the continuous dry switch (dry band (tiny_h, h_wet)),
// as used by the implicit solver, on the Houston1km edge between a drying upper cell (bed 16.53 m)
// and a 0.82 m deep cell below a 1.17 m bed step. Without the band the deep cell's momentum flux
// jumps as the upper cell's depth crosses tiny_h; with it the fluxes are continuous, and the
// Jacobian agrees with central differences inside the band.
static void TestAugmentedRoeDryBandVsFD(void **state) {
  const PetscReal zL = 16.5333, zR = 15.3667, sn = 1.0, cn = 0.0, h_anuga = 1e-3;
  const SWEState  qR = {0.8175, 0.6510, 0.0600};
  augroe_positivity  = 2;

  // the jump across tiny_h without the band, and its absence with it
  for (int band = 0; band < 2; band++) {
    augroe_h_wet = band ? 1e-5 : 0.0;
    PetscReal GLp[3], GRp[3], GLm[3], GRm[3];
    EdgeFluxesFromQFunction(2, (SWEState){TINY_H * (1.0 + 1e-6), -2.1e-8, 4.0e-8}, qR, zL, zR, sn, cn, h_anuga, GLp, GRp);
    EdgeFluxesFromQFunction(2, (SWEState){TINY_H * (1.0 - 1e-6), -2.1e-8, 4.0e-8}, qR, zL, zR, sn, cn, h_anuga, GLm, GRm);
    PetscReal jump = fabs(GRp[2] - GRm[2]);
    print_message("dry band %g: jump of the deep cell's momentum flux across tiny_h = %.3e\n", augroe_h_wet, jump);
    if (band) assert_true(jump < 1e-9);
    else assert_true(jump > 1e-3);
  }

  // Jacobian vs central differences with the upper cell inside the band
  augroe_h_wet          = 1e-5;
  const PetscReal hls[] = {2e-7, 1e-6, 4e-6, 9e-6};
  for (size_t k = 0; k < sizeof(hls) / sizeof(hls[0]); k++) {
    SWEState  qL = {hls[k], -0.2 * hls[k], 0.4 * hls[k]};
    PetscReal GL[3], GR[3], J[4][3][3];
    EdgeJacobian(2, qL, qR, zL, zR, sn, cn, h_anuga, GL, GR, J);
    PetscReal u[6] = {qL.h, qL.hu, qL.hv, qR.h, qR.hu, qR.hv};
    for (int c = 0; c < 6; c++) {
      PetscReal eps = 1e-4 * ((c < 3) ? hls[k] : fmax(1e-3, fabs(u[c]))), up[6], um[6];
      for (int j = 0; j < 6; j++) up[j] = um[j] = u[j];
      up[c] += eps;
      um[c] -= eps;
      PetscReal GLp[3], GRp[3], GLm[3], GRm[3];
      EdgeFluxesFromQFunction(2, (SWEState){up[0], up[1], up[2]}, (SWEState){up[3], up[4], up[5]}, zL, zR, sn, cn, h_anuga, GLp, GRp);
      EdgeFluxesFromQFunction(2, (SWEState){um[0], um[1], um[2]}, (SWEState){um[3], um[4], um[5]}, zL, zR, sn, cn, h_anuga, GLm, GRm);
      for (int i = 0; i < 3; i++) {
        PetscReal fdL = (GLp[i] - GLm[i]) / (2.0 * eps), fdR = (GRp[i] - GRm[i]) / (2.0 * eps);
        PetscReal anL = (c < 3) ? J[0][i][c] : J[1][i][c - 3], anR = (c < 3) ? J[2][i][c] : J[3][i][c - 3];
        PetscReal scL = fmax(1.0, fabs(fdL)), scR = fmax(1.0, fabs(fdR));
        if (!(fabs(fdL - anL) < 1e-4 * scL) || !(fabs(fdR - anR) < 1e-4 * scR)) {
          print_message("dry-band Jacobian mismatch, h_L = %g, row %d, column %d: G_L analytic %.10e FD %.10e, G_R analytic %.10e FD %.10e\n", hls[k],
                        i, c, anL, fdL, anR, fdR);
          fail();
        }
      }
    }
  }

  // random states with the band on (most lie outside it, where the blend is inactive)
  TestEdgeSchemeJacobianVsFD(2);
  augroe_h_wet      = 0.0;
  augroe_positivity = 0;
}

// Central-difference check of the edge Jacobian of scheme 2 (augmented Roe) at one state, skipping
// columns whose one-sided differences disagree (a kink lies within eps). Returns the number of
// columns checked.
static int CheckAugmentedRoeEdgeVsFD(SWEState qL, SWEState qR, PetscReal zL, PetscReal zR, PetscReal sn, PetscReal cn, PetscReal h_anuga) {
  PetscReal GL[3], GR[3], J[4][3][3], G0L[3], G0R[3];
  EdgeJacobian(2, qL, qR, zL, zR, sn, cn, h_anuga, GL, GR, J);
  EdgeFluxesFromQFunction(2, qL, qR, zL, zR, sn, cn, h_anuga, G0L, G0R);
  PetscReal u[6]    = {qL.h, qL.hu, qL.hv, qR.h, qR.hu, qR.hv};
  int       checked = 0;
  for (int c = 0; c < 6; c++) {
    PetscReal eps = 1e-7 * fmax(1e-2, fabs(u[c])), up[6], um[6];
    for (int j = 0; j < 6; j++) up[j] = um[j] = u[j];
    up[c] += eps;
    um[c] -= eps;
    PetscReal GLp[3], GRp[3], GLm[3], GRm[3];
    EdgeFluxesFromQFunction(2, (SWEState){up[0], up[1], up[2]}, (SWEState){up[3], up[4], up[5]}, zL, zR, sn, cn, h_anuga, GLp, GRp);
    EdgeFluxesFromQFunction(2, (SWEState){um[0], um[1], um[2]}, (SWEState){um[3], um[4], um[5]}, zL, zR, sn, cn, h_anuga, GLm, GRm);
    PetscBool kink = PETSC_FALSE;
    for (int i = 0; i < 3; i++) {
      PetscReal f[2] = {(GLp[i] - G0L[i]) / eps, (GRp[i] - G0R[i]) / eps}, b[2] = {(G0L[i] - GLm[i]) / eps, (G0R[i] - GRm[i]) / eps};
      for (int t = 0; t < 2; t++)
        if (fabs(f[t] - b[t]) > 1e-4 * fmax(1.0, fabs(f[t]))) kink = PETSC_TRUE;
    }
    if (kink) continue;
    checked++;
    for (int i = 0; i < 3; i++) {
      PetscReal fdL = (GLp[i] - GLm[i]) / (2.0 * eps), fdR = (GRp[i] - GRm[i]) / (2.0 * eps);
      PetscReal anL = (c < 3) ? J[0][i][c] : J[1][i][c - 3], anR = (c < 3) ? J[2][i][c] : J[3][i][c - 3];
      if (!(fabs(fdL - anL) < 1e-5 * fmax(1.0, fabs(fdL))) || !(fabs(fdR - anR) < 1e-5 * fmax(1.0, fabs(fdR)))) {
        print_message("sonic-band Jacobian mismatch, row %d, column %d: G_L analytic %.10e FD %.10e, G_R analytic %.10e FD %.10e\n", i, c, anL, fdL,
                      anR, fdR);
        fail();
      }
    }
  }
  return checked;
}

// augmented Roe with the sonic band (implicit default) on the Turning_30m crop edge 2869 -> 11037
// (see TestSonicBandContinuity in test_augmented_roe.c), sampled through the point where the
// Harten-Hyman-corrected lambda_3 vanishes, and on random states: the Jacobian agrees with central
// differences of the residual Q-function
static void TestAugmentedRoeSonicBandVsFD(void **state) {
  const PetscReal q0[6] = {0.33332005412192195, -0.8744936904132853,  -0.8968661421424838,
                           0.06029408044169912, -0.07847342141175445, -0.05430351644801719};
  const PetscReal dq[6] = {0.0007512822683204502, -0.003286899053532919,  0.007373651846956344,
                           9.197440232546632e-06, -2.239975089112834e-05, -6.345682703444611e-06};
  const PetscReal zL = 25.833333333333332, zR = 27.266666666666666, sn = 0.9683040231105331, cn = -0.24977453598787083;
  augroe_positivity = 2;
  augroe_sonic_band = 0.2;
  int checked       = 0;
  for (int i = 0; i <= 40; i++) {
    PetscReal t = 0.0001 * i, q[6];
    for (int j = 0; j < 6; j++) q[j] = q0[j] + t * dq[j];
    checked += CheckAugmentedRoeEdgeVsFD((SWEState){q[0], q[1], q[2]}, (SWEState){q[3], q[4], q[5]}, zL, zR, sn, cn, 1e-3);
  }
  print_message("sonic band, crop edge: %d of %d columns checked against FD\n", checked, 41 * 6);
  assert_true(checked > 41 * 6 / 2);
  TestEdgeSchemeJacobianVsFD(2);
  augroe_sonic_band = 0.0;
  augroe_positivity = 0;
}

// critical outflow with a turn-on band: the outflow flux is continuous through q = 0 (it jumps
// without the band), and the boundary Jacobian Q-function agrees with central differences of the
// boundary flux Q-function inside and outside the band
static void TestCriticalOutflowBandVsFD(void **state) {
  struct SWEContext_ ctx = {.dtime = 1.0, .tiny_h = TINY_H, .h_anuga_regular = 0.0, .gravity = G, .xq2018_threshold = 0.0};
  const PetscReal    sn = 0.6, cn = 0.8, h = 0.05;

// residual of the outflow Q-function (unit weight, so cell_L = F)
#define OUTFLOW_FLUX(qL, F)                                                                   \
  do {                                                                                        \
    CeedScalar        geom_[5] = {sn, cn, 1.0, 0.0, 0.0}, q_[3] = {(qL).h, (qL).hu, (qL).hv}; \
    CeedScalar        eb_[1] = {0.0}, ee_[1] = {0.0}, inst_[3], cnum_[1];                     \
    const CeedScalar *in_[4]  = {geom_, q_, eb_, ee_};                                        \
    CeedScalar       *out_[3] = {(F), inst_, cnum_};                                          \
    SWEBoundaryFlux_Outflow_Roe(&ctx, 1, in_, out_);                                          \
  } while (0)

  for (int band = 0; band < 2; band++) {
    ctx.outflow_band = band ? 0.2 : 0.0;
    PetscReal Fp[3], Fm[3];
    OUTFLOW_FLUX(((SWEState){h, 1e-9 * cn, 1e-9 * sn}), Fp);
    OUTFLOW_FLUX(((SWEState){h, -1e-9 * cn, -1e-9 * sn}), Fm);
    PetscReal jump = fmax(fabs(Fp[0] - Fm[0]), fmax(fabs(Fp[1] - Fm[1]), fabs(Fp[2] - Fm[2])));
    print_message("outflow band %g: flux jump across q = 0: %.3e\n", ctx.outflow_band, jump);
    if (band) assert_true(jump < 1e-12);
    else assert_true(jump > 1e-3);
  }

  ctx.outflow_band       = 0.2;
  const PetscReal qw     = 0.2 * h * sqrt(G * h);
  const PetscReal qs[]   = {0.1 * qw, 0.5 * qw, 0.9 * qw, 2.0 * qw};
  const PetscReal tang[] = {0.0, 0.01};
  for (size_t k = 0; k < sizeof(qs) / sizeof(qs[0]); k++) {
    for (size_t m = 0; m < 2; m++) {
      SWEState          qL      = {h, qs[k] * cn - tang[m] * sn, qs[k] * sn + tang[m] * cn};
      CeedScalar        geom[3] = {sn, cn, 1.0}, ql[3] = {qL.h, qL.hu, qL.hv}, block[9];
      const CeedScalar *in[2]  = {geom, ql};
      CeedScalar       *out[1] = {block};
      SWEBoundaryFluxJacobian_Outflow_Roe(&ctx, 1, in, out);
      for (int c = 0; c < 3; c++) {
        PetscReal x = GetComp(qL, c), eps = 1e-7 * fmax(1e-3, fabs(x));
        SWEState  qp = qL, qm = qL;
        SetComp(&qp, c, x + eps);
        SetComp(&qm, c, x - eps);
        PetscReal Fp[3], Fm[3];
        OUTFLOW_FLUX(qp, Fp);
        OUTFLOW_FLUX(qm, Fm);
        for (int r = 0; r < 3; r++) {
          PetscReal fd = (Fp[r] - Fm[r]) / (2.0 * eps);
          if (!(fabs(fd - block[3 * r + c]) < 1e-5 * fmax(1.0, fabs(fd)))) {
            print_message("outflow-band Jacobian mismatch, q = %g, (%d,%d): analytic %.10e, FD %.10e\n", qs[k], r, c, block[3 * r + c], fd);
            fail();
          }
        }
      }
    }
  }
#undef OUTFLOW_FLUX
}

static void TestAugmentedRoeSpeedClampJacobianVsFD(void **state) {
  augroe_positivity = 2;
  TestEdgeSchemeJacobianVsFD(2);

  const PetscReal hls[] = {0.0236, 0.0044, 1e-3};
  for (size_t k = 0; k < sizeof(hls) / sizeof(hls[0]); k++) {
    // small tangential velocities keep the momentum fluctuations away from the round-off cut-off
    SWEState  qL = {hls[k], 0.01 * hls[k], 0.074 * hls[k]}, qR = {0.29439, 0.02 * 0.29439, 0.2836 * 0.29439};
    PetscReal zL = 25.9, zR = 25.633, sn = 1.0, cn = 0.0;
    PetscReal GL[3], GR[3], J[4][3][3], GL0[3], GR0[3];

    // the clamp is active: the clamped and unclamped mass fluxes differ
    augroe_positivity = 0;
    EdgeFluxesFromQFunction(2, qL, qR, zL, zR, sn, cn, 0.0, GL0, GR0);
    augroe_positivity = 2;
    EdgeFluxesFromQFunction(2, qL, qR, zL, zR, sn, cn, 0.0, GL, GR);
    assert_true(GL0[0] > GL[0] + 1e-3);

    EdgeJacobian(2, qL, qR, zL, zR, sn, cn, 0.0, GL, GR, J);
    PetscReal u[6] = {qL.h, qL.hu, qL.hv, qR.h, qR.hu, qR.hv};
    for (int c = 0; c < 6; c++) {
      PetscReal eps = 1e-7 * fmax(1e-3, fabs(u[c])), up[6], um[6];
      for (int j = 0; j < 6; j++) up[j] = um[j] = u[j];
      up[c] += eps;
      um[c] -= eps;
      PetscReal GLp[3], GRp[3], GLm[3], GRm[3];
      EdgeFluxesFromQFunction(2, (SWEState){up[0], up[1], up[2]}, (SWEState){up[3], up[4], up[5]}, zL, zR, sn, cn, 0.0, GLp, GRp);
      EdgeFluxesFromQFunction(2, (SWEState){um[0], um[1], um[2]}, (SWEState){um[3], um[4], um[5]}, zL, zR, sn, cn, 0.0, GLm, GRm);
      for (int i = 0; i < 3; i++) {
        PetscReal fdL = (GLp[i] - GLm[i]) / (2.0 * eps), fdR = (GRp[i] - GRm[i]) / (2.0 * eps);
        PetscReal anL = (c < 3) ? J[0][i][c] : J[1][i][c - 3], anR = (c < 3) ? J[2][i][c] : J[3][i][c - 3];
        if (!(fabs(fdL - anL) < 1e-5 * fmax(1.0, fabs(fdL))) || !(fabs(fdR - anR) < 1e-5 * fmax(1.0, fabs(fdR)))) {
          print_message(
              "clamped augmented Roe Jacobian mismatch, h_L = %g, row %d, column %d: G_L analytic %.10e FD %.10e, G_R analytic %.10e FD %.10e\n",
              hls[k], i, c, anL, fdL, anR, fdR);
          fail();
        }
      }
    }
  }
  augroe_positivity = 0;
}

// on a flat edge, HR reduces to plain Roe (identical blocks)
static void TestHydroReconFlatBedIsRoe(void **state) {
  for (int trial = 0; trial < 100; trial++) {
    SWEState qL, qR;
    RandomWetState(&qL);
    RandomWetState(&qR);
    PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI), sn = sin(theta), cn = cos(theta), z = RandRange(-1.0, 1.0);
    PetscReal GL[3], GR[3], J[4][3][3], GL0[3], GR0[3], J0[4][3][3];
    SWEEdgeFluxJacobian_HydroRecon(RIEMANN_FLUX_ROE, G, TINY_H, 0.0, qL, qR, z, z, sn, cn, 0.0, GL, GR, J);
    SWEEdgeFluxJacobian_Roe(G, TINY_H, 0.0, qL, qR, sn, cn, GL0, GR0, J0);
    for (int k = 0; k < 4; k++)
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) assert_true(fabs(J[k][i][j] - J0[k][i][j]) <= 1e-12 * fmax(1.0, fabs(J0[k][i][j])));
  }
}

// PETSc twin of the HR edge (ApplyInteriorFluxHR in swe_petsc.c): the cell velocities go
// straight to the PETSc Riemann solver; G_K = F + (g/2)(h_K^2 - h*_K^2)(0, cn, sn)
static void HydroReconFluxesPetsc(SWEState qL, SWEState qR, PetscReal zL, PetscReal zR, PetscReal sn, PetscReal cn, PetscReal h_anuga,
                                  PetscReal h_wet, PetscReal GL[3], PetscReal GR[3]) {
  PetscReal z_max = fmax(zL, zR), hLr = fmax(0.0, qL.h + zL - z_max), hRr = fmax(0.0, qR.h + zR - z_max);
  PetscReal dL = qL.h * qL.h + h_anuga * h_anuga, dR = qR.h * qR.h + h_anuga * h_anuga;
  PetscReal uL = (qL.h > TINY_H) ? qL.hu * qL.h / dL : 0.0, vL = (qL.h > TINY_H) ? qL.hv * qL.h / dL : 0.0;
  PetscReal uR = (qR.h > TINY_H) ? qR.hu * qR.h / dR : 0.0, vR = (qR.h > TINY_H) ? qR.hv * qR.h / dR : 0.0;
  PetscReal F[3] = {0.0, 0.0, 0.0};
  if (hLr > TINY_H || hRr > TINY_H) {
    PetscReal amax;
    if (h_wet > TINY_H) {
      ComputeSWEFluxBlendedPointwise(hr_flux_type == RIEMANN_FLUX_HLLC ? RIEMANN_HLLC : RIEMANN_ROE, hLr, uL, vL, hRr, uR, vR, sn, cn, TINY_H, h_wet,
                                     F, &amax);
    } else {
      PetscReal        h_l = hLr, h_r = hRr, hu0 = 0.0;
      RiemannStateData L = {1, &h_l, &hu0, &hu0, &uL, &vL}, R = {1, &h_r, &hu0, &hu0, &uR, &vR};
      if (hr_flux_type == RIEMANN_FLUX_HLLC) ComputeSWEHLLCFlux(&L, &R, &sn, &cn, TINY_H, F, &amax);
      else ComputeSWERoeFlux(&L, &R, &sn, &cn, F, &amax);
    }
  }
  PetscReal cL = 0.5 * G * (qL.h * qL.h - hLr * hLr), cR = 0.5 * G * (qR.h * qR.h - hRr * hRr);
  GL[0] = F[0];
  GL[1] = F[1] + cL * cn;
  GL[2] = F[2] + cL * sn;
  GR[0] = F[0];
  GR[1] = F[1] + cR * cn;
  GR[2] = F[2] + cR * sn;
}

// Checks the HR Jacobian (dry band h_wet; 0: off) against the PETSc HR residual.
// band_states: put the left surface just above the right bed so that h*_L lies in (tiny_h, h_wet).
static void CheckHydroReconPetscVariantVsFD(PetscReal h_anuga, PetscReal h_wet, PetscBool band_states) {
  const PetscReal tol     = band_states ? 1e-5 : 1e-6;  // the differences are less accurate at small h*
  int             checked = 0, total = 0;
  for (int trial = 0; trial < 300; trial++) {
    SWEState qL, qR;
    RandomWetState(&qL);
    RandomWetState(&qR);
    PetscReal zL = RandRange(-0.5, 0.5), zR = RandRange(-0.5, 0.5);
    if (band_states) zR = zL + qL.h - TINY_H - RandRange(0.0, 1.2) * (h_wet - TINY_H);
    else if (trial % 9 == 0) qR = (SWEState){0.0, 0.0, 0.0};
    PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI), sn = sin(theta), cn = cos(theta);
    PetscReal GL[3], GR[3], GL0[3], GR0[3], J[4][3][3];
    SWEEdgeFluxJacobian_HydroRecon(hr_flux_type, G, TINY_H, h_anuga, qL, qR, zL, zR, sn, cn, h_wet, GL, GR, J);
    HydroReconFluxesPetsc(qL, qR, zL, zR, sn, cn, h_anuga, h_wet, GL0, GR0);
    for (int i = 0; i < 3; i++)
      assert_true(fabs(GL[i] - GL0[i]) <= 1e-12 * fmax(1.0, fabs(GL0[i])) && fabs(GR[i] - GR0[i]) <= 1e-12 * fmax(1.0, fabs(GR0[i])));
    for (PetscInt side = 0; side < 2; side++) {
      for (PetscInt k = 0; k < 3; k++) {
        total++;
        SWEState  q = side ? qR : qL, qp = q, qm = q;
        PetscReal x = GetComp(q, k), eps = 1e-6 * fmax(1.0, fabs(x)) * (k == 0 ? fmax(q.h, 1e-3) : 1.0);
        if (band_states) eps *= 0.1;                                            // resolve the curvature of the flux and of w(h*) over the band
        if (hr_flux_type == RIEMANN_FLUX_HLLC && k == 0 && x == 0.0) continue;  // as in TestEdgeSchemeJacobianVsFD
        SetComp(&qp, k, x + eps);
        SetComp(&qm, k, x - eps);
        PetscReal GLp[3], GRp[3], GLm[3], GRm[3];
        HydroReconFluxesPetsc(side ? qL : qp, side ? qp : qR, zL, zR, sn, cn, h_anuga, h_wet, GLp, GRp);
        HydroReconFluxesPetsc(side ? qL : qm, side ? qm : qR, zL, zR, sn, cn, h_anuga, h_wet, GLm, GRm);
        PetscBool kink = PETSC_FALSE;
        for (int i = 0; i < 3; i++) {
          if (fabs((GLp[i] - GL0[i]) - (GL0[i] - GLm[i])) / eps > 1e-4 * fmax(1.0, fabs((GLp[i] - GL0[i]) / eps))) kink = PETSC_TRUE;
          if (fabs((GRp[i] - GR0[i]) - (GR0[i] - GRm[i])) / eps > 1e-4 * fmax(1.0, fabs((GRp[i] - GR0[i]) / eps))) kink = PETSC_TRUE;
        }
        if (kink) continue;
        checked++;
        for (int i = 0; i < 3; i++) {
          PetscReal fdL = (GLp[i] - GLm[i]) / (2.0 * eps), fdR = (GRp[i] - GRm[i]) / (2.0 * eps);
          if (fabs(fdL - J[side][i][k]) > tol * fmax(1.0, fabs(fdL)) || fabs(fdR - J[2 + side][i][k]) > tol * fmax(1.0, fabs(fdR))) {
            print_message("PETSc HR Jacobian mismatch: side %d row %d col %d\n", (int)side, i, (int)k);
            fail();
          }
        }
      }
    }
  }
  print_message("HR Jacobian vs PETSc residual (h_anuga = %g, h_wet = %g): %d of %d columns checked against FD\n", h_anuga, h_wet, checked, total);
  assert_true(checked > total / 2);
}

// HR with h_anuga > 0: the Jacobian matches the PETSc HR residual
static void TestHydroReconPetscVariantVsFD(void **state) { CheckHydroReconPetscVariantVsFD(0.05, 0.0, PETSC_FALSE); }

// HR with h_anuga > 0, with and without the dry band: the CEED Q-function and the PETSc residual
// give the same edge fluxes (both pass the cell velocities to the Roe solver), including at the
// Houston1km state where re-forming velocities from h* u made the CEED flux non-monotone
static void TestHydroReconCeedPetscParity(void **state) {
  const PetscReal h_anuga = 1.0e-3;
  for (int band = 0; band < 2; band++) {
    hr_h_wet = band ? 1.0e-5 : 0.0;
    for (int trial = 0; trial < 400; trial++) {
      SWEState qL, qR;
      RandomWetState(&qL);
      RandomWetState(&qR);
      PetscReal zL = RandRange(-0.5, 0.5), zR = RandRange(-0.5, 0.5);
      if (trial % 4 == 0) zL = zR + qR.h - RandRange(0.0, 3.0e-3);  // h*_R of a few mm (or zero)
      if (trial % 4 == 1) zR = zL + qL.h - RandRange(0.0, 2.0e-5);  // h*_L in or near the band
      if (trial == 2) {                                             // Houston1km cells 2698 | 2701
        qL = (SWEState){0.41438992, 0.36798743, 0.14250844};
        qR = (SWEState){0.86965221, 0.88008161, -0.03934428};
        zL = 17.6;
        zR = 16.733333333333334;
      }
      PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI), sn = sin(theta), cn = cos(theta);
      PetscReal GL[3], GR[3], GL0[3], GR0[3];
      EdgeFluxesFromQFunction(1, qL, qR, zL, zR, sn, cn, h_anuga, GL, GR);
      HydroReconFluxesPetsc(qL, qR, zL, zR, sn, cn, h_anuga, hr_h_wet, GL0, GR0);
      for (int i = 0; i < 3; i++)
        assert_true(fabs(GL[i] - GL0[i]) <= 1e-12 * fmax(1.0, fabs(GL0[i])) && fabs(GR[i] - GR0[i]) <= 1e-12 * fmax(1.0, fabs(GR0[i])));
    }
  }
  hr_h_wet = 0.0;
}

// HR dry band: with h*_L in (tiny_h, h_wet) the blended flux and its Jacobian (including w'(h*))
static void TestHydroReconDryBandVsFD(void **state) {
  CheckHydroReconPetscVariantVsFD(0.05, 1.0e-3, PETSC_TRUE);
  CheckHydroReconPetscVariantVsFD(0.05, 1.0e-3, PETSC_FALSE);
}

// hydrostatic reconstruction with the HLLC flux: the checks above for both backends' residuals,
// with and without the dry band
static void TestHydroReconHLLCVsFD(void **state) {
  hr_flux_type = RIEMANN_FLUX_HLLC;
  TestEdgeSchemeJacobianVsFD(1);
  CheckHydroReconPetscVariantVsFD(0.05, 0.0, PETSC_FALSE);
  CheckHydroReconPetscVariantVsFD(0.05, 1.0e-3, PETSC_TRUE);
  CheckHydroReconPetscVariantVsFD(0.05, 1.0e-3, PETSC_FALSE);
  TestHydroReconCeedPetscParity(state);
  hr_flux_type = RIEMANN_FLUX_ROE;
}

static void HLLCFlux(SWEState qL, SWEState qR, PetscReal sn, PetscReal cn, PetscReal flux[3], PetscReal *amax) {
  SWERiemannFlux_HLLC(G, TINY_H, 0.0, qL, qR, sn, cn, flux, amax);
}

// properties of the HLLC flux: F(U, U) is the physical flux; swapping the sides and reversing the
// normal negates it; a supersonic flow gets the upwind flux; a stationary shear wave is kept (no
// tangential momentum flux); a side with zero depth is allowed; the mass flux out of a side never
// exceeds its depth times the largest wave speed
static void TestHLLCFluxProperties(void **state) {
  for (int trial = 0; trial < 1000; trial++) {
    SWEState qL, qR;
    RandomWetState(&qL);
    RandomWetState(&qR);
    if (trial % 9 == 0) qR = (SWEState){0.0, 0.0, 0.0};
    PetscReal theta = RandRange(0.0, 2.0 * PETSC_PI), sn = sin(theta), cn = cos(theta), F[3], Fr[3], amax;

    PetscReal un = (qL.hu * cn + qL.hv * sn) / qL.h, p = 0.5 * G * qL.h * qL.h;
    PetscReal Fn[3] = {qL.h * un, qL.hu * un + p * cn, qL.hv * un + p * sn};
    HLLCFlux(qL, qL, sn, cn, F, &amax);
    for (int i = 0; i < 3; i++) assert_true(fabs(F[i] - Fn[i]) <= 1e-12 * fmax(1.0, fabs(Fn[i])));
    assert_true(fabs(amax - (fabs(un) + sqrt(G * qL.h))) <= 1e-12 * amax);

    HLLCFlux(qL, qR, sn, cn, F, &amax);
    HLLCFlux(qR, qL, -sn, -cn, Fr, &amax);
    for (int i = 0; i < 3; i++) assert_true(isfinite(F[i]) && fabs(F[i] + Fr[i]) <= 1e-11 * fmax(1.0, fabs(F[i])));
    assert_true(F[0] <= qL.h * amax * (1.0 + 1e-12) && F[0] >= -qR.h * amax * (1.0 + 1e-12));

    // supersonic flow from left to right
    PetscReal s  = 10.0 + 2.0 * sqrt(G * 3.0);
    SWEState  sL = {qL.h, qL.hu + qL.h * s * cn, qL.hv + qL.h * s * sn}, sR = {qR.h, qR.hu + qR.h * s * cn, qR.hv + qR.h * s * sn};
    if (qR.h > 0.0) {
      un = (sL.hu * cn + sL.hv * sn) / sL.h;
      HLLCFlux(sL, sR, sn, cn, F, &amax);
      PetscReal Fs[3] = {sL.h * un, sL.hu * un + p * cn, sL.hv * un + p * sn};
      for (int i = 0; i < 3; i++) assert_true(fabs(F[i] - Fs[i]) <= 1e-12 * fmax(1.0, fabs(Fs[i])));
    }

    // stationary shear wave: equal depths, tangential velocities only
    PetscReal h = qL.h, utl = RandRange(-3.0, 3.0), utr = RandRange(-3.0, 3.0);
    HLLCFlux((SWEState){h, -h * utl * sn, h * utl * cn}, (SWEState){h, -h * utr * sn, h * utr * cn}, sn, cn, F, &amax);
    assert_true(fabs(F[0]) <= 1e-12 * amax * h && fabs(F[2] * cn - F[1] * sn) <= 1e-11 * fmax(1.0, h));
  }
}

// Evaluates a HLLC boundary Q-function (0 Dirichlet, 1 reflecting, 2 critical outflow) with w_L = 1,
// or its Jacobian Q-function
static void HLLCBoundary(int type, PetscBool jacobian, SWEState qL, SWEState qD, PetscReal sn, PetscReal cn, CeedScalar *result) {
  struct SWEContext_ ctx     = {.dtime = 1.0, .tiny_h = TINY_H, .h_anuga_regular = 1e-3, .gravity = G, .outflow_band = 0.1};
  CeedScalar         geom[5] = {sn, cn, 1.0, 0.0, 0.0}, eta[1] = {0.0}, ql[3] = {qL.h, qL.hu, qL.hv}, qd[3] = {qD.h, qD.hu, qD.hv};
  CeedScalar         inst[3], cnum[1];
  if (jacobian) {
    const CeedScalar *in[3]  = {geom, ql, qd};
    CeedScalar       *out[1] = {result};
    if (type == 0) SWEBoundaryFluxJacobian_Dirichlet_HLLC(&ctx, 1, in, out);
    else if (type == 1) SWEBoundaryFluxJacobian_Reflecting_HLLC(&ctx, 1, in, out);
    else SWEBoundaryFluxJacobian_Outflow_HLLC(&ctx, 1, in, out);
  } else {
    const CeedScalar *in[5]  = {geom, ql, eta, eta, qd};
    CeedScalar       *out[3] = {result, inst, cnum};
    if (type == 0) SWEBoundaryFlux_Dirichlet_HLLC(&ctx, 1, in, out);
    else if (type == 1) SWEBoundaryFlux_Reflecting_HLLC(&ctx, 1, in, out);
    else SWEBoundaryFlux_Outflow_HLLC(&ctx, 1, in, out);
  }
}

// HLLC boundary fluxes: a reflecting wall lets no mass through, and the Jacobian Q-functions agree
// with central differences of the flux Q-functions
static void TestHLLCBoundaryJacobianVsFD(void **state) {
  for (int type = 0; type < 3; type++) {
    int checked = 0, total = 0;
    for (int trial = 0; trial < 400; trial++) {
      SWEState qL, qD;
      RandomWetState(&qL);
      RandomWetState(&qD);
      if (trial % 9 == 0) qD = (SWEState){0.0, 0.0, 0.0};
      PetscReal  theta = RandRange(0.0, 2.0 * PETSC_PI), sn = sin(theta), cn = cos(theta);
      CeedScalar f0[3], J[9];
      HLLCBoundary(type, PETSC_FALSE, qL, qD, sn, cn, f0);
      HLLCBoundary(type, PETSC_TRUE, qL, qD, sn, cn, J);
      if (type == 1) assert_true(fabs(f0[0]) <= 1e-12 * fmax(1.0, fabs(qL.hu) + fabs(qL.hv)));
      for (PetscInt k = 0; k < 3; k++) {
        total++;
        PetscReal  x = GetComp(qL, k), eps = 1e-6 * fmax(1.0, fabs(x)) * (k == 0 ? fmax(qL.h, 1e-3) : 1.0);
        SWEState   qp = qL, qm = qL;
        CeedScalar fp[3], fm[3];
        SetComp(&qp, k, x + eps);
        SetComp(&qm, k, x - eps);
        HLLCBoundary(type, PETSC_FALSE, qp, qD, sn, cn, fp);
        HLLCBoundary(type, PETSC_FALSE, qm, qD, sn, cn, fm);
        PetscBool kink = PETSC_FALSE;
        for (int i = 0; i < 3; i++)
          if (fabs((fp[i] - f0[i]) - (f0[i] - fm[i])) / eps > 1e-4 * fmax(1.0, fabs((fp[i] - f0[i]) / eps))) kink = PETSC_TRUE;
        if (kink) continue;
        checked++;
        for (int i = 0; i < 3; i++) {
          PetscReal fd = (fp[i] - fm[i]) / (2.0 * eps);
          if (fabs(fd - J[3 * i + k]) > 1e-6 * fmax(1.0, fabs(fd))) {
            print_message("HLLC boundary %d Jacobian mismatch: row %d col %d: analytic %.12e, FD %.12e\n", type, i, (int)k, J[3 * i + k], fd);
            fail();
          }
        }
      }
    }
    print_message("HLLC boundary %d Jacobian: %d of %d columns checked against FD\n", type, checked, total);
    assert_true(checked > total / 2);
  }
}

static int    argc_ = 0;
static char **argv_ = NULL;

static int Setup(void **state) { return RDyInit(argc_, argv_, "test_swe_roe_jacobian - unit tests for the implicit SWE Jacobians."); }
static int Teardown(void **state) { return RDyFinalize(); }

int main(int argc, char *argv[]) {
  argc_                           = argc;
  argv_                           = argv;
  const struct CMUnitTest tests[] = {
      cmocka_unit_test(TestRoeFluxJacobianVsFD),       cmocka_unit_test(TestRoeFluxJacobianConsistency),
      cmocka_unit_test(TestSourceJacobianVsFD),        cmocka_unit_test(TestBoundaryJacobianVsFD),
      cmocka_unit_test(TestHydroReconJacobianVsFD),    cmocka_unit_test(TestHydroReconFlatBedIsRoe),
      cmocka_unit_test(TestAugmentedRoeJacobianVsFD),  cmocka_unit_test(TestAugmentedRoeSpeedClampJacobianVsFD),
      cmocka_unit_test(TestAugmentedRoeDryBandVsFD),   cmocka_unit_test(TestHydroReconPetscVariantVsFD),
      cmocka_unit_test(TestHydroReconDryBandVsFD),     cmocka_unit_test(TestHydroReconCeedPetscParity),
      cmocka_unit_test(TestAugmentedRoeSonicBandVsFD), cmocka_unit_test(TestCriticalOutflowBandVsFD),
      cmocka_unit_test(TestHydroReconHLLCVsFD),        cmocka_unit_test(TestHLLCFluxProperties),
      cmocka_unit_test(TestHLLCBoundaryJacobianVsFD),
  };
  return cmocka_run_group_tests(tests, Setup, Teardown);
}
