// This unit test suite tests the pointwise augmented Roe solver used by the
// augmented_roe well-balancing method (src/swe/swe_augmented_roe_flux_*.h).
// See https://cmocka.org for details about the CMocka testing framework.

#include <math.h>
#include <rdycore.h>

#include "../swe/swe_augmented_roe_flux_ceed.h"
#include "../swe/swe_augmented_roe_flux_petsc.h"
#include "../swe/swe_roe_flux_petsc.h"
#include "rdycore_tests.h"

// depth below which a cell is dry (RDycore's default tiny_h)
static const PetscReal TINY_H = 1e-7;

//------------------------------------------------------------------------
// Reference: a verbatim C port of SERGHEI's Solver::roe (src/Solvers.h,
// SERGHEI_POINTWISE_FRICTION != 0, SERGHEI_REBALANCE_SOLVER_CONTRIBUTIONS 0),
// with GRAV = 9.806 and TOLDRY = TINY_H. The dt-dependent wet-wet subcritical
// clamp is applied when dt > 0 (RDycore applies it in explicit runs only).
//------------------------------------------------------------------------

static void SergheiRoe(const PetscReal s1[4], const PetscReal s2[4], PetscReal dt, PetscReal dx, PetscReal nx, PetscReal ny, PetscReal upwM[3],
                       PetscReal upwP[3]) {
  const PetscReal GRAV = GRAVITY, SQRTGRAV = sqrt(GRAVITY), TOLDRY = TINY_H, TOL14 = 1e-14;
  PetscReal       lambda[3], lambdaE[3], alpha[3], beta[3], diff[3];
  PetscReal       eigenV[3][3];
  PetscReal       e1, e2, u1, u2, v1, v2;
  PetscReal       un;
  int             k;

  PetscReal betaB = 0.0;
  PetscReal betaF = 0.0;

  PetscReal h1 = s1[0], hu1 = s1[1], hv1 = s1[2], z1 = s1[3];
  PetscReal h2 = s2[0], hu2 = s2[1], hv2 = s2[2], z2 = s2[3];

  PetscReal sqrt1 = sqrt(h1);
  PetscReal sqrt2 = sqrt(h2);

  if (h1 > 0.0) {
    u1 = hu1 / h1;
    v1 = hv1 / h1;
  } else {
    u1 = 0.0;
    v1 = 0.0;
  }
  if (h2 > 0.0) {
    u2 = hu2 / h2;
    v2 = hv2 / h2;
  } else {
    u2 = 0.0;
    v2 = 0.0;
  }

  PetscReal htilde = 0.5 * (h1 + h2);
  PetscReal utilde = (u1 * sqrt1 + u2 * sqrt2) / (sqrt1 + sqrt2);
  PetscReal vtilde = (v1 * sqrt1 + v2 * sqrt2) / (sqrt1 + sqrt2);
  PetscReal ctilde = sqrt(GRAV * htilde);

  un = utilde * nx + vtilde * ny;

  lambda[0] = un - ctilde;
  lambda[1] = un;
  lambda[2] = un + ctilde;

  lambdaE[0] = 0.0;
  lambdaE[1] = 0.0;
  lambdaE[2] = 0.0;

  e1 = u1 * nx + v1 * ny - SQRTGRAV * sqrt1;
  e2 = u2 * nx + v2 * ny - SQRTGRAV * sqrt2;
  if (e1 < 0.0 && e2 > 0.0) {
    lambdaE[0] = lambda[0] - e1 * (e2 - lambda[0]) / (e2 - e1);
    lambda[0]  = e1 * (e2 - lambda[0]) / (e2 - e1);
  }

  e1 = u1 * nx + v1 * ny + SQRTGRAV * sqrt1;
  e2 = u2 * nx + v2 * ny + SQRTGRAV * sqrt2;
  if (e1 < 0.0 && e2 > 0.0) {
    lambdaE[2] = lambda[2] - e2 * (lambda[2] - e1) / (e2 - e1);
    lambda[2]  = e2 * (lambda[2] - e1) / (e2 - e1);
  }

  eigenV[0][0] = 1.0;
  eigenV[0][1] = utilde - ctilde * nx;
  eigenV[0][2] = vtilde - ctilde * ny;
  eigenV[1][0] = 0.0;
  eigenV[1][1] = -ctilde * ny;
  eigenV[1][2] = ctilde * nx;
  eigenV[2][0] = 1.0;
  eigenV[2][1] = utilde + ctilde * nx;
  eigenV[2][2] = vtilde + ctilde * ny;

  diff[0] = h2 - h1;
  diff[1] = hu2 - hu1;
  diff[2] = hv2 - hv1;

  alpha[0] = 0.5 * (diff[0] - ((diff[1] * nx + diff[2] * ny) - un * diff[0]) / ctilde);
  alpha[1] = ((diff[2] - vtilde * diff[0]) * nx - (diff[1] - utilde * diff[0]) * ny) / ctilde;
  alpha[2] = 0.5 * (diff[0] + ((diff[1] * nx + diff[2] * ny) - un * diff[0]) / ctilde);

  PetscReal deltaz = z2 - z1;
  PetscReal l1     = z1 + h1;
  PetscReal l2     = z2 + h2;
  PetscReal dzp    = deltaz;
  PetscReal hp;

  if (deltaz >= 0.0) {
    hp = h1;
    if (l1 < z2) dzp = h1;
  } else {
    hp = h2;
    if (l2 < z1) dzp = -h2;
  }

  betaB = 0.5 / ctilde * GRAV * (hp - 0.5 * fabs(dzp)) * dzp;

  beta[0] = betaB + betaF;

  hp = h1 + alpha[0];
  if (dt > 0.0 && lambda[0] * lambda[2] < 0.0 && hp > 0.0 && h1 > 0.0 && h2 > 0.0) {
    beta[0] = fmax(beta[0], alpha[0] * lambda[0] - h1 * dx * 0.5 / dt);
    beta[0] = fmin(beta[0], -alpha[2] * lambda[2] + h2 * dx * 0.5 / dt);
  }

  beta[1] = 0.0;
  beta[2] = -beta[0];

  for (k = 0; k < 3; k++) {
    upwM[k] = 0.0;
    upwP[k] = 0.0;
  }

  l1 = hp - beta[0] / lambda[0];
  l2 = hp + beta[2] / lambda[2];

  if (l2 < -TOLDRY && h2 < TOLDRY) {
    upwM[0] += (lambda[0] * alpha[0] - beta[0]) + (lambda[2] * alpha[2] - beta[2]);
  } else {
    if (l1 < -TOLDRY && h1 < TOLDRY) {
      upwP[0] += (lambda[0] * alpha[0] - beta[0]) + (lambda[2] * alpha[2] - beta[2]);
    } else {
      for (k = 0; k < 3; k++) {
        if (lambda[k] > 0.0) {
          upwP[0] += (lambda[k] * alpha[k] - beta[k]) * eigenV[k][0];
          upwP[1] += (lambda[k] * alpha[k] - beta[k]) * eigenV[k][1];
          upwP[2] += (lambda[k] * alpha[k] - beta[k]) * eigenV[k][2];
        } else {
          upwM[0] += (lambda[k] * alpha[k] - beta[k]) * eigenV[k][0];
          upwM[1] += (lambda[k] * alpha[k] - beta[k]) * eigenV[k][1];
          upwM[2] += (lambda[k] * alpha[k] - beta[k]) * eigenV[k][2];
        }
      }
    }
  }

  for (k = 0; k < 3; k++) {
    if (lambdaE[k] > 0.0) {
      upwP[0] += (lambdaE[k] * alpha[k]) * eigenV[k][0];
      upwP[1] += (lambdaE[k] * alpha[k]) * eigenV[k][1];
      upwP[2] += (lambdaE[k] * alpha[k]) * eigenV[k][2];
    } else {
      upwM[0] += (lambdaE[k] * alpha[k]) * eigenV[k][0];
      upwM[1] += (lambdaE[k] * alpha[k]) * eigenV[k][1];
      upwM[2] += (lambdaE[k] * alpha[k]) * eigenV[k][2];
    }
  }

  for (k = 0; k < 3; k++) {
    if (fabs(upwM[k]) < TOL14) upwM[k] = 0.0;
    if (fabs(upwP[k]) < TOL14) upwP[k] = 0.0;
  }
}

//------------------------------------------------------------------------
// Helpers
//------------------------------------------------------------------------

// a conserved state (h, hu, hv) on a bed of elevation z
typedef struct {
  PetscReal h, hu, hv, z;
} State;

// RDycore's (ANUGA-regularized, with h_anuga = 0) velocities
static void Velocities(State s, PetscReal *u, PetscReal *v) {
  *u = (s.h > TINY_H) ? s.hu * s.h / (s.h * s.h) : 0.0;
  *v = (s.h > TINY_H) ? s.hv * s.h / (s.h * s.h) : 0.0;
}

// bed-source limiting used by PetscFluxes/PetscFluctuations (0 none, 2 dt-free clamp); the
// at-rest tests are run with both
static PetscInt positivity_mode = 0;
// sonic band of the kernels under test (0: hard wave-sign switches)
static PetscReal sonic_band_mode = 0.0;

// computes the PETSc-kernel fluxes for the given states and normal
static void PetscFluxes(State L, State R, PetscReal sn, PetscReal cn, PetscReal flux_l[3], PetscReal flux_r[3], PetscReal *amax) {
  PetscReal ul, vl, ur, vr;
  Velocities(L, &ul, &vl);
  Velocities(R, &ur, &vr);
  ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, sn, cn, positivity_mode, 0.0, 0.0, sonic_band_mode, flux_l,
                                      flux_r, amax);
}

// computes the PETSc-kernel fluctuations for the given states and normal, with
// wet-wet clamp coefficients clamp_l, clamp_r (0 disables the clamp)
static void PetscFluctuationsClamped(State L, State R, PetscReal sn, PetscReal cn, PetscReal clamp_l, PetscReal clamp_r, PetscReal dm[3],
                                     PetscReal dp[3]) {
  PetscReal ul, vl, ur, vr, amax;
  Velocities(L, &ul, &vl);
  Velocities(R, &ur, &vr);
  ComputeSWEAugmentedRoeFluctuationsPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, sn, cn, (clamp_l > 0.0) ? 1 : positivity_mode,
                                              clamp_l, clamp_r, sonic_band_mode, dm, dp, &amax);
}

// computes the PETSc-kernel fluctuations for the given states and normal (no clamp)
static void PetscFluctuations(State L, State R, PetscReal sn, PetscReal cn, PetscReal dm[3], PetscReal dp[3]) {
  PetscFluctuationsClamped(L, R, sn, cn, 0.0, 0.0, dm, dp);
}

// normal flux F_n(U) = (h un, hu un + g h^2 cn / 2, hv un + g h^2 sn / 2)
static void NormalFlux(State s, PetscReal sn, PetscReal cn, PetscReal F[3]) {
  PetscReal u, v;
  Velocities(s, &u, &v);
  PetscReal un = u * cn + v * sn;
  F[0]         = s.h * un;
  F[1]         = s.h * u * un + 0.5 * GRAVITY * s.h * s.h * cn;
  F[2]         = s.h * v * un + 0.5 * GRAVITY * s.h * s.h * sn;
}

// deterministic pseudo-random numbers in [0, 1)
static PetscReal Random(void) {
  static unsigned long long seed = 20261030ULL;
  seed                           = seed * 6364136223846793005ULL + 1442695040888963407ULL;
  return (PetscReal)(seed >> 11) / 9007199254740992.0;
}

// a random state: dry with probability p_dry, otherwise depth in [1e-3, 3],
// velocities in [-umax, umax], bed in [0, 2]
static State RandomState(PetscReal p_dry, PetscReal umax) {
  State s;
  s.z = 2.0 * Random();
  if (Random() < p_dry) {
    s.h = s.hu = s.hv = 0.0;
  } else {
    s.h  = 1e-3 + 3.0 * Random();
    s.hu = s.h * umax * (2.0 * Random() - 1.0);
    s.hv = s.h * umax * (2.0 * Random() - 1.0);
  }
  return s;
}

#define NUM_RANDOM 20000

//------------------------------------------------------------------------
// Tests
//------------------------------------------------------------------------

// 1. wet-wet lake at rest over a step, both orientations and several normals:
//    no fluctuations, and each side sees its own hydrostatic pressure
static void TestLakeAtRestWetWet(void **state) {
  const PetscReal eta = 2.0, angles[] = {0.0, 0.3, M_PI / 2, 2.0, M_PI, -1.0};
  const PetscReal zs[][2] = {
      {0.5, 1.2},
      {1.2, 0.5},
      {1.9, 0.0},
      {0.0, 1.9}
  };
  for (size_t a = 0; a < sizeof(angles) / sizeof(angles[0]); a++) {
    PetscReal sn = sin(angles[a]), cn = cos(angles[a]);
    for (size_t i = 0; i < sizeof(zs) / sizeof(zs[0]); i++) {
      State     L = {eta - zs[i][0], 0.0, 0.0, zs[i][0]};
      State     R = {eta - zs[i][1], 0.0, 0.0, zs[i][1]};
      PetscReal dm[3], dp[3], flux_l[3], flux_r[3], amax;
      PetscFluctuations(L, R, sn, cn, dm, dp);
      for (int j = 0; j < 3; j++) {
        assert_true(fabs(dm[j]) < 1e-13);
        assert_true(fabs(dp[j]) < 1e-13);
      }
      PetscFluxes(L, R, sn, cn, flux_l, flux_r, &amax);
      assert_true(flux_l[0] == 0.0 && flux_r[0] == 0.0);
      assert_true(fabs(flux_l[1] - 0.5 * GRAVITY * L.h * L.h * cn) < 1e-13);
      assert_true(fabs(flux_l[2] - 0.5 * GRAVITY * L.h * L.h * sn) < 1e-13);
      assert_true(fabs(flux_r[1] - 0.5 * GRAVITY * R.h * R.h * cn) < 1e-13);
      assert_true(fabs(flux_r[2] - 0.5 * GRAVITY * R.h * R.h * sn) < 1e-13);
    }
  }
}

// 2. shoreline / dry step at rest: the step acts as a wall (no mass flux, the
//    wet side sees its hydrostatic pressure, the dry side sees nothing)
static void TestShorelineAtRest(void **state) {
  const PetscReal sn = 0.0, cn = 1.0;
  for (int orientation = 0; orientation < 2; orientation++) {
    State     wet = {0.8, 0.0, 0.0, 0.0};  // eta = 0.8
    State     dry = {0.0, 0.0, 0.0, 1.5};  // bed above eta
    State     L = orientation ? dry : wet, R = orientation ? wet : dry;
    PetscReal dm[3], dp[3], flux_l[3], flux_r[3], amax;
    PetscFluctuations(L, R, sn, cn, dm, dp);
    for (int j = 0; j < 3; j++) {
      assert_true(fabs(dm[j]) < 1e-13);
      assert_true(fabs(dp[j]) < 1e-13);
    }
    PetscFluxes(L, R, sn, cn, flux_l, flux_r, &amax);
    assert_true(flux_l[0] == 0.0 && flux_r[0] == 0.0);
    assert_true(fabs(flux_l[1] - 0.5 * GRAVITY * L.h * L.h) < 1e-13);
    assert_true(fabs(flux_r[1] - 0.5 * GRAVITY * R.h * R.h) < 1e-13);
  }
}

// 3. large depth ratio at rest (h_R/h_L = 0.1): well-balanced with the
//    Harten-Hyman entropy fix, while RDycore's critical-flow fix (used by the
//    standard Roe solver) would fire and destroy the balance
static void TestLargeDepthRatioAtRest(void **state) {
  const PetscReal sn = 0.0, cn = 1.0;
  State           L = {1.0, 0.0, 0.0, 0.0};
  State           R = {0.1, 0.0, 0.0, 0.9};
  PetscReal       dm[3], dp[3];
  PetscFluctuations(L, R, sn, cn, dm, dp);
  for (int j = 0; j < 3; j++) {
    assert_true(fabs(dm[j]) < 1e-13);
    assert_true(fabs(dp[j]) < 1e-13);
  }

  // RDycore's critical-flow fix: a1 = |u~n - c~| is replaced when a1 < da1
  PetscReal lambda[3], R_[3][3], dW[3], amax;
  ComputeSWERoeEigenspectrum(L.h, 0.0, 0.0, R.h, 0.0, 0.0, sn, cn, lambda, R_, dW, &amax);
  PetscReal ctilde = sqrt(0.5 * GRAVITY * (L.h + R.h));
  PetscReal da1    = 2.0 * (sqrt(GRAVITY * L.h) - sqrt(GRAVITY * R.h));
  assert_true(ctilde < da1);                              // the fix fires...
  assert_true(fabs(lambda[0] - ctilde) > 1e-3 * ctilde);  // ...and changes |lambda_1|
}

// 4. mass identity: flux_l[0] == flux_r[0] for random states
static void TestMassIdentity(void **state) {
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.2, 8.0), R = RandomState(0.2, 8.0);
    if (L.h <= TINY_H && R.h <= TINY_H) continue;
    PetscReal theta = 2.0 * M_PI * Random();
    PetscReal flux_l[3], flux_r[3], amax, dm[3], dp[3], FL[3], FR[3];
    PetscFluxes(L, R, sin(theta), cos(theta), flux_l, flux_r, &amax);
    assert_true(flux_l[0] == flux_r[0]);

    // and the mass fluctuations add up to the jump in normal discharge
    PetscFluctuations(L, R, sin(theta), cos(theta), dm, dp);
    NormalFlux(L, sin(theta), cos(theta), FL);
    NormalFlux(R, sin(theta), cos(theta), FR);
    assert_true(fabs(dm[0] + dp[0] - (FR[0] - FL[0])) < 1e-12 * (1.0 + fabs(FL[0]) + fabs(FR[0])));
  }
}

// 5. flat bed: flux_l == flux_r (the Roe property), and away from transonic
//    states the flux matches the standard Roe solver
static void TestFlatBed(void **state) {
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.0, 8.0), R = RandomState(0.0, 8.0);
    R.z             = L.z;
    PetscReal theta = 2.0 * M_PI * Random();
    PetscReal flux_l[3], flux_r[3], amax;
    PetscFluxes(L, R, sin(theta), cos(theta), flux_l, flux_r, &amax);
    PetscReal scale = 1.0 + 0.5 * GRAVITY * (L.h * L.h + R.h * R.h) + fabs(L.hu) + fabs(L.hv) + fabs(R.hu) + fabs(R.hv);
    for (int j = 0; j < 3; j++) assert_true(fabs(flux_l[j] - flux_r[j]) < 1e-12 * scale);
  }

  // subcritical states with small jumps, for which RDycore's critical-flow fix
  // is inactive
  const State states[][2] = {
      {{1.0, 0.3, 0.1, 0.0},  {1.1, 0.275, 0.0, 0.0} },
      {{2.0, -1.0, 0.5, 0.0}, {1.9, -0.8, 0.6, 0.0}  },
      {{0.5, 0.1, -0.2, 0.0}, {0.52, 0.12, -0.2, 0.0}},
  };
  const PetscReal angles[] = {0.0, 0.7, M_PI / 2, 2.5, -2.0};
  for (size_t s = 0; s < sizeof(states) / sizeof(states[0]); s++) {
    for (size_t a = 0; a < sizeof(angles) / sizeof(angles[0]); a++) {
      State     L = states[s][0], R = states[s][1];
      PetscReal sn = sin(angles[a]), cn = cos(angles[a]);
      PetscReal flux_l[3], flux_r[3], amax;
      PetscFluxes(L, R, sn, cn, flux_l, flux_r, &amax);

      RiemannStateData datal, datar;
      PetscReal        ul, vl, ur, vr, roe_flux[3], roe_amax;
      Velocities(L, &ul, &vl);
      Velocities(R, &ur, &vr);
      datal = (RiemannStateData){.num_states = 1, .h = &L.h, .u = &ul, .v = &vl};
      datar = (RiemannStateData){.num_states = 1, .h = &R.h, .u = &ur, .v = &vr};
      assert_int_equal(0, ComputeSWERoeFlux(&datal, &datar, &sn, &cn, roe_flux, &roe_amax));
      for (int j = 0; j < 3; j++) assert_true(fabs(flux_l[j] - roe_flux[j]) < 1e-12);
      assert_true(fabs(amax - roe_amax) < 1e-12);
    }
  }
}

// 6. SERGHEI parity: fluctuations match the reference port for n = (1, 0) and
//    (0, +-1) over random wet/dry, step, and transonic states
static void TestSergheiParity(void **state) {
  const PetscReal normals[][2] = {
      {1.0, 0.0 },
      {0.0, 1.0 },
      {0.0, -1.0},
  };
  int num_transonic = 0, num_wetdry = 0;
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.25, 10.0), R = RandomState(0.25, 10.0);
    if (L.h <= TINY_H && R.h <= TINY_H) continue;
    if (L.h <= TINY_H || R.h <= TINY_H) num_wetdry++;
    for (int n = 0; n < 3; n++) {
      PetscReal nx = normals[n][0], ny = normals[n][1];
      PetscReal s1[4] = {L.h, L.hu, L.hv, L.z}, s2[4] = {R.h, R.hu, R.hv, R.z};
      PetscReal upwM[3], upwP[3], dm[3], dp[3];
      SergheiRoe(s1, s2, 0.0, 1.0, nx, ny, upwM, upwP);  // dt = 0: no wet-wet clamp
      PetscFluctuations(L, R, ny, nx, dm, dp);

      PetscReal ul, vl, ur, vr;
      Velocities(L, &ul, &vl);
      Velocities(R, &ur, &vr);
      PetscReal unl = ul * nx + vl * ny, unr = ur * nx + vr * ny;
      if ((unl - sqrt(GRAVITY * L.h) < 0 && unr - sqrt(GRAVITY * R.h) > 0) || (unl + sqrt(GRAVITY * L.h) < 0 && unr + sqrt(GRAVITY * R.h) > 0)) {
        num_transonic++;
      }

      PetscReal scale = 1.0 + 0.5 * GRAVITY * (L.h * L.h + R.h * R.h) + fabs(L.hu) + fabs(L.hv) + fabs(R.hu) + fabs(R.hv);
      for (int j = 0; j < 3; j++) {
        assert_true(fabs(dm[j] - upwM[j]) < 1e-13 * scale);
        assert_true(fabs(dp[j] - upwP[j]) < 1e-13 * scale);
      }
    }
  }
  // make sure the table exercises the interesting branches
  assert_true(num_transonic > 100);
  assert_true(num_wetdry > 100);
}

// 6b. parity with SERGHEI with the wet-wet subcritical clamp active. SERGHEI's
//     dx/(2 dt) maps to RDycore's clamp coefficient A/(2 L dt); a large dt/dx
//     makes the clamp bind often. Both RDycore kernels must match.
static void TestSergheiParityWithClamp(void **state) {
  const PetscReal dt = 100.0, dx = 10.0, clamp = 0.5 * dx / dt;
  int             num_clamped = 0;
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.25, 10.0), R = RandomState(0.25, 10.0);
    if (L.h <= TINY_H && R.h <= TINY_H) continue;
    PetscReal s1[4] = {L.h, L.hu, L.hv, L.z}, s2[4] = {R.h, R.hu, R.hv, R.z};
    PetscReal upwM[3], upwP[3], dm[3], dp[3], dm0[3], dp0[3];
    SergheiRoe(s1, s2, dt, dx, 1.0, 0.0, upwM, upwP);
    PetscFluctuationsClamped(L, R, 0.0, 1.0, clamp, clamp, dm, dp);
    PetscFluctuations(L, R, 0.0, 1.0, dm0, dp0);
    if (fabs(dm[0] - dm0[0]) > 1e-12 || fabs(dp[0] - dp0[0]) > 1e-12) num_clamped++;

    PetscReal ul, vl, ur, vr;
    Velocities(L, &ul, &vl);
    Velocities(R, &ur, &vr);
    SWEState   qL = {L.h, L.hu, L.hv}, qR = {R.h, R.hu, R.hv};
    CeedScalar ceed_flux_l[3], ceed_flux_r[3], ceed_amax, petsc_flux_l[3], petsc_flux_r[3], petsc_amax;
    SWERiemannFlux_AugmentedRoe(GRAVITY, TINY_H, 0.0, qL, qR, L.z, R.z, 0.0, 1.0, 1, clamp, clamp, 0.0, ceed_flux_l, ceed_flux_r, &ceed_amax);
    ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, 0.0, 1.0, 1, clamp, clamp, 0.0, petsc_flux_l,
                                        petsc_flux_r, &petsc_amax);

    PetscReal scale = 1.0 + 0.5 * GRAVITY * (L.h * L.h + R.h * R.h) + fabs(L.hu) + fabs(L.hv) + fabs(R.hu) + fabs(R.hv);
    for (int j = 0; j < 3; j++) {
      assert_true(fabs(dm[j] - upwM[j]) < 1e-13 * scale);
      assert_true(fabs(dp[j] - upwP[j]) < 1e-13 * scale);
      assert_true(fabs(ceed_flux_l[j] - petsc_flux_l[j]) < 1e-13 * scale);
      assert_true(fabs(ceed_flux_r[j] - petsc_flux_r[j]) < 1e-13 * scale);
    }
  }
  assert_true(num_clamped > 50);
}

// 6c. Houston1km regression: a shallow cell on a 0.27 m bed step next to a
//     deeper cell flowing away from it. Without the clamp the edge drains
//     about 0.04 m^2/s from the left cell whatever its depth; with it, one
//     explicit step (A = 4.9e5 m^2, L = 990 m, dt = 10 s) never removes more
//     water than the left cell holds.
static void TestShallowCellOnBedStep(void **state) {
  const PetscReal A = 490050.0, Ledge = 990.0, dt = 10.0, clamp = 0.5 * A / (Ledge * dt);
  const PetscReal hls[] = {0.0236, 0.0044, 1e-3, 1e-4, 1e-5, 1e-6};
  for (size_t k = 0; k < sizeof(hls) / sizeof(hls[0]); k++) {
    State     L = {hls[k], 0.0, 0.074 * hls[k], 25.9}, R = {0.29439, 0.0, 0.2836 * 0.29439, 25.633};
    PetscReal ul, vl, ur, vr, flux_l[3], flux_r[3], amax, flux0_l[3], flux0_r[3];
    Velocities(L, &ul, &vl);
    Velocities(R, &ur, &vr);
    ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, 1.0, 0.0, 1, clamp, clamp, 0.0, flux_l, flux_r, &amax);
    ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, 1.0, 0.0, 0, 0.0, 0.0, 0.0, flux0_l, flux0_r, &amax);
    assert_true(flux0_l[0] > 0.03);                  // unclamped: drains regardless of depth
    assert_true(flux_l[0] * dt * Ledge / A <= L.h);  // clamped: cannot overdraw the left cell
  }
}

static void TestPetscCeedDrift(void **state);

// 6d. dt-free clamp (positivity 2) on the Houston1km edge: the mass flux out of the shallow left
//     cell is bounded by h_L (|u_n,L| + |lambda_1|), so it vanishes with h_L, unlike the
//     unlimited flux (about 0.04 m^2/s at every depth)
static void TestSpeedClampVanishingOutflow(void **state) {
  const PetscReal hls[] = {0.0236, 0.0044, 1e-3, 1e-4, 1e-5, 1e-6};
  for (size_t k = 0; k < sizeof(hls) / sizeof(hls[0]); k++) {
    State     L = {hls[k], 0.0, 0.074 * hls[k], 25.9}, R = {0.29439, 0.0, 0.2836 * 0.29439, 25.633};
    PetscReal ul, vl, ur, vr, flux_l[3], flux_r[3], amax;
    Velocities(L, &ul, &vl);
    Velocities(R, &ur, &vr);
    ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, 1.0, 0.0, 2, 0.0, 0.0, 0.0, flux_l, flux_r, &amax);
    // |lambda_1| <= |u~_n| + c~ <= amax
    assert_true(flux_l[0] <= L.h * (fabs(vl) + amax) + 1e-14);
  }
}

// 6e. dt-free clamp: states at rest are unchanged (the clamp is inactive when lambda_k alpha_k =
//     beta_k), and the CEED and PETSc kernels agree on random states
static void TestSpeedClampAtRestAndParity(void **state) {
  positivity_mode = 2;
  TestLakeAtRestWetWet(state);
  TestShorelineAtRest(state);
  TestLargeDepthRatioAtRest(state);
  TestPetscCeedDrift(state);
  positivity_mode = 0;

  // the clamp binds for a good fraction of random wet-wet states
  int num_clamped = 0;
  for (int i = 0; i < NUM_RANDOM; i++) {
    State     L = RandomState(0.0, 2.0), R = RandomState(0.0, 2.0);
    PetscReal dm0[3], dp0[3], dm2[3], dp2[3];
    PetscFluctuations(L, R, 0.0, 1.0, dm0, dp0);
    positivity_mode = 2;
    PetscFluctuations(L, R, 0.0, 1.0, dm2, dp2);
    positivity_mode = 0;
    if (fabs(dm2[0] - dm0[0]) > 1e-12) num_clamped++;
  }
  assert_true(num_clamped > 20);
}

// 6f. continuous dry switch: the CEED and PETSc blended kernels agree, states at rest with dry or
//     fully wet cells are unchanged, and the blend is the plain flux outside the dry band
static void TestDryBandBlend(void **state) {
  const PetscReal h_wet = 1e-5;
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.2, 2.0), R = RandomState(0.2, 2.0);
    // put a third of the left states inside the band
    if (i % 3 == 0 && L.h > 0.0) {
      PetscReal scale = (2e-7 + 9e-6 * Random()) / L.h;
      L.h *= scale;
      L.hu *= scale;
      L.hv *= scale;
    }
    if (L.h <= TINY_H && R.h <= TINY_H) continue;
    PetscReal ul, vl, ur, vr;
    Velocities(L, &ul, &vl);
    Velocities(R, &ur, &vr);
    SWEState   qL = {L.h, L.hu, L.hv}, qR = {R.h, R.hu, R.hv};
    CeedScalar cfl[3], cfr[3], camax;
    PetscReal  pfl[3], pfr[3], pamax, ofl[3], ofr[3], oamax;
    SWERiemannFlux_AugmentedRoeBlended(GRAVITY, TINY_H, 0.0, qL, qR, L.z, R.z, 0.0, 1.0, 2, 0.0, 0.0, 0.0, h_wet, cfl, cfr, &camax);
    ComputeSWEAugmentedRoeFluxBlendedPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, 0.0, 1.0, 2, 0.0, 0.0, 0.0, h_wet, pfl, pfr,
                                               &pamax);
    ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, L.h, ul, vl, L.z, R.h, ur, vr, R.z, 0.0, 1.0, 2, 0.0, 0.0, 0.0, ofl, ofr, &oamax);
    PetscReal scale   = 1.0 + 0.5 * GRAVITY * (L.h * L.h + R.h * R.h) + fabs(L.hu) + fabs(L.hv) + fabs(R.hu) + fabs(R.hv);
    int       outside = (L.h <= TINY_H || L.h >= h_wet) && (R.h <= TINY_H || R.h >= h_wet);
    for (int j = 0; j < 3; j++) {
      assert_true(fabs(cfl[j] - pfl[j]) < 1e-13 * scale);
      assert_true(fabs(cfr[j] - pfr[j]) < 1e-13 * scale);
      if (outside) {
        assert_true(fabs(pfl[j] - ofl[j]) < 1e-13 * scale);
        assert_true(fabs(pfr[j] - ofr[j]) < 1e-13 * scale);
      }
    }
    assert_true(pfl[0] == pfr[0]);  // mass conserved
  }
}

// 7. rotation invariance: rotating the normal and the velocities together
//    rotates the fluxes
static void TestRotationInvariance(void **state) {
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.2, 8.0), R = RandomState(0.2, 8.0);
    if (L.h <= TINY_H && R.h <= TINY_H) continue;
    PetscReal theta = 2.0 * M_PI * Random(), phi = 2.0 * M_PI * Random();
    PetscReal c = cos(phi), s = sin(phi);

    PetscReal flux_l[3], flux_r[3], amax;
    PetscFluxes(L, R, sin(theta), cos(theta), flux_l, flux_r, &amax);

    State     Lr = {L.h, c * L.hu - s * L.hv, s * L.hu + c * L.hv, L.z};
    State     Rr = {R.h, c * R.hu - s * R.hv, s * R.hu + c * R.hv, R.z};
    PetscReal flux_lr[3], flux_rr[3], amax_r;
    PetscFluxes(Lr, Rr, sin(theta + phi), cos(theta + phi), flux_lr, flux_rr, &amax_r);

    PetscReal scale = 1.0 + 0.5 * GRAVITY * (L.h * L.h + R.h * R.h) + fabs(L.hu) + fabs(L.hv) + fabs(R.hu) + fabs(R.hv);
    assert_true(fabs(flux_lr[0] - flux_l[0]) < 1e-12 * scale);
    assert_true(fabs(flux_lr[1] - (c * flux_l[1] - s * flux_l[2])) < 1e-12 * scale);
    assert_true(fabs(flux_lr[2] - (s * flux_l[1] + c * flux_l[2])) < 1e-12 * scale);
    assert_true(fabs(flux_rr[1] - (c * flux_r[1] - s * flux_r[2])) < 1e-12 * scale);
    assert_true(fabs(flux_rr[2] - (s * flux_r[1] + c * flux_r[2])) < 1e-12 * scale);
    assert_true(fabs(amax_r - amax) < 1e-12 * (1.0 + amax));
  }
}

// 8. PETSc vs CEED kernel drift: identical outputs on the same inputs
// 6g. sonic band (implicit default): states at rest are unchanged, and the CEED and PETSc kernels
//     agree exactly on random states
static void TestSonicBandAtRestAndParity(void **state) {
  positivity_mode = 2;
  sonic_band_mode = 0.2;
  TestLakeAtRestWetWet(state);
  TestShorelineAtRest(state);
  TestLargeDepthRatioAtRest(state);
  TestPetscCeedDrift(state);
  sonic_band_mode = 0.0;
  positivity_mode = 0;
}

// 6h. sonic band on an edge of the Turning_30m crop (cell 2869 -> 11037: a 0.33 m deep
//     supercritical cell below a 1.43 m bed step, with a 0.06 m deep upper neighbour). Along the
//     Newton direction that stalled the implicit solver, the Harten-Hyman-corrected lambda_3 passes
//     through 0 and, without the band, the fluxes jump (the bed-source wave and the wet-wet clamp
//     switch sides). With the band the fluxes are continuous.
static void TestSonicBandContinuity(void **state) {
  const PetscReal q0[6] = {0.33332005412192195, -0.8744936904132853,  -0.8968661421424838,
                           0.06029408044169912, -0.07847342141175445, -0.05430351644801719};
  const PetscReal dq[6] = {0.0007512822683204502, -0.003286899053532919,  0.007373651846956344,
                           9.197440232546632e-06, -2.239975089112834e-05, -6.345682703444611e-06};
  const PetscReal zl = 25.833333333333332, zr = 27.266666666666666, sn = 0.9683040231105331, cn = -0.24977453598787083;
  const int       n = 20000;
  positivity_mode   = 2;
  for (int band = 0; band < 2; band++) {
    sonic_band_mode    = band ? 0.2 : 0.0;
    PetscReal max_jump = 0.0, prev[6] = {0};
    for (int i = 0; i <= n; i++) {
      PetscReal t = 0.01 * i / n, q[6];
      for (int j = 0; j < 6; j++) q[j] = q0[j] + t * dq[j];
      // velocities with the implicit solver's ANUGA regularization (h_anuga = 1e-3)
      PetscReal dl = q[0] * q[0] + 1e-6, dr = q[3] * q[3] + 1e-6;
      PetscReal fl[3], fr[3], amax;
      ComputeSWEAugmentedRoeFluxPointwise(GRAVITY, TINY_H, q[0], q[1] * q[0] / dl, q[2] * q[0] / dl, zl, q[3], q[4] * q[3] / dr, q[5] * q[3] / dr, zr,
                                          sn, cn, positivity_mode, 0.0, 0.0, sonic_band_mode, fl, fr, &amax);
      PetscReal cur[6] = {fl[0], fl[1], fl[2], fr[0], fr[1], fr[2]};
      if (i)
        for (int j = 0; j < 6; j++) max_jump = fmax(max_jump, fabs(cur[j] - prev[j]));
      for (int j = 0; j < 6; j++) prev[j] = cur[j];
    }
    print_message("sonic band %g: largest flux change between neighbouring samples = %.3e\n", sonic_band_mode, max_jump);
    if (band) assert_true(max_jump < 1e-5);
    else assert_true(max_jump > 0.1);
  }
  sonic_band_mode = 0.0;
  positivity_mode = 0;
}

static void TestPetscCeedDrift(void **state) {
  for (int i = 0; i < NUM_RANDOM; i++) {
    State L = RandomState(0.2, 10.0), R = RandomState(0.2, 10.0);
    if (L.h <= TINY_H && R.h <= TINY_H) continue;
    PetscReal theta = 2.0 * M_PI * Random();
    PetscReal sn = sin(theta), cn = cos(theta);

    PetscReal flux_l[3], flux_r[3], amax;
    PetscFluxes(L, R, sn, cn, flux_l, flux_r, &amax);

    SWEState   qL = {L.h, L.hu, L.hv}, qR = {R.h, R.hu, R.hv};
    CeedScalar ceed_flux_l[3], ceed_flux_r[3], ceed_amax;
    SWERiemannFlux_AugmentedRoe(GRAVITY, TINY_H, 0.0, qL, qR, L.z, R.z, sn, cn, positivity_mode, 0.0, 0.0, sonic_band_mode, ceed_flux_l, ceed_flux_r,
                                &ceed_amax);

    for (int j = 0; j < 3; j++) {
      assert_true(flux_l[j] == ceed_flux_l[j]);
      assert_true(flux_r[j] == ceed_flux_r[j]);
    }
    assert_true(amax == ceed_amax);
  }
}

// 9. zero-eigenvalue guard: u~n = +-c~ (lambda_1 = 0 or lambda_3 = 0) with a
//    bed step produces finite fluxes
static void TestZeroEigenvalueGuard(void **state) {
  const PetscReal h = 1.0, c = sqrt(GRAVITY * h);
  for (int sign = -1; sign <= 1; sign += 2) {
    State     L = {h, sign * h * c, 0.0, 0.0};
    State     R = {h, sign * h * c, 0.0, 0.3};
    PetscReal flux_l[3], flux_r[3], amax, dm[3], dp[3];
    PetscFluxes(L, R, 0.0, 1.0, flux_l, flux_r, &amax);
    PetscFluctuations(L, R, 0.0, 1.0, dm, dp);
    for (int j = 0; j < 3; j++) {
      assert_true(isfinite(flux_l[j]) && isfinite(flux_r[j]));
      assert_true(isfinite(dm[j]) && isfinite(dp[j]));
    }
    assert_true(isfinite(amax));
  }
}

static int    argc_ = 0;
static char **argv_ = NULL;

// Called in advance of tests
static int Setup(void **state) { return RDyInit(argc_, argv_, "test_augmented_roe - a unit test for the augmented Roe solver."); }

// Called upon completion of tests
static int Teardown(void **state) { return RDyFinalize(); }

int main(int argc, char *argv[]) {
  // Jot down our command line args to allow PETSc access to them.
  argc_ = argc;
  argv_ = argv;

  // Define our set of unit tests.
  const struct CMUnitTest tests[] = {
      cmocka_unit_test(TestLakeAtRestWetWet),
      cmocka_unit_test(TestShorelineAtRest),
      cmocka_unit_test(TestLargeDepthRatioAtRest),
      cmocka_unit_test(TestMassIdentity),
      cmocka_unit_test(TestFlatBed),
      cmocka_unit_test(TestSergheiParity),
      cmocka_unit_test(TestSergheiParityWithClamp),
      cmocka_unit_test(TestShallowCellOnBedStep),
      cmocka_unit_test(TestSpeedClampVanishingOutflow),
      cmocka_unit_test(TestSpeedClampAtRestAndParity),
      cmocka_unit_test(TestDryBandBlend),
      cmocka_unit_test(TestRotationInvariance),
      cmocka_unit_test(TestPetscCeedDrift),
      cmocka_unit_test(TestZeroEigenvalueGuard),
      cmocka_unit_test(TestSonicBandAtRestAndParity),
      cmocka_unit_test(TestSonicBandContinuity),
  };

  // The last two arguments are for setup and teardown functions.
  // (See https://api.cmocka.org/group__cmocka__exec.html)
  return cmocka_run_group_tests(tests, Setup, Teardown);
}
