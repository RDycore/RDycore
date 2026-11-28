#ifndef SWE_CRITICAL_OUTFLOW_CEED_H
#define SWE_CRITICAL_OUTFLOW_CEED_H

#include <ceed/types.h>

// disable compiler warnings for implicitly-declared math functions known to
// the JIT compiler
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wimplicit-function-declaration"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wimplicit-function-declaration"

/// Weight of the critical-outflow boundary flux. The critical-outflow flux is zero while the
/// normal discharge q = hu cn + hv sn points into the domain and jumps to the Roe flux against a
/// vanishing critical depth (q^2/g)^(1/3) as q turns outward, so the residual is discontinuous at
/// q = 0 (and the ghost depth has an infinite derivative there). With band > 0 the outflow flux is
/// multiplied by the C^1 smoothstep w = 3 s^2 - 2 s^3, s = q / (band h sqrt(g h)) clipped to [0, 1],
/// i.e. it is turned on over normal Froude numbers 0 to band. With band <= 0, w = 1.
/// Used by the PETSc and CEED residuals and by the analytic Jacobians.
/// @param [in]  gravity gravitational acceleration
/// @param [in]  h       depth of the interior cell
/// @param [in]  q       normal discharge of the interior cell (positive out of the domain)
/// @param [in]  band    turn-on band in normal Froude number (<= 0: off)
/// @param [out] dw_dh   derivative of the weight with respect to h
/// @param [out] dw_dq   derivative of the weight with respect to q
/// @return the weight in [0, 1]
CEED_QFUNCTION_HELPER CeedScalar SWECriticalOutflowWeight(const CeedScalar gravity, const CeedScalar h, const CeedScalar q, const CeedScalar band,
                                                          CeedScalar *dw_dh, CeedScalar *dw_dq) {
  *dw_dh = 0.0;
  *dw_dq = 0.0;
  if (!(band > 0.0)) return 1.0;
  const CeedScalar hp = (h > 0.0) ? h : 0.0;
  const CeedScalar qw = band * hp * sqrt(gravity * hp);  // q at which the outflow is fully on
  if (q <= 0.0 || !(qw > 0.0)) return 0.0;
  if (q >= qw) return 1.0;
  const CeedScalar s     = q / qw;
  const CeedScalar dw_ds = 6.0 * s * (1.0 - s);
  // qw = band sqrt(g) h^{3/2}: dqw/dh = 1.5 qw / h
  *dw_dq = dw_ds / qw;
  *dw_dh = -dw_ds * s * 1.5 / hp;
  return s * s * (3.0 - 2.0 * s);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop

#endif
