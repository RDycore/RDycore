#ifndef SWE_RIEMANN_FLUX_TYPE_CEED_H
#define SWE_RIEMANN_FLUX_TYPE_CEED_H

// Riemann solver types supported by the flux Q-functions and their Jacobians
typedef enum {
  RIEMANN_FLUX_ROE,
  RIEMANN_FLUX_UPWIND_ROE,
  RIEMANN_FLUX_HLLC,
} RiemannFluxType;

#endif
