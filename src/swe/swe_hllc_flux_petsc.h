#ifndef SWE_HLLC_FLUX_PETSC_H
#define SWE_HLLC_FLUX_PETSC_H

#include "swe_hllc_flux_ceed.h"
#include "swe_types_petsc.h"

/// Computes HLLC fluxes from the depths and velocities of the left and right states, with the
/// kernel used by the CEED backend (SWERiemannFlux_HLLCPrimitive). Edges with both depths at or
/// below tiny_h get zero fluxes.
/// @param [in]  datal, datar  left and right Riemann states (h, u, v)
/// @param [in]  sn, cn        sines and cosines of the edge normal angles
/// @param [in]  tiny_h        water height at or below which a state is dry
/// @param [out] fij           fluxes (3 per edge)
/// @param [out] amax          maximum wave speeds
static inline PetscErrorCode ComputeSWEHLLCFlux(RiemannStateData *datal, RiemannStateData *datar, const PetscReal *sn, const PetscReal *cn,
                                                const PetscReal tiny_h, PetscReal *fij, PetscReal *amax) {
  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < datal->num_states; ++i) {
    if (datal->h[i] > tiny_h || datar->h[i] > tiny_h) {
      SWERiemannFlux_HLLCPrimitive(GRAVITY, datal->h[i], datal->u[i], datal->v[i], datar->h[i], datar->u[i], datar->v[i], sn[i], cn[i], &fij[3 * i],
                                   &amax[i]);
    } else {
      fij[3 * i + 0] = fij[3 * i + 1] = fij[3 * i + 2] = 0.0;
      amax[i]                                          = 0.0;
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

#endif  // SWE_HLLC_FLUX_PETSC_H
