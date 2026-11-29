#ifndef CELL_COURANT_CEED_H
#define CELL_COURANT_CEED_H

// Q-functions that scatter the per-side edge Courant numbers amax * L * dt / A
// written by the flux operators (their "courant_number" outputs) to the cells
// on either side of each edge. Applied through cell restrictions, the
// contributions are summed, giving the per-cell Courant number
// dt * sum_e amax_e * L_e / A.

#include <ceed/types.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvla"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wvla"

// interior edges: in[0] = courant_number[2] (left, right); out[0] = cell_left, out[1] = cell_right
CEED_QFUNCTION(CellCourant_Interior)(void *ctx, CeedInt Q, const CeedScalar *const in[], CeedScalar *const out[]) {
  const CeedScalar(*cnum)[CEED_Q_VLA] = (const CeedScalar(*)[CEED_Q_VLA])in[0];
  CeedScalar *cell_L                  = out[0];
  CeedScalar *cell_R                  = out[1];
  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) {
    cell_L[i] = cnum[0][i];
    cell_R[i] = cnum[1][i];
  }
  return 0;
}

// boundary edges: in[0] = courant_number[1]; out[0] = cell_left
CEED_QFUNCTION(CellCourant_Boundary)(void *ctx, CeedInt Q, const CeedScalar *const in[], CeedScalar *const out[]) {
  const CeedScalar *cnum   = in[0];
  CeedScalar       *cell_L = out[0];
  CeedPragmaSIMD for (CeedInt i = 0; i < Q; i++) { cell_L[i] = cnum[i]; }
  return 0;
}

#pragma GCC diagnostic pop
#pragma clang diagnostic pop

#endif
