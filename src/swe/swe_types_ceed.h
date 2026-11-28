#ifndef SWE_TYPES_CEED_H
#define SWE_TYPES_CEED_H

#include "swe_ceed.h"

// Q-function context with data attached
typedef struct SWEContext_ *SWEContext;
struct SWEContext_ {
  CeedScalar dtime;
  CeedScalar tiny_h;
  CeedScalar h_anuga_regular;
  CeedScalar gravity;
  CeedScalar xq2018_threshold;
  CeedScalar augroe_positivity;
  CeedScalar augroe_h_wet;  // augmented Roe dry band: fluxes are blended over (tiny_h, h_wet); <= tiny_h disables  // augmented Roe bed-source
                            // limiting: 0 none, 1 SERGHEI's dt clamp, 2 dt-free clamp
};

struct SWEState_ {
  CeedScalar h, hu, hv;
};
typedef struct SWEState_ SWEState;

#endif
