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
  CeedScalar wetwet_clamp;  // 1: apply the augmented Roe wet-wet subcritical clamp (explicit runs), 0: off
};

struct SWEState_ {
  CeedScalar h, hu, hv;
};
typedef struct SWEState_ SWEState;

#endif
