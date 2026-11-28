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
  CeedScalar augroe_positivity;  // augmented Roe bed-source limiting: 0 none, 1 SERGHEI's dt clamp, 2 dt-free clamp
  CeedScalar augroe_h_wet;       // augmented Roe dry band: fluxes are blended over (tiny_h, h_wet); <= tiny_h disables
  CeedScalar hr_h_wet;           // hydrostatic reconstruction dry band on reconstructed depths; <= tiny_h disables
  CeedScalar augroe_sonic_band;  // augmented Roe sonic band (relative to c~) for wave-sign switches; 0 disables
  CeedScalar outflow_band;       // critical-outflow turn-on band (normal Froude number); 0 disables
};

struct SWEState_ {
  CeedScalar h, hu, hv;
};
typedef struct SWEState_ SWEState;

#endif
