#ifndef RDY_DRIVER_AMR_H
#define RDY_DRIVER_AMR_H

#include <rdycore.h>

extern const char *rdy_amr_help_str;

PetscErrorCode RDyDriverShouldUseAMR(PetscBool default_amr, PetscBool *use_amr);
PetscErrorCode RDyDriverRunAMR(RDy rdy);

#endif
