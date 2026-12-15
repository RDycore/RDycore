#ifndef RDYTRACERIMPL_H
#define RDYTRACERIMPL_H

#include <ceed/types.h>
#include <petscsys.h>
#include <private/rdycoreimpl.h>
#include <private/rdyoperatorimpl.h>

PETSC_INTERN PetscErrorCode CreateTracerQFunctionContext(Ceed, const RDyConfig, CeedQFunctionContext *);

#endif
