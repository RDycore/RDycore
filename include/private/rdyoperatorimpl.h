#ifndef RDYOPERATORIMPL_H
#define RDYOPERATORIMPL_H

#include <ceed/ceed.h>
#include <petsc/private/petscimpl.h>
#include <private/rdyboundaryimpl.h>
#include <private/rdyconditionimpl.h>
#include <private/rdyconfigimpl.h>
#include <private/rdymeshimpl.h>
#include <private/rdyregionimpl.h>
#include <rdycore.h>  // for MAX_NAME_LEN

//--------------------------------
// Maximum Wave Speed Diagnostics
//--------------------------------

// This diagnostic structure captures information about the conditions under
// which the maximum courant number is encountered. If you change this struct,
// update the call to MPI_Type_create_struct in InitCourantNumberDiagnostics
// below.
typedef struct {
  PetscReal max_courant_num;  // maximum courant number
  PetscInt  global_edge_id;   // edge at which the max courant number was encountered
  PetscInt  global_cell_id;   // cell in which the max courant number was encountered
} CourantNumberDiagnostics;

// MPI datatype and operator for reducing CourantNumberDiagnostics with MPI_AllReduce,
// and related initialization function
extern MPI_Datatype         MPI_COURANT_NUMBER_DIAGNOSTICS;
extern MPI_Op               MPI_MAX_COURANT_NUMBER;
PETSC_INTERN PetscErrorCode InitCourantNumberDiagnostics(void);

//------------------------------
// General Operator Diagnostics
//------------------------------

/// This type encapsulates all operator diagnostics.
typedef struct {
  /// information about the maximum wave speed
  CourantNumberDiagnostics courant_number;
  /// whether the diagnostics are up to date
  PetscBool updated;
} OperatorDiagnostics;

//----------
// Operator
//----------

// This type and its related functions define an interface for creating a
// nonlinear operator F that computes the time derivative du/dt of a local
// solution vector u at time t:
//
// F(u, t) -> du/dt
//
typedef struct Operator {
  // simulation configuration defining physics, numerics, etc
  RDyConfig *config;

  // number of solution components and component names
  PetscInt num_components;
  char   **field_names;

  // DM and mesh defining the computational domain
  DM       dm;
  RDyMesh *mesh;

  // regions and boundaries in computational domain local to this process
  PetscInt     num_regions;
  RDyRegion   *regions;  // pointer to RDy-owned regions array
  PetscInt     num_boundaries;
  RDyBoundary *boundaries;  // pointer to RDy-owned boundaries array

  // boundary conditions corresponding to boundaries
  RDyCondition *boundary_conditions;  // pointer to RDy-owned boundary_conditions array

  // CEED backends
  union {
    struct {
      // CEED flux and source operators (each composed of sub-operators, see
      // CreateOperator in src/operator.c)
      CeedOperator flux, source;
      CeedOperator muscl_interior_flux;  // MUSCL interior sub-op applied separately (MPI-safe)

      // timestep last set on operators
      PetscReal dt;

      // bookkeeping vectors
      CeedVector u_local, rhs, sources;

      // for well balancing
      CeedVector   eta_vertices;
      CeedOperator eta_vertices_operator;

      // domain-wide flux_divergence vector;
      CeedVector flux_divergence;

      // MUSCL slope reconstruction data (only allocated when use_slope_reconstruction is true)
      PetscBool    use_slope_reconstruction;
      PetscBool    use_limiter;                 // minmod limiter (default on with -second_order)
      PetscScalar *grad_h, *grad_hu, *grad_hv;  // [num_cells * 2]: [c*2+0]=dq/dx, [c*2+1]=dq/dy
      PetscReal   *ls_grad_coeffs;              // [num_internal_edges * 4]: precomputed LS gradient coefficients
      CeedVector   q_reconstructed;             // [num_owned_internal_edges * 6]: h_L,hu_L,hv_L,h_R,hu_R,hv_R

      // domain-wide primitive variables vector (current step, output from source Q-function)
      CeedVector primitive_variables;
      // domain-wide primitive variables accumulation vector (dt-weighted sum)
      CeedVector primitive_variables_accum;

      // instantaneous external source snapshot and accumulation for time-averaged source output
      CeedVector ceed_src_inst;   // instantaneous source snapshot
      CeedVector ceed_src_accum;  // running sum for time averaging
    } ceed;
  };

  // domain-wide flux divergence data
  Vec flux_divergence;

  // domain-wide primitive variables (current step; 3 components: h, u, v)
  Vec primitive_variables;
  // domain-wide primitive variables accumulation (dt-weighted sum)
  Vec primitive_variables_accum;

  // source output snapshot and accumulation
  Vec src_inst;   // instantaneous source snapshot (PETSc backend)
  Vec src_accum;  // running sum for time averaging (PETSc backend)

  //-------------
  // diagnostics 
  //-------------

  OperatorDiagnostics diagnostics;
} Operator;

PETSC_INTERN PetscErrorCode CreateOperator(RDyConfig *, DM, RDyMesh *, PetscInt, PetscInt, RDyRegion *, PetscInt, RDyBoundary *, RDyCondition *,
                                           Operator **);
PETSC_INTERN PetscErrorCode DestroyOperator(Operator **);

// operator timestepping function
PETSC_INTERN PetscErrorCode ApplyOperator(Operator *, PetscReal, Vec, Vec);

//--------------------------------------------------
// CEED/PETSc Flux and Source Operator Constructors
//--------------------------------------------------

PETSC_INTERN PetscErrorCode CreateCeedFluxOperator(RDyConfig *, RDyMesh *, PetscInt, RDyBoundary *, RDyCondition *, CeedVector *, CeedOperator *);
PETSC_INTERN PetscErrorCode CreateCeedFluxHROperator(RDyConfig *, RDyMesh *, PetscInt, RDyBoundary *, RDyCondition *, CeedOperator *);
PETSC_INTERN PetscErrorCode CreateCeedBoundaryFluxSuboperator(const RDyConfig, RDyMesh *, CeedVector *, RDyBoundary *, RDyCondition, CeedOperator *);
PETSC_INTERN PetscErrorCode CreateCeedFluxOperatorReconstructed(RDyConfig *, RDyMesh *, PetscInt, RDyBoundary *, RDyCondition *, CeedVector *,
                                                                CeedVector *, CeedOperator *, CeedOperator *);
PETSC_INTERN PetscErrorCode PrecomputeLSGradCoeffs(MPI_Comm, RDyMesh *, PetscReal *);
PETSC_INTERN PetscErrorCode ComputeLeastSquaresGradients(RDyMesh *, const PetscReal *, const PetscScalar *, PetscScalar *, PetscScalar *,
                                                         PetscScalar *);
PETSC_INTERN PetscErrorCode CommunicateCellGradients(DM, RDyMesh *, PetscScalar *, PetscScalar *, PetscScalar *);
PETSC_INTERN PetscErrorCode ReconstructFaceValues(RDyMesh *, const PetscScalar *, const PetscScalar *, const PetscScalar *, const PetscScalar *,
                                                  RDyLimiterType, CeedScalar *);
PETSC_INTERN PetscErrorCode CreateCeedSourceOperator(RDyConfig *, RDyMesh *, CeedOperator *);
PETSC_INTERN PetscErrorCode CreateCeedSourceHROperator(RDyConfig *, RDyMesh *, CeedOperator *);
PETSC_INTERN PetscErrorCode CreateCeedEtaVerticesVector(RDyMesh *, CeedVector *);
PETSC_INTERN PetscErrorCode CreateCeedEtaVerticesOperator(RDyConfig *, RDyMesh *, CeedVector *, CeedOperator *);

//----------------------
// Operator Data Access
//----------------------

// This type provides access to multi-component operator data.
typedef struct {
  PetscInt    num_components;  // number of data components
  PetscReal **values;          // array of values ([component][index])
  PetscReal  *array_pointer;   // pointer to CEED/PETSc array owning data (used internally for regional/domain data)
} OperatorData;

PETSC_INTERN PetscErrorCode DestroyOperatorData(OperatorData *);

PETSC_INTERN PetscErrorCode SetOperatorBoundaryValues(Operator *, RDyBoundary, PetscInt, PetscInt, PetscInt, PetscReal *);
PETSC_INTERN PetscErrorCode GetOperatorBoundaryValues(Operator *, RDyBoundary, PetscInt, PetscInt, PetscInt, PetscReal *);

PETSC_INTERN PetscErrorCode ExtractOperatorBoundaryFluxes(Operator *, RDyBoundary *, OperatorData *);

PETSC_INTERN PetscErrorCode GetOperatorRegionalExternalSource(Operator *, RDyRegion, OperatorData *);
PETSC_INTERN PetscErrorCode RestoreOperatorRegionalExternalSource(Operator *, RDyRegion, OperatorData *);
PETSC_INTERN PetscErrorCode GetOperatorDomainExternalSource(Operator *, OperatorData *);
PETSC_INTERN PetscErrorCode RestoreOperatorDomainExternalSource(Operator *, OperatorData *);

PETSC_INTERN PetscErrorCode GetOperatorRegionalMaterialProperties(Operator *, RDyRegion, OperatorData *);
PETSC_INTERN PetscErrorCode RestoreOperatorRegionalMaterialProperties(Operator *, RDyRegion, OperatorData *);
PETSC_INTERN PetscErrorCode GetOperatorDomainMaterialProperties(Operator *, OperatorData *);
PETSC_INTERN PetscErrorCode RestoreOperatorDomainMaterialProperties(Operator *, OperatorData *);

// diagnostics
PETSC_INTERN PetscErrorCode ResetOperatorDiagnostics(Operator *);
PETSC_INTERN PetscErrorCode UpdateOperatorDiagnostics(Operator *);
PETSC_INTERN PetscErrorCode GetOperatorDiagnostics(Operator *, OperatorDiagnostics *);

// source output
PETSC_INTERN PetscErrorCode AddOperatorSourceVariables(Operator *);

#endif
