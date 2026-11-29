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
  /// per-cell Courant numbers dt * sum over owned edges of amax * L / A
  /// (PETSc backend only; indexed by local cell, NULL if not tracked). Ghost
  /// cells hold partial sums that DMLocalToGlobal(ADD_VALUES) completes.
  PetscReal *cell_courant;
} OperatorDiagnostics;

/// Adds an interior edge's contributions amax * L * dt / A to the per-cell
/// Courant numbers of its two cells (only on the rank that owns the edge).
static inline void AddInteriorEdgeCellCourant(OperatorDiagnostics *diags, const RDyEdges *edges, PetscInt edge_id, PetscInt l, PetscInt r,
                                              PetscReal amax_L_dt, PetscReal area_l, PetscReal area_r) {
  if (diags->cell_courant && edges->is_owned[edge_id]) {
    diags->cell_courant[l] += amax_L_dt / area_l;
    diags->cell_courant[r] += amax_L_dt / area_r;
  }
}

/// Adds a boundary edge's contribution amax * L * dt / A to the per-cell
/// Courant number of its (owned) cell.
static inline void AddBoundaryEdgeCellCourant(OperatorDiagnostics *diags, PetscInt cell, PetscReal amax_L_dt, PetscReal area) {
  if (diags->cell_courant) diags->cell_courant[cell] += amax_L_dt / area;
}

//------------------------------
// PETSc (CEED-like) "operator"
//------------------------------

// a "field" associating a symbolic name (e. g. "riemannf") with a PETSc Vec
typedef struct {
  char name[MAX_NAME_LEN + 1];
  Vec  vec;
} PetscOperatorField;

// a collection of operator fields
typedef struct {
  PetscInt            num_fields, capacity;
  PetscOperatorField *fields;
} PetscOperatorFields;

PETSC_INTERN PetscErrorCode PetscOperatorFieldsGet(PetscOperatorFields, const char *, Vec *);

// This operator type has a context that stores physics-specific data and two
// operations:
//
// 1. apply(context, dt, u, F), which updates the global right-hand-side vector
//    F by applying the operator to the local vector u over the timestep dt
// 2. destroy(context), which deallocates all resources related to the context
//
// The PetscOperator resembles the CeedOperator type, which allows us to
// structure our PETSc-backed physics similarly to CEED-backed physics. Because
// PETSc runs on CPUs only, the PetscOperator type is much simpler than
// the CeedOperator type, with no need for concepts like active and passive
// inputs, restrictions, etc.
typedef struct _p_PetscOperator *PetscOperator;
struct _p_PetscOperator {
  void               *context;
  PetscOperatorFields fields;
  PetscBool           is_composite;
  PetscErrorCode (*apply)(void *, PetscOperatorFields, PetscReal, Vec, Vec);
  PetscErrorCode (*destroy)(void *);
};

PETSC_INTERN PetscErrorCode PetscOperatorCreate(void *, PetscErrorCode (*)(void *, PetscOperatorFields, PetscReal, Vec, Vec),
                                                PetscErrorCode (*)(void *), PetscOperator *);
PETSC_INTERN PetscErrorCode PetscOperatorDestroy(PetscOperator *);
PETSC_INTERN PetscErrorCode PetscOperatorApply(PetscOperator, PetscReal, Vec, Vec);
PETSC_INTERN PetscErrorCode PetscOperatorSetField(PetscOperator, const char *, Vec);
PETSC_INTERN PetscErrorCode PetscOperatorCreateComposite(PetscOperator *);
PETSC_INTERN PetscErrorCode PetscOperatorCompositeAddSub(PetscOperator, PetscOperator);

//----------
// Operator
//----------

// This type and its related functions define an interface for creating a
// nonlinear operator F that computes the time derivative du/dt of a local
// solution vector u at time t:
//
// F(u, t) -> du/dt
//
// There are two families of operator implementations:
// 1. CEED implementation: a composite CeedOperator with interior and boundary
//    flux sub-operators and region-based source sub-operators
// 2. PETSc implementation: a composite PetscOperator with a similar set of
//    sub-operators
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

  // CEED/PETSc backends
  union {
    struct {
      // CEED flux and source operators (each composed of sub-operators, see
      // CreateOperator in src/operator.c)
      CeedOperator flux, source;
      CeedOperator muscl_interior_flux;  // MUSCL interior sub-op applied separately (MPI-safe)

      // scatters the flux operators' per-side edge Courant numbers to cells
      // (built by EnableOperatorCellCourantNumbers; NULL if not tracked)
      CeedOperator cell_courant;
      CeedVector   cell_courant_vec;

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

    // PETSc operator data
    struct {
      // PETSc composite operators with sub-operators identical in structure to
      // the CEED composite operators above
      PetscOperator flux, source;

      // array of Dirichlet boundary value vectors, indexed by boundary
      Vec *boundary_values;

      // array of boundary flux vectors, indexed by boundary
      Vec *boundary_fluxes;

      // array of boundary flux vectors, indexed by boundary
      Vec *boundary_fluxes_accum;

      // domain-wide external source vector
      Vec external_sources;

      // domain-wide material property vector (# of components == # of scalar properties)
      Vec material_properties;
    } petsc;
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

  //-------------------------------------------
  // diagnostics (used by both PETSc and CEED)
  //-------------------------------------------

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
PETSC_INTERN PetscErrorCode CreateCeedFluxAugRoeOperator(RDyConfig *, RDyMesh *, PetscInt, RDyBoundary *, RDyCondition *, CeedOperator *);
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
PETSC_INTERN PetscErrorCode CreatePetscFluxOperator(RDyConfig *, RDyMesh *, MPI_Comm, PetscInt, RDyBoundary *, RDyCondition *, Vec *, Vec *, Vec *,
                                                    OperatorDiagnostics *, PetscOperator *);
PETSC_INTERN PetscErrorCode CreatePetscFluxHROperator(RDyConfig *, RDyMesh *, PetscInt, RDyBoundary *, RDyCondition *, Vec *, Vec *, Vec *,
                                                      OperatorDiagnostics *, PetscOperator *);
PETSC_INTERN PetscErrorCode CreatePetscFluxAugRoeOperator(RDyConfig *, RDyMesh *, PetscInt, RDyBoundary *, RDyCondition *, Vec *, Vec *, Vec *,
                                                          OperatorDiagnostics *, PetscOperator *);
PETSC_INTERN PetscErrorCode CreatePetscSourceOperator(RDyConfig *, RDyMesh *, Vec, Vec, PetscOperator *);
PETSC_INTERN PetscErrorCode CreatePetscSourceHROperator(RDyConfig *, RDyMesh *, Vec, Vec, PetscOperator *);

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
PETSC_INTERN PetscErrorCode GetOperatorLocalMaxCourantNumber(Operator *, PetscReal *);
PETSC_INTERN PetscErrorCode EnableOperatorCellCourantNumbers(Operator *);
PETSC_INTERN PetscErrorCode ComputeOperatorCellCourantNumbers(Operator *, Vec);

// source output
PETSC_INTERN PetscErrorCode AddOperatorSourceVariables(Operator *);

#endif
