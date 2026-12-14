#ifndef RDYCOREIMPL_H
#define RDYCOREIMPL_H

#include <ceed/ceed.h>
#include <petsc/private/petscimpl.h>
#include <private/rdyboundaryimpl.h>
#include <private/rdyconfigimpl.h>
#include <private/rdydmimpl.h>
#include <private/rdyforcingimpl.h>
#include <private/rdylogimpl.h>
#include <private/rdymeshimpl.h>
#include <private/rdyoperatorimpl.h>
#include <private/rdyoutputimpl.h>
#include <private/rdyregionimpl.h>
#include <rdycore.h>

// CEED initialization, availability, context, useful for creating CEED
// sub-operators
PETSC_INTERN PetscErrorCode SetCeedResource(char *);
PETSC_INTERN PetscBool      CeedEnabled(void);
PETSC_INTERN Ceed           CeedContext(void);
PETSC_INTERN PetscErrorCode GetCeedVecType(VecType *);

// This type keeps track of accumulated time series data appended periodically
// to files.
typedef struct {
  PetscReal water_mass;
  PetscReal x_momentum;
  PetscReal y_momentum;
} TimeSeriesBoundaryFlux;

typedef struct {
  // fluxes on boundary edges
  struct {
    // per-process numbers of local boundary edges on which fluxes are accumulated
    PetscInt *num_local_edges;
    // number of global boundary edges on which fluxes are accumulated
    PetscInt num_global_edges;
    // global flux metadata (global edge ID, boundary ID, BC type)
    PetscInt *global_flux_md;
    // array of per-boundary offsets in local fluxes array below
    PetscInt *offsets;

    // local array of boundary fluxes
    TimeSeriesBoundaryFlux *fluxes;

    // last step for which boundary flux time series data was written
    PetscInt last_step;

    // accumulated time for computing fluxes averaged over output intervals
    PetscReal accumulated_time;
  } boundary_fluxes;

  // observations recorded at specific sites
  struct {
    struct {
      // global indices corresponding to observation site natural cell indices in input
      PetscInt *global_indices;
      // fixed x, y, z coordinates of observation sites
      PetscReal *x, *y, *z;
      // serial vector containing data for all observation sites on process 0
      Vec u;
    } sites;
    // VecScatter governing observation site vector scatter
    VecScatter scatter_u;
    // accumulation vector for averaged observations or for instantaneous values
    Vec accum_u;
    // last step for which observations data was written
    PetscInt last_step;
    // accumulated time for computing fluxes averaged over output intervals
    PetscReal accumulated_time;
  } observations;
} RDyTimeSeriesData;

typedef enum {
  RDY_AMR_INDICATOR_JUMP = 0,
  RDY_AMR_INDICATOR_DISCHARGE,
  RDY_AMR_INDICATOR_COMBINED,
} RDyAMRIndicatorType;

typedef struct {
  char      file[PETSC_MAX_PATH_LEN];
  PetscInt  ncols, nrows;
  PetscReal xlc, ylc, cellsize;
  PetscReal *data;  // [nrows * ncols] elevation values (m), replicated on all ranks
} RDyAMRDEM;

typedef struct {
  // base mesh before any refinements
  DM dm_base;
  DM dm_1dof_base;

  // for marking cells for refinement
  PetscBool  cells_marked_for_refinement;
  PetscBool *refine_cell;

  // injects a field from the base mesh onto the current one; also what says
  // which base cell a current cell descends from (RDyAMRBaseCellOfLocalCell)
  Mat BaseToCurrentMatNDof, BaseToCurrentMat1Dof;

  // identifies if the mesh has been refined and the model has not taken a step
  PetscBool mesh_was_refined;

  // number of times the mesh has been refined
  int num_refinements;

  // last refined mesh that was outputted
  int last_refinement_level_outputted;

  // is refinement on or off
  PetscBool is_refinement_on;

  // when set, the cells to adapt come from RDycore's own water-surface-jump
  // criterion (src/rdyamr_adaptor.c) rather than from the caller marking them
  PetscBool use_surface_jump;

  // deepest refinement any base cell may be MARKED at, from -rdy_amr_max_levels.
  // The mesh can come back one level finer than this: refine_sbr splits a
  // marked triangle into two children or, where conformity needs a second
  // edge split, into three of areas 1/2, 1/4, 1/4 (plexrefsbr.c,
  // SBRGetTriangleSplit{Single,Double}), so a marked cell at max_levels - 1
  // can land at max_levels + 1.
  PetscInt max_levels;

  // surface-jump indicator floor (m), discharge-jump floor (m^2/s), indicator
  // type, and dilation layers, from -rdy_amr_min_jump,
  // -rdy_amr_min_discharge_jump, -rdy_amr_indicator, and -rdy_amr_buffer_layers
  PetscReal           min_jump;
  PetscReal           min_discharge_jump;
  RDyAMRIndicatorType indicator;
  PetscInt            buffer_layers;

  // when set (-rdy_amr_conserve_shoreline_volume), enforces exact per-base-cell
  // water volume conservation across wet/dry shorelines as well as DEM updates
  PetscBool conserve_shoreline_volume;

  // optional DEM raster used to set vertex and centroid z on adapted meshes
  // (-rdy_amr_dem_file)
  RDyAMRDEM dem;

  // when set, each adapt rebuilds the mesh from dm_base instead of refining
  // the current one, so regions the indicator no longer marks come back coarse
  PetscBool allow_coarsening;

  // when set, each rebuild repartitions the base mesh first, so that the ranks
  // end up with about the same number of adapted cells. Only the rebuild can:
  // refining the mesh in hand does not go near the base mesh.
  PetscBool balance;

  // refinement level of each base cell (allocated with the base mesh); the
  // rebuild refines a base cell's descendants to this depth
  PetscInt *base_level;
  PetscInt  num_base_cells;

  // area of each base cell, recorded by RDyEnableAMR alongside base_level.
  // Solution-driven marking caps refinement against a cell's OWN base cell:
  // refine_sbr bisects, so a cell max_levels below its base cell has 2^-max_levels
  // of its area and is never marked again. One threshold for the whole mesh
  // would cap a graded mesh at the wrong depth everywhere but its finest base cell.
  PetscReal *base_cell_area;
} RDyAMR;

// This type serves as a "virtual table" containing function pointers that
// define the behavior of the dycore.
typedef struct _RDyOps *RDyOps;
struct _RDyOps {
  // Called by RDyCreate to allocate implementation-specific resources, storing
  // the result in the given context pointer.
  PetscErrorCode (*create)(void **);
  // Called by RDyDestroy to free implementation-specific resources.
  PetscErrorCode (*destroy)(void *);
};

// class ID for PETSc logging events
extern PetscClassId RDY_CLASSID;

// an application context that stores data relevant to a simulation
struct _p_RDy {
  PETSCHEADER(struct _RDyOps);

  // MPI communicator used for the simulation
  MPI_Comm comm;
  // global MPI communicator, used for ensemble analysis (equivalent to comm for
  // single simulations)
  MPI_Comm global_comm;
  // MPI rank of local process
  PetscMPIInt rank;
  // number of processes in the communicator
  PetscMPIInt nproc;
  // file storing input data for the simulation
  char config_file[PETSC_MAX_PATH_LEN];

  // index of the ensemble member for the local process
  PetscInt ensemble_member_index;

  // configuration data read from config_file
  RDyConfig config;

  // PETSc (DMPlex) grid
  DM               dm;
  SectionFieldSpec soln_fields;
  PetscBool        refine;

  PetscInt last_accumulated_step;  // last step for variables were accumulated for time-averaged output

  // Output variables: bundle field specs, vectors, and accumulated time for
  // solution, primitive variables, and sources.  The vecs are non-owning
  // references except soln_output.petsc_accum (RDy-owned, allocated in CreateVectors).
  OutputVar soln_output;       // solution time-averaged output (avg_fields only; inst uses u_global + soln_fields)
  OutputVar prim_vars_output;  // primitive variable instantaneous + time-averaged output
  OutputVar src_output;        // source instantaneous + time-averaged output

  DM               dm_1dof;
  SectionFieldSpec field_1dof;
  Vec              vec_1dof;

  // DM for tracers
  DM               tracer_dm;
  SectionFieldSpec tracer_fields;
  Vec              tracer_global_vec, tracer_local_vec;

  // DM for flow
  DM               flow_dm;
  SectionFieldSpec flow_fields;
  Vec              flow_global_vec, flow_local_vec;

  // mesh representing simulation domain
  RDyMesh mesh;

  // mesh regions
  PetscInt   num_regions;
  RDyRegion *regions;

  // mesh boundaries
  PetscInt     num_boundaries;
  RDyBoundary *boundaries;

  // tracers
  PetscInt num_tracers;

  // initial conditions associated with mesh regions (1 per region)
  RDyCondition *initial_conditions;

  // sources (and sinks) associated with mesh regions (1 per region)
  RDyCondition *sources;

  // boundary conditions associated with mesh boundaries (1 per boundary)
  RDyCondition *boundary_conditions;

  // log file handle
  FILE *log;

  //--------------------------
  // Refinements
  //--------------------------

  RDyAMR amr;

  //--------------------------
  // Restart
  //--------------------------
  PetscBool is_a_restart_run;  // is this a restart run?
  PetscInt  restart_step;

  //--------------------------
  // Solver and solution data
  //--------------------------

  // fixed time step size (if specified)
  PetscReal dt;

  // time₋stepping solver
  TS ts;

  // host solution vectors (global and local)
  Vec u_global, u_local;

  // host right-hand-side (residual) vector
  Vec rhs;

  // RHS Jacobian (allocated only when numerics.jacobian != none)
  Mat rhs_jac;
  // FD-coloring context for the finite-difference Jacobian baseline
  MatFDColoring rhs_jac_fd_coloring;
  // time at which the RHS Jacobian was requested (used by the FD wrapper)
  PetscReal rhs_jac_time;
  // COO assembly buffers for the analytic RHS Jacobian: the sparsity pattern
  // is fixed by mesh topology (4 blocks per interior edge + boundary and
  // source diagonal blocks), so it is registered once with
  // MatSetPreallocationCOO and each assembly fills rhs_jac_coo_v and makes a
  // single MatSetValuesCOO call (state-dependent skips write zero blocks)
  PetscScalar *rhs_jac_coo_v;
  PetscCount   rhs_jac_ncoo;
  // Kokkos device-assembly context for the analytic Jacobian (NULL when the
  // matrix is not a Kokkos type or PETSc lacks Kokkos); the bedge arrays map
  // the flattened boundary-edge list back to (boundary, edge) for gathering
  // Dirichlet values into the host staging buffer each assembly
  void        *rhs_jac_kokkos;
  PetscInt     rhs_jac_n_bedges;
  PetscInt    *rhs_jac_bedge_bnd, *rhs_jac_bedge_idx;
  PetscScalar *rhs_jac_dirichlet;
  // host-side bookkeeping for the Kokkos device RHS (SWERHSKokkosData; also
  // referenced by operator->petsc.swe_rhs_kokkos, but owned here)
  void        *swe_rhs_kokkos;
  // parameter Jacobian df/dn (n = per-cell Manning coefficient); allocated
  // alongside rhs_jac -- two nonzeros per cell (the momentum rows)
  Mat rhs_jac_p;
  // implicit-part Jacobian for ARK-IMEX friction (shift I - dS_fric/du)
  Mat imex_ijac;
  // zero explicit-part parameter Jacobian for ARK-IMEX (the ARKIMEX adjoint
  // consumes both dF/dp and dG/dp; the explicit part has no n-dependence)
  Mat imex_jacp_rhs;

  // operator representing the system of equations
  Operator *operator;

  // time series bookkeeping
  RDyTimeSeriesData time_series_data;

  //-------------------
  // Simulatіon output
  //-------------------
  PetscViewer           output_viewer;
  PetscViewerAndFormat *output_vf;

  //----------------------------------
  // Forcing (rainfall / boundary BCs)
  //----------------------------------
  struct _p_RDyForcing *forcing;
};

// these are used by both the main (RDycore) driver and the MMS driver
PETSC_INTERN PetscErrorCode DetermineConfigPrefix(RDy, char *);
PETSC_INTERN PetscErrorCode ReadConfigFile(RDy);     // for RDycore driver only!
PETSC_INTERN PetscErrorCode ReadMMSConfigFile(RDy);  // for MMS driver only!
PETSC_INTERN PetscErrorCode InitBoundaries(RDy);
PETSC_INTERN PetscErrorCode InitRegions(RDy);
PETSC_INTERN PetscErrorCode InitBoundaryConditions(RDy);

// The two halves of setup that an adapt has to repeat, split where the
// solution lands: RDySetup fills it from the initial conditions, an adapt
// transfers it from the old mesh. Anything added to these reaches both.
PETSC_INTERN PetscErrorCode RDySetupMeshObjects(RDy);
PETSC_INTERN PetscErrorCode RDySetupSolverObjects(RDy);
PETSC_INTERN PetscErrorCode OverrideCellElevation(RDy);
PETSC_INTERN PetscErrorCode OverrideParameters(RDy);
PETSC_INTERN PetscErrorCode PrintConfig(RDy);
PETSC_INTERN PetscErrorCode DestroyConfig(RDy);

PETSC_INTERN PetscErrorCode RDyDestroyVectors(RDy *);
PETSC_INTERN PetscErrorCode RDyDestroyBoundaries(RDy *);

// output functions
PETSC_INTERN PetscErrorCode GetOutputDirectory(RDy, char dir[PETSC_MAX_PATH_LEN]);
PETSC_INTERN PetscErrorCode GenerateIndexedFilename(const char *, const char *, PetscInt, PetscInt, const char *, char *);
PETSC_INTERN PetscErrorCode DetermineOutputFile(RDy, PetscInt, PetscReal, const char *, char *);
PETSC_INTERN PetscErrorCode WriteXDMFOutput(TS, PetscInt, PetscReal, Vec, void *);

// checkpoint/restart functions
PETSC_INTERN PetscErrorCode InitCheckpoints(RDy);
PETSC_INTERN PetscErrorCode ReadCheckpointFile(RDy, const char *);

// time series
PETSC_INTERN PetscErrorCode InitTimeSeries(RDy);
PETSC_INTERN PetscErrorCode WriteTimeSeries(TS, PetscInt, PetscReal, Vec, void *);
PETSC_INTERN PetscErrorCode DestroyTimeSeries(RDy);

// utility functions
PETSC_INTERN const char *TimeUnitAsString(RDyTimeUnit);
PETSC_INTERN PetscReal   ConvertTimeToSeconds(PetscReal, RDyTimeUnit);
PETSC_INTERN PetscReal   ConvertTimeFromSeconds(PetscReal, RDyTimeUnit);

#endif
