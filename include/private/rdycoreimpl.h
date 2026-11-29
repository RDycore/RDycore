#ifndef RDYCOREIMPL_H
#define RDYCOREIMPL_H

#include <ceed/ceed.h>
#include <petsc/private/petscimpl.h>
#include <petscts.h>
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
PETSC_INTERN PetscErrorCode SetCeedResource(char*);
PETSC_INTERN PetscBool      CeedEnabled(void);
PETSC_INTERN Ceed           CeedContext(void);
PETSC_INTERN PetscErrorCode GetCeedVecType(VecType*);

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
    PetscInt* num_local_edges;
    // number of global boundary edges on which fluxes are accumulated
    PetscInt num_global_edges;
    // global flux metadata (global edge ID, boundary ID, BC type)
    PetscInt* global_flux_md;
    // array of per-boundary offsets in local fluxes array below
    PetscInt* offsets;

    // local array of boundary fluxes
    TimeSeriesBoundaryFlux* fluxes;

    // last step for which boundary flux time series data was written
    PetscInt last_step;

    // accumulated time for computing fluxes averaged over output intervals
    PetscReal accumulated_time;

    // step and time [s] at which boundary fluxes were last accumulated
    PetscInt  last_accumulated_step;
    PetscReal last_accumulated_time;
  } boundary_fluxes;

  // observations recorded at specific sites
  struct {
    struct {
      // global indices corresponding to observation site natural cell indices in input
      PetscInt* global_indices;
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

typedef struct {
  // base mesh before any refinements
  DM dm_base;
  DM dm_1dof_base;

  // for marking cells for refinement
  PetscBool  cells_marked_for_refinement;
  PetscBool* refine_cell;

  // for mapping data between base and current meshes
  Mat BaseToCurrentMatNDof, CurrentToBaseMatNDof;
  Mat BaseToCurrentMat1Dof, CurrentToBaseMat1Dof;

  // identifies if the mesh has been refined and the model has not taken a step
  PetscBool mesh_was_refined;

  // number of times the mesh has been refined
  int num_refinements;

  // last refined mesh that was outputted
  int last_refinement_level_outputted;

  // is refinement on or off
  PetscBool is_refinement_on;
} RDyAMR;

// This type serves as a "virtual table" containing function pointers that
// define the behavior of the dycore.
typedef struct _RDyOps* RDyOps;
struct _RDyOps {
  // Called by RDyCreate to allocate implementation-specific resources, storing
  // the result in the given context pointer.
  PetscErrorCode (*create)(void**);
  // Called by RDyDestroy to free implementation-specific resources.
  PetscErrorCode (*destroy)(void*);
};

// class ID for PETSc logging events
extern PetscClassId RDY_CLASSID;

typedef struct _RDyHeat* RDyHeat;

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

  PetscInt  last_accumulated_step;  // last step for variables were accumulated for time-averaged output
  PetscReal last_accumulated_time;  // time [s] at which variables were last accumulated for time-averaged output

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
  RDyRegion* regions;

  // mesh boundaries
  PetscInt     num_boundaries;
  RDyBoundary* boundaries;

  // tracers
  PetscInt num_tracers;

  // initial conditions associated with mesh regions (1 per region)
  RDyCondition* initial_conditions;

  // sources (and sinks) associated with mesh regions (1 per region)
  RDyCondition* sources;

  // boundary conditions associated with mesh boundaries (1 per boundary)
  RDyCondition* boundary_conditions;

  // log file handle
  FILE* log;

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

  // fixed time step size (if specified); with adaptive time stepping, the
  // step size proposed for the next step [seconds]
  PetscReal dt;

  // CFL time step tracking for adaptive time stepping. Two Courant numbers
  // are tracked: the edge Courant number amax * L * dt / min(A_L, A_R) (limit
  // time.adaptive.target_courant_number) and the per-cell Courant number
  // dt * sum_e amax_e * L_e / A (limit time.adaptive.max_cell_courant_number).
  // Each has a CFL time step dt / Courant (the step at which it is 1), which
  // does not depend on the step size. All times are in seconds.
  struct {
    PetscBool track;                      // compute the CFL time step in every RHS evaluation?
    PetscBool track_edge;                 // also compute the edge Courant number (skipped when its limit cannot bind)?
    PetscBool lazy;                       // interval method without per-step syncs: accumulate rates, reduce once per interval?
    Vec       cell_rate_max;              // lazy: local elementwise max over the interval of this rank's partial per-cell
                                          // Courant rates sum_e amax_e * L_e / A (1/s) over its owned edges
    PetscInt  nonfinite_check_interval;   // check the solution for NaN/Inf every this many steps (and at interval ends)
    PetscReal step_local_min_dt;          // local min edge CFL time step over the RHS evaluations of the current step
    PetscReal interval_min_dt;            // global min edge CFL time step over accepted steps of the coupling interval
    PetscReal interval_max_courant;       // global max edge Courant number over accepted steps of the coupling interval
    PetscReal step_local_min_dt_cell;     // local min per-cell CFL time step over the RHS evaluations of the current step
    PetscReal interval_min_dt_cell;       // global min per-cell CFL time step over accepted steps of the coupling interval
    PetscReal interval_max_cell_courant;  // global max per-cell Courant number over accepted steps of the coupling interval
    Vec       cell_courant_seq;           // sequential view of the owned part of the global per-cell Courant vector
    PetscBool write_history;              // write one line per step attempt to <prefix>-time_steps.dat (rank 0)?
    PetscBool history_open;               // has the history file been opened (on all ranks)?
    FILE*     history_fp;                 // history file (NULL except on rank 0)
    PetscInt  interval_num_steps;         // accepted steps in the coupling interval
    PetscInt  interval_num_rejected;      // rejected steps in the coupling interval
    PetscBool check_courant;              // fail if the interval max Courant number exceeds check_courant_factor x target?
    PetscReal check_courant_factor;       // set with -adaptive_check_courant <factor> (used by regression tests)
  } cfl;

  // time₋stepping solver
  TS ts;

  // PETSc-only heat source correction
  TS      heat_ts;
  Mat     heat_jac;
  RDyHeat heat_context;

  // host solution vectors (global and local)
  Vec u_global, u_local;

  // host right-hand-side (residual) vector
  Vec rhs;

  // operator representing the system of equations
  Operator* operator;

  // time series bookkeeping
  RDyTimeSeriesData time_series_data;

  //-------------------
  // Simulatіon output
  //-------------------
  PetscViewer           output_viewer;
  PetscViewerAndFormat* output_vf;

  //----------------------------------
  // Forcing (rainfall / boundary BCs)
  //----------------------------------
  struct _p_RDyForcing* forcing;
};

// these are used by both the main (RDycore) driver and the MMS driver
PETSC_INTERN PetscErrorCode DetermineConfigPrefix(RDy, char*);
PETSC_INTERN PetscErrorCode ReadConfigFile(RDy);     // for RDycore driver only!
PETSC_INTERN PetscErrorCode ReadMMSConfigFile(RDy);  // for MMS driver only!
PETSC_INTERN PetscErrorCode InitBoundaries(RDy);
PETSC_INTERN PetscErrorCode InitRegions(RDy);
PETSC_INTERN PetscErrorCode OverrideCellElevation(RDy);
PETSC_INTERN PetscErrorCode OverrideParameters(RDy);
PETSC_INTERN PetscErrorCode PrintConfig(RDy);
PETSC_INTERN PetscErrorCode DestroyConfig(RDy);

PETSC_INTERN PetscErrorCode RDyDestroyVectors(RDy*);
PETSC_INTERN PetscErrorCode RDyDestroyBoundaries(RDy*);

// output functions
PETSC_INTERN PetscErrorCode GetOutputDirectory(RDy, char dir[PETSC_MAX_PATH_LEN]);
PETSC_INTERN PetscErrorCode GenerateIndexedFilename(const char*, const char*, PetscInt, PetscInt, const char*, char*);
PETSC_INTERN PetscErrorCode DetermineOutputFile(RDy, PetscInt, PetscReal, const char*, char*);
PETSC_INTERN PetscErrorCode WriteXDMFOutput(TS, PetscInt, PetscReal, Vec, void*);

// checkpoint/restart functions
// CFL-based time step adaptivity
#define TSADAPTRDYCFL "rdycfl"
PETSC_INTERN PetscErrorCode RDyTSAdaptCFLRegister(void);
PETSC_INTERN PetscErrorCode RDyTSAdaptCFLSetControl(TSAdapt, PetscBool);
PETSC_INTERN PetscErrorCode RDyResetCFLDiagnostics(RDy);
PETSC_INTERN PetscErrorCode RDyFlushTimeStepHistory(RDy);
PETSC_INTERN PetscErrorCode RDyCloseTimeStepHistory(RDy);

PETSC_INTERN PetscErrorCode InitCheckpoints(RDy);
PETSC_INTERN PetscErrorCode ReadCheckpointFile(RDy, const char*);

// time series
PETSC_INTERN PetscErrorCode InitTimeSeries(RDy);
PETSC_INTERN PetscErrorCode WriteTimeSeries(TS, PetscInt, PetscReal, Vec, void*);
PETSC_INTERN PetscErrorCode DestroyTimeSeries(RDy);

// utility functions
PETSC_INTERN const char* TimeUnitAsString(RDyTimeUnit);
PETSC_INTERN PetscReal   ConvertTimeToSeconds(PetscReal, RDyTimeUnit);
PETSC_INTERN PetscReal   ConvertTimeFromSeconds(PetscReal, RDyTimeUnit);

#endif
