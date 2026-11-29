// A TSAdapt implementation that limits the time step with the CFL condition of
// the shallow water equations.
//
// PETSc's own TSADAPTCFL cannot reject a step, so the step size lags the CFL
// condition by one step. This adaptor uses two Courant numbers, each with a
// CFL time step (the step size at which it is 1) recorded from the right hand
// side evaluations of each step by OperatorRHSFunction:
//
//   edge:     C_e = amax * L * dt / min(A_L, A_R),  limit target_courant_number
//   per cell: C_c = dt * sum_e amax_e * L_e / A,    limit max_cell_courant_number
//
// The per-cell Courant number bounds the forward Euler update of a cell (C_c
// <= 1 keeps water heights non-negative for the Roe/HLL family), and is the
// stronger of the two on meshes whose cells have three or more wet edges. The
// allowed step is
//
//   h_max = min(target_courant_number * dt_cfl_edge, max_cell_courant_number * dt_cfl_cell).
//
// * In "control" mode (time.adaptive.method = step), a step longer than h_max
//   is rejected, and the next step size is safety * h_max, limited to
//   max_increase_factor times the previous proposal.
// * Otherwise (time.adaptive.method = interval), every step is accepted and
//   the step size is kept; RDyAdvance sets it once per coupling interval.
//
// In both modes it records the maximum Courant numbers and the minimum CFL time
// steps over the accepted steps of the coupling interval.

#include <petsc/private/tsimpl.h>
#include <private/rdycoreimpl.h>

// writes one line of the time step history (rank 0 only; every value is
// already the same on all ranks). The file is opened on first use, after
// RDyAdvance has created the output directory.
static PetscErrorCode WriteTimeStepHistory(RDy rdy, PetscInt step, PetscReal t, PetscReal h, const char* status, PetscReal courant,
                                           PetscReal cell_courant, PetscReal next_h, const char* limit) {
  PetscFunctionBegin;
  if (!rdy->cfl.write_history || PetscPreLoadingOn) PetscFunctionReturn(PETSC_SUCCESS);
  if (!rdy->cfl.history_open) {
    char dir[PETSC_MAX_PATH_LEN], prefix[PETSC_MAX_PATH_LEN], path[PETSC_MAX_PATH_LEN];
    PetscCall(GetOutputDirectory(rdy, dir));
    PetscCall(DetermineConfigPrefix(rdy, prefix));
    snprintf(path, PETSC_MAX_PATH_LEN - 1, "%s/%s-time_steps.dat", dir, prefix);
    // a restart appends to the history of the run it continues
    PetscCall(PetscFOpen(rdy->comm, path, rdy->is_a_restart_run ? "a" : "w", &rdy->cfl.history_fp));
    if (!rdy->is_a_restart_run) {
      PetscCall(PetscFPrintf(rdy->comm, rdy->cfl.history_fp,
                             "# RDycore time step history: one line per step attempt; times in seconds\n"
                             "# step: number of the step being taken; status: accepted, rejected or nonfinite\n"
                             "# courant_edge = dt * max_e amax*L/min(A_L,A_R); courant_cell = dt * max_cell sum_e amax*L/A\n"
                             "# dt_next: step size proposed for the next attempt; limit: constraint that sets dt_next (edge, cell, dry or fixed)\n"
                             "#     step          t_start               dt     status     courant_edge     courant_cell          dt_next  limit\n"));
    }
    rdy->cfl.history_open = PETSC_TRUE;
  }
  PetscCall(PetscFPrintf(rdy->comm, rdy->cfl.history_fp, "%10" PetscInt_FMT " %16.9e %16.9e %10s %16.9e %16.9e %16.9e  %s\n", step, (double)t,
                         (double)h, status, (double)courant, (double)cell_courant, (double)next_h, limit));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Flushes the time step history file (called once per coupling interval).
PetscErrorCode RDyFlushTimeStepHistory(RDy rdy) {
  PetscFunctionBegin;
  if (rdy->cfl.history_fp) fflush(rdy->cfl.history_fp);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Closes the time step history file.
PetscErrorCode RDyCloseTimeStepHistory(RDy rdy) {
  PetscFunctionBegin;
  if (rdy->cfl.history_open) {
    PetscCall(PetscFClose(rdy->comm, rdy->cfl.history_fp));
    rdy->cfl.history_fp   = NULL;
    rdy->cfl.history_open = PETSC_FALSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef struct {
  PetscBool control;  // reject steps and propose step sizes (true) or only record diagnostics (false)
} TSAdapt_RDyCFL;

// relative tolerance on the Courant number test, which absorbs the roundoff
// in dt / Courant
static const PetscReal courant_rtol = 1e-10;

static PetscErrorCode TSAdaptChoose_RDyCFL(TSAdapt adapt, TS ts, PetscReal h, PetscInt* next_sc, PetscReal* next_h, PetscBool* accept,
                                           PetscReal* wlte, PetscReal* wltea, PetscReal* wlter) {
  PetscFunctionBegin;
  TSAdapt_RDyCFL* cfl = adapt->data;

  RDy rdy;
  PetscCall(TSGetApplicationContext(ts, &rdy));

  // global CFL time steps (edge, cell) over the right hand side evaluations of this step
  MPI_Comm  comm;
  PetscReal local_dt_cfl[2] = {rdy->cfl.step_local_min_dt, rdy->cfl.step_local_min_dt_cell}, dt_cfl[2];
  PetscCall(PetscObjectGetComm((PetscObject)ts, &comm));
  PetscCallMPI(MPIU_Allreduce(local_dt_cfl, dt_cfl, 2, MPIU_REAL, MPIU_MIN, comm));
  rdy->cfl.step_local_min_dt      = PETSC_MAX_REAL;
  rdy->cfl.step_local_min_dt_cell = PETSC_MAX_REAL;

  RDyTimeAdaptiveSection* time_adapt   = &rdy->config.time.adaptive;
  PetscReal               courant      = (dt_cfl[0] < PETSC_MAX_REAL) ? h / dt_cfl[0] : 0.0;
  PetscReal               cell_courant = (dt_cfl[1] < PETSC_MAX_REAL) ? h / dt_cfl[1] : 0.0;
  PetscReal               h_edge       = time_adapt->target_courant_number * dt_cfl[0];
  PetscReal               h_cell       = time_adapt->max_cell_courant_number * dt_cfl[1];
  PetscReal               h_max        = PetscMin(h_edge, h_cell);
  PetscBool               all_dry      = (dt_cfl[0] >= PETSC_MAX_REAL && dt_cfl[1] >= PETSC_MAX_REAL) ? PETSC_TRUE : PETSC_FALSE;
  const char*             limit        = !cfl->control ? "fixed" : (all_dry ? "dry" : (h_cell <= h_edge ? "cell" : "edge"));
  PetscInt                step         = ts->steps + 1;  // the step being taken

  // the Courant number maxima ignore NaNs, so check the solution itself (the
  // new solution for TSRK, the step's initial solution for TSEULER); a NaN
  // cannot be rolled back, so stop. The check is a device sync, so it runs
  // every nonfinite_check_interval steps (RDyAdvance also checks at the end of
  // each coupling interval).
  PetscReal u_max = 0.0;
  if (step % rdy->cfl.nonfinite_check_interval == 0) PetscCall(VecNorm(ts->vec_sol, NORM_INFINITY, &u_max));
  if (PetscIsInfOrNanReal(u_max)) {
    PetscCall(WriteTimeStepHistory(rdy, step, ts->ptime, h, "nonfinite", courant, cell_courant, h, limit));
    PetscCall(RDyFlushTimeStepHistory(rdy));
    SETERRQ(comm, PETSC_ERR_FP,
            "Non-finite solution at step %" PetscInt_FMT
            " (t = %g, dt = %g); the time step is too large (lower time.adaptive.max_cell_courant_number "
            "or time_step)",
            ts->steps, (double)ts->ptime, (double)h);
  }

  *accept = PETSC_TRUE;
  *next_h = h;
  if (cfl->control) {
    if (!all_dry && h > h_max * (1.0 + courant_rtol)) {
      if (h <= adapt->dt_min) {
        PetscCall(PetscInfo(adapt, "Step %g exceeds the CFL limit %g at the minimum time step, proceeding anyway\n", (double)h, (double)h_max));
      } else {
        *accept = PETSC_FALSE;
      }
    }

    // the CFL step for the next step; rdy->dt holds the previous proposal,
    // which (unlike h) is not shortened to land on the end of the coupling
    // interval
    PetscReal h_cfl  = all_dry ? PETSC_MAX_REAL : adapt->safety * h_max;
    PetscReal h_grow = time_adapt->max_increase_factor * rdy->dt;
    *next_h          = PetscClipInterval(PetscMin(h_cfl, h_grow), adapt->dt_min, adapt->dt_max);
    rdy->dt          = *next_h;
  }

  PetscCall(WriteTimeStepHistory(rdy, step, ts->ptime, h, *accept ? "accepted" : "rejected", courant, cell_courant, *next_h, limit));

  if (*accept) {
    rdy->cfl.interval_max_courant      = PetscMax(rdy->cfl.interval_max_courant, courant);
    rdy->cfl.interval_max_cell_courant = PetscMax(rdy->cfl.interval_max_cell_courant, cell_courant);
    rdy->cfl.interval_min_dt           = PetscMin(rdy->cfl.interval_min_dt, dt_cfl[0]);
    rdy->cfl.interval_min_dt_cell      = PetscMin(rdy->cfl.interval_min_dt_cell, dt_cfl[1]);
    rdy->cfl.interval_num_steps++;
  } else {
    rdy->cfl.interval_num_rejected++;
    PetscCall(PetscInfo(adapt,
                        "Step %" PetscInt_FMT
                        " at t = %g with dt = %g rejected: Courant numbers %g (edge), %g (cell) exceed the limits; retrying with "
                        "dt = %g\n",
                        ts->steps, (double)ts->ptime, (double)h, (double)courant, (double)cell_courant, (double)*next_h));
  }

  *next_sc = 0;
  *wlte    = -1;
  *wltea   = -1;
  *wlter   = -1;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSAdaptDestroy_RDyCFL(TSAdapt adapt) {
  PetscFunctionBegin;
  PetscCall(PetscFree(adapt->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSAdaptView_RDyCFL(TSAdapt adapt, PetscViewer viewer) {
  PetscFunctionBegin;
  TSAdapt_RDyCFL* cfl = adapt->data;
  PetscBool       isascii;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) PetscCall(PetscViewerASCIIPrintf(viewer, "  RDycore CFL adaptor (%s)\n", cfl->control ? "per-step control" : "diagnostics only"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSAdaptCreate_RDyCFL(TSAdapt adapt) {
  PetscFunctionBegin;
  TSAdapt_RDyCFL* cfl;
  PetscCall(PetscNew(&cfl));
  adapt->data         = cfl;
  adapt->ops->choose  = TSAdaptChoose_RDyCFL;
  adapt->ops->destroy = TSAdaptDestroy_RDyCFL;
  adapt->ops->view    = TSAdaptView_RDyCFL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Registers the "rdycfl" TSAdapt type (once).
PetscErrorCode RDyTSAdaptCFLRegister(void) {
  PetscFunctionBegin;
  static PetscBool registered = PETSC_FALSE;
  if (!registered) {
    PetscCall(TSAdaptRegister(TSADAPTRDYCFL, TSAdaptCreate_RDyCFL));
    registered = PETSC_TRUE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets whether an "rdycfl" TSAdapt rejects steps and chooses step sizes
/// (control = true) or only records CFL diagnostics (control = false). In
/// control mode the default safety factor is 0.95 (-ts_adapt_safety).
PetscErrorCode RDyTSAdaptCFLSetControl(TSAdapt adapt, PetscBool control) {
  PetscFunctionBegin;
  PetscBool match;
  PetscCall(PetscObjectTypeCompare((PetscObject)adapt, TSADAPTRDYCFL, &match));
  if (match) {
    TSAdapt_RDyCFL* cfl = adapt->data;
    cfl->control        = control;
    if (control) PetscCall(TSAdaptSetSafety(adapt, 0.95, PETSC_CURRENT));
    // How far TS_EXACTFINALTIME_MATCHSTEP may stretch the last step of a
    // coupling interval to land on its end. Under control, only far enough to
    // absorb roundoff, so the last step never exceeds the CFL step; otherwise
    // PETSc's default 1%, so record-only runs step exactly like TSADAPTNONE.
    adapt->matchstepfac[0] = control ? 1e-10 : 0.01;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Resets the CFL diagnostics recorded over a coupling interval.
PetscErrorCode RDyResetCFLDiagnostics(RDy rdy) {
  PetscFunctionBegin;
  rdy->cfl.step_local_min_dt         = PETSC_MAX_REAL;
  rdy->cfl.interval_min_dt           = PETSC_MAX_REAL;
  rdy->cfl.interval_max_courant      = 0.0;
  rdy->cfl.step_local_min_dt_cell    = PETSC_MAX_REAL;
  rdy->cfl.interval_min_dt_cell      = PETSC_MAX_REAL;
  rdy->cfl.interval_max_cell_courant = 0.0;
  rdy->cfl.interval_num_steps        = 0;
  rdy->cfl.interval_num_rejected     = 0;
  if (rdy->cfl.cell_rate_max) PetscCall(VecZeroEntries(rdy->cfl.cell_rate_max));
  PetscFunctionReturn(PETSC_SUCCESS);
}
