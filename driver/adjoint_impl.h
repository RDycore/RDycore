#ifndef RDY_DRIVER_ADJOINT_IMPL_H
#define RDY_DRIVER_ADJOINT_IMPL_H

#include <petscsys.h>
#include <petsctao.h>
#include <petscts.h>
#include <private/rdycoreimpl.h>
#include <private/rdyforcingimpl.h>
#include <private/rdymathimpl.h>
#include <private/rdymeshimpl.h>
#include <rdycore.h>

#define NDOF 3
#define TRAJ_DIR "rdycore-traj"

typedef struct {
  PetscBool  enabled;
  PetscInt   nloc;  // owned marks
  Vec        y, w;  // borrowed: observations and the LIVE weights vec
  PetscReal  sigma;
  PetscInt  *kstar;  // [nloc] argmax sample of the last evaluation
  PetscReal *hpeak;  // [nloc] model peak h of the last evaluation
} HwmProbeCtx;

extern HwmProbeCtx hwm_probe;

typedef struct {
  RDy       rdy;
  Mat       H;
  Vec       y, r_work, u_ic, lambda, mu;
  PetscReal sigma, t_final;
} CalibrationCtx;

typedef struct {
  CalibrationCtx base;
  Vec            n_prior;      // constant prior n0 (also the initial guess)
  PetscReal      beta;         // Tikhonov weight
  PetscInt       total_steps;  // forward steps in the window
  PetscInt       obs_freq;     // observe every obs_freq steps
  PetscInt       K;            // number of observation times
  Vec           *y_k, *r_k;    // per-observation-time data and residuals
  Vec           *w_k;          // optional 0/1 weights (missing data); NULL = all present
  PetscBool      hwm;
  Vec            y_hwm, w_hwm;  // per-mark target h (WSE - zb, clamped) and 0/1 weight
  PetscReal      hwm_mae;       // unweighted peak-WSE MAE of the last evaluation
  PetscInt       hwm_ndry;      // marks whose model peak stayed dry in the last evaluation
} PerCellCtx;

typedef struct {
  PerCellCtx pc;           // forward/adjoint machinery (multi-time gauge obs)
  PetscInt   nclass;       // number of distinct classes present globally
  PetscInt  *class_codes;  // [nclass] NLCD code for each parameter
  PetscInt  *cell_class;   // [n_owned] parameter index for each owned cell
  PetscInt   n_owned;
  Vec        p_prior;    // [nclass] prior value per class (NLCD table)
  PetscReal *prior_k;    // [nclass] the same, replicated on every rank
  PetscReal *n_k;        // [nclass] Manning n of the point last evaluated
  PetscReal *n_scratch;  // [n_owned]
  PetscBool  relative;
  PetscBool  rel_prior;                      // -adjoint_sigma_alpha: penalize fractional, not absolute, departure
  PetscReal  Jscale;                         // 1 = off; otherwise 1/J at the start point
  char       dump_path[PETSC_MAX_PATH_LEN];  // -adjoint_classes_dump; "" = off
} ClassCtx;

static inline PetscReal ClassN(const ClassCtx *cc, PetscInt k, PetscReal p_k) { return cc->relative ? p_k * cc->prior_k[k] : p_k; }

// Observation operators, data I/O, rain schedule, and forward/adjoint trajectories (adjoint_obs.c)
PetscErrorCode CreateObservationMatrix(MPI_Comm comm, PetscInt ncells, Vec u_global, PetscInt obs_stride, Mat *H, PetscInt *nobs);
PetscErrorCode CreateGaugeObservationMatrix(RDy rdy, PetscInt ngauges, const PetscInt *gauge_cells, Mat *H, PetscReal *zb_gauges);
PetscErrorCode ReadObsTable(MPI_Comm comm, const char *path, PetscInt *ngauges, PetscInt **gauge_cells, PetscInt *K, PetscReal **times,
                            PetscReal **wse);
PetscErrorCode WriteObsTable(MPI_Comm comm, const char *path, PetscInt ngauges, const PetscInt *gauge_cells, PetscInt K, PetscReal obs_dt, Vec *y_k,
                             const PetscReal *zb_gauges);
PetscErrorCode ReadHWMFile(MPI_Comm comm, const char *path, PetscInt *nmarks, PetscInt **cells, PetscReal **wse);
PetscErrorCode WriteHWMFile(MPI_Comm comm, const char *path, PetscInt nmarks, const PetscInt *cells, const PetscReal *wse);
PetscErrorCode ReadNaturalCellField(RDy rdy, const char *path, PetscReal **owned_values);
PetscErrorCode WriteCellFieldVTK(RDy rdy, Vec p, const char *field_name, const char *filename);
PetscErrorCode ResetTrajectory(TS ts);
PetscErrorCode SetupRainSchedule(RDy rdy, PetscReal t_final);
PetscErrorCode DestroyRainSchedule(void);
PetscErrorCode ForwardObserve(RDy rdy, Vec ic, PetscInt total_steps, PetscInt freq, Mat H, Vec *y_k, Vec *r_k, Vec *w_k, PetscReal sigma,
                              PetscReal *J_out);
PetscErrorCode HwmProbeEnable(Vec y_hwm, Vec w_hwm, PetscReal sigma);
PetscErrorCode HwmProbeDisable(void);
PetscErrorCode ForwardObservePeak(RDy rdy, Vec ic, PetscInt total_steps, PetscInt freq, Mat H, PetscInt K, Vec *h_k, Vec y_hwm, Vec w_hwm,
                                  PetscReal sigma, Vec *r_k, PetscReal *J, PetscReal *mae, PetscInt *n_dry, const char *dump_path);
PetscErrorCode AdjointSweepMulti(RDy rdy, Mat H, PetscReal sigma, PetscInt freq, PetscInt K, Vec *r_k, Vec r_scratch, Vec lambda, Vec mu);
PetscErrorCode ForwardSolve(RDy rdy, Vec ic, PetscReal t_final);
PetscErrorCode AddObservationNoise(Vec *y_k, PetscInt K, PetscReal stddev);
PetscErrorCode CheckTruthForward(RDy rdy, const char *what);
PetscErrorCode ForwardDiverged(RDy rdy, PetscBool *diverged);
PetscErrorCode Misfit(Mat H, Vec u, Vec y, PetscReal sigma, Vec r_work, PetscReal *J);
PetscErrorCode SetupHWMObservations(RDy rdy, Vec u_ic, const char *hwm_file, PetscBool twin, PetscReal twin_noise, PetscInt stride,
                                    PetscInt total_steps, PetscInt obs_freq, PetscReal sigma, PetscInt *K_out, Mat *Hg_out, Vec *y_hwm, Vec *w_hwm,
                                    Vec **h_k, Vec **r_k, PetscInt *nmarks_out);

// 4D-Var objective/gradient callbacks and FD gradient verification (adjoint_calibration.c)
PetscErrorCode ApplyRegionManning(RDy rdy, const PetscReal *p_all);
PetscErrorCode FormObjectiveAndGradient(Tao tao, Vec p, PetscReal *J, Vec g, void *ctx);
PetscErrorCode VecDuplicateHostLayout(Vec x, Vec *y);
PetscErrorCode FormObjectiveAndGradientPerCell(Tao tao, Vec p, PetscReal *J, Vec g, void *ctx);
PetscErrorCode WriteClassSolution(const ClassCtx *cc, Vec p, const char *path, PetscInt its, PetscReal J);
PetscErrorCode ReadClassTable(MPI_Comm comm, const char *path, PetscInt nclass, const PetscInt *class_codes, PetscReal *out);
PetscErrorCode ClassDumpMonitor(Tao tao, void *ctx);
PetscErrorCode FormObjectiveAndGradientClasses(Tao tao, Vec p, PetscReal *J, Vec g, void *ctx);
PetscErrorCode FDCheckParamGradient(PetscErrorCode (*obj)(Tao, Vec, PetscReal *, Vec, void *), void *ctx, Vec p, Vec g_ref, PetscInt nsamp,
                                    PetscReal eps_scale, PetscReal tol, const char *label);

#endif
