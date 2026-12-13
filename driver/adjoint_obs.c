#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "adjoint_impl.h"

// observation-matrix type matching the state vec: a device (aijkokkos) H
// keeps the per-observation-time MatMult / MatMultTranspose applies -- and,
// via MatCreateVecs, the observation-space vecs -- off the host when the
// solve runs on kokkos types
static PetscErrorCode ObservationMatrixType(Vec state, MatType *type) {
  PetscBool is_kokkos;
  PetscFunctionBeginUser;
  PetscCall(PetscObjectTypeCompareAny((PetscObject)state, &is_kokkos, VECKOKKOS, VECSEQKOKKOS, VECMPIKOKKOS, ""));
  *type = is_kokkos ? MATAIJKOKKOS : MATAIJ;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// observation operator: height (DOF 0) at every obs_stride-th cell
// (same layout as the LETKF driver's observation matrix)
PetscErrorCode CreateObservationMatrix(MPI_Comm comm, PetscInt ncells, Vec u_global, PetscInt obs_stride, Mat *H, PetscInt *nobs) {
  PetscInt state_size = ncells * NDOF;
  PetscInt n_obs      = 0, state_nlocal;
  MatType  mat_type;
  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < ncells; i++)
    if (i % obs_stride == 0) n_obs++;
  PetscCall(VecGetLocalSize(u_global, &state_nlocal));

  PetscCall(MatCreate(comm, H));
  // the column layout must match u_global's (uneven) DMPlex distribution
  PetscCall(MatSetSizes(*H, PETSC_DECIDE, state_nlocal, n_obs, state_size));
  PetscCall(ObservationMatrixType(u_global, &mat_type));
  PetscCall(MatSetType(*H, mat_type));
  PetscCall(MatSeqAIJSetPreallocation(*H, 1, NULL));
  PetscCall(MatMPIAIJSetPreallocation(*H, 1, NULL, 1, NULL));

  PetscInt rstart, rend, obs_idx = 0;
  PetscCall(MatGetOwnershipRange(*H, &rstart, &rend));
  for (PetscInt i = 0; i < ncells; i++) {
    if (i % obs_stride == 0) {
      if (obs_idx >= rstart && obs_idx < rend) PetscCall(MatSetValue(*H, obs_idx, i * NDOF, 1.0, INSERT_VALUES));
      obs_idx++;
    }
  }
  PetscCall(MatAssemblyBegin(*H, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(*H, MAT_FINAL_ASSEMBLY));
  *nobs = n_obs;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// gauge observation operator: height (DOF 0) at gauge cells given by NATURAL
// cell IDs (mesh-file order, the numbering observations.sites.cells and
// map_gauges_to_cells.py use). Also returns the bed elevation (centroid z) at
// each gauge, replicated on all ranks, for the WSE <-> h conversion.
PetscErrorCode CreateGaugeObservationMatrix(RDy rdy, PetscInt ngauges, const PetscInt *gauge_cells, Mat *H, PetscReal *zb_gauges) {
  MPI_Comm comm;
  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)rdy->u_global, &comm));

  PetscInt state_lo, state_size, state_nlocal;
  PetscCall(VecGetOwnershipRange(rdy->u_global, &state_lo, NULL));
  PetscCall(VecGetSize(rdy->u_global, &state_size));
  PetscCall(VecGetLocalSize(rdy->u_global, &state_nlocal));

  MatType mat_type;
  PetscCall(MatCreate(comm, H));
  // the column layout must match u_global's (uneven) DMPlex distribution
  PetscCall(MatSetSizes(*H, PETSC_DECIDE, state_nlocal, ngauges, state_size));
  PetscCall(ObservationMatrixType(rdy->u_global, &mat_type));
  PetscCall(MatSetType(*H, mat_type));
  PetscCall(MatSeqAIJSetPreallocation(*H, 1, NULL));
  PetscCall(MatMPIAIJSetPreallocation(*H, 1, NULL, 1, NULL));

  PetscInt *found;  // how many owned cells matched each gauge (validation)
  PetscCall(PetscCalloc1(ngauges, &found));
  for (PetscInt g = 0; g < ngauges; ++g) zb_gauges[g] = 0.0;

  RDyCells *cells = &rdy->mesh.cells;
  for (PetscInt i = 0; i < rdy->mesh.num_cells; ++i) {
    if (!cells->is_owned[i]) continue;
    for (PetscInt g = 0; g < ngauges; ++g) {
      if (cells->natural_ids[i] == gauge_cells[g]) {
        PetscInt col = state_lo + cells->local_to_owned[i] * NDOF;  // h dof
        PetscCall(MatSetValue(*H, g, col, 1.0, INSERT_VALUES));
        zb_gauges[g] = cells->centroids[i].X[2];
        found[g]++;
      }
    }
  }
  PetscCall(MatAssemblyBegin(*H, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(*H, MAT_FINAL_ASSEMBLY));

  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, found, ngauges, MPIU_INT, MPI_SUM, comm));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, zb_gauges, ngauges, MPIU_REAL, MPIU_SUM, comm));
  for (PetscInt g = 0; g < ngauges; ++g)
    PetscCheck(found[g] == 1, comm, PETSC_ERR_USER,
               "gauge %" PetscInt_FMT " (natural cell %" PetscInt_FMT ") matched %" PetscInt_FMT " owned cells (expected exactly 1)", g,
               gauge_cells[g], found[g]);
  PetscCall(PetscFree(found));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// ---------------------------------------------------------------------------
// gauge observation table: plain text, WSE in meters (same vertical datum as
// the mesh z). Missing observations are recorded as nan and zero-weighted.
//   line 1: ngauges K
//   line 2: ngauges natural cell IDs
//   lines 3..K+2: time_seconds then ngauges WSE values
// ---------------------------------------------------------------------------

PetscErrorCode ReadObsTable(MPI_Comm comm, const char *path, PetscInt *ngauges, PetscInt **gauge_cells, PetscInt *K, PetscReal **times,
                            PetscReal **wse) {
  PetscMPIInt rank;
  PetscInt    hdr[2] = {0, 0};
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  FILE *fp = NULL;
  if (rank == 0) {
    fp = fopen(path, "r");
    PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not open observation table %s", path);
    PetscCheck(fscanf(fp, "%" PetscInt_FMT " %" PetscInt_FMT, &hdr[0], &hdr[1]) == 2, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "bad header in %s", path);
  }
  PetscCallMPI(MPI_Bcast(hdr, 2, MPIU_INT, 0, comm));
  *ngauges = hdr[0];
  *K       = hdr[1];
  PetscCall(PetscMalloc1(*ngauges, gauge_cells));
  PetscCall(PetscMalloc1(*K, times));
  PetscCall(PetscMalloc1((*K) * (*ngauges), wse));
  if (rank == 0) {
    for (PetscInt g = 0; g < *ngauges; ++g)
      PetscCheck(fscanf(fp, "%" PetscInt_FMT, &(*gauge_cells)[g]) == 1, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "bad cell list in %s", path);
    for (PetscInt k = 0; k < *K; ++k) {
      PetscCheck(fscanf(fp, "%lf", &(*times)[k]) == 1, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "bad time row %" PetscInt_FMT " in %s", k, path);
      for (PetscInt g = 0; g < *ngauges; ++g)
        PetscCheck(fscanf(fp, "%lf", &(*wse)[k * (*ngauges) + g]) == 1, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "bad wse row %" PetscInt_FMT " in %s",
                   k, path);
    }
    fclose(fp);
  }
  PetscCallMPI(MPI_Bcast(*gauge_cells, *ngauges, MPIU_INT, 0, comm));
  PetscCallMPI(MPI_Bcast(*times, *K, MPIU_REAL, 0, comm));
  PetscCallMPI(MPI_Bcast(*wse, (*K) * (*ngauges), MPIU_REAL, 0, comm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// gathers each y_k (h at gauges) to rank 0, converts to WSE with zb, writes the table
PetscErrorCode WriteObsTable(MPI_Comm comm, const char *path, PetscInt ngauges, const PetscInt *gauge_cells, PetscInt K, PetscReal obs_dt, Vec *y_k,
                             const PetscReal *zb_gauges) {
  PetscMPIInt rank;
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  FILE *fp = NULL;
  if (rank == 0) {
    fp = fopen(path, "w");
    PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not open %s for writing", path);
    fprintf(fp, "%" PetscInt_FMT " %" PetscInt_FMT "\n", ngauges, K);
    for (PetscInt g = 0; g < ngauges; ++g) fprintf(fp, "%" PetscInt_FMT "%c", gauge_cells[g], g + 1 == ngauges ? '\n' : ' ');
  }
  for (PetscInt k = 0; k < K; ++k) {
    Vec        y_all;
    VecScatter sc;
    PetscCall(VecScatterCreateToZero(y_k[k], &sc, &y_all));
    PetscCall(VecScatterBegin(sc, y_k[k], y_all, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(sc, y_k[k], y_all, INSERT_VALUES, SCATTER_FORWARD));
    if (rank == 0) {
      const PetscScalar *ya;
      PetscCall(VecGetArrayRead(y_all, &ya));
      fprintf(fp, "%.10g", (double)((k + 1) * obs_dt));
      for (PetscInt g = 0; g < ngauges; ++g) fprintf(fp, " %.10g", (double)(PetscRealPart(ya[g]) + zb_gauges[g]));
      fprintf(fp, "\n");
      PetscCall(VecRestoreArrayRead(y_all, &ya));
    }
    PetscCall(VecScatterDestroy(&sc));
    PetscCall(VecDestroy(&y_all));
  }
  if (rank == 0) fclose(fp);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// high-water-mark table: "n_marks" header, then one "cell_id wse_m" line per
// mark (natural cell IDs, WSE in meters, same datum as the mesh z; see
// papers/manning-calibration/data/harvey_hwm/). Several marks may share a cell -- each is an independent
// observation row.
PetscErrorCode ReadHWMFile(MPI_Comm comm, const char *path, PetscInt *nmarks, PetscInt **cells, PetscReal **wse) {
  PetscMPIInt rank;
  PetscInt    n = 0;
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  FILE *fp = NULL;
  if (rank == 0) {
    fp = fopen(path, "r");
    PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not open high-water-mark table %s", path);
    PetscCheck(fscanf(fp, "%" PetscInt_FMT, &n) == 1, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "bad header in %s", path);
  }
  PetscCallMPI(MPI_Bcast(&n, 1, MPIU_INT, 0, comm));
  *nmarks = n;
  PetscCall(PetscMalloc1(n, cells));
  PetscCall(PetscMalloc1(n, wse));
  if (rank == 0) {
    for (PetscInt m = 0; m < n; ++m)
      PetscCheck(fscanf(fp, "%" PetscInt_FMT " %lf", &(*cells)[m], &(*wse)[m]) == 2, PETSC_COMM_SELF, PETSC_ERR_FILE_READ,
                 "bad mark row %" PetscInt_FMT " in %s", m, path);
    fclose(fp);
  }
  PetscCallMPI(MPI_Bcast(*cells, n, MPIU_INT, 0, comm));
  PetscCallMPI(MPI_Bcast(*wse, n, MPIU_REAL, 0, comm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode WriteHWMFile(MPI_Comm comm, const char *path, PetscInt nmarks, const PetscInt *cells, const PetscReal *wse) {
  PetscMPIInt rank;
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  if (rank == 0) {
    FILE *fp = fopen(path, "w");
    PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not open %s for writing", path);
    fprintf(fp, "%" PetscInt_FMT "\n", nmarks);
    for (PetscInt m = 0; m < nmarks; ++m) fprintf(fp, "%" PetscInt_FMT " %.10g\n", cells[m], (double)wse[m]);
    fclose(fp);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Reads a PETSc binary Vec written in NATURAL cell order (mesh-file order --
// what make_nlcd_manning.py and the gauge tools produce) and returns
// the values for this rank's owned cells, in owned order.
PetscErrorCode ReadNaturalCellField(RDy rdy, const char *path, PetscReal **owned_values) {
  PetscViewer viewer;
  PetscInt    hdr[2], n_owned;
  PetscFunctionBeginUser;

  PetscCall(PetscViewerBinaryOpen(rdy->comm, path, FILE_MODE_READ, &viewer));
  PetscCall(PetscViewerBinaryRead(viewer, hdr, 2, NULL, PETSC_INT));
  PetscCheck(hdr[0] == 1211214, rdy->comm, PETSC_ERR_FILE_UNEXPECTED, "%s is not a PETSc binary Vec (classid %" PetscInt_FMT ")", path, hdr[0]);
  PetscInt ncells_global;
  PetscCall(RDyGetNumGlobalCells(rdy, &ncells_global));
  PetscCheck(hdr[1] == ncells_global, rdy->comm, PETSC_ERR_FILE_UNEXPECTED,
             "%s holds %" PetscInt_FMT " values but the mesh has %" PetscInt_FMT " cells", path, hdr[1], ncells_global);

  PetscReal *all;
  PetscCall(PetscMalloc1(hdr[1], &all));
  PetscCall(PetscViewerBinaryRead(viewer, all, hdr[1], NULL, PETSC_REAL));
  PetscCall(PetscViewerDestroy(&viewer));

  PetscCall(RDyGetNumOwnedCells(rdy, &n_owned));
  PetscCall(PetscMalloc1(n_owned, owned_values));
  RDyCells *cells = &rdy->mesh.cells;
  for (PetscInt c = 0; c < rdy->mesh.num_cells; ++c) {
    if (!cells->is_owned[c]) continue;
    (*owned_values)[cells->local_to_owned[c]] = all[cells->natural_ids[c]];
  }
  PetscCall(PetscFree(all));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// writes a per-owned-cell field as a cell field on a 1-dof clone of the DM
// (VTK .vtu -- the "Manning map" artifact)
PetscErrorCode WriteCellFieldVTK(RDy rdy, Vec p, const char *field_name, const char *filename) {
  PetscFunctionBeginUser;
  DM dm1;
  PetscCall(DMClone(rdy->dm, &dm1));
  PetscSection sec;
  PetscInt     c_start, c_end;
  PetscCall(DMPlexGetHeightStratum(dm1, 0, &c_start, &c_end));
  PetscCall(PetscSectionCreate(PETSC_COMM_WORLD, &sec));
  PetscCall(PetscSectionSetNumFields(sec, 1));
  PetscCall(PetscSectionSetFieldName(sec, 0, field_name));
  PetscCall(PetscSectionSetFieldComponents(sec, 0, 1));
  PetscCall(PetscSectionSetChart(sec, c_start, c_end));
  for (PetscInt c = c_start; c < c_end; ++c) {
    PetscCall(PetscSectionSetDof(sec, c, 1));
    PetscCall(PetscSectionSetFieldDof(sec, c, 0, 1));
  }
  PetscCall(PetscSectionSetUp(sec));
  PetscCall(DMSetLocalSection(dm1, sec));
  PetscCall(PetscSectionDestroy(&sec));

  Vec field;
  PetscCall(DMCreateGlobalVector(dm1, &field));
  PetscCall(PetscObjectSetName((PetscObject)field, field_name));
  // both global vecs enumerate the same owned cells in the same order
  const PetscScalar *p_ptr;
  PetscScalar       *f_ptr;
  PetscInt           n_owned;
  PetscCall(VecGetLocalSize(p, &n_owned));
  PetscCall(VecGetArrayRead(p, &p_ptr));
  PetscCall(VecGetArray(field, &f_ptr));
  for (PetscInt i = 0; i < n_owned; ++i) f_ptr[i] = p_ptr[i];
  PetscCall(VecRestoreArray(field, &f_ptr));
  PetscCall(VecRestoreArrayRead(p, &p_ptr));

  PetscViewer viewer;
  PetscCall(PetscViewerVTKOpen(PETSC_COMM_WORLD, filename, FILE_MODE_WRITE, &viewer));
  PetscCall(VecView(field, viewer));
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(VecDestroy(&field));
  PetscCall(DMDestroy(&dm1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ResetTrajectory(TS ts) {
  TSTrajectory tj;
  PetscFunctionBeginUser;
  PetscCall(TSGetTrajectory(ts, &tj));
  if (!tj) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(TSTrajectoryReset(tj));
  PetscBool is_basic;
  PetscCall(PetscObjectTypeCompare((PetscObject)tj, TSTRAJECTORYBASIC, &is_basic));
  if (is_basic) {
    MPI_Comm    comm;
    PetscMPIInt rank;
    PetscCall(PetscObjectGetComm((PetscObject)tj, &comm));
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0) {
      PetscBool exists;
      PetscCall(PetscTestDirectory(TRAJ_DIR, 'w', &exists));
      if (exists) PetscCall(PetscRMTree(TRAJ_DIR));
    }
    PetscCall(PetscBarrier((PetscObject)tj));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef struct {
  Mat       H;
  Vec      *y_k, *r_k, *w_k;
  PetscInt  freq, K;
  PetscReal sigma;
  PetscReal J;       // accumulated misfit (residual mode)
  PetscBool active;  // record only during ForwardObserve's own TSSolve
} ObsMonitorCtx;

static ObsMonitorCtx obs_mon;  // one TS per driver run; installed once

typedef struct {
  RDy         rdy;
  PetscInt    nhours, ndata;
  PetscReal **hours;  // [nhours][ndata]: water source (m/s) per owned region cell
  PetscInt    cur_bucket;
} RainSchedule;

static RainSchedule rain_sched;  // one TS per driver run, like obs_mon

static PetscErrorCode PreStageApplyRain(TS ts, PetscReal stage_time) {
  RainSchedule *rs = &rain_sched;
  (void)ts;
  PetscFunctionBeginUser;
  if (!rs->nhours) PetscFunctionReturn(PETSC_SUCCESS);
  PetscInt bucket = (PetscInt)PetscFloorReal((stage_time - 1e-9) / 3600.0);
  if (bucket < 0) bucket = 0;
  if (bucket >= rs->nhours) bucket = rs->nhours - 1;
  if (bucket != rs->cur_bucket) {
    PetscCall(RDySetRegionalWaterSource(rs->rdy, 1, rs->ndata, rs->hours[bucket]));
    rs->cur_bucket = bucket;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode SetupRainSchedule(RDy rdy, PetscReal t_final) {
  MPI_Comm comm;
  PetscFunctionBeginUser;
  rain_sched            = (RainSchedule){.rdy = rdy, .cur_bucket = -1};
  RDyForcing forcing    = rdy->forcing;
  PetscInt   start_hour = 0;
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-adjoint_rain_start_hour", &start_hour, NULL));
  if (!forcing || forcing->source.type == FORCING_DATASET_UNSET || !forcing->source.ndata) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(PetscObjectGetComm((PetscObject)rdy->ts, &comm));
  PetscCheck(start_hour >= 0, comm, PETSC_ERR_USER, "-adjoint_rain_start_hour must be >= 0");

  PetscInt nhours = (PetscInt)PetscCeilReal(t_final / 3600.0);
  if (nhours < 1) nhours = 1;
  rain_sched.nhours = nhours;
  rain_sched.ndata  = forcing->source.ndata;
  PetscCall(PetscMalloc1(nhours, &rain_sched.hours));
  for (PetscInt h = 0; h < start_hour + nhours; ++h) {
    PetscCall(RDyApplyForcing(rdy, forcing, 3600.0 * h));  // streams dataset files forward
    if (h < start_hour) continue;                          // streamed past: before the window
    PetscInt hw = h - start_hour;
    PetscCall(PetscMalloc1(rain_sched.ndata, &rain_sched.hours[hw]));
    for (PetscInt i = 0; i < rain_sched.ndata; ++i) rain_sched.hours[hw][i] = forcing->source.data_for_rdycore[i];
  }
  PetscCall(RDySetRegionalWaterSource(rdy, 1, rain_sched.ndata, rain_sched.hours[0]));
  rain_sched.cur_bucket = 0;
  PetscCall(TSSetPreStage(rdy->ts, PreStageApplyRain));
  PetscCall(PetscPrintf(
      comm, "rain schedule: %" PetscInt_FMT " hourly datasets preloaded for the %.0f s window (event hours %" PetscInt_FMT "-%" PetscInt_FMT ")\n",
      nhours, (double)t_final, start_hour, start_hour + nhours - 1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode DestroyRainSchedule(void) {
  PetscFunctionBeginUser;
  for (PetscInt h = 0; h < rain_sched.nhours; ++h) PetscCall(PetscFree(rain_sched.hours[h]));
  if (rain_sched.hours) PetscCall(PetscFree(rain_sched.hours));
  rain_sched = (RainSchedule){0};
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ObsMonitor(TS ts, PetscInt step, PetscReal t, Vec u, void *ctx) {
  ObsMonitorCtx *m = ctx;
  PetscFunctionBeginUser;
  if (!m->active || step <= 0 || step % m->freq != 0) PetscFunctionReturn(PETSC_SUCCESS);
  PetscInt k = step / m->freq;
  if (k > m->K) PetscFunctionReturn(PETSC_SUCCESS);
  if (m->r_k) {  // residual mode
    PetscCall(MatMult(m->H, u, m->r_k[k - 1]));
    PetscCall(VecAXPY(m->r_k[k - 1], -1.0, m->y_k[k - 1]));
    if (m->w_k) PetscCall(VecPointwiseMult(m->r_k[k - 1], m->r_k[k - 1], m->w_k[k - 1]));
    PetscReal norm;
    PetscCall(VecNorm(m->r_k[k - 1], NORM_2, &norm));
    m->J += 0.5 * norm * norm / (m->sigma * m->sigma);
  } else {  // record mode
    PetscCall(MatMult(m->H, u, m->y_k[k - 1]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ForwardObserve(RDy rdy, Vec ic, PetscInt total_steps, PetscInt freq, Mat H, Vec *y_k, Vec *r_k, Vec *w_k, PetscReal sigma,
                              PetscReal *J_out) {
  static PetscBool obs_mon_installed = PETSC_FALSE;
  PetscFunctionBeginUser;
  PetscCall(ResetTrajectory(rdy->ts));
  PetscCall(VecCopy(ic, rdy->u_global));
  PetscCall(TSSetTime(rdy->ts, 0.0));
  PetscCall(TSSetStepNumber(rdy->ts, 0));
  PetscCall(TSSetMaxTime(rdy->ts, PETSC_MAX_REAL));
  PetscCall(TSSetExactFinalTime(rdy->ts, TS_EXACTFINALTIME_STEPOVER));
  PetscCall(TSSetTimeStep(rdy->ts, rdy->dt));
  PetscCall(TSSetSolution(rdy->ts, rdy->u_global));
  PetscCall(TSSetMaxSteps(rdy->ts, total_steps));

  if (!obs_mon_installed) {
    PetscCall(TSMonitorSet(rdy->ts, ObsMonitor, &obs_mon, NULL));
    obs_mon_installed = PETSC_TRUE;
  }
  obs_mon        = (ObsMonitorCtx){.H = H, .y_k = y_k, .r_k = r_k, .w_k = w_k, .freq = freq, .K = total_steps / freq, .sigma = sigma};
  obs_mon.active = PETSC_TRUE;
  PetscCall(TSSolve(rdy->ts, rdy->u_global));
  obs_mon.active = PETSC_FALSE;
  if (J_out) *J_out = obs_mon.J;
  PetscFunctionReturn(PETSC_SUCCESS);
}

HwmProbeCtx hwm_probe;  // one TS per driver run, like obs_mon

PetscErrorCode HwmProbeEnable(Vec y_hwm, Vec w_hwm, PetscReal sigma) {
  PetscInt rlo, rhi;
  PetscFunctionBeginUser;
  PetscCall(VecGetOwnershipRange(y_hwm, &rlo, &rhi));
  hwm_probe.enabled = PETSC_TRUE;
  hwm_probe.nloc    = rhi - rlo;
  hwm_probe.y       = y_hwm;
  hwm_probe.w       = w_hwm;
  hwm_probe.sigma   = sigma;
  PetscCall(PetscMalloc1(PetscMax(hwm_probe.nloc, 1), &hwm_probe.kstar));
  PetscCall(PetscMalloc1(PetscMax(hwm_probe.nloc, 1), &hwm_probe.hpeak));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode HwmProbeDisable(void) {
  PetscFunctionBeginUser;
  PetscCall(PetscFree(hwm_probe.kstar));
  PetscCall(PetscFree(hwm_probe.hpeak));
  hwm_probe = (HwmProbeCtx){0};
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ForwardObservePeak(RDy rdy, Vec ic, PetscInt total_steps, PetscInt freq, Mat H, PetscInt K, Vec *h_k, Vec y_hwm, Vec w_hwm,
                                  PetscReal sigma, Vec *r_k, PetscReal *J, PetscReal *mae, PetscInt *n_dry, const char *dump_path) {
  const PetscReal dry_h = 0.01;  // model-peak-below-this counts as "model dry at the mark"
  PetscFunctionBeginUser;
  PetscCall(ForwardObserve(rdy, ic, total_steps, freq, H, h_k, NULL, NULL, sigma, NULL));  // record mode

  // per owned mark row: peak sample, residual at the peak time only
  PetscInt rlo, rhi;
  PetscCall(VecGetOwnershipRange(y_hwm, &rlo, &rhi));
  const PetscInt nloc = rhi - rlo;
  PetscInt      *kstar;
  PetscReal     *hpeak;
  PetscCall(PetscMalloc1(nloc, &kstar));
  PetscCall(PetscMalloc1(nloc, &hpeak));
  for (PetscInt i = 0; i < nloc; ++i) {
    kstar[i] = 0;
    hpeak[i] = -PETSC_MAX_REAL;
  }
  for (PetscInt k = 0; k < K; ++k) {
    const PetscScalar *ha;
    PetscCall(VecGetArrayRead(h_k[k], &ha));
    for (PetscInt i = 0; i < nloc; ++i) {
      PetscReal h = PetscRealPart(ha[i]);
      if (h > hpeak[i]) {
        hpeak[i] = h;
        kstar[i] = k;
      }
    }
    PetscCall(VecRestoreArrayRead(h_k[k], &ha));
  }

  // deposit this evaluation's argmax/peak snapshot for the FD kink diagnosis
  if (hwm_probe.enabled && hwm_probe.nloc == nloc) {
    for (PetscInt i = 0; i < nloc; ++i) {
      hwm_probe.kstar[i] = kstar[i];
      hwm_probe.hpeak[i] = hpeak[i];
    }
  }

  PetscReal sums[3] = {0.0, 0.0, 0.0};  // J, sum |err|, n_weighted; dry count separate
  PetscReal ndry_l  = 0.0;
  {
    const PetscScalar *ya, *wa;
    PetscCall(VecGetArrayRead(y_hwm, &ya));
    PetscCall(VecGetArrayRead(w_hwm, &wa));
    for (PetscInt k = 0; k < K; ++k) PetscCall(VecZeroEntries(r_k[k]));
    for (PetscInt i = 0; i < nloc; ++i) {
      PetscReal w = PetscRealPart(wa[i]);
      if (w == 0.0) continue;
      PetscReal r = w * (hpeak[i] - PetscRealPart(ya[i]));
      PetscCall(VecSetValue(r_k[kstar[i]], rlo + i, r, INSERT_VALUES));
      sums[0] += 0.5 * r * r / (sigma * sigma);
      sums[1] += PetscAbsReal(hpeak[i] - PetscRealPart(ya[i]));
      sums[2] += 1.0;
      if (hpeak[i] < dry_h) ndry_l += 1.0;
    }
    PetscCall(VecRestoreArrayRead(y_hwm, &ya));
    PetscCall(VecRestoreArrayRead(w_hwm, &wa));
  }
  for (PetscInt k = 0; k < K; ++k) {
    PetscCall(VecAssemblyBegin(r_k[k]));
    PetscCall(VecAssemblyEnd(r_k[k]));
  }

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)y_hwm, &comm));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, sums, 3, MPIU_REAL, MPIU_SUM, comm));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &ndry_l, 1, MPIU_REAL, MPIU_SUM, comm));
  if (J) *J = sums[0];
  if (mae) *mae = sums[1] / PetscMax(sums[2], 1.0);
  if (n_dry) *n_dry = (PetscInt)ndry_l;

  if (dump_path) {
    Vec vals[4], vals0[4];  // hpeak, peak step, h_obs, weight (same layout)
    PetscCall(VecDuplicate(y_hwm, &vals[0]));
    PetscCall(VecDuplicate(y_hwm, &vals[1]));
    vals[2] = y_hwm;
    vals[3] = w_hwm;
    {
      PetscScalar *pa, *ka;
      PetscCall(VecGetArray(vals[0], &pa));
      PetscCall(VecGetArray(vals[1], &ka));
      for (PetscInt i = 0; i < nloc; ++i) {
        pa[i] = hpeak[i];
        ka[i] = (PetscReal)((kstar[i] + 1) * freq);  // step number of the peak sample
      }
      PetscCall(VecRestoreArray(vals[0], &pa));
      PetscCall(VecRestoreArray(vals[1], &ka));
    }
    VecScatter sc;
    PetscCall(VecScatterCreateToZero(vals[0], &sc, &vals0[0]));
    for (PetscInt v = 1; v < 4; ++v) PetscCall(VecDuplicate(vals0[0], &vals0[v]));
    for (PetscInt v = 0; v < 4; ++v) {
      PetscCall(VecScatterBegin(sc, vals[v], vals0[v], INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(sc, vals[v], vals0[v], INSERT_VALUES, SCATTER_FORWARD));
    }
    PetscMPIInt rank;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0) {
      FILE *fp = fopen(dump_path, "w");
      PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not open %s for writing", dump_path);
      const PetscScalar *pa, *ka, *ya, *wa;
      PetscInt           N;
      PetscCall(VecGetSize(vals0[0], &N));
      PetscCall(VecGetArrayRead(vals0[0], &pa));
      PetscCall(VecGetArrayRead(vals0[1], &ka));
      PetscCall(VecGetArrayRead(vals0[2], &ya));
      PetscCall(VecGetArrayRead(vals0[3], &wa));
      fprintf(fp, "# mark  weight  h_obs[m]  h_model_peak[m]  peak_step\n");
      for (PetscInt m = 0; m < N; ++m)
        fprintf(fp, "%" PetscInt_FMT " %g %.6g %.6g %.0f\n", m, (double)PetscRealPart(wa[m]), (double)PetscRealPart(ya[m]),
                (double)PetscRealPart(pa[m]), (double)PetscRealPart(ka[m]));
      PetscCall(VecRestoreArrayRead(vals0[0], &pa));
      PetscCall(VecRestoreArrayRead(vals0[1], &ka));
      PetscCall(VecRestoreArrayRead(vals0[2], &ya));
      PetscCall(VecRestoreArrayRead(vals0[3], &wa));
      fclose(fp);
    }
    PetscCall(VecScatterDestroy(&sc));
    PetscCall(VecDestroy(&vals[0]));
    PetscCall(VecDestroy(&vals[1]));
    for (PetscInt v = 0; v < 4; ++v) PetscCall(VecDestroy(&vals0[v]));
  }
  PetscCall(PetscFree(kstar));
  PetscCall(PetscFree(hpeak));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// backward sweep over the observation windows: lambda accumulates the
// H^T R^-1 r_k jumps at each observation time; mu integrates dJ/dn
PetscErrorCode AdjointSweepMulti(RDy rdy, Mat H, PetscReal sigma, PetscInt freq, PetscInt K, Vec *r_k, Vec r_scratch, Vec lambda, Vec mu) {
  PetscFunctionBeginUser;
  PetscCall(VecCopy(r_k[K - 1], r_scratch));
  PetscCall(VecScale(r_scratch, 1.0 / (sigma * sigma)));
  PetscCall(MatMultTranspose(H, r_scratch, lambda));
  PetscCall(VecZeroEntries(mu));
  PetscCall(TSSetCostGradients(rdy->ts, 1, &lambda, &mu));
  Vec jump;
  PetscCall(VecDuplicate(lambda, &jump));
  for (PetscInt k = K; k >= 1; --k) {
    PetscCall(TSAdjointSetSteps(rdy->ts, freq));
    PetscCall(TSAdjointSolve(rdy->ts));
    if (k > 1) {
      PetscCall(VecCopy(r_k[k - 2], r_scratch));
      PetscCall(VecScale(r_scratch, 1.0 / (sigma * sigma)));
      PetscCall(MatMultTranspose(H, r_scratch, jump));
      PetscCall(VecAXPY(lambda, 1.0, jump));
    }
  }
  PetscCall(VecDestroy(&jump));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// resets the TS clock and solves forward from ic (copied into rdy->u_global)
PetscErrorCode ForwardSolve(RDy rdy, Vec ic, PetscReal t_final) {
  PetscFunctionBeginUser;
  PetscCall(ResetTrajectory(rdy->ts));
  PetscCall(VecCopy(ic, rdy->u_global));
  PetscCall(TSSetTime(rdy->ts, 0.0));
  PetscCall(TSSetStepNumber(rdy->ts, 0));
  PetscCall(TSSetMaxTime(rdy->ts, t_final));
  PetscCall(TSSetExactFinalTime(rdy->ts, TS_EXACTFINALTIME_MATCHSTEP));
  PetscCall(TSSetTimeStep(rdy->ts, rdy->dt));
  PetscCall(TSSetSolution(rdy->ts, rdy->u_global));
  PetscCall(TSSolve(rdy->ts, rdy->u_global));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static uint64_t SplitMix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

PetscErrorCode AddObservationNoise(Vec *y_k, PetscInt K, PetscReal stddev) {
  PetscFunctionBeginUser;
  if (stddev <= 0.0) PetscFunctionReturn(PETSC_SUCCESS);
  for (PetscInt k = 0; k < K; ++k) {
    PetscInt     rlo, rhi;
    PetscScalar *ya;
    PetscCall(VecGetOwnershipRange(y_k[k], &rlo, &rhi));
    PetscCall(VecGetArray(y_k[k], &ya));
    for (PetscInt g = rlo; g < rhi; ++g) {
      uint64_t  ctr = (uint64_t)(k + 1) * 0x51ED2701ULL + (uint64_t)g;
      PetscReal u1  = ((SplitMix64(ctr) >> 11) + 1.0) / 9007199254740993.0;  // (0, 1]
      PetscReal u2  = (SplitMix64(ctr ^ 0xDEADBEEFCAFEF00DULL) >> 11) / 9007199254740992.0;
      ya[g - rlo] += stddev * PetscSqrtReal(-2.0 * PetscLogReal(u1)) * PetscCosReal(2.0 * PETSC_PI * u2);
    }
    PetscCall(VecRestoreArray(y_k[k], &ya));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode CheckTruthForward(RDy rdy, const char *what) {
  TSConvergedReason r;
  PetscFunctionBeginUser;
  PetscCall(TSGetConvergedReason(rdy->ts, &r));
  PetscCheck(r > 0, PetscObjectComm((PetscObject)rdy->ts), PETSC_ERR_CONV_FAILED, "%s forward solve diverged (%s)", what, TSConvergedReasons[r]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ForwardDiverged(RDy rdy, PetscBool *diverged) {
  TSConvergedReason r;
  PetscFunctionBeginUser;
  PetscCall(TSGetConvergedReason(rdy->ts, &r));
  *diverged = (PetscBool)(r < 0);
  if (r < 0)
    PetscCall(PetscPrintf(PetscObjectComm((PetscObject)rdy->ts),
                          "  objective evaluation: forward solve diverged (%s) -- rejecting this trial point\n", TSConvergedReasons[r]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Misfit(Mat H, Vec u, Vec y, PetscReal sigma, Vec r_work, PetscReal *J) {
  PetscFunctionBeginUser;
  PetscCall(MatMult(H, u, r_work));
  PetscCall(VecAXPY(r_work, -1.0, y));
  PetscReal norm;
  PetscCall(VecNorm(r_work, NORM_2, &norm));
  *J = 0.5 * norm * norm / (sigma * sigma);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode SetupHWMObservations(RDy rdy, Vec u_ic, const char *hwm_file, PetscBool twin, PetscReal twin_noise, PetscInt stride,
                                    PetscInt total_steps, PetscInt obs_freq, PetscReal sigma, PetscInt *K_out, Mat *Hg_out, Vec *y_hwm, Vec *w_hwm,
                                    Vec **h_k, Vec **r_k, PetscInt *nmarks_out) {
  MPI_Comm comm;
  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)u_ic, &comm));
  PetscInt K = total_steps / obs_freq;
  PetscCheck(K >= 1, comm, PETSC_ERR_USER, "observation cadence %" PetscInt_FMT " exceeds the window (%" PetscInt_FMT " steps)", obs_freq,
             total_steps);

  if (twin) {
    PetscInt   ng;
    PetscInt  *gc;
    PetscReal *wse_old = NULL;
    PetscBool  table_exists;
    PetscCall(PetscTestFile(hwm_file, 'r', &table_exists));
    if (table_exists) {
      PetscCall(ReadHWMFile(comm, hwm_file, &ng, &gc, &wse_old));
      PetscCall(PetscFree(wse_old));
      PetscCall(PetscPrintf(comm, "hwm twin: reusing %" PetscInt_FMT " mark cells from %s\n", ng, hwm_file));
    } else {
      PetscInt ncells_global;
      PetscCall(RDyGetNumGlobalCells(rdy, &ncells_global));
      ng = (ncells_global + stride - 1) / stride;
      PetscCall(PetscMalloc1(ng, &gc));
      for (PetscInt g = 0; g < ng; ++g) gc[g] = g * stride;
    }
    PetscReal *zbg;
    Mat        Hg;
    PetscCall(PetscMalloc1(ng, &zbg));
    PetscCall(CreateGaugeObservationMatrix(rdy, ng, gc, &Hg, zbg));
    Vec *ht;
    PetscCall(PetscMalloc1(K, &ht));
    for (PetscInt k = 0; k < K; ++k) PetscCall(MatCreateVecs(Hg, NULL, &ht[k]));
    PetscCall(ForwardObserve(rdy, u_ic, total_steps, obs_freq, Hg, ht, NULL, NULL, sigma, NULL));  // record h at the marks
    PetscCall(CheckTruthForward(rdy, "hwm twin truth"));
    // peak WSE per mark = zb + max_k h_k, gathered to rank 0 through one vec
    Vec hpeak;
    PetscCall(MatCreateVecs(Hg, NULL, &hpeak));
    PetscCall(VecCopy(ht[0], hpeak));
    for (PetscInt k = 1; k < K; ++k) PetscCall(VecPointwiseMax(hpeak, hpeak, ht[k]));
    PetscCall(AddObservationNoise(&hpeak, 1, twin_noise));
    Vec        hp_all;
    VecScatter sc;
    PetscCall(VecScatterCreateToZero(hpeak, &sc, &hp_all));
    PetscCall(VecScatterBegin(sc, hpeak, hp_all, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(sc, hpeak, hp_all, INSERT_VALUES, SCATTER_FORWARD));
    PetscMPIInt rank;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0) {
      const PetscScalar *hp;
      PetscReal         *wse_new;
      PetscCall(PetscMalloc1(ng, &wse_new));
      PetscCall(VecGetArrayRead(hp_all, &hp));
      for (PetscInt g = 0; g < ng; ++g) wse_new[g] = PetscRealPart(hp[g]) + zbg[g];
      PetscCall(VecRestoreArrayRead(hp_all, &hp));
      PetscCall(WriteHWMFile(PETSC_COMM_SELF, hwm_file, ng, gc, wse_new));
      PetscCall(PetscFree(wse_new));
    }
    PetscCall(PetscBarrier((PetscObject)hpeak));
    PetscCall(PetscPrintf(comm, "hwm twin: wrote %" PetscInt_FMT " mark peaks (of %" PetscInt_FMT " obs times) to %s\n", ng, K, hwm_file));
    PetscCall(VecScatterDestroy(&sc));
    PetscCall(VecDestroy(&hp_all));
    PetscCall(VecDestroy(&hpeak));
    for (PetscInt k = 0; k < K; ++k) PetscCall(VecDestroy(&ht[k]));
    PetscCall(PetscFree(ht));
    PetscCall(MatDestroy(&Hg));
    PetscCall(PetscFree(gc));
    PetscCall(PetscFree(zbg));
  }

  // read the table and build the observation set from its cells
  PetscInt   nmarks;
  PetscInt  *mark_cells;
  PetscReal *mark_wse;
  PetscCall(ReadHWMFile(comm, hwm_file, &nmarks, &mark_cells, &mark_wse));
  PetscReal *zbg;
  PetscCall(PetscMalloc1(nmarks, &zbg));
  PetscCall(CreateGaugeObservationMatrix(rdy, nmarks, mark_cells, Hg_out, zbg));

  PetscCall(MatCreateVecs(*Hg_out, NULL, y_hwm));
  PetscCall(MatCreateVecs(*Hg_out, NULL, w_hwm));
  PetscInt rlo, rhi, n_below = 0;
  PetscCall(VecGetOwnershipRange(*y_hwm, &rlo, &rhi));
  {
    PetscScalar *ya, *wa;
    PetscCall(VecGetArray(*y_hwm, &ya));
    PetscCall(VecGetArray(*w_hwm, &wa));
    for (PetscInt g = rlo; g < rhi; ++g) {
      PetscReal h_obs = mark_wse[g] - zbg[g];
      if (h_obs <= 0.0) {  // mark below the cell-mean bed: unusable (channel-incision trap)
        ya[g - rlo] = 0.0;
        wa[g - rlo] = 0.0;
        n_below++;
      } else {
        ya[g - rlo] = h_obs;
        wa[g - rlo] = 1.0;
      }
    }
    PetscCall(VecRestoreArray(*y_hwm, &ya));
    PetscCall(VecRestoreArray(*w_hwm, &wa));
  }
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &n_below, 1, MPIU_INT, MPI_SUM, comm));

  PetscCall(PetscMalloc1(K, h_k));
  PetscCall(PetscMalloc1(K, r_k));
  for (PetscInt k = 0; k < K; ++k) {
    PetscCall(MatCreateVecs(*Hg_out, NULL, &(*h_k)[k]));
    PetscCall(MatCreateVecs(*Hg_out, NULL, &(*r_k)[k]));
  }
  PetscCall(PetscPrintf(comm,
                        "hwm observations: %" PetscInt_FMT " marks (%" PetscInt_FMT " below cell bed, zero-weighted), peaks sampled at %" PetscInt_FMT
                        " times every %" PetscInt_FMT " steps\n",
                        nmarks, n_below, K, obs_freq));
  *K_out      = K;
  *nmarks_out = nmarks;
  PetscCall(PetscFree(mark_cells));
  PetscCall(PetscFree(mark_wse));
  PetscCall(PetscFree(zbg));
  PetscFunctionReturn(PETSC_SUCCESS);
}
