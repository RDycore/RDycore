#include <stdio.h>
#include <string.h>

#include "adjoint_impl.h"

// applies the per-region parameter vector p to the model's Manning field
PetscErrorCode ApplyRegionManning(RDy rdy, const PetscReal *p_all) {
  PetscFunctionBeginUser;
  for (PetscInt r = 0; r < rdy->num_regions; ++r) {
    RDyRegion *region = &rdy->regions[r];
    if (region->num_owned_cells > 0) {
      PetscReal *vals;
      PetscCall(PetscMalloc1(region->num_owned_cells, &vals));
      for (PetscInt i = 0; i < region->num_owned_cells; ++i) vals[i] = p_all[r];
      PetscCall(RDySetRegionalManningsN(rdy, r, region->num_owned_cells, vals));
      PetscCall(PetscFree(vals));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// TAO objective + gradient: forward solve -> misfit; adjoint sweep -> mu;
// region gradient g_r = sum of mu over the region's owned cells
PetscErrorCode FormObjectiveAndGradient(Tao tao, Vec p, PetscReal *J, Vec g, void *ctx) {
  CalibrationCtx *cal = ctx;
  RDy             rdy = cal->rdy;
  PetscFunctionBeginUser;

  // broadcast the (tiny) parameter vector to all ranks
  Vec        p_all_vec;
  VecScatter scatter;
  PetscCall(VecScatterCreateToAll(p, &scatter, &p_all_vec));
  PetscCall(VecScatterBegin(scatter, p, p_all_vec, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(scatter, p, p_all_vec, INSERT_VALUES, SCATTER_FORWARD));
  const PetscScalar *p_all;
  PetscCall(VecGetArrayRead(p_all_vec, &p_all));

  PetscReal *p_vals;
  PetscCall(PetscMalloc1(rdy->num_regions, &p_vals));
  for (PetscInt r = 0; r < rdy->num_regions; ++r) p_vals[r] = PetscRealPart(p_all[r]);
  PetscCall(VecRestoreArrayRead(p_all_vec, &p_all));
  PetscCall(VecScatterDestroy(&scatter));
  PetscCall(VecDestroy(&p_all_vec));

  PetscCall(ApplyRegionManning(rdy, p_vals));
  PetscCall(ForwardSolve(rdy, cal->u_ic, cal->t_final));
  PetscBool diverged;
  PetscCall(ForwardDiverged(rdy, &diverged));
  if (diverged) {  // broken trial field: huge J, zero gradient -> line search backs off
    *J = 1e30;
    PetscCall(VecZeroEntries(g));
    PetscCall(PetscFree(p_vals));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(Misfit(cal->H, rdy->u_global, cal->y, cal->sigma, cal->r_work, J));

  // adjoint sweep for dJ/dn (per owned cell)
  PetscCall(VecScale(cal->r_work, 1.0 / (cal->sigma * cal->sigma)));
  PetscCall(MatMultTranspose(cal->H, cal->r_work, cal->lambda));
  PetscCall(VecZeroEntries(cal->mu));
  PetscCall(TSSetCostGradients(rdy->ts, 1, &cal->lambda, &cal->mu));
  PetscCall(TSAdjointSolve(rdy->ts));

  // reduce mu over each region's owned cells
  const PetscScalar *mu_ptr;
  PetscCall(VecGetArrayRead(cal->mu, &mu_ptr));
  PetscReal *g_vals;
  PetscCall(PetscCalloc1(rdy->num_regions, &g_vals));
  for (PetscInt r = 0; r < rdy->num_regions; ++r) {
    RDyRegion *region = &rdy->regions[r];
    for (PetscInt i = 0; i < region->num_owned_cells; ++i) g_vals[r] += PetscRealPart(mu_ptr[region->owned_cell_global_ids[i]]);
  }
  PetscCall(VecRestoreArrayRead(cal->mu, &mu_ptr));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, g_vals, rdy->num_regions, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)tao)));

  PetscInt lo, hi;
  PetscCall(VecGetOwnershipRange(g, &lo, &hi));
  for (PetscInt r = lo; r < hi; ++r) PetscCall(VecSetValue(g, r, g_vals[r], INSERT_VALUES));
  PetscCall(VecAssemblyBegin(g));
  PetscCall(VecAssemblyEnd(g));
  PetscCall(PetscFree(g_vals));
  PetscCall(PetscFree(p_vals));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecDuplicateHostLayout(Vec x, Vec *y) {
  PetscInt n, N;
  PetscFunctionBeginUser;
  PetscCall(VecGetLocalSize(x, &n));
  PetscCall(VecGetSize(x, &N));
  PetscCall(VecCreate(PetscObjectComm((PetscObject)x), y));
  PetscCall(VecSetSizes(*y, n, N));
  PetscCall(VecSetType(*y, VECSTANDARD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FormObjectiveAndGradientPerCell(Tao tao, Vec p, PetscReal *J, Vec g, void *ctx) {
  PerCellCtx     *pc  = ctx;
  CalibrationCtx *cal = &pc->base;
  RDy             rdy = cal->rdy;
  PetscFunctionBeginUser;

  // apply p (local part == owned cells, same layout as mu)
  const PetscScalar *p_ptr;
  PetscInt           n_owned;
  PetscCall(VecGetLocalSize(p, &n_owned));
  PetscCall(VecGetArrayRead(p, &p_ptr));
  PetscReal *n_vals;
  PetscCall(PetscMalloc1(n_owned, &n_vals));
  for (PetscInt i = 0; i < n_owned; ++i) n_vals[i] = PetscRealPart(p_ptr[i]);
  PetscCall(VecRestoreArrayRead(p, &p_ptr));
  PetscCall(RDySetDomainManningsN(rdy, n_owned, n_vals));
  PetscCall(PetscFree(n_vals));

  if (pc->hwm) {
    PetscCall(ForwardObservePeak(rdy, cal->u_ic, pc->total_steps, pc->obs_freq, cal->H, pc->K, pc->y_k, pc->y_hwm, pc->w_hwm, cal->sigma, pc->r_k, J,
                                 &pc->hwm_mae, &pc->hwm_ndry, NULL));
  } else {
    PetscCall(ForwardObserve(rdy, cal->u_ic, pc->total_steps, pc->obs_freq, cal->H, pc->y_k, pc->r_k, pc->w_k, cal->sigma, J));
  }
  PetscBool diverged;
  PetscCall(ForwardDiverged(rdy, &diverged));
  if (diverged) {  // broken trial field: huge J, zero gradient -> line search backs off
    *J = 1e30;
    PetscCall(VecZeroEntries(g));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(AdjointSweepMulti(rdy, cal->H, cal->sigma, pc->obs_freq, pc->K, pc->r_k, cal->r_work, cal->lambda, cal->mu));

  // g = mu + beta (p - n_prior); J += beta/2 |p - n_prior|^2
  PetscCall(VecCopy(p, g));
  PetscCall(VecAXPY(g, -1.0, pc->n_prior));
  PetscReal reg_norm;
  PetscCall(VecNorm(g, NORM_2, &reg_norm));
  *J += 0.5 * pc->beta * reg_norm * reg_norm;
  {
    const PetscScalar *mu_ptr;
    PetscScalar       *g_ptr;
    PetscInt           n;
    PetscCall(VecGetLocalSize(g, &n));
    PetscCall(VecGetArrayRead(cal->mu, &mu_ptr));
    PetscCall(VecGetArray(g, &g_ptr));
    for (PetscInt i = 0; i < n; ++i) g_ptr[i] = mu_ptr[i] + pc->beta * g_ptr[i];
    PetscCall(VecRestoreArray(g, &g_ptr));
    PetscCall(VecRestoreArrayRead(cal->mu, &mu_ptr));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode WriteClassSolution(const ClassCtx *cc, Vec p, const char *path, PetscInt its, PetscReal J) {
  Vec                p_all;
  VecScatter         sc;
  const PetscScalar *pa;
  PetscMPIInt        rank;
  MPI_Comm           comm;
  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)p, &comm));
  PetscCall(VecScatterCreateToAll(p, &sc, &p_all));
  PetscCall(VecScatterBegin(sc, p, p_all, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(sc, p, p_all, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecGetArrayRead(p_all, &pa));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  if (rank == 0) {
    FILE *fp = fopen(path, "w");
    PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "cannot write -adjoint_classes_dump file %s", path);
    fprintf(fp, "# NLCD_code  manning_n   (after %d TAO iterations, J %.6e)\n", (int)its, (double)J);
    for (PetscInt kk = 0; kk < cc->nclass; ++kk) fprintf(fp, "%d %.10g\n", (int)cc->class_codes[kk], (double)ClassN(cc, kk, PetscRealPart(pa[kk])));
    fclose(fp);
  }
  PetscCall(VecRestoreArrayRead(p_all, &pa));
  PetscCall(VecScatterDestroy(&sc));
  PetscCall(VecDestroy(&p_all));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ReadClassTable(MPI_Comm comm, const char *path, PetscInt nclass, const PetscInt *class_codes, PetscReal *out) {
  PetscInt    nread = 0;
  PetscMPIInt rank;
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  if (rank == 0) {
    FILE *fp = fopen(path, "r");
    PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "cannot open class table %s", path);
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
      if (line[0] == '#' || line[0] == '\n') continue;
      int    code;
      double val;
      if (sscanf(line, "%d %lf", &code, &val) != 2) continue;
      for (PetscInt kk = 0; kk < nclass; ++kk) {
        if (class_codes[kk] == code) {
          out[kk] = val;
          ++nread;
          break;
        }
      }
    }
    fclose(fp);
  }
  PetscCallMPI(MPI_Bcast(out, (int)nclass, MPIU_REAL, 0, comm));
  PetscCallMPI(MPI_Bcast(&nread, 1, MPIU_INT, 0, comm));
  PetscCheck(nread == nclass, comm, PETSC_ERR_USER, "%s supplied %" PetscInt_FMT " of %" PetscInt_FMT " classes", path, nread, nclass);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode ClassDumpMonitor(Tao tao, void *ctx) {
  ClassCtx *cc = ctx;
  Vec       p;
  PetscInt  its;
  PetscReal J;
  PetscFunctionBeginUser;
  PetscCall(TaoGetSolution(tao, &p));
  PetscCall(TaoGetIterationNumber(tao, &its));
  PetscCall(TaoGetSolutionStatus(tao, NULL, &J, NULL, NULL, NULL, NULL));
  PetscCall(WriteClassSolution(cc, p, cc->dump_path, its, J / cc->Jscale));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FormObjectiveAndGradientClasses(Tao tao, Vec p, PetscReal *J, Vec g, void *ctx) {
  ClassCtx       *cc  = ctx;
  CalibrationCtx *cal = &cc->pc.base;
  RDy             rdy = cal->rdy;
  MPI_Comm        comm;
  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)p, &comm));

  // p is tiny; replicate it so every rank can expand it onto its cells
  Vec                p_all;
  VecScatter         scatter;
  const PetscScalar *pa;
  PetscCall(VecScatterCreateToAll(p, &scatter, &p_all));
  PetscCall(VecScatterBegin(scatter, p, p_all, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(scatter, p, p_all, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecGetArrayRead(p_all, &pa));
  for (PetscInt k = 0; k < cc->nclass; ++k) cc->n_k[k] = ClassN(cc, k, PetscRealPart(pa[k]));
  PetscCall(VecRestoreArrayRead(p_all, &pa));
  for (PetscInt i = 0; i < cc->n_owned; ++i) cc->n_scratch[i] = cc->n_k[cc->cell_class[i]];
  PetscCall(RDySetDomainManningsN(rdy, cc->n_owned, cc->n_scratch));

  if (cc->pc.hwm) {
    PetscCall(ForwardObservePeak(rdy, cal->u_ic, cc->pc.total_steps, cc->pc.obs_freq, cal->H, cc->pc.K, cc->pc.y_k, cc->pc.y_hwm, cc->pc.w_hwm,
                                 cal->sigma, cc->pc.r_k, J, &cc->pc.hwm_mae, &cc->pc.hwm_ndry, NULL));
  } else {
    PetscCall(ForwardObserve(rdy, cal->u_ic, cc->pc.total_steps, cc->pc.obs_freq, cal->H, cc->pc.y_k, cc->pc.r_k, cc->pc.w_k, cal->sigma, J));
  }
  PetscBool diverged;
  PetscCall(ForwardDiverged(rdy, &diverged));
  if (diverged) {  // broken trial field: huge J, zero gradient -> line search backs off
    *J = 1e30;
    PetscCall(VecZeroEntries(g));
    PetscCall(VecScatterDestroy(&scatter));
    PetscCall(VecDestroy(&p_all));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(AdjointSweepMulti(rdy, cal->H, cal->sigma, cc->pc.obs_freq, cc->pc.K, cc->pc.r_k, cal->r_work, cal->lambda, cal->mu));

  // reduce the per-cell gradient onto classes
  const PetscScalar *mu;
  PetscReal         *gk;
  PetscCall(PetscCalloc1(cc->nclass, &gk));
  PetscCall(VecGetArrayRead(cal->mu, &mu));
  for (PetscInt i = 0; i < cc->n_owned; ++i) gk[cc->cell_class[i]] += PetscRealPart(mu[i]);
  PetscCall(VecRestoreArrayRead(cal->mu, &mu));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, gk, cc->nclass, MPIU_REAL, MPIU_SUM, comm));

  for (PetscInt k = 0; k < cc->nclass; ++k) {
    if (cc->rel_prior) {
      PetscReal d = cc->n_k[k] / cc->prior_k[k] - 1.0;  // fractional departure
      *J += 0.5 * cc->pc.beta * d * d;
      gk[k] += cc->pc.beta * d / cc->prior_k[k];  // dJ/dn_k
    } else {
      PetscReal d = cc->n_k[k] - cc->prior_k[k];
      *J += 0.5 * cc->pc.beta * d * d;
      gk[k] += cc->pc.beta * d;
    }
  }
  // chain rule dJ/dalpha_k = prior_k dJ/dn_k, and the objective scaling
  if (cc->relative)
    for (PetscInt k = 0; k < cc->nclass; ++k) gk[k] *= cc->prior_k[k];
  if (cc->Jscale != 1.0) {
    *J *= cc->Jscale;
    for (PetscInt k = 0; k < cc->nclass; ++k) gk[k] *= cc->Jscale;
  }
  PetscCall(VecScatterDestroy(&scatter));
  PetscCall(VecDestroy(&p_all));

  PetscInt lo, hi;
  PetscCall(VecGetOwnershipRange(g, &lo, &hi));
  for (PetscInt k = lo; k < hi; ++k) PetscCall(VecSetValue(g, k, gk[k], INSERT_VALUES));
  PetscCall(VecAssemblyBegin(g));
  PetscCall(VecAssemblyEnd(g));
  PetscCall(PetscFree(gk));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DirDot(Vec g, PetscInt s, PetscReal *out) {
  PetscFunctionBeginUser;
  if (s < 0) {
    PetscCall(VecSum(g, out));
  } else {
    MPI_Comm comm;
    PetscInt lo, hi;
    PetscCall(PetscObjectGetComm((PetscObject)g, &comm));
    PetscCall(VecGetOwnershipRange(g, &lo, &hi));
    PetscReal gl = 0.0;
    if (s >= lo && s < hi) {
      const PetscScalar *ga;
      PetscCall(VecGetArrayRead(g, &ga));
      gl = PetscRealPart(ga[s - lo]);
      PetscCall(VecRestoreArrayRead(g, &ga));
    }
    PetscCallMPI(MPIU_Allreduce(&gl, out, 1, MPIU_REAL, MPIU_SUM, comm));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FDCheckParamGradient(PetscErrorCode (*obj)(Tao, Vec, PetscReal *, Vec, void *), void *ctx, Vec p, Vec g_ref, PetscInt nsamp,
                                    PetscReal eps_scale, PetscReal tol, const char *label) {
  MPI_Comm comm;
  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)p, &comm));
  PetscInt N;
  PetscCall(VecGetSize(p, &N));
  PetscReal pnorm;
  PetscCall(VecNorm(p, NORM_INFINITY, &pnorm));
  PetscReal eps_rel = (eps_scale > 1e-6) ? eps_scale : 1e-3;
  PetscReal eps     = eps_rel * PetscMax(pnorm, 1e-2);

  // the nsamp components with the largest |g|, chosen on rank 0
  nsamp              = PetscMin(nsamp, N);
  PetscInt *samp_idx = NULL;
  PetscCall(PetscMalloc1(PetscMax(nsamp, 1), &samp_idx));
  {
    Vec        g_all;
    VecScatter sc;
    PetscCall(VecScatterCreateToZero(g_ref, &sc, &g_all));
    PetscCall(VecScatterBegin(sc, g_ref, g_all, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(sc, g_ref, g_all, INSERT_VALUES, SCATTER_FORWARD));
    PetscMPIInt rank;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0) {
      const PetscScalar *ga;
      PetscBool         *taken;
      PetscCall(PetscCalloc1(N, &taken));
      PetscCall(VecGetArrayRead(g_all, &ga));
      for (PetscInt s = 0; s < nsamp; ++s) {
        PetscInt  best   = -1;
        PetscReal bestab = -1.0;
        for (PetscInt i = 0; i < N; ++i) {
          if (taken[i]) continue;
          PetscReal ab = PetscAbsReal(PetscRealPart(ga[i]));
          if (ab > bestab) {
            bestab = ab;
            best   = i;
          }
        }
        taken[best] = PETSC_TRUE;
        samp_idx[s] = best;
      }
      PetscCall(VecRestoreArrayRead(g_all, &ga));
      PetscCall(PetscFree(taken));
    }
    PetscCallMPI(MPI_Bcast(samp_idx, PetscMax(nsamp, 1), MPIU_INT, 0, comm));
    PetscCall(VecScatterDestroy(&sc));
    PetscCall(VecDestroy(&g_all));
  }

  Vec pp, gs;
  PetscCall(VecDuplicate(p, &pp));
  PetscCall(VecDuplicate(p, &gs));

  const PetscBool probe = hwm_probe.enabled;
  const PetscReal dry_h = 0.01;  // matches ForwardObservePeak
  PetscInt       *ks_p = NULL, *ks_m = NULL;
  PetscReal      *hp_p = NULL, *hp_m = NULL;
  Vec             w_saved = NULL;
  if (probe) {
    const PetscInt nl = PetscMax(hwm_probe.nloc, 1);
    PetscCall(PetscMalloc1(nl, &ks_p));
    PetscCall(PetscMalloc1(nl, &ks_m));
    PetscCall(PetscMalloc1(nl, &hp_p));
    PetscCall(PetscMalloc1(nl, &hp_m));
    PetscCall(VecDuplicate(hwm_probe.w, &w_saved));
    PetscCall(VecCopy(hwm_probe.w, w_saved));
  }

  PetscReal max_rel = 0.0, max_rel_smooth = 0.0;
  for (PetscInt si = -1; si < nsamp; ++si) {
    // si = -1: all-ones direction; si >= 0: coordinate direction e_{samp_idx[si]}
    PetscInt  s = (si < 0) ? -1 : samp_idx[si];
    PetscReal gdotd;
    PetscCall(DirDot(g_ref, s, &gdotd));
    PetscInt plo, phi;
    PetscCall(VecGetOwnershipRange(pp, &plo, &phi));
    PetscReal Jp, Jm;
    PetscCall(VecCopy(p, pp));
    if (s < 0) PetscCall(VecShift(pp, eps));
    else if (s >= plo && s < phi) PetscCall(VecSetValue(pp, s, eps, ADD_VALUES));
    PetscCall(VecAssemblyBegin(pp));
    PetscCall(VecAssemblyEnd(pp));
    PetscCall(obj(NULL, pp, &Jp, gs, ctx));
    if (probe) {
      for (PetscInt i = 0; i < hwm_probe.nloc; ++i) {
        ks_p[i] = hwm_probe.kstar[i];
        hp_p[i] = hwm_probe.hpeak[i];
      }
    }
    PetscCall(VecCopy(p, pp));
    if (s < 0) PetscCall(VecShift(pp, -eps));
    else if (s >= plo && s < phi) PetscCall(VecSetValue(pp, s, -eps, ADD_VALUES));
    PetscCall(VecAssemblyBegin(pp));
    PetscCall(VecAssemblyEnd(pp));
    PetscCall(obj(NULL, pp, &Jm, gs, ctx));
    if (probe) {
      for (PetscInt i = 0; i < hwm_probe.nloc; ++i) {
        ks_m[i] = hwm_probe.kstar[i];
        hp_m[i] = hwm_probe.hpeak[i];
      }
    }
    PetscReal fd  = (Jp - Jm) / (2.0 * eps);
    PetscReal rel = PetscAbsReal(fd - gdotd) / PetscMax(PetscAbsReal(gdotd), 1e-12);
    if (rel > max_rel) max_rel = rel;
    char dirname[32];
    if (s < 0) PetscCall(PetscSNPrintf(dirname, sizeof(dirname), "ones"));
    else PetscCall(PetscSNPrintf(dirname, sizeof(dirname), "e_%" PetscInt_FMT, s));
    PetscCall(PetscPrintf(comm, "  %s fd check dir %s: adjoint %.8e  fd %.8e  rel %.3e  (Jp %.10e  Jm %.10e  eps %.3e)\n", label, dirname,
                          (double)gdotd, (double)fd, (double)rel, (double)Jp, (double)Jm, (double)eps));

    if (probe) {
      PetscInt rlo2, rhi2;
      PetscCall(VecGetOwnershipRange(hwm_probe.w, &rlo2, &rhi2));
      const PetscScalar *ya, *wa;
      PetscCall(VecGetArrayRead(hwm_probe.y, &ya));
      PetscCall(VecGetArrayRead(w_saved, &wa));
      // n_argmax, n_wetdry, n_smooth, J_S(+), J_S(-)
      PetscReal acc[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      for (PetscInt i = 0; i < hwm_probe.nloc; ++i) {
        PetscReal w = PetscRealPart(wa[i]);
        if (w == 0.0) continue;
        PetscBool arg_flip = (PetscBool)(ks_p[i] != ks_m[i]);
        PetscBool wd_flip  = (PetscBool)((hp_p[i] >= dry_h) != (hp_m[i] >= dry_h));
        if (arg_flip) acc[0] += 1.0;
        if (wd_flip) acc[1] += 1.0;
        if (arg_flip || wd_flip) {
          PetscCall(VecSetValue(hwm_probe.w, rlo2 + i, 0.0, INSERT_VALUES));
        } else {
          acc[2] += 1.0;
          PetscReal rp = w * (hp_p[i] - PetscRealPart(ya[i]));
          PetscReal rm = w * (hp_m[i] - PetscRealPart(ya[i]));
          acc[3] += 0.5 * rp * rp / (hwm_probe.sigma * hwm_probe.sigma);
          acc[4] += 0.5 * rm * rm / (hwm_probe.sigma * hwm_probe.sigma);
        }
      }
      PetscCall(VecRestoreArrayRead(hwm_probe.y, &ya));
      PetscCall(VecRestoreArrayRead(w_saved, &wa));
      PetscCall(VecAssemblyBegin(hwm_probe.w));
      PetscCall(VecAssemblyEnd(hwm_probe.w));
      PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, acc, 5, MPIU_REAL, MPIU_SUM, comm));

      PetscReal J_S, gdotd_S;
      PetscCall(obj(NULL, p, &J_S, gs, ctx));
      PetscCall(DirDot(gs, s, &gdotd_S));

      PetscReal base_mismatch = 0.0;
      {
        const PetscScalar *wa2;
        PetscCall(VecGetArrayRead(w_saved, &wa2));
        for (PetscInt i = 0; i < hwm_probe.nloc; ++i) {
          if (PetscRealPart(wa2[i]) == 0.0) continue;
          if (ks_p[i] == ks_m[i] && (hp_p[i] >= dry_h) == (hp_m[i] >= dry_h) && hwm_probe.kstar[i] != ks_p[i]) base_mismatch += 1.0;
        }
        PetscCall(VecRestoreArrayRead(w_saved, &wa2));
        PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &base_mismatch, 1, MPIU_REAL, MPIU_SUM, comm));
      }
      PetscCall(VecCopy(w_saved, hwm_probe.w));  // restore for the next direction

      PetscReal fd_S  = (acc[3] - acc[4]) / (2.0 * eps);
      PetscReal rel_S = PetscAbsReal(fd_S - gdotd_S) / PetscMax(PetscAbsReal(gdotd_S), 1e-12);
      if (rel_S > max_rel_smooth) max_rel_smooth = rel_S;
      PetscCall(PetscPrintf(comm,
                            "    kink probe: argmax moved %d, wet/dry flipped %d of %d weighted marks; smooth subset %d (base argmax differs "
                            "at %d): J_S %.6e  adjoint %.8e  fd %.8e  rel %.3e\n",
                            (int)acc[0], (int)acc[1], (int)(acc[0] + acc[1] + acc[2]), (int)acc[2], (int)base_mismatch, (double)J_S, (double)gdotd_S,
                            (double)fd_S, (double)rel_S));
    }
  }
  if (probe) {
    PetscCall(PetscPrintf(comm, "  %s kink-probe verdict: max rel error %.3e full, %.3e on the smooth subsets\n", label, (double)max_rel,
                          (double)max_rel_smooth));
    PetscCall(PetscFree(ks_p));
    PetscCall(PetscFree(ks_m));
    PetscCall(PetscFree(hp_p));
    PetscCall(PetscFree(hp_m));
    PetscCall(VecDestroy(&w_saved));
  }
  PetscCall(PetscFree(samp_idx));
  PetscCall(VecDestroy(&pp));
  PetscCall(VecDestroy(&gs));
  PetscCall(PetscPrintf(comm, "%s parameter-gradient FD check: max rel error %.3e (gate %.1e)\n", label, (double)max_rel, (double)tol));
  PetscCheck(max_rel < tol, comm, PETSC_ERR_PLIB, "%s parameter gradient fails the FD gate: %g >= %g", label, (double)max_rel, (double)tol);
  PetscFunctionReturn(PETSC_SUCCESS);
}
