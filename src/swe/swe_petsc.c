#include <private/rdymathimpl.h>
#include <private/rdyoperatorimpl.h>
#include <private/rdysweimpl.h>

#include "swe_augmented_roe_flux_petsc.h"
#include "swe_critical_outflow_ceed.h"
#include "swe_hllc_flux_petsc.h"
#include "swe_roe_flux_petsc.h"

static PetscErrorCode CreateRiemannStateData(PetscInt num_states, RiemannStateData *data) {
  PetscFunctionBegin;

  data->num_states = num_states;
  PetscCall(PetscCalloc1(num_states, &data->h));
  PetscCall(PetscCalloc1(num_states, &data->hu));
  PetscCall(PetscCalloc1(num_states, &data->hv));
  PetscCall(PetscCalloc1(num_states, &data->u));
  PetscCall(PetscCalloc1(num_states, &data->v));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroyRiemannStateData(RiemannStateData data) {
  PetscFunctionBegin;

  data.num_states = 0;
  PetscCall(PetscFree(data.h));
  PetscCall(PetscFree(data.hu));
  PetscCall(PetscFree(data.hv));
  PetscCall(PetscFree(data.u));
  PetscCall(PetscFree(data.v));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateRiemannEdgeData(PetscInt num_edges, PetscInt num_comp, RiemannEdgeData *data) {
  PetscFunctionBegin;

  data->num_edges = num_edges;
  PetscCall(PetscCalloc1(num_edges, &data->cn));
  PetscCall(PetscCalloc1(num_edges, &data->sn));
  PetscCall(PetscCalloc1(num_edges * num_comp, &data->fluxes));
  PetscCall(PetscCalloc1(num_edges, &data->amax));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroyRiemannEdgeData(RiemannEdgeData data) {
  PetscFunctionBegin;

  data.num_edges = 0;
  PetscCall(PetscFree(data.cn));
  PetscCall(PetscFree(data.sn));
  PetscCall(PetscFree(data.fluxes));
  PetscCall(PetscFree(data.amax));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ComputeRiemannVelocities(PetscReal tiny_h, PetscReal h_anuga, RiemannStateData *data) {
  PetscFunctionBeginUser;
  PetscReal denom;

  for (PetscInt n = 0; n < data->num_states; n++) {
    if (data->h[n] < tiny_h) {
      data->u[n] = 0.0;
      data->v[n] = 0.0;
    } else {
      denom      = Square(data->h[n]) + Square(h_anuga);
      data->u[n] = data->hu[n] * data->h[n] / denom;
      data->v[n] = data->hv[n] * data->h[n] / denom;
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

//------------------------
// Interior Flux Operator
//------------------------

typedef struct {
  RDyNumericsRiemann   riemann;          // Riemann solver method
  RDyMesh             *mesh;             // domain mesh
  PetscReal            tiny_h;           // minimum water height for wet conditions
  PetscReal            h_anuga_regular;  // ANUGA height parameter used in velocity regularization
  RiemannStateData     left_states;      // "left" riemann states on interior edges
  RiemannStateData     right_states;     // "right" riemann states on interior edges
  RiemannEdgeData      edges;            // riemann fluxes on interior edges
  OperatorDiagnostics *diagnostics;      // courant number, etc
  // MUSCL second-order reconstruction (allocated only when use_slope_reconstruction is true)
  PetscBool      use_slope_reconstruction;
  RDyLimiterType limiter;                     // MUSCL slope limiter (none, minmod, or van Leer)
  PetscReal     *ls_grad_coeffs;              // [num_internal_edges * 4]: precomputed LS gradient coefficients
  PetscScalar   *grad_h, *grad_hu, *grad_hv;  // [num_cells * 2]: cell-centered gradients
  PetscScalar   *q_reconstructed;             // [num_owned_internal_edges * 6]: reconstructed face states
} InteriorFluxOperator;

// Second-order MUSCL interior flux: only the edge owner accumulates,
// and its ghost-side contribution is communicated back
static PetscErrorCode ApplyInteriorFlux2R(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  InteriorFluxOperator *interior_flux_op = context;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  RDyMesh  *mesh  = interior_flux_op->mesh;
  RDyCells *cells = &mesh->cells;
  RDyEdges *edges = &mesh->edges;

  PetscScalar *u_ptr;
  PetscCall(VecGetArray(u_local, &u_ptr));

  PetscInt n_dof;
  PetscCall(VecGetBlockSize(u_local, &n_dof));
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  RiemannStateData *datal        = &interior_flux_op->left_states;
  RiemannStateData *datar        = &interior_flux_op->right_states;
  RiemannEdgeData  *data_edge    = &interior_flux_op->edges;
  PetscReal        *sn_vec_int   = data_edge->sn;
  PetscReal        *cn_vec_int   = data_edge->cn;
  PetscReal        *amax_vec_int = data_edge->amax;
  PetscReal        *flux_vec_int = data_edge->fluxes;

  DM dm;
  PetscCall(VecGetDM(u_local, &dm));

  // compute cell-centered gradients, communicate them into ghost cells so partition-boundary
  // edges stay second order, then reconstruct face states
  PetscCall(ComputeLeastSquaresGradients(mesh, interior_flux_op->ls_grad_coeffs, u_ptr, interior_flux_op->grad_h, interior_flux_op->grad_hu,
                                         interior_flux_op->grad_hv));
  PetscCall(CommunicateCellGradients(dm, mesh, interior_flux_op->grad_h, interior_flux_op->grad_hu, interior_flux_op->grad_hv));
  PetscCall(ReconstructFaceValues(mesh, u_ptr, interior_flux_op->grad_h, interior_flux_op->grad_hu, interior_flux_op->grad_hv,
                                  interior_flux_op->limiter, interior_flux_op->q_reconstructed));

  // Collect reconstructed face states for each OWNED interior edge, packed by owned-edge
  // index (owned_e) to match q_reconstructed and the Riemann batch. Non-owned edges are
  // not solved here; their flux is supplied by the owning rank via DMLocalToGlobal below.
  PetscInt owned_e = 0;
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    if (!edges->is_owned[edge_id]) continue;
    datal->h[owned_e]  = fmax(0.0, interior_flux_op->q_reconstructed[owned_e * 6 + 0]);
    datal->hu[owned_e] = interior_flux_op->q_reconstructed[owned_e * 6 + 1];
    datal->hv[owned_e] = interior_flux_op->q_reconstructed[owned_e * 6 + 2];
    datar->h[owned_e]  = fmax(0.0, interior_flux_op->q_reconstructed[owned_e * 6 + 3]);
    datar->hu[owned_e] = interior_flux_op->q_reconstructed[owned_e * 6 + 4];
    datar->hv[owned_e] = interior_flux_op->q_reconstructed[owned_e * 6 + 5];
    owned_e++;
  }

  const PetscReal tiny_h  = interior_flux_op->tiny_h;
  const PetscReal h_anuga = interior_flux_op->h_anuga_regular;
  PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datal));
  PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datar));

  switch (interior_flux_op->riemann) {
    case RIEMANN_ROE:
      PetscCall(ComputeSWERoeFlux(datal, datar, sn_vec_int, cn_vec_int, flux_vec_int, amax_vec_int));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Unsupported Riemann solver");
  }

  Vec          rhs_local;
  PetscScalar *rhs_local_ptr;
  PetscCall(DMGetLocalVector(dm, &rhs_local));
  PetscCall(VecZeroEntries(rhs_local));
  PetscCall(VecGetArray(rhs_local, &rhs_local_ptr));

  owned_e = 0;
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    if (!edges->is_owned[edge_id]) continue;  // non-owned edges are contributed by their owning rank

    PetscInt left_local_cell_id  = edges->cell_ids[2 * edge_id];
    PetscInt right_local_cell_id = edges->cell_ids[2 * edge_id + 1];

    PetscReal edge_len = edges->lengths[edge_id];
    PetscReal hl       = datal->h[owned_e];
    PetscReal hr       = datar->h[owned_e];

    if (!(hr < tiny_h && hl < tiny_h)) {
      PetscReal areal = cells->areas[left_local_cell_id];
      PetscReal arear = cells->areas[right_local_cell_id];

      PetscReal                 cnum              = amax_vec_int[owned_e] * edge_len / fmin(areal, arear) * dt;
      CourantNumberDiagnostics *courant_num_diags = &interior_flux_op->diagnostics->courant_number;
      if (cnum > courant_num_diags->max_courant_num) {
        courant_num_diags->max_courant_num = cnum;
        courant_num_diags->global_edge_id  = edges->global_ids[edge_id];
        if (areal < arear) courant_num_diags->global_cell_id = cells->global_ids[left_local_cell_id];
        else courant_num_diags->global_cell_id = cells->global_ids[right_local_cell_id];
      }

      for (PetscInt i_dof = 0; i_dof < n_dof; i_dof++) {
        rhs_local_ptr[n_dof * left_local_cell_id + i_dof] += flux_vec_int[n_dof * owned_e + i_dof] * (-edge_len / areal);
        rhs_local_ptr[n_dof * right_local_cell_id + i_dof] += flux_vec_int[n_dof * owned_e + i_dof] * (edge_len / arear);
      }
    }
    owned_e++;
  }

  PetscCall(VecRestoreArray(rhs_local, &rhs_local_ptr));
  PetscCall(VecRestoreArray(u_local, &u_ptr));
  // Needed for 2R but not first order: 2R accumulates each owned edge's reconstructed flux into both adjacent cells of a
  // local vector (including ghost cells), and DMLocalToGlobal(ADD_VALUES) adds the ghost contributions back onto their
  // owning ranks. (The CEED version instead calls DMLocalToGlobal once, after both interior and boundary fluxes are accumulated.)
  PetscCall(DMLocalToGlobal(dm, rhs_local, ADD_VALUES, f_global));
  PetscCall(DMRestoreLocalVector(dm, &rhs_local));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ApplyInteriorFlux(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  InteriorFluxOperator *interior_flux_op = context;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  RDyMesh  *mesh  = interior_flux_op->mesh;
  RDyCells *cells = &mesh->cells;
  RDyEdges *edges = &mesh->edges;

  PetscScalar *u_ptr, *f_ptr;
  PetscCall(VecGetArray(u_local, &u_ptr));
  PetscCall(VecGetArray(f_global, &f_ptr));

  PetscInt n_dof;
  PetscCall(VecGetBlockSize(u_local, &n_dof));
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  RiemannStateData *datal        = &interior_flux_op->left_states;
  RiemannStateData *datar        = &interior_flux_op->right_states;
  RiemannEdgeData  *data_edge    = &interior_flux_op->edges;
  PetscReal        *sn_vec_int   = data_edge->sn;
  PetscReal        *cn_vec_int   = data_edge->cn;
  PetscReal        *amax_vec_int = data_edge->amax;
  PetscReal        *flux_vec_int = data_edge->fluxes;

  // first-order: use cell-averaged values for left and right states
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id             = edges->internal_edge_ids[e];
    PetscInt left_local_cell_id  = edges->cell_ids[2 * edge_id];
    PetscInt right_local_cell_id = edges->cell_ids[2 * edge_id + 1];

    if (right_local_cell_id != -1) {
      datal->h[e]  = u_ptr[n_dof * left_local_cell_id + 0];
      datal->hu[e] = u_ptr[n_dof * left_local_cell_id + 1];
      datal->hv[e] = u_ptr[n_dof * left_local_cell_id + 2];
      datar->h[e]  = u_ptr[n_dof * right_local_cell_id + 0];
      datar->hu[e] = u_ptr[n_dof * right_local_cell_id + 1];
      datar->hv[e] = u_ptr[n_dof * right_local_cell_id + 2];
    }
  }

  const PetscReal tiny_h  = interior_flux_op->tiny_h;
  const PetscReal h_anuga = interior_flux_op->h_anuga_regular;
  PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datal));
  PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datar));

  switch (interior_flux_op->riemann) {
    case RIEMANN_ROE:
      PetscCall(ComputeSWERoeFlux(datal, datar, sn_vec_int, cn_vec_int, flux_vec_int, amax_vec_int));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Unsupported Riemann solver");
  }

  // Accumulate directly into f_global using owned-cell indices.
  // Both processes compute the same first-order flux for shared edges
  // and each writes only to its own owned cells — no communication needed.
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id             = edges->internal_edge_ids[e];
    PetscInt left_local_cell_id  = edges->cell_ids[2 * edge_id];
    PetscInt right_local_cell_id = edges->cell_ids[2 * edge_id + 1];

    if (right_local_cell_id != -1) {
      PetscReal edge_len = edges->lengths[edge_id];
      PetscReal hl       = datal->h[e];
      PetscReal hr       = datar->h[e];

      if (!(hr < tiny_h && hl < tiny_h)) {
        PetscReal areal = cells->areas[left_local_cell_id];
        PetscReal arear = cells->areas[right_local_cell_id];

        PetscReal                 cnum              = amax_vec_int[e] * edge_len / fmin(areal, arear) * dt;
        CourantNumberDiagnostics *courant_num_diags = &interior_flux_op->diagnostics->courant_number;
        if (cnum > courant_num_diags->max_courant_num) {
          courant_num_diags->max_courant_num = cnum;
          courant_num_diags->global_edge_id  = edges->global_ids[edge_id];
          if (areal < arear) courant_num_diags->global_cell_id = cells->global_ids[left_local_cell_id];
          else courant_num_diags->global_cell_id = cells->global_ids[right_local_cell_id];
        }

        for (PetscInt i_dof = 0; i_dof < n_dof; i_dof++) {
          if (cells->is_owned[left_local_cell_id]) {
            PetscInt left_owned_cell_id = cells->local_to_owned[left_local_cell_id];
            f_ptr[n_dof * left_owned_cell_id + i_dof] += flux_vec_int[n_dof * e + i_dof] * (-edge_len / areal);
          }
          if (cells->is_owned[right_local_cell_id]) {
            PetscInt right_owned_cell_id = cells->local_to_owned[right_local_cell_id];
            f_ptr[n_dof * right_owned_cell_id + i_dof] += flux_vec_int[n_dof * e + i_dof] * (edge_len / arear);
          }
        }
      }
    }
  }

  PetscCall(VecRestoreArray(u_local, &u_ptr));
  PetscCall(VecRestoreArray(f_global, &f_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroyInteriorFlux(void *context) {
  PetscFunctionBegin;
  InteriorFluxOperator *interior_flux_op = context;
  DestroyRiemannStateData(interior_flux_op->left_states);
  DestroyRiemannStateData(interior_flux_op->right_states);
  DestroyRiemannEdgeData(interior_flux_op->edges);
  if (interior_flux_op->use_slope_reconstruction) {
    PetscCall(PetscFree(interior_flux_op->ls_grad_coeffs));
    PetscCall(PetscFree(interior_flux_op->grad_h));
    PetscCall(PetscFree(interior_flux_op->grad_hu));
    PetscCall(PetscFree(interior_flux_op->grad_hv));
    PetscCall(PetscFree(interior_flux_op->q_reconstructed));
  }
  PetscCall(PetscFree(interior_flux_op));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates a PetscOperator that computes fluxes between pairs of cells on the
/// domain's interior, suitable for the shallow water equations.
/// @param [in]    mesh        mesh defining the computational domain of the operator
/// @param [in]    config      RDycore's configuration
/// @param [inout] diagnostics a set of diagnostics that can be updated by the PetscOperator
/// @param [out]   petsc_op    the newly created PetscOperator
PetscErrorCode CreatePetscSWEInteriorFluxOperator(RDyMesh *mesh, MPI_Comm comm, const RDyConfig config, OperatorDiagnostics *diagnostics,
                                                  PetscOperator *petsc_op) {
  PetscFunctionBegin;

  const PetscInt num_comp = 3;

  InteriorFluxOperator *interior_flux_op;
  PetscCall(PetscCalloc1(1, &interior_flux_op));
  *interior_flux_op = (InteriorFluxOperator){
      .riemann         = config.numerics.riemann,
      .mesh            = mesh,
      .diagnostics     = diagnostics,
      .tiny_h          = config.physics.flow.tiny_h,
      .h_anuga_regular = config.physics.flow.h_anuga_regular,
  };

  if (config.numerics.second_order) {
    // Resolve the slope limiter. Default is minmod (config.numerics.limiter == LIMITER_MINMOD == 0).
    // Back-compat: numerics.no_limiter / -no_limiter force LIMITER_NONE; -van_leer forces LIMITER_VANLEER.
    RDyLimiterType limiter = config.numerics.limiter;
    if (config.numerics.no_limiter) limiter = LIMITER_NONE;
    PetscBool no_limiter = PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-no_limiter", &no_limiter, NULL));
    if (no_limiter) limiter = LIMITER_NONE;
    PetscBool van_leer = PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-van_leer", &van_leer, NULL));
    if (van_leer) limiter = LIMITER_VANLEER;
    interior_flux_op->use_slope_reconstruction = PETSC_TRUE;
    interior_flux_op->limiter                  = limiter;
    PetscCall(PetscCalloc1(mesh->num_internal_edges * 4, &interior_flux_op->ls_grad_coeffs));
    PetscCall(PetscCalloc1(mesh->num_cells * 2, &interior_flux_op->grad_h));
    PetscCall(PetscCalloc1(mesh->num_cells * 2, &interior_flux_op->grad_hu));
    PetscCall(PetscCalloc1(mesh->num_cells * 2, &interior_flux_op->grad_hv));
    PetscCall(PetscCalloc1(mesh->num_owned_internal_edges * 6, &interior_flux_op->q_reconstructed));
    PetscCall(PrecomputeLSGradCoeffs(comm, mesh, interior_flux_op->ls_grad_coeffs));
  }

  // Allocate left/right/edge Riemann data. The 2R path solves only owned internal edges
  // (reconstructed states are owned-only), so size its batch to num_owned_internal_edges;
  // first order solves all internal edges.
  RDyEdges *edges  = &mesh->edges;
  PetscInt  n_riem = interior_flux_op->use_slope_reconstruction ? mesh->num_owned_internal_edges : mesh->num_internal_edges;
  PetscCall(CreateRiemannStateData(n_riem, &interior_flux_op->left_states));
  PetscCall(CreateRiemannStateData(n_riem, &interior_flux_op->right_states));
  PetscCall(CreateRiemannEdgeData(n_riem, num_comp, &interior_flux_op->edges));

  // copy edge normals into place, in the order the Apply loop reads them: owned-edge
  // order (owned_e) for 2R, full internal-edge order (e) for first order
  PetscInt owned_e = 0;
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    if (interior_flux_op->use_slope_reconstruction) {
      if (!edges->is_owned[edge_id]) continue;
      interior_flux_op->edges.cn[owned_e] = edges->cn[edge_id];
      interior_flux_op->edges.sn[owned_e] = edges->sn[edge_id];
      owned_e++;
    } else if (edges->cell_ids[2 * edge_id + 1] != -1) {
      interior_flux_op->edges.cn[e] = edges->cn[edge_id];
      interior_flux_op->edges.sn[e] = edges->sn[edge_id];
    }
  }

  PetscErrorCode (*apply)(void *, PetscOperatorFields, PetscReal, Vec, Vec) =
      interior_flux_op->use_slope_reconstruction ? ApplyInteriorFlux2R : ApplyInteriorFlux;
  PetscCall(PetscOperatorCreate(interior_flux_op, apply, DestroyInteriorFlux, petsc_op));

  PetscFunctionReturn(PETSC_SUCCESS);
}

//------------------------
// Boundary Flux Operator
//------------------------

typedef struct {
  RDyNumericsRiemann   riemann;                // Riemann solver method
  RDyMesh             *mesh;                   // domain mesh
  RDyBoundary          boundary;               // boundary associated with this sub-operator
  RDyCondition         boundary_condition;     // boundary condition associated with this sub-operator
  Vec                  boundary_values;        // Dirichlet boundary values vector
  Vec                  boundary_fluxes;        // boundary flux values vector
  Vec                  boundary_fluxes_accum;  // boundary flux values vector
  OperatorDiagnostics *diagnostics;            // courant number, boundary fluxes
  PetscReal            tiny_h;                 // minimum water height for wet conditions
  PetscReal            h_anuga_regular;        // ANUGA height parameter used in velocity regularization
  PetscReal            outflow_band;           // critical-outflow turn-on band (normal Froude number); 0: off
  RiemannStateData     left_states;
  RiemannStateData     right_states;
  RiemannEdgeData      edges;
  PetscReal           *cosines, *sines;  // cosine and sine of the angle between the edge and y-axis
  PetscReal           *a_max;            // maximum courant number
} BoundaryFluxOperator;

// applies a reflecting boundary condition on the given boundary, computing
// fluxes F for the solution vector components X
static PetscErrorCode ApplyReflectingBC(RDyMesh *mesh, RDyBoundary boundary, RiemannStateData *datal, RiemannStateData *datar,
                                        RiemannEdgeData *data_edge) {
  PetscFunctionBeginUser;

  RDyCells *cells = &mesh->cells;
  RDyEdges *edges = &mesh->edges;

  PetscReal *sn_vec_bnd = data_edge->sn;
  PetscReal *cn_vec_bnd = data_edge->cn;

  // compute h/u/v for right cells
  for (PetscInt e = 0; e < boundary.num_edges; ++e) {
    PetscInt edge_id            = boundary.edge_ids[e];
    PetscInt left_local_cell_id = edges->cell_ids[2 * edge_id];

    if (cells->is_owned[left_local_cell_id]) {
      datar->h[e] = datal->h[e];

      PetscReal dum1 = Square(sn_vec_bnd[e]) - Square(cn_vec_bnd[e]);
      PetscReal dum2 = 2.0 * sn_vec_bnd[e] * cn_vec_bnd[e];

      datar->u[e] = datal->u[e] * dum1 - datal->v[e] * dum2;
      datar->v[e] = -datal->u[e] * dum2 - datal->v[e] * dum1;
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// applies a critical outflow boundary condition, computing
// fluxes F for the solution vector components X. The normal discharge q = hu cn + hv sn of the
// interior cell (not h times its regularized velocity) sets the critical ghost state, whose
// momenta are stored in datar->hu, datar->hv; the caller regularizes its velocities like any other
// state, as in the CEED kernel and the analytic Jacobian.
static PetscErrorCode ApplyCriticalOutflowBC(RDyMesh *mesh, RDyBoundary boundary, RiemannStateData *datal, RiemannStateData *datar,
                                             RiemannEdgeData *data_edge) {
  PetscFunctionBeginUser;

  RDyCells *cells = &mesh->cells;
  RDyEdges *edges = &mesh->edges;

  PetscReal *sn_vec_bnd = data_edge->sn;
  PetscReal *cn_vec_bnd = data_edge->cn;

  // Compute h/u/v for right cells
  for (PetscInt e = 0; e < boundary.num_edges; ++e) {
    PetscInt edge_id            = boundary.edge_ids[e];
    PetscInt left_local_cell_id = edges->cell_ids[2 * edge_id];

    if (cells->is_owned[left_local_cell_id]) {
      PetscReal q = datal->hu[e] * cn_vec_bnd[e] + datal->hv[e] * sn_vec_bnd[e];
      if (q < 0.0) {
        // the flow is not towards the edge -- set dry state, so no flux leaves/enters
        // the domain
        datal->h[e]  = 0.0;
        datal->u[e]  = 0.0;
        datal->v[e]  = 0.0;
        datar->h[e]  = 0.0;
        datar->hu[e] = 0.0;
        datar->hv[e] = 0.0;
      } else {
        datar->h[e] = PetscPowReal(Square(q) / GRAVITY, 1.0 / 3.0);

        PetscReal velocity = PetscPowReal(GRAVITY * datar->h[e], 0.5);
        datar->hu[e]       = datar->h[e] * velocity * cn_vec_bnd[e];
        datar->hv[e]       = datar->h[e] * velocity * sn_vec_bnd[e];
      }
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// application of boundary flux operator for its specific boundary
static PetscErrorCode ApplyBoundaryFlux(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBeginUser;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  BoundaryFluxOperator *boundary_flux_op = context;

  RDyBoundary  boundary              = boundary_flux_op->boundary;
  RDyCondition boundary_condition    = boundary_flux_op->boundary_condition;
  Vec          boundary_values       = boundary_flux_op->boundary_values;
  Vec          boundary_fluxes       = boundary_flux_op->boundary_fluxes;
  Vec          boundary_fluxes_accum = boundary_flux_op->boundary_fluxes_accum;

  // get pointers to vector data
  PetscScalar *u_ptr, *f_ptr, *boundary_values_ptr, *boundary_fluxes_ptr;
  PetscCall(VecGetArray(u_local, &u_ptr));
  PetscCall(VecGetArray(f_global, &f_ptr));
  PetscCall(VecGetArray(boundary_values, &boundary_values_ptr));
  PetscCall(VecGetArray(boundary_fluxes, &boundary_fluxes_ptr));

  PetscInt n_dof;
  PetscCall(VecGetBlockSize(u_local, &n_dof));
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  // apply boundary conditions
  RiemannStateData *datal     = &boundary_flux_op->left_states;
  RiemannStateData *datar     = &boundary_flux_op->right_states;
  RiemannEdgeData  *data_edge = &boundary_flux_op->edges;

  // copy the "left cell" values into the "left states"
  const PetscReal tiny_h  = boundary_flux_op->tiny_h;
  const PetscReal h_anuga = boundary_flux_op->h_anuga_regular;

  RDyEdges *edges = &boundary_flux_op->mesh->edges;
  for (PetscInt e = 0; e < boundary.num_edges; ++e) {
    PetscInt edge_id            = boundary.edge_ids[e];
    PetscInt left_local_cell_id = edges->cell_ids[2 * edge_id];
    datal->h[e]                 = u_ptr[n_dof * left_local_cell_id + 0];
    datal->hu[e]                = u_ptr[n_dof * left_local_cell_id + 1];
    datal->hv[e]                = u_ptr[n_dof * left_local_cell_id + 2];
  }
  PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datal));

  // compute the "right" Riemann cell values using the boundary condition
  switch (boundary_condition.flow->type) {
    case CONDITION_DIRICHLET:
      // copy Dirichlet boundary values into the "right states"
      for (PetscInt e = 0; e < boundary.num_edges; ++e) {
        datar->h[e]  = boundary_values_ptr[n_dof * e + 0];
        datar->hu[e] = boundary_values_ptr[n_dof * e + 1];
        datar->hv[e] = boundary_values_ptr[n_dof * e + 2];
      }
      PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datar));
      break;
    case CONDITION_REFLECTING:
      PetscCall(ApplyReflectingBC(boundary_flux_op->mesh, boundary, datal, datar, data_edge));
      break;
    case CONDITION_CRITICAL_OUTFLOW:
      PetscCall(ApplyCriticalOutflowBC(boundary_flux_op->mesh, boundary, datal, datar, data_edge));
      PetscCall(ComputeRiemannVelocities(tiny_h, h_anuga, datar));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Invalid boundary condition encountered for boundary %" PetscInt_FMT "\n", boundary.id);
  }

  // solve the Riemann problem
  switch (boundary_flux_op->riemann) {
    case RIEMANN_ROE:
      PetscCall(ComputeSWERoeFlux(datal, datar, data_edge->sn, data_edge->cn, boundary_fluxes_ptr, data_edge->amax));
      break;
    case RIEMANN_HLLC:
      PetscCall(ComputeSWEHLLCFlux(datal, datar, data_edge->sn, data_edge->cn, tiny_h, boundary_fluxes_ptr, data_edge->amax));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Unsupported Riemann solver");
  }

  // turn the critical-outflow flux on continuously as the normal discharge turns outward
  if (boundary_condition.flow->type == CONDITION_CRITICAL_OUTFLOW && boundary_flux_op->outflow_band > 0.0) {
    for (PetscInt e = 0; e < boundary.num_edges; ++e) {
      PetscInt  l = edges->cell_ids[2 * boundary.edge_ids[e]];
      PetscReal q = u_ptr[n_dof * l + 1] * data_edge->cn[e] + u_ptr[n_dof * l + 2] * data_edge->sn[e];
      PetscReal dw_dh, dw_dq;
      PetscReal w = SWECriticalOutflowWeight(GRAVITY, u_ptr[n_dof * l], q, boundary_flux_op->outflow_band, &dw_dh, &dw_dq);
      for (PetscInt i_dof = 0; i_dof < n_dof; i_dof++) boundary_fluxes_ptr[n_dof * e + i_dof] *= w;
    }
  }

  // accumulate the flux values in f_global
  RDyCells                 *cells             = &boundary_flux_op->mesh->cells;
  CourantNumberDiagnostics *courant_num_diags = &boundary_flux_op->diagnostics->courant_number;
  for (PetscInt e = 0; e < boundary.num_edges; ++e) {
    PetscInt  edge_id       = boundary.edge_ids[e];
    PetscReal edge_len      = edges->lengths[edge_id];
    PetscInt  local_cell_id = edges->cell_ids[2 * edge_id];

    if (cells->is_owned[local_cell_id]) {
      PetscReal cell_area = cells->areas[local_cell_id];
      PetscReal hl        = datal->h[e];
      PetscReal hr        = datar->h[e];

      if (!(hl < tiny_h && hr < tiny_h)) {
        PetscReal cnum = data_edge->amax[e] * edge_len / cell_area * dt;
        if (cnum > courant_num_diags->max_courant_num) {
          courant_num_diags->max_courant_num = cnum;
          courant_num_diags->global_edge_id  = edges->global_ids[edge_id];
          courant_num_diags->global_cell_id  = cells->global_ids[local_cell_id];
        }

        PetscInt owned_cell_id = cells->local_to_owned[local_cell_id];
        for (PetscInt i_dof = 0; i_dof < n_dof; i_dof++) {
          f_ptr[n_dof * owned_cell_id + i_dof] += boundary_fluxes_ptr[n_dof * e + i_dof] * (-edge_len / cell_area);
        }
      }
    }
  }

  // restore vectors
  PetscCall(VecRestoreArray(u_local, &u_ptr));
  PetscCall(VecRestoreArray(f_global, &f_ptr));
  PetscCall(VecRestoreArray(boundary_values, &boundary_values_ptr));
  PetscCall(VecRestoreArray(boundary_fluxes, &boundary_fluxes_ptr));

  // accumulate boundary fluxes
  if (0) {
    printf("dt = %f\n", dt);
    printf("Before accumulation, boundary_fluxes_accum = \n");
    VecView(boundary_fluxes_accum, PETSC_VIEWER_STDOUT_WORLD);
    printf("Before accumulation, boundary_fluxes = \n");
    VecView(boundary_fluxes, PETSC_VIEWER_STDOUT_WORLD);
  }
  PetscCall(VecAXPY(boundary_fluxes_accum, dt, boundary_fluxes));
  if (0) {
    printf("After accumulation, boundary_fluxes_accum = \n");
    VecView(boundary_fluxes_accum, PETSC_VIEWER_STDOUT_WORLD);
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroyBoundaryFlux(void *context) {
  PetscFunctionBegin;
  BoundaryFluxOperator *boundary_flux_op = context;
  DestroyRiemannStateData(boundary_flux_op->left_states);
  DestroyRiemannStateData(boundary_flux_op->right_states);
  DestroyRiemannEdgeData(boundary_flux_op->edges);
  PetscCall(PetscFree(boundary_flux_op));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates a PetscOperator that computes fluxes through edges on the boundary
/// of a domain, suitable for the shallow water equations.
/// @param [in]    mesh                  mesh defining the computational domain of the operator
/// @param [in]    config                RDycore's configuration
/// @param [in]    boundary              the boundary through which fluxes are to be computed
/// @param [in]    boundary_condition    the boundary condition associated with the boundary of interest
/// @param [in]    boundary_values       a Vec storing Dirichlet values (if any) for this boundary
/// @param [inout] boundary_fluxes       a Vec storing fluxes for this boundary
/// @param [inout] boundary_fluxes_accum a Vec storing accumulated fluxes for this boundary
/// @param [inout] diagnostics           a set of diagnostics that can be updated by the PetscOperator
/// @param [out]   petsc_op              the newly created PetscOperator
PetscErrorCode CreatePetscSWEBoundaryFluxOperator(RDyMesh *mesh, const RDyConfig config, RDyBoundary boundary, RDyCondition boundary_condition,
                                                  Vec boundary_values, Vec boundary_fluxes, Vec boundary_fluxes_accum,
                                                  OperatorDiagnostics *diagnostics, PetscOperator *petsc_op) {
  PetscFunctionBegin;
  BoundaryFluxOperator *boundary_flux_op;
  PetscCall(PetscCalloc1(1, &boundary_flux_op));
  *boundary_flux_op = (BoundaryFluxOperator){
      .riemann               = config.numerics.riemann,
      .mesh                  = mesh,
      .boundary              = boundary,
      .boundary_condition    = boundary_condition,
      .boundary_values       = boundary_values,
      .boundary_fluxes       = boundary_fluxes,
      .boundary_fluxes_accum = boundary_fluxes_accum,
      .diagnostics           = diagnostics,
      .tiny_h                = config.physics.flow.tiny_h,
      .h_anuga_regular       = config.physics.flow.h_anuga_regular,
      .outflow_band          = config.physics.flow.outflow_band,
  };

  // allocate left/right/edge Riemann data structures
  PetscCall(CreateRiemannStateData(boundary.num_edges, &boundary_flux_op->left_states));
  PetscCall(CreateRiemannStateData(boundary.num_edges, &boundary_flux_op->right_states));
  PetscCall(CreateRiemannEdgeData(boundary.num_edges, 3, &boundary_flux_op->edges));

  // copy mesh geometry data into place
  RDyEdges *edges = &mesh->edges;
  for (PetscInt e = 0; e < boundary.num_edges; ++e) {
    PetscInt edge_id              = boundary.edge_ids[e];
    boundary_flux_op->edges.cn[e] = edges->cn[edge_id];
    boundary_flux_op->edges.sn[e] = edges->sn[edge_id];
  }
  PetscCall(PetscOperatorCreate(boundary_flux_op, ApplyBoundaryFlux, DestroyBoundaryFlux, petsc_op));

  PetscFunctionReturn(PETSC_SUCCESS);
}

//-----------------
// Source Operator
//-----------------

typedef struct {
  RDyMesh  *mesh;  // domain mesh
  Vec       external_sources;
  Vec       material_properties;
  PetscReal tiny_h;             // minimum water height for wet conditions
  PetscReal h_anuga_regular;    // ANUGA height parameter used for velocity regularization
  PetscReal xq2018_threshold;   // threshold for the XQ2018's implicit time integration of source term
  PetscBool include_bed_slope;  // if false, bed slope is zero (HR: handled by flux pressure correction)
  PetscBool desingularize;      // if true, friction uses u = hu h / (h^2 + h_anuga^2) (as the CEED kernels do)
} SourceOperator;

// adds source terms to the right hand side vector F
static PetscErrorCode ApplySourceSemiImplicit(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBeginUser;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  SourceOperator *source_op     = context;
  Vec             source_vec    = source_op->external_sources;
  Vec             mat_props_vec = source_op->material_properties;
  RDyMesh        *mesh          = source_op->mesh;
  RDyCells       *cells         = &mesh->cells;
  PetscReal       tiny_h        = source_op->tiny_h;

  // access Vec data
  PetscScalar *source_ptr, *mat_props_ptr, *u_ptr, *f_ptr;
  PetscCall(VecGetArray(source_vec, &source_ptr));        // sequential vector
  PetscCall(VecGetArray(mat_props_vec, &mat_props_ptr));  // sequential vector
  PetscCall(VecGetArray(u_local, &u_ptr));                // domain local vector (indexed by local cells)
  PetscCall(VecGetArray(f_global, &f_ptr));               // domain global vector (indexed by owned cells)

  // access previously-computed flux divergence data
  Vec flux_div;
  PetscCall(PetscOperatorFieldsGet(fields, "riemannf", &flux_div));
  PetscCheck(flux_div, comm, PETSC_ERR_USER, "No 'riemannf' field found in source operator!");
  PetscScalar *flux_div_ptr;
  PetscCall(VecGetArray(flux_div, &flux_div_ptr));  // domain global vector

  // access primitive variables output vector
  Vec prim_vars_vec;
  PetscCall(PetscOperatorFieldsGet(fields, "primitive_variables", &prim_vars_vec));
  PetscCheck(prim_vars_vec, comm, PETSC_ERR_USER, "No 'primitive_variables' field found in source operator!");
  PetscScalar *pv_ptr;
  PetscCall(VecGetArray(prim_vars_vec, &pv_ptr));

  PetscInt size;
  PetscCall(VecGetSize(source_vec, &size));
  PetscInt n_dof = size / mesh->num_owned_cells;
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  PetscReal h_anuga       = source_op->h_anuga_regular;
  PetscInt  num_mat_props = NUM_MATERIAL_PROPERTIES;
  for (PetscInt c = 0; c < mesh->num_cells; ++c) {
    if (cells->is_owned[c]) {
      PetscInt owned_cell_id = cells->local_to_owned[c];

      PetscReal h  = u_ptr[n_dof * c + 0];
      PetscReal hu = u_ptr[n_dof * c + 1];
      PetscReal hv = u_ptr[n_dof * c + 2];

      PetscReal bedx = 0.0, bedy = 0.0;
      if (source_op->include_bed_slope) {
        bedx = cells->dz_dx[c] * GRAVITY * h;
        bedy = cells->dz_dy[c] * GRAVITY * h;
      }

      PetscReal Fsum_x = flux_div_ptr[n_dof * owned_cell_id + 1];
      PetscReal Fsum_y = flux_div_ptr[n_dof * owned_cell_id + 2];

      PetscReal tbx = 0.0, tby = 0.0;

      if (h >= tiny_h) {  // wet conditions
        // velocity: hu/h, or ANUGA-desingularized (fully implicit friction, matching the CEED
        // kernel and the analytic Jacobian)
        PetscReal u, v;
        if (source_op->desingularize) {
          PetscReal denom_u = Square(h) + Square(source_op->h_anuga_regular);
          u                 = hu * h / denom_u;
          v                 = hv * h / denom_u;
        } else {
          u = hu / h;
          v = hv / h;
        }

        // Manning's coefficient
        PetscReal N_mannings = mat_props_ptr[num_mat_props * owned_cell_id + MATERIAL_PROPERTY_MANNINGS];

        // Cd = g n^2 h^{-1/3}, where n is Manning's coefficient
        PetscReal Cd = GRAVITY * Square(N_mannings) * PetscPowReal(h, -1.0 / 3.0);

        PetscReal velocity = PetscSqrtReal(Square(u) + Square(v));
        PetscReal tb       = Cd * velocity / h;
        // EXPERIMENTAL (off unless RDY_FRICTION_REG is set, PETSc backend only, no analytic Jacobian):
        // use the desingularized velocity for both factors of u|u|, so friction vanishes as h -> 0
        static int friction_reg = -1;
        if (friction_reg < 0) friction_reg = getenv("RDY_FRICTION_REG") ? 1 : 0;
        if (source_op->desingularize && friction_reg) tb *= Square(h) / (Square(h) + Square(source_op->h_anuga_regular));
        PetscReal factor = tb / (1.0 + dt * tb);

        tbx = (hu + dt * Fsum_x - dt * bedx) * factor;
        tby = (hv + dt * Fsum_y - dt * bedy) * factor;
      }

      // NOTE: we accumulate everything into the RHS vector by convention.
      f_ptr[n_dof * owned_cell_id + 0] += source_ptr[n_dof * owned_cell_id + 0];
      f_ptr[n_dof * owned_cell_id + 1] += -bedx - tbx + source_ptr[n_dof * owned_cell_id + 1];
      f_ptr[n_dof * owned_cell_id + 2] += -bedy - tby + source_ptr[n_dof * owned_cell_id + 2];

      // write primitive variables (h, u, v) using ANUGA regularization
      PetscReal denom                   = Square(h) + Square(h_anuga);
      pv_ptr[n_dof * owned_cell_id + 0] = h;
      pv_ptr[n_dof * owned_cell_id + 1] = (h >= tiny_h) ? (hu * h / denom) : 0.0;
      pv_ptr[n_dof * owned_cell_id + 2] = (h >= tiny_h) ? (hv * h / denom) : 0.0;
    }
  }

  // restore vectors
  PetscCall(VecRestoreArray(u_local, &u_ptr));
  PetscCall(VecRestoreArray(f_global, &f_ptr));
  PetscCall(VecRestoreArray(source_vec, &source_ptr));
  PetscCall(VecRestoreArray(mat_props_vec, &mat_props_ptr));
  PetscCall(VecRestoreArray(flux_div, &flux_div_ptr));
  PetscCall(VecRestoreArray(prim_vars_vec, &pv_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Adds contribution of the source-term using implicit time integration approach of:
///        Xia, Xilin, and Qiuhua Liang. "A new efficient implicit scheme for discretising the stiff
///        friction terms in the shallow water equations." Advances in water resources 117 (2018): 87-97.
///        https://www.sciencedirect.com/science/article/pii/S0309170818302124?ref=cra_js_challenge&fr=RR-1
/// @param [in] context   a context for the SourceOperator
/// @param [in] fields    a PetscOperatorFields from which includes the "rimeannf" field
/// @param [in] dt        time step
/// @param [in] u_local   a Vec that contain unknowns for locally-present and ghost cells
/// @param [out] f_global a Vec that stores the fluxes for only locally-present cells
/// @return
static PetscErrorCode ApplySourceImplicitXQ2018(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBeginUser;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  SourceOperator *source_op        = context;
  Vec             source_vec       = source_op->external_sources;
  Vec             mat_props_vec    = source_op->material_properties;
  RDyMesh        *mesh             = source_op->mesh;
  RDyCells       *cells            = &mesh->cells;
  PetscReal       tiny_h           = source_op->tiny_h;
  PetscReal       xq2018_threshold = source_op->xq2018_threshold;

  // access Vec data
  PetscScalar *source_ptr, *mat_props_ptr, *u_ptr, *f_ptr;
  PetscCall(VecGetArray(source_vec, &source_ptr));        // sequential vector
  PetscCall(VecGetArray(mat_props_vec, &mat_props_ptr));  // sequential vector
  PetscCall(VecGetArray(u_local, &u_ptr));                // domain local vector (indexed by local cells)
  PetscCall(VecGetArray(f_global, &f_ptr));               // domain global vector (indexed by owned cells)

  // access previously-computed flux divergence data
  Vec flux_div;
  PetscCall(PetscOperatorFieldsGet(fields, "riemannf", &flux_div));
  PetscCheck(flux_div, comm, PETSC_ERR_USER, "No 'riemannf' field found in source operator!");
  PetscScalar *flux_div_ptr;
  PetscCall(VecGetArray(flux_div, &flux_div_ptr));  // domain global vector

  // access primitive variables output vector
  Vec prim_vars_vec_xq2018;
  PetscCall(PetscOperatorFieldsGet(fields, "primitive_variables", &prim_vars_vec_xq2018));
  PetscCheck(prim_vars_vec_xq2018, comm, PETSC_ERR_USER, "No 'primitive_variables' field found in source operator!");
  PetscScalar *pv_ptr_xq2018;
  PetscCall(VecGetArray(prim_vars_vec_xq2018, &pv_ptr_xq2018));

  PetscInt size;
  PetscCall(VecGetSize(source_vec, &size));
  PetscInt n_dof = size / mesh->num_owned_cells;
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  PetscReal h_anuga_xq2018 = source_op->h_anuga_regular;
  PetscInt  num_mat_props  = NUM_MATERIAL_PROPERTIES;
  for (PetscInt c = 0; c < mesh->num_cells; ++c) {
    if (cells->is_owned[c]) {
      PetscInt owned_cell_id = cells->local_to_owned[c];

      PetscReal h  = u_ptr[n_dof * c + 0];
      PetscReal hu = u_ptr[n_dof * c + 1];
      PetscReal hv = u_ptr[n_dof * c + 2];

      PetscReal bedx = 0.0, bedy = 0.0;
      if (source_op->include_bed_slope) {
        bedx = cells->dz_dx[c] * GRAVITY * h;
        bedy = cells->dz_dy[c] * GRAVITY * h;
      }

      PetscReal tbx = 0.0, tby = 0.0;

      if (h >= tiny_h) {  // wet conditions

        // Manning's coefficient
        PetscReal N_mannings = mat_props_ptr[num_mat_props * owned_cell_id + MATERIAL_PROPERTY_MANNINGS];

        PetscReal Fsum_x = flux_div_ptr[n_dof * owned_cell_id + 1];
        PetscReal Fsum_y = flux_div_ptr[n_dof * owned_cell_id + 2];

        // defined in the text below equation 22 of XQ2018
        PetscReal Ax = Fsum_x - bedx;
        PetscReal Ay = Fsum_y - bedy;

        // equation 27 of XQ2018
        PetscReal mx = hu + Ax * dt;
        PetscReal my = hv + Ay * dt;

        PetscReal lambda = GRAVITY * Square(N_mannings) * PetscPowReal(h, -4.0 / 3.0) * PetscPowReal(Square(mx / h) + Square(my / h), 0.5);

        PetscReal qx_nplus1, qy_nplus1;

        // equation 36 and 37 of XQ2018
        if (dt * lambda < xq2018_threshold) {
          qx_nplus1 = mx;
          qy_nplus1 = my;
        } else {
          qx_nplus1 = (mx - mx * PetscPowReal(1.0 + 4.0 * dt * lambda, 0.5)) / (-2.0 * dt * lambda);
          qy_nplus1 = (my - my * PetscPowReal(1.0 + 4.0 * dt * lambda, 0.5)) / (-2.0 * dt * lambda);
        }

        PetscReal q_magnitude = PetscPowReal(Square(qx_nplus1) + Square(qy_nplus1), 0.5);

        // equation 21 and 22 of XQ2018
        tbx = GRAVITY * Square(N_mannings) * PetscPowReal(h, -7.0 / 3.0) * qx_nplus1 * q_magnitude;
        tby = GRAVITY * Square(N_mannings) * PetscPowReal(h, -7.0 / 3.0) * qy_nplus1 * q_magnitude;
      }

      // NOTE: we accumulate everything into the RHS vector by convention.
      f_ptr[n_dof * owned_cell_id + 0] += source_ptr[n_dof * owned_cell_id + 0];
      f_ptr[n_dof * owned_cell_id + 1] += -bedx - tbx + source_ptr[n_dof * owned_cell_id + 1];
      f_ptr[n_dof * owned_cell_id + 2] += -bedy - tby + source_ptr[n_dof * owned_cell_id + 2];

      // write primitive variables (h, u, v) using ANUGA regularization
      PetscReal denom                          = Square(h) + Square(h_anuga_xq2018);
      pv_ptr_xq2018[n_dof * owned_cell_id + 0] = h;
      pv_ptr_xq2018[n_dof * owned_cell_id + 1] = (h >= tiny_h) ? (hu * h / denom) : 0.0;
      pv_ptr_xq2018[n_dof * owned_cell_id + 2] = (h >= tiny_h) ? (hv * h / denom) : 0.0;
    }
  }

  // restore vectors
  PetscCall(VecRestoreArray(u_local, &u_ptr));
  PetscCall(VecRestoreArray(f_global, &f_ptr));
  PetscCall(VecRestoreArray(source_vec, &source_ptr));
  PetscCall(VecRestoreArray(mat_props_vec, &mat_props_ptr));
  PetscCall(VecRestoreArray(flux_div, &flux_div_ptr));
  PetscCall(VecRestoreArray(prim_vars_vec_xq2018, &pv_ptr_xq2018));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// adds pointwise source terms (no time-step dependence) for a fully implicit flow TS.
// With dt = 0, the semi-implicit friction reduces exactly to S_f(U) = -Cd |u| hu / h, with the
// ANUGA-desingularized velocity u as in the CEED kernel (SWEFullyImplicitBedFrictionRoughness).
static PetscErrorCode ApplySourceFullyImplicit(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBeginUser;
  SourceOperator *source_op = context;
  source_op->desingularize  = PETSC_TRUE;
  PetscCall(ApplySourceSemiImplicit(context, fields, 0.0, u_local, f_global));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroySource(void *context) {
  PetscFunctionBegin;
  SourceOperator *source_op = context;
  PetscFree(source_op);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates a PetscOperator that computes sources within a region in a domain,
/// suitable for the shallow water equations.
/// @param [in]  mesh                mesh defining the computational domain of the operator
/// @param [in]  config              RDycore's configuration
/// @param [in]  external_sources    a Vec storing external source values (if any) for the domain
/// @param [in]  material_properties a Vec storing material properties for the domain
/// @param [out] petsc_op            the newly created PetscOperator
PetscErrorCode CreatePetscSWESourceOperator(RDyMesh *mesh, const RDyConfig config, Vec external_sources, Vec material_properties,
                                            PetscOperator *petsc_op) {
  PetscFunctionBegin;
  SourceOperator *source_op;
  PetscCall(PetscCalloc1(1, &source_op));
  *source_op = (SourceOperator){
      .mesh                = mesh,
      .external_sources    = external_sources,
      .material_properties = material_properties,
      .tiny_h              = config.physics.flow.tiny_h,
      .h_anuga_regular     = config.physics.flow.h_anuga_regular,
      .xq2018_threshold    = config.physics.flow.source.xq2018_threshold,
      .include_bed_slope   = PETSC_TRUE,
  };

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)external_sources, &comm));

  switch (config.physics.flow.source.method) {
    case SOURCE_SEMI_IMPLICIT:
      PetscCall(PetscOperatorCreate(source_op, ApplySourceSemiImplicit, DestroySource, petsc_op));
      break;
    case SOURCE_IMPLICIT_XQ2018:
      PetscCall(PetscOperatorCreate(source_op, ApplySourceImplicitXQ2018, DestroySource, petsc_op));
      break;
    case SOURCE_FULLY_IMPLICIT:
      PetscCall(PetscOperatorCreate(source_op, ApplySourceFullyImplicit, DestroySource, petsc_op));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Only semi_implicit, implicit_xq2018 and fully_implicit are supported in the PETSc version");
      break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

//=====================================================================
// Hydrostatic Reconstruction (HR) Operators
//=====================================================================

//--------------------------------------
// HR Interior Flux Operator
//--------------------------------------

typedef struct {
  RDyNumericsRiemann   riemann;
  RDyMesh             *mesh;
  PetscReal            tiny_h;
  PetscReal            h_anuga_regular;
  PetscReal            h_wet;         // dry band (tiny_h, h_wet) on reconstructed depths; <= tiny_h: off
  PetscReal           *zc;            // bed elevation per cell (local indexing)
  RiemannStateData     left_states;   // reconstructed "left" states on interior edges
  RiemannStateData     right_states;  // reconstructed "right" states on interior edges
  RiemannEdgeData      edges;
  OperatorDiagnostics *diagnostics;
} InteriorFluxHROperator;

static PetscErrorCode ApplyInteriorFluxHR(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  InteriorFluxHROperator *op = context;

  RDyMesh  *mesh  = op->mesh;
  RDyCells *cells = &mesh->cells;
  RDyEdges *edges = &mesh->edges;

  PetscScalar *u_ptr, *f_ptr;
  PetscCall(VecGetArray(u_local, &u_ptr));
  PetscCall(VecGetArray(f_global, &f_ptr));

  PetscInt n_dof;
  PetscCall(VecGetBlockSize(u_local, &n_dof));
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  RiemannStateData *datal        = &op->left_states;
  RiemannStateData *datar        = &op->right_states;
  RiemannEdgeData  *data_edge    = &op->edges;
  PetscReal        *sn_vec_int   = data_edge->sn;
  PetscReal        *cn_vec_int   = data_edge->cn;
  PetscReal        *amax_vec_int = data_edge->amax;
  PetscReal        *flux_vec_int = data_edge->fluxes;

  const PetscReal  tiny_h  = op->tiny_h;
  const PetscReal  h_anuga = op->h_anuga_regular;
  const PetscReal *zc      = op->zc;

  // For each internal edge, perform hydrostatic reconstruction and compute the
  // Riemann flux on the reconstructed states.
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    PetscInt l       = edges->cell_ids[2 * edge_id];
    PetscInt r       = edges->cell_ids[2 * edge_id + 1];

    if (r == -1) continue;

    PetscReal h_L  = u_ptr[n_dof * l + 0];
    PetscReal hu_L = u_ptr[n_dof * l + 1];
    PetscReal hv_L = u_ptr[n_dof * l + 2];
    PetscReal h_R  = u_ptr[n_dof * r + 0];
    PetscReal hu_R = u_ptr[n_dof * r + 1];
    PetscReal hv_R = u_ptr[n_dof * r + 2];

    // hydrostatic reconstruction
    PetscReal zc_L   = zc[l];
    PetscReal zc_R   = zc[r];
    PetscReal eta_L  = h_L + zc_L;
    PetscReal eta_R  = h_R + zc_R;
    PetscReal z_max  = fmax(zc_L, zc_R);
    PetscReal hL_rec = fmax(0.0, eta_L - z_max);
    PetscReal hR_rec = fmax(0.0, eta_R - z_max);

    // preserve velocities using ANUGA regularization
    PetscReal denom_L = Square(h_L) + Square(h_anuga);
    PetscReal denom_R = Square(h_R) + Square(h_anuga);
    PetscReal uL      = (h_L > tiny_h) ? hu_L * h_L / denom_L : 0.0;
    PetscReal vL      = (h_L > tiny_h) ? hv_L * h_L / denom_L : 0.0;
    PetscReal uR      = (h_R > tiny_h) ? hu_R * h_R / denom_R : 0.0;
    PetscReal vR      = (h_R > tiny_h) ? hv_R * h_R / denom_R : 0.0;

    // set reconstructed states for the Riemann solver
    datal->h[e] = hL_rec;
    datal->u[e] = uL;
    datal->v[e] = vL;
    datar->h[e] = hR_rec;
    datar->u[e] = uR;
    datar->v[e] = vR;
  }

  // call Riemann solver on reconstructed states
  switch (op->riemann) {
    case RIEMANN_ROE:
      PetscCall(ComputeSWERoeFlux(datal, datar, sn_vec_int, cn_vec_int, flux_vec_int, amax_vec_int));
      break;
    case RIEMANN_HLLC:
      PetscCall(ComputeSWEHLLCFlux(datal, datar, sn_vec_int, cn_vec_int, tiny_h, flux_vec_int, amax_vec_int));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Unsupported Riemann solver");
  }

  // continuous dry switch: on edges with a reconstructed depth in the dry band, blend the Riemann flux
  if (op->h_wet > tiny_h) {
    for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
      PetscReal hl = datal->h[e], hr = datar->h[e];
      if (!(hl < op->h_wet || hr < op->h_wet) || !(hl > tiny_h || hr > tiny_h)) continue;
      PetscCall(ComputeSWEFluxBlendedPointwise(op->riemann, hl, datal->u[e], datal->v[e], hr, datar->u[e], datar->v[e], sn_vec_int[e], cn_vec_int[e],
                                               tiny_h, op->h_wet, &flux_vec_int[3 * e], &amax_vec_int[e]));
    }
  }

  // accumulate fluxes + pressure correction
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    PetscInt l       = edges->cell_ids[2 * edge_id];
    PetscInt r       = edges->cell_ids[2 * edge_id + 1];

    if (r == -1) continue;

    PetscReal h_L = u_ptr[n_dof * l + 0];
    PetscReal h_R = u_ptr[n_dof * r + 0];

    if (!(h_R < tiny_h && h_L < tiny_h)) {
      PetscReal edge_len = edges->lengths[edge_id];
      PetscReal areal    = cells->areas[l];
      PetscReal arear    = cells->areas[r];

      // hydrostatic reconstruction (recompute for correction)
      PetscReal zc_L   = zc[l];
      PetscReal zc_R   = zc[r];
      PetscReal eta_L  = h_L + zc_L;
      PetscReal eta_R  = h_R + zc_R;
      PetscReal z_max  = fmax(zc_L, zc_R);
      PetscReal hL_rec = fmax(0.0, eta_L - z_max);
      PetscReal hR_rec = fmax(0.0, eta_R - z_max);

      // inner guard: skip if both reconstructed heights are dry
      PetscReal flux_scale_l = -edge_len / areal;
      PetscReal flux_scale_r = edge_len / arear;

      if (hL_rec > tiny_h || hR_rec > tiny_h) {
        // Courant number diagnostic
        PetscReal                 cnum              = amax_vec_int[e] * edge_len / fmin(areal, arear) * dt;
        CourantNumberDiagnostics *courant_num_diags = &op->diagnostics->courant_number;
        if (cnum > courant_num_diags->max_courant_num) {
          courant_num_diags->max_courant_num = cnum;
          courant_num_diags->global_edge_id  = edges->global_ids[edge_id];
          if (areal < arear) courant_num_diags->global_cell_id = cells->global_ids[l];
          else courant_num_diags->global_cell_id = cells->global_ids[r];
        }

        // accumulate Riemann fluxes
        for (PetscInt i_dof = 0; i_dof < n_dof; i_dof++) {
          if (cells->is_owned[l]) {
            PetscInt lo = cells->local_to_owned[l];
            f_ptr[n_dof * lo + i_dof] += flux_vec_int[n_dof * e + i_dof] * flux_scale_l;
          }
          if (cells->is_owned[r]) {
            PetscInt ro = cells->local_to_owned[r];
            f_ptr[n_dof * ro + i_dof] += flux_vec_int[n_dof * e + i_dof] * flux_scale_r;
          }
        }
      }

      // hydrostatic pressure correction (applied even when both reconstructed
      // heights are below tiny_h, matching the CEED implementation where it
      // sits outside the inner guard)
      PetscReal corr_L = 0.5 * GRAVITY * (Square(h_L) - Square(hL_rec));
      PetscReal corr_R = 0.5 * GRAVITY * (Square(h_R) - Square(hR_rec));
      PetscReal cn     = cn_vec_int[e];
      PetscReal sn     = sn_vec_int[e];

      if (cells->is_owned[l]) {
        PetscInt lo = cells->local_to_owned[l];
        f_ptr[n_dof * lo + 1] += corr_L * cn * flux_scale_l;
        f_ptr[n_dof * lo + 2] += corr_L * sn * flux_scale_l;
      }
      if (cells->is_owned[r]) {
        PetscInt ro = cells->local_to_owned[r];
        f_ptr[n_dof * ro + 1] += corr_R * cn * flux_scale_r;
        f_ptr[n_dof * ro + 2] += corr_R * sn * flux_scale_r;
      }
    }
  }

  PetscCall(VecRestoreArray(u_local, &u_ptr));
  PetscCall(VecRestoreArray(f_global, &f_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroyInteriorFluxHR(void *context) {
  PetscFunctionBegin;
  InteriorFluxHROperator *op = context;
  PetscCall(DestroyRiemannStateData(op->left_states));
  PetscCall(DestroyRiemannStateData(op->right_states));
  PetscCall(DestroyRiemannEdgeData(op->edges));
  PetscCall(PetscFree(op->zc));
  PetscCall(PetscFree(op));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates a PetscOperator that computes interior fluxes with hydrostatic
/// reconstruction for well-balanced shallow water equations.
PetscErrorCode CreatePetscSWEInteriorFluxHROperator(RDyMesh *mesh, const RDyConfig config, OperatorDiagnostics *diagnostics,
                                                    PetscOperator *petsc_op) {
  PetscFunctionBegin;

  const PetscInt num_comp = 3;

  InteriorFluxHROperator *op;
  PetscCall(PetscCalloc1(1, &op));
  *op = (InteriorFluxHROperator){
      .riemann         = config.numerics.riemann,
      .mesh            = mesh,
      .diagnostics     = diagnostics,
      .tiny_h          = config.physics.flow.tiny_h,
      .h_anuga_regular = config.physics.flow.h_anuga_regular,
      .h_wet           = config.physics.flow.hr_h_wet,
  };

  // allocate Riemann data structures
  PetscCall(CreateRiemannStateData(mesh->num_internal_edges, &op->left_states));
  PetscCall(CreateRiemannStateData(mesh->num_internal_edges, &op->right_states));
  PetscCall(CreateRiemannEdgeData(mesh->num_internal_edges, num_comp, &op->edges));

  // copy edge geometry
  RDyEdges *edges = &mesh->edges;
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id       = edges->internal_edge_ids[e];
    PetscInt right_cell_id = edges->cell_ids[2 * edge_id + 1];
    if (right_cell_id != -1) {
      op->edges.cn[e] = edges->cn[edge_id];
      op->edges.sn[e] = edges->sn[edge_id];
    }
  }

  // compute bed elevation for each cell
  PetscCall(PetscCalloc1(mesh->num_cells, &op->zc));
  PetscCall(RDyMeshGetCellBedElevations(mesh, config.grid.cell_elevation.file[0] ? PETSC_TRUE : PETSC_FALSE, op->zc));

  PetscCall(PetscOperatorCreate(op, ApplyInteriorFluxHR, DestroyInteriorFluxHR, petsc_op));

  PetscFunctionReturn(PETSC_SUCCESS);
}

//=====================================================================
// Augmented Roe Operators
//=====================================================================

//--------------------------------------
// Augmented Roe Interior Flux Operator
//--------------------------------------

typedef struct {
  RDyMesh             *mesh;
  PetscReal            tiny_h;
  PetscReal            h_anuga_regular;
  PetscReal           *zl, *zr;                // bed elevations of the left/right cells of each interior edge
  RDyAugRoePositivity  positivity;             // bed-source limiting (none, SERGHEI's dt clamp, dt-free clamp)
  PetscReal            h_wet;                  // upper end of the dry band of the blended flux
  PetscReal            sonic_band;             // sonic band (relative to c~) of the wave-sign switches
  PetscReal           *al_over_l, *ar_over_l;  // A_L/L and A_R/L on each interior edge
  PetscReal           *clamp_l, *clamp_r;      // clamp coefficients A/(2 L dt), updated when dt changes
  PetscReal            clamp_dt;               // time step for which clamp_l/clamp_r were computed
  RiemannStateData     left_states;            // "left" states on interior edges
  RiemannStateData     right_states;           // "right" states on interior edges
  RiemannEdgeData      edges;                  // edge geometry, fluxes seen by left cells, and wave speeds
  PetscReal           *fluxes_r;               // fluxes seen by right cells
  OperatorDiagnostics *diagnostics;
} InteriorFluxAugRoeOperator;

static PetscErrorCode ApplyInteriorFluxAugRoe(void *context, PetscOperatorFields fields, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)u_local, &comm));

  InteriorFluxAugRoeOperator *op = context;

  RDyMesh  *mesh  = op->mesh;
  RDyCells *cells = &mesh->cells;
  RDyEdges *edges = &mesh->edges;

  PetscScalar *u_ptr, *f_ptr;
  PetscCall(VecGetArray(u_local, &u_ptr));
  PetscCall(VecGetArray(f_global, &f_ptr));

  PetscInt n_dof;
  PetscCall(VecGetBlockSize(u_local, &n_dof));
  PetscCheck(n_dof == 3, comm, PETSC_ERR_USER, "Number of dof in local vector must be 3!");

  RiemannStateData *datal     = &op->left_states;
  RiemannStateData *datar     = &op->right_states;
  RiemannEdgeData  *data_edge = &op->edges;
  PetscReal        *fluxes_l  = data_edge->fluxes;
  PetscReal        *fluxes_r  = op->fluxes_r;
  PetscReal        *amax      = data_edge->amax;

  const PetscReal tiny_h  = op->tiny_h;
  const PetscReal h_anuga = op->h_anuga_regular;

  // gather left and right states (h, u, v) on each internal edge
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    PetscInt l       = edges->cell_ids[2 * edge_id];
    PetscInt r       = edges->cell_ids[2 * edge_id + 1];

    if (r == -1) continue;

    PetscReal h_L = u_ptr[n_dof * l + 0];
    PetscReal h_R = u_ptr[n_dof * r + 0];

    // velocities with ANUGA regularization
    PetscReal denom_L = Square(h_L) + Square(h_anuga);
    PetscReal denom_R = Square(h_R) + Square(h_anuga);

    datal->h[e] = h_L;
    datal->u[e] = (h_L > tiny_h) ? u_ptr[n_dof * l + 1] * h_L / denom_L : 0.0;
    datal->v[e] = (h_L > tiny_h) ? u_ptr[n_dof * l + 2] * h_L / denom_L : 0.0;
    datar->h[e] = h_R;
    datar->u[e] = (h_R > tiny_h) ? u_ptr[n_dof * r + 1] * h_R / denom_R : 0.0;
    datar->v[e] = (h_R > tiny_h) ? u_ptr[n_dof * r + 2] * h_R / denom_R : 0.0;
  }

  // wet-wet subcritical clamp coefficients A/(2 L dt)
  PetscInt  positivity = (op->positivity == AUGROE_POSITIVITY_DT && !(dt > 0.0)) ? AUGROE_POSITIVITY_NONE : op->positivity;
  PetscBool use_clamp  = (positivity == AUGROE_POSITIVITY_DT) ? PETSC_TRUE : PETSC_FALSE;
  if (use_clamp && op->clamp_dt != dt) {
    for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
      op->clamp_l[e] = 0.5 * op->al_over_l[e] / dt;
      op->clamp_r[e] = 0.5 * op->ar_over_l[e] / dt;
    }
    op->clamp_dt = dt;
  }

  // compute the left and right fluxes (zero on edges between dry cells)
  PetscCall(ComputeSWEAugmentedRoeFlux(datal, datar, op->zl, op->zr, data_edge->sn, data_edge->cn, tiny_h, positivity, use_clamp ? op->clamp_l : NULL,
                                       use_clamp ? op->clamp_r : NULL, op->sonic_band, op->h_wet, fluxes_l, fluxes_r, amax));

  // accumulate fluxes into the left and right cells
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id = edges->internal_edge_ids[e];
    PetscInt l       = edges->cell_ids[2 * edge_id];
    PetscInt r       = edges->cell_ids[2 * edge_id + 1];

    if (r == -1) continue;

    PetscReal h_L = u_ptr[n_dof * l + 0];
    PetscReal h_R = u_ptr[n_dof * r + 0];

    if (h_L > tiny_h || h_R > tiny_h) {
      PetscReal edge_len = edges->lengths[edge_id];
      PetscReal areal    = cells->areas[l];
      PetscReal arear    = cells->areas[r];

      // Courant number diagnostic
      PetscReal                 cnum              = amax[e] * edge_len / fmin(areal, arear) * dt;
      CourantNumberDiagnostics *courant_num_diags = &op->diagnostics->courant_number;
      if (cnum > courant_num_diags->max_courant_num) {
        courant_num_diags->max_courant_num = cnum;
        courant_num_diags->global_edge_id  = edges->global_ids[edge_id];
        if (areal < arear) courant_num_diags->global_cell_id = cells->global_ids[l];
        else courant_num_diags->global_cell_id = cells->global_ids[r];
      }

      for (PetscInt i_dof = 0; i_dof < n_dof; i_dof++) {
        if (cells->is_owned[l]) {
          PetscInt lo = cells->local_to_owned[l];
          f_ptr[n_dof * lo + i_dof] -= fluxes_l[n_dof * e + i_dof] * edge_len / areal;
        }
        if (cells->is_owned[r]) {
          PetscInt ro = cells->local_to_owned[r];
          f_ptr[n_dof * ro + i_dof] += fluxes_r[n_dof * e + i_dof] * edge_len / arear;
        }
      }
    }
  }

  PetscCall(VecRestoreArray(u_local, &u_ptr));
  PetscCall(VecRestoreArray(f_global, &f_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DestroyInteriorFluxAugRoe(void *context) {
  PetscFunctionBegin;
  InteriorFluxAugRoeOperator *op = context;
  PetscCall(DestroyRiemannStateData(op->left_states));
  PetscCall(DestroyRiemannStateData(op->right_states));
  PetscCall(DestroyRiemannEdgeData(op->edges));
  PetscCall(PetscFree(op->fluxes_r));
  PetscCall(PetscFree2(op->zl, op->zr));
  PetscCall(PetscFree4(op->al_over_l, op->ar_over_l, op->clamp_l, op->clamp_r));
  PetscCall(PetscFree(op));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates a PetscOperator that computes interior fluxes with the augmented
/// Roe solver, which includes the bed-slope source in the edge fluctuations.
PetscErrorCode CreatePetscSWEInteriorFluxAugRoeOperator(RDyMesh *mesh, const RDyConfig config, OperatorDiagnostics *diagnostics,
                                                        PetscOperator *petsc_op) {
  PetscFunctionBegin;

  const PetscInt num_comp = 3;

  InteriorFluxAugRoeOperator *op;
  PetscCall(PetscCalloc1(1, &op));
  *op = (InteriorFluxAugRoeOperator){
      .mesh            = mesh,
      .diagnostics     = diagnostics,
      .tiny_h          = config.physics.flow.tiny_h,
      .h_anuga_regular = config.physics.flow.h_anuga_regular,
      .positivity      = config.physics.flow.augroe_positivity,
      .h_wet           = config.physics.flow.augroe_h_wet,
      .sonic_band      = config.physics.flow.augroe_sonic_band,
      .clamp_dt        = -1.0,
  };

  // allocate Riemann data structures
  PetscCall(CreateRiemannStateData(mesh->num_internal_edges, &op->left_states));
  PetscCall(CreateRiemannStateData(mesh->num_internal_edges, &op->right_states));
  PetscCall(CreateRiemannEdgeData(mesh->num_internal_edges, num_comp, &op->edges));
  PetscCall(PetscCalloc1(num_comp * mesh->num_internal_edges, &op->fluxes_r));

  // compute the bed elevation of each cell
  PetscReal *zc;
  PetscCall(PetscCalloc1(mesh->num_cells, &zc));
  PetscCall(RDyMeshGetCellBedElevations(mesh, config.grid.cell_elevation.file[0] ? PETSC_TRUE : PETSC_FALSE, zc));

  // copy edge geometry and bed elevations of the cells on either side
  RDyEdges *edges = &mesh->edges;
  PetscCall(PetscCalloc2(mesh->num_internal_edges, &op->zl, mesh->num_internal_edges, &op->zr));
  PetscCall(PetscCalloc4(mesh->num_internal_edges, &op->al_over_l, mesh->num_internal_edges, &op->ar_over_l, mesh->num_internal_edges, &op->clamp_l,
                         mesh->num_internal_edges, &op->clamp_r));
  for (PetscInt e = 0; e < mesh->num_internal_edges; e++) {
    PetscInt edge_id       = edges->internal_edge_ids[e];
    PetscInt left_cell_id  = edges->cell_ids[2 * edge_id];
    PetscInt right_cell_id = edges->cell_ids[2 * edge_id + 1];
    if (right_cell_id != -1) {
      op->edges.cn[e]  = edges->cn[edge_id];
      op->edges.sn[e]  = edges->sn[edge_id];
      op->zl[e]        = zc[left_cell_id];
      op->zr[e]        = zc[right_cell_id];
      op->al_over_l[e] = mesh->cells.areas[left_cell_id] / edges->lengths[edge_id];
      op->ar_over_l[e] = mesh->cells.areas[right_cell_id] / edges->lengths[edge_id];
    }
  }
  PetscCall(PetscFree(zc));

  PetscCall(PetscOperatorCreate(op, ApplyInteriorFluxAugRoe, DestroyInteriorFluxAugRoe, petsc_op));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates a PetscOperator that computes source terms for the HR well-balanced
/// shallow water equations (bed slope = 0, friction only).
PetscErrorCode CreatePetscSWESourceHROperator(RDyMesh *mesh, const RDyConfig config, Vec external_sources, Vec material_properties,
                                              PetscOperator *petsc_op) {
  PetscFunctionBegin;
  SourceOperator *source_op;
  PetscCall(PetscCalloc1(1, &source_op));
  *source_op = (SourceOperator){
      .mesh                = mesh,
      .external_sources    = external_sources,
      .material_properties = material_properties,
      .tiny_h              = config.physics.flow.tiny_h,
      .h_anuga_regular     = config.physics.flow.h_anuga_regular,
      .xq2018_threshold    = config.physics.flow.source.xq2018_threshold,
      .include_bed_slope   = PETSC_FALSE,  // HR: bed slope handled by flux pressure correction
  };

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)external_sources, &comm));

  switch (config.physics.flow.source.method) {
    case SOURCE_SEMI_IMPLICIT:
      PetscCall(PetscOperatorCreate(source_op, ApplySourceSemiImplicit, DestroySource, petsc_op));
      break;
    case SOURCE_IMPLICIT_XQ2018:
      PetscCall(PetscOperatorCreate(source_op, ApplySourceImplicitXQ2018, DestroySource, petsc_op));
      break;
    case SOURCE_FULLY_IMPLICIT:
      PetscCall(PetscOperatorCreate(source_op, ApplySourceFullyImplicit, DestroySource, petsc_op));
      break;
    default:
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Only semi_implicit, implicit_xq2018 and fully_implicit are supported in the PETSc version");
      break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
