#include <ceed/backend.h>
#include <ceed/ceed.h>
#include <petscdmceed.h>
#include <private/rdycoreimpl.h>
#include <private/rdyoperatorimpl.h>
#include <private/rdysweimpl.h>
#include <private/rdytracerimpl.h>
#include <string.h>

#include "cell_courant_ceed.h"

// CEED uses C99 VLA features for shaping multidimensional
// arrays, which don't have the same drawbacks as VLA allocations.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvla"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wvla"

// operator logging/profiling events
PetscLogEvent RDY_CeedOperatorApply_;

//-------------------------------------
// Operator Construction / Destruction
//-------------------------------------

// defines the computational domain for the operator
static PetscErrorCode SetOperatorDomain(Operator* op, DM dm, RDyMesh* mesh) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCheck(mesh, comm, PETSC_ERR_USER, "Operator mesh must be non-NULL");

  op->dm   = dm;
  op->mesh = mesh;

  // create bookkeeping vectors
  if (CeedEnabled()) {
    Ceed     ceed     = CeedContext();
    PetscInt num_comp = op->num_components;
    PetscCallCEED(CeedVectorCreate(ceed, mesh->num_cells * num_comp, &op->ceed.u_local));
    PetscCallCEED(CeedVectorCreate(ceed, mesh->num_cells * num_comp, &op->ceed.rhs));
    PetscCallCEED(CeedVectorCreate(ceed, mesh->num_owned_cells * num_comp, &op->ceed.sources));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// creates a sequential vector appropriate for our chosen architecture
static PetscErrorCode CreateSequentialVector(MPI_Comm comm, PetscInt size, PetscInt block_size, Vec* vec) {
  PetscFunctionBegin;

  VecType seq_vec_type;
  if (CeedEnabled()) {
    VecType ceed_vec_type = NULL;
    PetscCall(GetCeedVecType(&ceed_vec_type));
    if (!strcmp(VECCUDA, ceed_vec_type)) {
      seq_vec_type = VECSEQCUDA;
    } else if (!strcmp(VECKOKKOS, ceed_vec_type)) {
      seq_vec_type = VECSEQKOKKOS;
    } else if (!strcmp(VECHIP, ceed_vec_type)) {
      seq_vec_type = VECSEQHIP;
    } else if (!strcmp(VECSTANDARD, ceed_vec_type)) {
      seq_vec_type = VECSEQ;
    } else {
      PetscCheck(PETSC_FALSE, comm, PETSC_ERR_USER, "Unsupported CEED vector type: %s", ceed_vec_type);
    }
  } else {
    seq_vec_type = VECSEQ;
  }
  PetscCall(VecCreate(PETSC_COMM_SELF, vec));
  PetscCall(VecSetSizes(*vec, size, size));
  PetscCall(VecSetBlockSize(*vec, block_size));
  PetscCall(VecSetType(*vec, seq_vec_type));
  PetscCall(VecSetUp(*vec));
  PetscCall(VecZeroEntries(*vec));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// defines the distinct regions of owned cells for the operator
static PetscErrorCode SetOperatorRegions(Operator* op, PetscInt num_regions, RDyRegion* regions) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCheck(num_regions > 0, comm, PETSC_ERR_USER, "Number of operator regions must be positive");
  PetscCheck(regions, comm, PETSC_ERR_USER, "Operator region array must be non-NULL");

  // the operator does not manage its boundaries or boundary conditions -- these
  // are managed by RDy itself
  op->num_regions = num_regions;
  op->regions     = regions;

  // allocate sequential vectors that store sources and material properties for
  // the PETSc operator, similar to how restrictions are used in CEED
  if (!CeedEnabled()) {
    PetscCall(CreateSequentialVector(comm, op->num_components * op->mesh->num_owned_cells, op->num_components, &op->petsc.external_sources));
    PetscCall(CreateSequentialVector(comm, op->mesh->num_owned_cells, NUM_MATERIAL_PROPERTIES, &op->petsc.material_properties));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// defines the distinct boundaries (edges) for the operator
static PetscErrorCode SetOperatorBoundaries(Operator* op, PetscInt num_boundaries, RDyBoundary* boundaries, RDyCondition* conditions) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCheck(num_boundaries > 0, comm, PETSC_ERR_USER, "Number of operator boundaries must be positive");
  PetscCheck(boundaries, comm, PETSC_ERR_USER, "Operator boundary array must be non-NULL");
  PetscCheck(conditions, comm, PETSC_ERR_USER, "Operator boundary conditions array must be non-NULL");

  // the operator does not manage its boundaries or boundary conditions -- these
  // are managed by RDy itself
  op->num_boundaries      = num_boundaries;
  op->boundaries          = boundaries;
  op->boundary_conditions = conditions;

  if (!CeedEnabled()) {
    // in the PETSc case, allocate sequential vectors for storing boundary values
    // and fluxes, similar to how restrictions are used in CEED
    PetscCall(PetscCalloc1(num_boundaries, &op->petsc.boundary_values));        // NOLINT(bugprone-sizeof-expression)
    PetscCall(PetscCalloc1(num_boundaries, &op->petsc.boundary_fluxes));        // NOLINT(bugprone-sizeof-expression)
    PetscCall(PetscCalloc1(num_boundaries, &op->petsc.boundary_fluxes_accum));  // NOLINT(bugprone-sizeof-expression)

    for (PetscInt b = 0; b < num_boundaries; ++b) {
      PetscInt num_edges = boundaries[b].num_edges;
      PetscCall(CreateSequentialVector(comm, op->num_components * num_edges, op->num_components, &op->petsc.boundary_values[b]));
      PetscCall(CreateSequentialVector(comm, op->num_components * num_edges, op->num_components, &op->petsc.boundary_fluxes[b]));
      PetscCall(CreateSequentialVector(comm, op->num_components * num_edges, op->num_components, &op->petsc.boundary_fluxes_accum[b]));
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Constructs the backend-specific (CEED or PETSc) flux and source sub-operators
/// for the given operator, based on its configuration. Must be called after
/// SetOperatorDomain, SetOperatorBoundaries, and SetOperatorRegions have been called.
/// @param [inout] op the operator for which sub-operators are created
/// @return         0 on success, or a non-zero error code on failure
static PetscErrorCode CreateOperatorSubOperators(Operator* op) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));

  if (CeedEnabled()) {
    // register a logging event for applying our CEED operator
    static PetscBool first_time = PETSC_TRUE;
    if (first_time) {
      PetscCall(PetscLogEventRegister("CeedOperatorApp", RDY_CLASSID, &RDY_CeedOperatorApply_));
      first_time = PETSC_FALSE;
    }

    switch (op->config->physics.flow.well_balancing) {
      case WELL_BALANCING_NONE:
        PetscCall(CreateCeedEtaVerticesVector(op->mesh, &op->ceed.eta_vertices));
        if (op->ceed.use_slope_reconstruction) {
          PetscCall(CreateCeedFluxOperatorReconstructed(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions,
                                                        &op->ceed.eta_vertices, &op->ceed.q_reconstructed, &op->ceed.muscl_interior_flux,
                                                        &op->ceed.flux));
          PetscCall(PetscCalloc1(op->mesh->num_cells * 2, &op->ceed.grad_h));
          PetscCall(PetscCalloc1(op->mesh->num_cells * 2, &op->ceed.grad_hu));
          PetscCall(PetscCalloc1(op->mesh->num_cells * 2, &op->ceed.grad_hv));
          PetscCall(PetscCalloc1(op->mesh->num_internal_edges * 4, &op->ceed.ls_grad_coeffs));
          PetscCall(PrecomputeLSGradCoeffs(comm, op->mesh, op->ceed.ls_grad_coeffs));
        } else {
          PetscCall(CreateCeedFluxOperator(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions, &op->ceed.eta_vertices,
                                           &op->ceed.flux));
        }
        PetscCall(CreateCeedSourceOperator(op->config, op->mesh, &op->ceed.source));
        break;
      case WELL_BALANCING_BS2002:
        PetscCall(CreateCeedEtaVerticesOperator(op->config, op->mesh, &op->ceed.eta_vertices, &op->ceed.eta_vertices_operator));
        if (op->ceed.use_slope_reconstruction) {
          PetscCall(CreateCeedFluxOperatorReconstructed(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions,
                                                        &op->ceed.eta_vertices, &op->ceed.q_reconstructed, &op->ceed.muscl_interior_flux,
                                                        &op->ceed.flux));
          PetscCall(PetscCalloc1(op->mesh->num_cells * 2, &op->ceed.grad_h));
          PetscCall(PetscCalloc1(op->mesh->num_cells * 2, &op->ceed.grad_hu));
          PetscCall(PetscCalloc1(op->mesh->num_cells * 2, &op->ceed.grad_hv));
          PetscCall(PetscCalloc1(op->mesh->num_internal_edges * 4, &op->ceed.ls_grad_coeffs));
          PetscCall(PrecomputeLSGradCoeffs(comm, op->mesh, op->ceed.ls_grad_coeffs));
        } else {
          PetscCall(CreateCeedFluxOperator(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions, &op->ceed.eta_vertices,
                                           &op->ceed.flux));
        }
        PetscCall(CreateCeedSourceOperator(op->config, op->mesh, &op->ceed.source));
        break;
      case WELL_BALANCING_HR:
        PetscCall(CreateCeedFluxHROperator(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions, &op->ceed.flux));
        PetscCall(CreateCeedSourceHROperator(op->config, op->mesh, &op->ceed.source));
        break;
      case WELL_BALANCING_AUGMENTED_ROE:
        PetscCall(CreateCeedFluxAugRoeOperator(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions, &op->ceed.flux));
        // the bed-slope source lives in the edge fluctuations, so reuse HR's
        // source operator (friction only, no bed slope)
        PetscCall(CreateCeedSourceHROperator(op->config, op->mesh, &op->ceed.source));
        break;
    }
  } else {
    switch (op->config->physics.flow.well_balancing) {
      case WELL_BALANCING_NONE:
        PetscCall(CreatePetscFluxOperator(op->config, op->mesh, comm, op->num_boundaries, op->boundaries, op->boundary_conditions,
                                          op->petsc.boundary_values, op->petsc.boundary_fluxes, op->petsc.boundary_fluxes_accum, &op->diagnostics,
                                          &op->petsc.flux));
        PetscCall(CreatePetscSourceOperator(op->config, op->mesh, op->petsc.external_sources, op->petsc.material_properties, &op->petsc.source));
        break;
      case WELL_BALANCING_BS2002:
        // BS2002 well-balancing is only implemented in the CEED backend;
        // the PETSc backend uses the standard operators.
        PetscCall(CreatePetscFluxOperator(op->config, op->mesh, comm, op->num_boundaries, op->boundaries, op->boundary_conditions,
                                          op->petsc.boundary_values, op->petsc.boundary_fluxes, op->petsc.boundary_fluxes_accum, &op->diagnostics,
                                          &op->petsc.flux));
        PetscCall(CreatePetscSourceOperator(op->config, op->mesh, op->petsc.external_sources, op->petsc.material_properties, &op->petsc.source));
        break;
      case WELL_BALANCING_HR:
        PetscCall(CreatePetscFluxHROperator(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions,
                                            op->petsc.boundary_values, op->petsc.boundary_fluxes, op->petsc.boundary_fluxes_accum, &op->diagnostics,
                                            &op->petsc.flux));
        PetscCall(CreatePetscSourceHROperator(op->config, op->mesh, op->petsc.external_sources, op->petsc.material_properties, &op->petsc.source));
        break;
      case WELL_BALANCING_AUGMENTED_ROE:
        PetscCall(CreatePetscFluxAugRoeOperator(op->config, op->mesh, op->num_boundaries, op->boundaries, op->boundary_conditions,
                                                op->petsc.boundary_values, op->petsc.boundary_fluxes, op->petsc.boundary_fluxes_accum,
                                                &op->diagnostics, &op->petsc.flux));
        // the bed-slope source lives in the edge fluctuations, so reuse HR's
        // source operator (friction only, no bed slope)
        PetscCall(CreatePetscSourceHROperator(op->config, op->mesh, op->petsc.external_sources, op->petsc.material_properties, &op->petsc.source));
        break;
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// sets up a field named "riemannf" for the source operator, associating
// it with a vector that stores flux divergences computed by the flux operator
static PetscErrorCode AddOperatorFluxDivergence(Operator* op) {
  PetscFunctionBegin;

  // Create a flux divergence PETSc vector with the same characteristics as
  // the solution vector
  PetscCall(DMCreateGlobalVector(op->dm, &op->flux_divergence));
  PetscCall(VecZeroEntries(op->flux_divergence));

  if (CeedEnabled()) {
    Ceed    ceed               = CeedContext();
    CeedInt num_comp           = op->num_components;
    CeedInt num_owned_cells    = op->mesh->num_owned_cells;
    CeedInt flux_div_strides[] = {num_comp, 1, num_comp};

    // create a vector that provides flux divergence data to the source operator
    CeedElemRestriction flux_div_restriction;
    PetscCallCEED(
        CeedElemRestrictionCreateStrided(ceed, num_owned_cells, 1, num_comp, num_owned_cells * num_comp, flux_div_strides, &flux_div_restriction));
    PetscCallCEED(CeedElemRestrictionCreateVector(flux_div_restriction, &op->ceed.flux_divergence, NULL));

    // add this vector to all source sub-operators
    CeedInt num_source_suboperators;
    PetscCallCEED(CeedOperatorCompositeGetNumSub(op->ceed.source, &num_source_suboperators));
    CeedOperator* source_suboperators;
    PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &source_suboperators));
    for (CeedInt i = 0; i < num_source_suboperators; ++i) {
      PetscCallCEED(CeedOperatorSetField(source_suboperators[i], "riemannf", flux_div_restriction, CEED_BASIS_NONE, op->ceed.flux_divergence));
    }

    // clean up (the suboperators keep references to restrictions and vectors)
    PetscCallCEED(CeedElemRestrictionDestroy(&flux_div_restriction));
  } else {
    PetscCall(PetscOperatorSetField(op->petsc.source, "riemannf", op->flux_divergence));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// sets up primitive variables fields for the source operator — an num_components-component
// vector (h, u, v[, c_0, c_1, ...]) computed each timestep and its dt-weighted accumulator
static PetscErrorCode AddOperatorPrimitiveVariables(Operator* op) {
  PetscFunctionBegin;

  const CeedInt num_pv_comp     = op->num_components;
  const CeedInt num_owned_cells = op->mesh->num_owned_cells;

  PetscCall(DMCreateGlobalVector(op->dm, &op->primitive_variables));
  PetscCall(DMCreateGlobalVector(op->dm, &op->primitive_variables_accum));
  PetscCall(VecZeroEntries(op->primitive_variables_accum));

  if (CeedEnabled()) {
    Ceed                ceed         = CeedContext();
    CeedInt             pv_strides[] = {num_pv_comp, 1, num_pv_comp};
    CeedElemRestriction pv_restriction;
    PetscCallCEED(
        CeedElemRestrictionCreateStrided(ceed, num_owned_cells, 1, num_pv_comp, num_owned_cells * num_pv_comp, pv_strides, &pv_restriction));
    PetscCallCEED(CeedElemRestrictionCreateVector(pv_restriction, &op->ceed.primitive_variables, NULL));
    PetscCallCEED(CeedElemRestrictionCreateVector(pv_restriction, &op->ceed.primitive_variables_accum, NULL));
    PetscCallCEED(CeedVectorSetValue(op->ceed.primitive_variables, 0.0));
    PetscCallCEED(CeedVectorSetValue(op->ceed.primitive_variables_accum, 0.0));

    CeedInt       num_source_suboperators;
    CeedOperator* source_suboperators;
    PetscCallCEED(CeedOperatorCompositeGetNumSub(op->ceed.source, &num_source_suboperators));
    PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &source_suboperators));
    for (CeedInt i = 0; i < num_source_suboperators; ++i) {
      PetscCallCEED(
          CeedOperatorSetField(source_suboperators[i], "primitive_variables", pv_restriction, CEED_BASIS_NONE, op->ceed.primitive_variables));
    }
    PetscCallCEED(CeedElemRestrictionDestroy(&pv_restriction));
  } else {
    PetscCall(PetscOperatorSetField(op->petsc.source, "primitive_variables", op->primitive_variables));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// sets up source instantaneous snapshot and accumulation vectors for source output
PetscErrorCode AddOperatorSourceVariables(Operator* op) {
  PetscFunctionBegin;

  const PetscInt num_comp        = op->num_components;
  const PetscInt num_owned_cells = op->mesh->num_owned_cells;

  PetscCall(DMCreateGlobalVector(op->dm, &op->src_inst));
  PetscCall(DMCreateGlobalVector(op->dm, &op->src_accum));
  PetscCall(VecZeroEntries(op->src_accum));

  if (CeedEnabled()) {
    Ceed                ceed          = CeedContext();
    CeedInt             src_strides[] = {num_comp, 1, num_comp};
    CeedElemRestriction src_restriction;
    PetscCallCEED(CeedElemRestrictionCreateStrided(ceed, num_owned_cells, 1, num_comp, num_owned_cells * num_comp, src_strides, &src_restriction));
    PetscCallCEED(CeedElemRestrictionCreateVector(src_restriction, &op->ceed.ceed_src_inst, NULL));
    PetscCallCEED(CeedElemRestrictionCreateVector(src_restriction, &op->ceed.ceed_src_accum, NULL));
    PetscCallCEED(CeedVectorSetValue(op->ceed.ceed_src_inst, 0.0));
    PetscCallCEED(CeedVectorSetValue(op->ceed.ceed_src_accum, 0.0));

    // wire ceed_src_inst as the permanent backing vector for the "sources" field
    // in all source sub-operators (mirrors AddOperatorPrimitiveVariables pattern)
    CeedInt       num_source_suboperators;
    CeedOperator* source_suboperators;
    PetscCallCEED(CeedOperatorCompositeGetNumSub(op->ceed.source, &num_source_suboperators));
    PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &source_suboperators));
    for (CeedInt i = 0; i < num_source_suboperators; ++i) {
      PetscCallCEED(CeedOperatorSetField(source_suboperators[i], "sources", src_restriction, CEED_BASIS_NONE, op->ceed.ceed_src_inst));
    }
    PetscCallCEED(CeedElemRestrictionDestroy(&src_restriction));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates an operator representing the system of equations described in the
/// given configuration.
/// @param [in]  domain_dm           a DM representing the computational domain on which the operator is defined
/// @param [in]  domain_mesh         a mesh containing geometric and topological information for the domain
/// @param [in]  num_regions         the number of disjoint regions partitioning the computational domain
/// @param [in]  regions             an array of disjoint regions paratitioning the computational domain
/// @param [in]  num_boundaries      the number of distinct boundaries bounding the computational domain
/// @param [in]  boundaries          an array of distinct boundaries bounding the computational domain
/// @param [in]  boundary_conditions an array of boundary conditions corresponding to the domain boundaries
/// @param [out] op                  the newly created operator
/// @return 0 on success, or a non-zero error code on failure
PetscErrorCode CreateOperator(RDyConfig* config, DM domain_dm, RDyMesh* domain_mesh, PetscInt num_comp, PetscInt num_regions, RDyRegion* regions,
                              PetscInt num_boundaries, RDyBoundary* boundaries, RDyCondition* boundary_conditions, Operator** operator) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)domain_dm, &comm));

  // second_order can be set via yaml (numerics.second_order) or command line (-second_order).
  PetscBool use_slope_reconstruction = config->numerics.second_order;
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-second_order", &use_slope_reconstruction, NULL));
  config->numerics.second_order = use_slope_reconstruction;
  if (use_slope_reconstruction) {
    PetscBool has_tracers = (config->physics.sediment.num_classes > 0 || config->physics.salinity || config->physics.heat);
    PetscCheck(!has_tracers, comm, PETSC_ERR_USER,
               "second_order MUSCL reconstruction is only supported for pure SWE (no sediment, salinity, or heat tracers)");
  }

  // check our arguments
  PetscCheck(domain_mesh, comm, PETSC_ERR_USER, "Cannot create an operator with no mesh");
  PetscCheck(num_regions > 0, comm, PETSC_ERR_USER, "Cannot create an operator with no regions");
  // NOTE: num_boundaries can be zero in a subdomain in a parallel simulation

  PetscCall(PetscCalloc1(1, operator));
  (*operator)->config         = config;
  (*operator)->num_components = num_comp;

  PetscCall(SetOperatorDomain(*operator, domain_dm, domain_mesh));
  if (num_boundaries > 0) {
    // set up boundaries for the operator, allocating any necessary storage
    // (e.g. sequential vectors for PETSc operator)
    PetscCall(SetOperatorBoundaries(*operator, num_boundaries, boundaries, boundary_conditions));
  }

  // set up regions for the operator, allocating any necessary storage
  // (e.g. sequential vectors for PETSc operator)
  PetscCall(SetOperatorRegions(*operator, num_regions, regions));

  // construct CEED or PETSc versions of the flux/sources operators based on
  // our configuration
  if (use_slope_reconstruction) {
    PetscCheck(config->physics.flow.well_balancing != WELL_BALANCING_HR, comm, PETSC_ERR_USER,
               "-second_order cannot be used with well_balancing = HR simultaneously (not yet implemented)");
    PetscCheck(config->physics.flow.well_balancing != WELL_BALANCING_AUGMENTED_ROE, comm, PETSC_ERR_USER,
               "-second_order cannot be used with well_balancing = augmented_roe simultaneously (not yet implemented)");
    if (CeedEnabled()) {
      // Limiter is ON by default when MUSCL is active.
      // Disable via YAML (numerics.no_limiter: true) or CLI (-no_limiter).
      PetscBool use_limiter = !config->numerics.no_limiter;
      PetscBool no_limiter  = PETSC_FALSE;
      PetscCall(PetscOptionsGetBool(NULL, NULL, "-no_limiter", &no_limiter, NULL));
      if (no_limiter) use_limiter = PETSC_FALSE;
      (*operator)->ceed.use_slope_reconstruction = PETSC_TRUE;
      (*operator)->ceed.use_limiter              = use_limiter;
    }
    // PETSc reads config->numerics.second_order directly in CreatePetscSWEInteriorFluxOperator.
  }
  PetscCall(CreateOperatorSubOperators(*operator));

  // set up our flux divergence vector(s)
  PetscCall(AddOperatorFluxDivergence(*operator));

  // set up primitive variables vectors for time-averaged output
  PetscCall(AddOperatorPrimitiveVariables(*operator));

  // set up source instantaneous snapshot and accumulation vectors
  PetscCall(AddOperatorSourceVariables(*operator));

  // initialize diagnostics
  PetscCall(ResetOperatorDiagnostics(*operator));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Frees all resources devoted to the operator.
/// @param [out] op the operator to be freed
PetscErrorCode DestroyOperator(Operator** op) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)(*op)->dm, &comm));

  PetscBool ceed_enabled = CeedEnabled();

  if (ceed_enabled) {
    if ((*op)->ceed.cell_courant) {
      PetscCallCEED(CeedOperatorDestroy(&((*op)->ceed.cell_courant)));
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.cell_courant_vec)));
    }
    PetscCallCEED(CeedOperatorDestroy(&((*op)->ceed.flux)));
    PetscCallCEED(CeedOperatorDestroy(&((*op)->ceed.source)));
    PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.u_local)));
    PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.rhs)));
    PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.sources)));
    PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.eta_vertices)));
    if ((*op)->ceed.eta_vertices_operator) {
      PetscCallCEED(CeedOperatorDestroy(&((*op)->ceed.eta_vertices_operator)));
    }
    if ((*op)->ceed.flux_divergence) {
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.flux_divergence)));
    }
    if ((*op)->ceed.use_slope_reconstruction) {
      PetscCallCEED(CeedOperatorDestroy(&((*op)->ceed.muscl_interior_flux)));
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.q_reconstructed)));
      PetscCall(PetscFree((*op)->ceed.grad_h));
      PetscCall(PetscFree((*op)->ceed.grad_hu));
      PetscCall(PetscFree((*op)->ceed.grad_hv));
      PetscCall(PetscFree((*op)->ceed.ls_grad_coeffs));
    }
    if ((*op)->ceed.primitive_variables) {
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.primitive_variables)));
    }
    if ((*op)->ceed.primitive_variables_accum) {
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.primitive_variables_accum)));
    }
    if ((*op)->ceed.ceed_src_inst) {
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.ceed_src_inst)));
    }
    if ((*op)->ceed.ceed_src_accum) {
      PetscCallCEED(CeedVectorDestroy(&((*op)->ceed.ceed_src_accum)));
    }
  } else {  // petsc
    for (PetscInt b = 0; b < (*op)->num_boundaries; ++b) {
      PetscCall(VecDestroy(&(*op)->petsc.boundary_values[b]));
      PetscCall(VecDestroy(&(*op)->petsc.boundary_fluxes[b]));
      PetscCall(VecDestroy(&(*op)->petsc.boundary_fluxes_accum[b]));
    }
    PetscFree((*op)->petsc.boundary_values);
    PetscFree((*op)->petsc.boundary_fluxes);
    PetscFree((*op)->petsc.boundary_fluxes_accum);
    PetscCall(VecDestroy(&(*op)->petsc.external_sources));
    PetscCall(VecDestroy(&(*op)->petsc.material_properties));
    PetscCall(PetscOperatorDestroy(&(*op)->petsc.flux));
    PetscCall(PetscOperatorDestroy(&(*op)->petsc.source));
  }
  if ((*op)->flux_divergence) {
    PetscCall(VecDestroy(&(*op)->flux_divergence));
  }
  if ((*op)->primitive_variables) {
    PetscCall(VecDestroy(&(*op)->primitive_variables));
  }
  if ((*op)->primitive_variables_accum) {
    PetscCall(VecDestroy(&(*op)->primitive_variables_accum));
  }
  if ((*op)->src_inst) {
    PetscCall(VecDestroy(&(*op)->src_inst));
  }
  if ((*op)->src_accum) {
    PetscCall(VecDestroy(&(*op)->src_accum));
  }

  PetscCall(PetscFree((*op)->diagnostics.cell_courant));

  PetscFree(*op);
  *op = NULL;

  PetscFunctionReturn(PETSC_SUCCESS);
}

//----------------------
// Operator Application
//----------------------

static inline CeedMemType MemTypeP2C(PetscMemType mem_type) { return PetscMemTypeDevice(mem_type) ? CEED_MEM_DEVICE : CEED_MEM_HOST; }

// zeros the passive output vectors (e.g. "flux", "courant_number") of a
// non-composite flux operator. libCEED adds into passive outputs on every
// apply, so without this they accumulate across right-hand-side evaluations.
static PetscErrorCode ZeroCeedPassiveOutputs(CeedOperator ceed_op) {
  PetscFunctionBegin;
  CeedInt            num_outputs;
  CeedOperatorField* outputs;
  PetscCallCEED(CeedOperatorGetFields(ceed_op, NULL, NULL, &num_outputs, &outputs));
  for (CeedInt i = 0; i < num_outputs; ++i) {
    CeedVector vec;
    PetscCallCEED(CeedOperatorFieldGetVector(outputs[i], &vec));
    if (vec != CEED_VECTOR_ACTIVE && vec != CEED_VECTOR_NONE) PetscCallCEED(CeedVectorSetValue(vec, 0.0));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// zeros the passive output vectors of every sub-operator of a composite operator
static PetscErrorCode ZeroCeedCompositePassiveOutputs(CeedOperator composite_op) {
  PetscFunctionBegin;
  CeedInt       num_sub_ops;
  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetNumSub(composite_op, &num_sub_ops));
  PetscCallCEED(CeedOperatorCompositeGetSubList(composite_op, &sub_ops));
  for (CeedInt i = 0; i < num_sub_ops; ++i) PetscCall(ZeroCeedPassiveOutputs(sub_ops[i]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ApplyCeedOperator(Operator* op, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  // update the timestep for the ceed operators if necessary
  if (op->ceed.dt != dt) {
    op->ceed.dt = dt;

    CeedContextFieldLabel label;
    PetscCallCEED(CeedOperatorGetContextFieldLabel(op->ceed.flux, "time step", &label));
    PetscCallCEED(CeedOperatorSetContextDouble(op->ceed.flux, label, &op->ceed.dt));
    PetscCallCEED(CeedOperatorGetContextFieldLabel(op->ceed.source, "time step", &label));
    PetscCallCEED(CeedOperatorSetContextDouble(op->ceed.source, label, &op->ceed.dt));
  }

  //------------------
  // Eta Calculation
  //------------------
  // NOTE: only the tracer-free SWE Q-functions consume the eta vertex fields, so
  // NOTE: this must match the Q-function selection in operator_fluxes_ceed.c
  PetscBool flow_only = (PetscBool)(op->config->physics.sediment.num_classes == 0 && !op->config->physics.salinity && !op->config->physics.heat);
  if (op->config->physics.flow.well_balancing == WELL_BALANCING_BS2002 && flow_only) {
    // point our CEED solution vector at our PETSc solution vector
    PetscMemType mem_type;
    PetscScalar* u_local_ptr;
    PetscCall(VecGetArrayAndMemType(u_local, &u_local_ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.u_local, MemTypeP2C(mem_type), CEED_USE_POINTER, u_local_ptr));

    // apply the eta operator
    PetscCall(PetscLogEventBegin(RDY_CeedOperatorApply_, u_local, f_global, 0, 0));
    PetscCall(PetscLogGpuTimeBegin());
    PetscCallCEED(CeedVectorSetValue(op->ceed.eta_vertices, 0.0));  // zero eta_vertices vector before use
    PetscCallCEED(CeedOperatorApply(op->ceed.eta_vertices_operator, op->ceed.u_local, op->ceed.eta_vertices, CEED_REQUEST_IMMEDIATE));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogEventEnd(RDY_CeedOperatorApply_, u_local, f_global, 0, 0));

    // reset our CeedVectors and restore our PETSc vectors
    PetscCallCEED(CeedVectorTakeArray(op->ceed.u_local, MemTypeP2C(mem_type), &u_local_ptr));
    PetscCall(VecRestoreArrayAndMemType(u_local, &u_local_ptr));
  }

  //-------------------------------------
  // MUSCL Reconstruction Pre-processing
  //-------------------------------------
  if (op->ceed.use_slope_reconstruction) {
    const PetscScalar* q_ptr;
    PetscCall(VecGetArrayRead(u_local, &q_ptr));
    PetscCall(ComputeLeastSquaresGradients(op->mesh, op->ceed.ls_grad_coeffs, q_ptr, op->ceed.grad_h, op->ceed.grad_hu, op->ceed.grad_hv));
    // fill ghost-cell gradients so partition-boundary edges reconstruct to second order
    PetscCall(CommunicateCellGradients(op->dm, op->mesh, op->ceed.grad_h, op->ceed.grad_hu, op->ceed.grad_hv));

    CeedScalar* q_face_ptr;
    PetscCallCEED(CeedVectorGetArray(op->ceed.q_reconstructed, CEED_MEM_HOST, &q_face_ptr));
    // CEED (incl. GPU) path keeps the binary minmod/none choice; van Leer is CPU/PETSc-only for now.
    PetscCall(ReconstructFaceValues(op->mesh, q_ptr, op->ceed.grad_h, op->ceed.grad_hu, op->ceed.grad_hv,
                                    op->ceed.use_limiter ? LIMITER_MINMOD : LIMITER_NONE, q_face_ptr));
    PetscCallCEED(CeedVectorRestoreArray(op->ceed.q_reconstructed, &q_face_ptr));
    PetscCall(VecRestoreArrayRead(u_local, &q_ptr));
  }

  //------------------
  // Flux Calculation
  //------------------

  {
    // point our CEED solution vector at our PETSc solution vector
    PetscMemType mem_type;
    PetscScalar* u_local_ptr;
    PetscCall(VecGetArrayAndMemType(u_local, &u_local_ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.u_local, MemTypeP2C(mem_type), CEED_USE_POINTER, u_local_ptr));

    // point our CEED right-hand side vector at a PETSc right-hand side vector
    Vec f_local;
    PetscCall(DMGetLocalVector(op->dm, &f_local));
    PetscScalar* f_local_ptr;
    PetscCall(VecGetArrayAndMemType(f_local, &f_local_ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.rhs, MemTypeP2C(mem_type), CEED_USE_POINTER, f_local_ptr));

    // apply the flux operator(s), computing flux divergences
    PetscCall(PetscLogEventBegin(RDY_CeedOperatorApply_, u_local, f_global, 0, 0));
    PetscCall(PetscLogGpuTimeBegin());
    // Zero rhs before accumulating contributions from separate operators.
    // We use CeedOperatorApplyAdd for each operator so that their contributions
    // are summed rather than overwritten.
    PetscCallCEED(CeedVectorSetValue(op->ceed.rhs, 0.0));
    if (op->ceed.use_slope_reconstruction) PetscCall(ZeroCeedPassiveOutputs(op->ceed.muscl_interior_flux));
    PetscCall(ZeroCeedCompositePassiveOutputs(op->ceed.flux));
    if (op->ceed.use_slope_reconstruction) {
      // Interior: MUSCL sub-op applied standalone (all inputs are passive, reads from q_reconstructed)
      PetscCallCEED(CeedOperatorApplyAdd(op->ceed.muscl_interior_flux, op->ceed.u_local, op->ceed.rhs, CEED_REQUEST_IMMEDIATE));
    }
    // Boundary composite (always 1st-order), accumulated on top of interior
    PetscCallCEED(CeedOperatorApplyAdd(op->ceed.flux, op->ceed.u_local, op->ceed.rhs, CEED_REQUEST_IMMEDIATE));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogEventEnd(RDY_CeedOperatorApply_, u_local, f_global, 0, 0));

    // accumulate f_local into f_global
    PetscCall(VecZeroEntries(f_global));
    PetscCall(DMLocalToGlobal(op->dm, f_local, ADD_VALUES, f_global));

    // reset our CeedVectors and restore our PETSc vectors
    PetscCallCEED(CeedVectorTakeArray(op->ceed.rhs, MemTypeP2C(mem_type), &f_local_ptr));
    PetscCallCEED(CeedVectorTakeArray(op->ceed.u_local, MemTypeP2C(mem_type), &u_local_ptr));

    PetscCall(VecRestoreArrayAndMemType(f_local, &f_local_ptr));
    PetscCall(VecRestoreArrayAndMemType(u_local, &u_local_ptr));

    PetscCall(DMRestoreLocalVector(op->dm, &f_local));
  }

  //--------------------
  // Source Calculation
  //--------------------

  {
    // point our CEED solution vector at our PETSc solution vector
    PetscMemType mem_type;
    PetscScalar* u_local_ptr;
    PetscCall(VecGetArrayAndMemType(u_local, &u_local_ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.u_local, MemTypeP2C(mem_type), CEED_USE_POINTER, u_local_ptr));

    // copy the flux divergences out of f_global for use with the source operator
    PetscCall(VecCopy(f_global, op->flux_divergence));

    // point our flux divergence CeedVector at our flux divergence PETSc Vec
    PetscScalar* flux_div_ptr;
    PetscCall(VecGetArrayAndMemType(op->flux_divergence, &flux_div_ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.flux_divergence, MemTypeP2C(mem_type), CEED_USE_POINTER, flux_div_ptr));

    // point our source CEED vector at f_global, where the final RHS ends up
    PetscScalar* f_global_ptr;
    PetscCall(VecGetArrayAndMemType(f_global, &f_global_ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.sources, MemTypeP2C(mem_type), CEED_USE_POINTER, f_global_ptr));

    // apply the source operator(s)
    PetscCall(PetscLogEventBegin(RDY_CeedOperatorApply_, u_local, f_global, 0, 0));
    PetscCall(PetscLogGpuTimeBegin());
    PetscCallCEED(CeedOperatorApply(op->ceed.source, op->ceed.u_local, op->ceed.sources, CEED_REQUEST_IMMEDIATE));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogEventEnd(RDY_CeedOperatorApply_, u_local, f_global, 0, 0));

    // reset our CeedVectors and restore our PETSc vectors
    PetscCallCEED(CeedVectorTakeArray(op->ceed.sources, MemTypeP2C(mem_type), &f_global_ptr));
    PetscCallCEED(CeedVectorTakeArray(op->ceed.flux_divergence, MemTypeP2C(mem_type), &flux_div_ptr));
    PetscCallCEED(CeedVectorTakeArray(op->ceed.u_local, MemTypeP2C(mem_type), &u_local_ptr));

    PetscCall(VecRestoreArrayAndMemType(f_global, &f_global_ptr));
    PetscCall(VecRestoreArrayAndMemType(op->flux_divergence, &flux_div_ptr));
    PetscCall(VecRestoreArrayAndMemType(u_local, &u_local_ptr));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief The two PETSc operators (flux and source) are applied to fill up the global
///        right hand side of the discretized equation
/// @param [in] op         an Operator struct
/// @param [in] dt         the time step
/// @param [in] u_local    the solution Vec containing locally-owned and ghost cells
/// @param [out] f_global  the global right hand side Vec to be evaluated at time t
/// @return 0 on success, or a non-zero error code on failure
static PetscErrorCode ApplyPetscOperator(Operator* op, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  // apply the composite PETSc flux operators
  PetscCall(PetscOperatorApply(op->petsc.flux, dt, u_local, f_global));

  // copy the flux divergences out of f_global for use with the source operator
  PetscCall(VecCopy(f_global, op->flux_divergence));

  // apply the composite PETSc source operators
  PetscCall(PetscOperatorApply(op->petsc.source, dt, u_local, f_global));

  // snapshot the external sources into src_inst for output
  PetscCall(VecCopy(op->petsc.external_sources, op->src_inst));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Applies the operator to a local solution vector, storing the result in the
/// given global vector.
/// @param [inout] op       the operator to be applied to the solution vector
/// @param [dt]    dt       the time step over which the operator is applied
/// @param [in]    u_local  the local solution vector to which the operator is applied
/// @param [inout] f_global the global vector storing the result of the application
PetscErrorCode ApplyOperator(Operator* op, PetscReal dt, Vec u_local, Vec f_global) {
  PetscFunctionBegin;

  if (CeedEnabled()) {
    PetscCall(ApplyCeedOperator(op, dt, u_local, f_global));
  } else {
    PetscCall(ApplyPetscOperator(op, dt, u_local, f_global));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

//----------------------
// Operator Diagnostics
//----------------------

// MPI datatype corresponding to CourantNumberDiagnostics. Created during
// CreateSWEOperator.
MPI_Datatype MPI_COURANT_NUMBER_DIAGNOSTICS = MPI_DATATYPE_NULL;

// MPI operator used to determine the prevailing diagnostics for the maximum
// courant number on all processes. Created during CreateSWEOperator.
MPI_Op MPI_MAX_COURANT_NUMBER = MPI_OP_NULL;

// function implementing the above MPI operator
static void FindCourantNumberDiagnostics(void* in_vec, void* result_vec, int* len, MPI_Datatype* type) {
  CourantNumberDiagnostics* in_diags     = in_vec;
  CourantNumberDiagnostics* result_diags = result_vec;

  // select the item with the maximum courant number
  for (int i = 0; i < *len; ++i) {
    if (in_diags[i].max_courant_num > result_diags[i].max_courant_num) {
      result_diags[i] = in_diags[i];
    }
  }
}

// this function destroys the above MPI datatype and operator
static void DestroyCourantNumberDiagnostics(void) {
  MPI_Op_free(&MPI_MAX_COURANT_NUMBER);
  MPI_Type_free(&MPI_COURANT_NUMBER_DIAGNOSTICS);
}

// this function initializes some MPI machinery for the above Courant number
// diagnostics, and is called by CreateBasicOperator, which is called when a
// CEED or PETSc Operator is created
PetscErrorCode InitCourantNumberDiagnostics(void) {
  PetscFunctionBegin;

  static PetscBool initialized = PETSC_FALSE;

  if (!initialized) {
    // create an MPI data type for the CourantNumberDiagnostics struct
    const int      num_blocks             = 3;
    const int      block_lengths[3]       = {1, 1, 1};
    const MPI_Aint block_displacements[3] = {
        offsetof(CourantNumberDiagnostics, max_courant_num),
        offsetof(CourantNumberDiagnostics, global_edge_id),
        offsetof(CourantNumberDiagnostics, global_cell_id),
    };
    MPI_Datatype block_types[3] = {MPIU_REAL, MPI_INT, MPI_INT};
    MPI_Type_create_struct(num_blocks, block_lengths, block_displacements, block_types, &MPI_COURANT_NUMBER_DIAGNOSTICS);
    MPI_Type_commit(&MPI_COURANT_NUMBER_DIAGNOSTICS);

    // create a corresponding reduction operator for the new type
    MPI_Op_create(FindCourantNumberDiagnostics, 1, &MPI_MAX_COURANT_NUMBER);

    // make sure the operator and the type are destroyed upon exit
    PetscCall(RDyOnFinalize(DestroyCourantNumberDiagnostics));

    initialized = PETSC_TRUE;
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}
/// Resets all operator diagnostics so they can be re-accumulated.
/// @param [inout] op the operator for which diagnostics are reset
PetscErrorCode ResetOperatorDiagnostics(Operator* op) {
  PetscFunctionBegin;

  op->diagnostics.updated        = PETSC_FALSE;
  op->diagnostics.courant_number = (CourantNumberDiagnostics){
      .max_courant_num = 0.0,
      .global_edge_id  = -1,
      .global_cell_id  = -1,
  };
  if (op->diagnostics.cell_courant) PetscCall(PetscArrayzero(op->diagnostics.cell_courant, op->mesh->num_cells));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// adds the maximum of the passive "courant_number" output of a non-composite
// CEED operator (if it has one) into max_courant. The reduction runs in the
// vector's memory space, so no data are copied off the GPU.
static PetscErrorCode CeedAccumulateMaxCourantNumber(CeedOperator ceed_op, PetscReal* max_courant) {
  PetscFunctionBegin;
  CeedInt            num_outputs;
  CeedOperatorField* outputs;
  PetscCallCEED(CeedOperatorGetFields(ceed_op, NULL, NULL, &num_outputs, &outputs));
  for (CeedInt i = 0; i < num_outputs; ++i) {
    const char* name;
    PetscCallCEED(CeedOperatorFieldGetName(outputs[i], &name));
    if (strcmp(name, "courant_number")) continue;
    CeedVector vec;
    PetscCallCEED(CeedOperatorFieldGetVector(outputs[i], &vec));
    CeedScalar norm;
    PetscCallCEED(CeedVectorNorm(vec, CEED_NORM_MAX, &norm));
    PetscCallCEED(CeedVectorDestroy(&vec));
    *max_courant = PetscMax(*max_courant, norm);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Finds the local maximum Courant number over the owned interior and
///        boundary edges of the CEED flux operator (no MPI reduction).
static PetscErrorCode CeedFindLocalMaxCourantNumber(Operator* op, PetscReal* max_courant) {
  PetscFunctionBegin;
  *max_courant = 0.0;
  // for MUSCL, the interior sub-operator is stored outside the composite operator
  if (op->ceed.use_slope_reconstruction) PetscCall(CeedAccumulateMaxCourantNumber(op->ceed.muscl_interior_flux, max_courant));
  CeedInt       num_sub_ops;
  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetNumSub(op->ceed.flux, &num_sub_ops));
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.flux, &sub_ops));
  for (CeedInt i = 0; i < num_sub_ops; ++i) PetscCall(CeedAccumulateMaxCourantNumber(sub_ops[i], max_courant));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Finds the maximum Courant number of the most recent operator
///        application over the edges owned by this process (no MPI reduction).
///        The Courant number of an edge is amax * L / min(A_left, A_right) * dt.
/// @param [in]  op          the operator
/// @param [out] max_courant the local maximum Courant number
PetscErrorCode GetOperatorLocalMaxCourantNumber(Operator* op, PetscReal* max_courant) {
  PetscFunctionBegin;
  if (CeedEnabled()) {
    PetscCall(CeedFindLocalMaxCourantNumber(op, max_courant));
  } else {
    // the PETSc operators update the local maximum in place
    *max_courant = op->diagnostics.courant_number.max_courant_num;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// creates a 1-component restriction from edges to local cells from a flux
// operator's restriction of the same edges to cell states (num_comp components
// per cell, offsets cell * num_comp)
static PetscErrorCode CreateCellRestriction(Ceed ceed, CeedElemRestriction state_rstr, CeedInt num_cells, CeedElemRestriction* cell_rstr) {
  PetscFunctionBegin;
  CeedInt num_elem, num_comp;
  PetscCallCEED(CeedElemRestrictionGetNumElements(state_rstr, &num_elem));
  PetscCallCEED(CeedElemRestrictionGetNumComponents(state_rstr, &num_comp));
  const CeedInt* state_offsets;
  PetscCallCEED(CeedElemRestrictionGetOffsets(state_rstr, CEED_MEM_HOST, &state_offsets));
  CeedInt* offsets;
  PetscCall(PetscMalloc1(num_elem, &offsets));
  for (CeedInt e = 0; e < num_elem; ++e) offsets[e] = state_offsets[e] / num_comp;
  PetscCallCEED(CeedElemRestrictionRestoreOffsets(state_rstr, &state_offsets));
  PetscCallCEED(CeedElemRestrictionCreate(ceed, num_elem, 1, 1, 1, num_cells, CEED_MEM_HOST, CEED_COPY_VALUES, offsets, cell_rstr));
  PetscCall(PetscFree(offsets));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// returns the named field of a CEED operator, or NULL if it has none
static PetscErrorCode FindCeedOperatorField(CeedOperator ceed_op, const char* field_name, PetscBool output, CeedOperatorField* field) {
  PetscFunctionBegin;
  CeedInt            num_fields;
  CeedOperatorField* fields;
  if (output) PetscCallCEED(CeedOperatorGetFields(ceed_op, NULL, NULL, &num_fields, &fields));
  else PetscCallCEED(CeedOperatorGetFields(ceed_op, &num_fields, &fields, NULL, NULL));
  *field = NULL;
  for (CeedInt i = 0; i < num_fields; ++i) {
    const char* name;
    PetscCallCEED(CeedOperatorFieldGetName(fields[i], &name));
    if (!strcmp(name, field_name)) *field = fields[i];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// adds to the composite cell Courant operator a sub-operator that scatters the
// "courant_number" output of the given flux sub-operator to its cells
static PetscErrorCode AddCellCourantSubOperator(Ceed ceed, CeedOperator flux_op, CeedInt num_cells, CeedOperator cell_courant) {
  PetscFunctionBegin;
  CeedOperatorField cnum_field, left_field, right_field;
  PetscCall(FindCeedOperatorField(flux_op, "courant_number", PETSC_TRUE, &cnum_field));
  if (!cnum_field) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(FindCeedOperatorField(flux_op, "cell_left", PETSC_TRUE, &left_field));
  PetscCall(FindCeedOperatorField(flux_op, "cell_right", PETSC_TRUE, &right_field));
  PetscCheck(left_field, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Flux operator has a courant_number output but no cell_left output");

  CeedElemRestriction cnum_rstr, left_rstr, right_rstr = NULL;
  CeedVector          cnum_vec;
  CeedInt             num_comp_cnum;
  PetscCallCEED(CeedOperatorFieldGetElemRestriction(cnum_field, &cnum_rstr));
  PetscCallCEED(CeedOperatorFieldGetVector(cnum_field, &cnum_vec));
  PetscCallCEED(CeedElemRestrictionGetNumComponents(cnum_rstr, &num_comp_cnum));
  PetscCheck(num_comp_cnum == 1 || (num_comp_cnum == 2 && right_field), PETSC_COMM_SELF, PETSC_ERR_PLIB,
             "Unexpected courant_number layout in flux operator");

  CeedElemRestriction state_rstr;
  PetscCallCEED(CeedOperatorFieldGetElemRestriction(left_field, &state_rstr));
  PetscCall(CreateCellRestriction(ceed, state_rstr, num_cells, &left_rstr));
  PetscCallCEED(CeedElemRestrictionDestroy(&state_rstr));
  if (num_comp_cnum == 2) {
    PetscCallCEED(CeedOperatorFieldGetElemRestriction(right_field, &state_rstr));
    PetscCall(CreateCellRestriction(ceed, state_rstr, num_cells, &right_rstr));
    PetscCallCEED(CeedElemRestrictionDestroy(&state_rstr));
  }

  CeedQFunction qf;
  if (num_comp_cnum == 2) {
    PetscCallCEED(CeedQFunctionCreateInterior(ceed, 1, CellCourant_Interior, CellCourant_Interior_loc, &qf));
  } else {
    PetscCallCEED(CeedQFunctionCreateInterior(ceed, 1, CellCourant_Boundary, CellCourant_Boundary_loc, &qf));
  }
  PetscCallCEED(CeedQFunctionAddInput(qf, "courant_number", num_comp_cnum, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddOutput(qf, "cell_left", 1, CEED_EVAL_NONE));
  if (num_comp_cnum == 2) PetscCallCEED(CeedQFunctionAddOutput(qf, "cell_right", 1, CEED_EVAL_NONE));

  CeedOperator sub_op;
  PetscCallCEED(CeedOperatorCreate(ceed, qf, NULL, NULL, &sub_op));
  PetscCallCEED(CeedOperatorSetField(sub_op, "courant_number", cnum_rstr, CEED_BASIS_NONE, cnum_vec));
  PetscCallCEED(CeedOperatorSetField(sub_op, "cell_left", left_rstr, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));
  if (num_comp_cnum == 2) PetscCallCEED(CeedOperatorSetField(sub_op, "cell_right", right_rstr, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));
  PetscCallCEED(CeedOperatorCompositeAddSub(cell_courant, sub_op));

  PetscCallCEED(CeedOperatorDestroy(&sub_op));
  PetscCallCEED(CeedQFunctionDestroy(&qf));
  PetscCallCEED(CeedElemRestrictionDestroy(&left_rstr));
  if (right_rstr) PetscCallCEED(CeedElemRestrictionDestroy(&right_rstr));
  PetscCallCEED(CeedElemRestrictionDestroy(&cnum_rstr));
  PetscCallCEED(CeedVectorDestroy(&cnum_vec));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Enables the computation of per-cell Courant numbers
/// dt * sum over edges of amax * L / A (see ComputeOperatorCellCourantNumbers).
/// @param [inout] op the operator
PetscErrorCode EnableOperatorCellCourantNumbers(Operator* op) {
  PetscFunctionBegin;
  PetscInt num_cells = op->mesh->num_cells;
  if (CeedEnabled()) {
    if (!op->ceed.cell_courant) {
      Ceed ceed = CeedContext();
      PetscCallCEED(CeedOperatorCreateComposite(ceed, &op->ceed.cell_courant));
      if (op->ceed.use_slope_reconstruction)
        PetscCall(AddCellCourantSubOperator(ceed, op->ceed.muscl_interior_flux, num_cells, op->ceed.cell_courant));
      CeedInt       num_sub_ops;
      CeedOperator* sub_ops;
      PetscCallCEED(CeedOperatorCompositeGetNumSub(op->ceed.flux, &num_sub_ops));
      PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.flux, &sub_ops));
      for (CeedInt i = 0; i < num_sub_ops; ++i) PetscCall(AddCellCourantSubOperator(ceed, sub_ops[i], num_cells, op->ceed.cell_courant));
      PetscCallCEED(CeedVectorCreate(ceed, num_cells, &op->ceed.cell_courant_vec));
    }
  } else if (!op->diagnostics.cell_courant) {
    PetscCall(PetscCalloc1(num_cells, &op->diagnostics.cell_courant));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Computes the per-cell Courant numbers of the most recent operator
/// application, dt * sum over the cell's edges owned by this process of
/// amax * L / A, in a local cell vector (one value per local cell, ghost
/// cells included). DMLocalToGlobal(ADD_VALUES) then completes the sums for
/// cells on partition boundaries. Requires EnableOperatorCellCourantNumbers.
/// @param [in]    op         the operator
/// @param [inout] cell_local a local vector with one component per cell
PetscErrorCode ComputeOperatorCellCourantNumbers(Operator* op, Vec cell_local) {
  PetscFunctionBegin;
  PetscInt n;
  PetscCall(VecGetLocalSize(cell_local, &n));
  PetscCheck(n == op->mesh->num_cells, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
             "Cell Courant vector has %" PetscInt_FMT " entries (expected %" PetscInt_FMT ")", n, op->mesh->num_cells);
  if (CeedEnabled()) {
    PetscCheck(op->ceed.cell_courant, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Cell Courant numbers were not enabled");
    PetscMemType mem_type;
    PetscScalar* ptr;
    PetscCall(VecGetArrayAndMemType(cell_local, &ptr, &mem_type));
    PetscCallCEED(CeedVectorSetArray(op->ceed.cell_courant_vec, MemTypeP2C(mem_type), CEED_USE_POINTER, ptr));
    PetscCallCEED(CeedVectorSetValue(op->ceed.cell_courant_vec, 0.0));
    PetscCallCEED(CeedOperatorApplyAdd(op->ceed.cell_courant, CEED_VECTOR_NONE, op->ceed.cell_courant_vec, CEED_REQUEST_IMMEDIATE));
    PetscCallCEED(CeedVectorTakeArray(op->ceed.cell_courant_vec, MemTypeP2C(mem_type), &ptr));
    PetscCall(VecRestoreArrayAndMemType(cell_local, &ptr));
  } else {
    PetscCheck(op->diagnostics.cell_courant, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Cell Courant numbers were not enabled");
    PetscScalar* ptr;
    PetscCall(VecGetArrayWrite(cell_local, &ptr));
    PetscCall(PetscArraycpy(ptr, op->diagnostics.cell_courant, n));
    PetscCall(VecRestoreArrayWrite(cell_local, &ptr));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Ensures that all operator diagnostics are updated (reduced over all
/// processes).
/// @param [inout] op the operator for which diagnostics are updated
PetscErrorCode UpdateOperatorDiagnostics(Operator* op) {
  PetscFunctionBegin;
  if (!op->diagnostics.updated) {
    // our PETSc operators update diagnostics in place, so we only need to
    // extract the local maximum for CEED
    if (CeedEnabled()) {
      PetscCall(CeedFindLocalMaxCourantNumber(op, &op->diagnostics.courant_number.max_courant_num));
    }

    // reduce courant diagnostics across all processes
    MPI_Comm comm;
    PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
    MPI_Allreduce(MPI_IN_PLACE, &op->diagnostics.courant_number, 1, MPI_COURANT_NUMBER_DIAGNOSTICS, MPI_MAX_COURANT_NUMBER, comm);

    op->diagnostics.updated = PETSC_TRUE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Retrieves diagnostics from an operator, whether or not they are updated.
/// @param [in]  op          the operator from which diagnostics are retrieved
/// @param [out] diagnostics the diagnostics retrieved from the operator
PetscErrorCode GetOperatorDiagnostics(Operator* op, OperatorDiagnostics* diagnostics) {
  PetscFunctionBegin;
  *diagnostics = op->diagnostics;
  PetscFunctionReturn(PETSC_SUCCESS);
}

//----------------------------------------
// Boundary (Edge-Centered) Operator Data
//----------------------------------------

static PetscErrorCode CheckOperatorBoundary(Operator* op, RDyBoundary boundary, MPI_Comm comm) {
  PetscFunctionBegin;
  PetscCheck(boundary.index >= 0 && boundary.index < op->num_boundaries, comm, PETSC_ERR_USER,
             "Invalid boundary for operator (index: %" PetscInt_FMT ")", boundary.index);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateOperatorBoundaryData(Operator* op, RDyBoundary boundary, OperatorData* data) {
  PetscFunctionBegin;
  data->num_components = op->num_components;
  PetscCall(PetscCalloc1(op->num_components, &data->values));
  for (PetscInt c = 0; c < op->num_components; ++c) {
    PetscCall(PetscCalloc1(boundary.num_edges, &data->values[c]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode DestroyOperatorData(OperatorData* data) {
  PetscFunctionBegin;
  for (PetscInt c = 0; c < data->num_components; ++c) {
    PetscCall(PetscFree(data->values[c]));
  }
  PetscCall(PetscFree(data->values));
  *data = (OperatorData){0};
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ExtractCeedOperatorBoundaryFluxes(Operator* op, RDyBoundary* boundary, OperatorData* boundary_data) {
  PetscFunctionBegin;

  // get array pointer and copy out operator data
  PetscInt    num_comp = boundary_data->num_components;
  CeedScalar* array_ptr;
  PetscCallCEED(CeedVectorGetArray(boundary->flux_accumulated, CEED_MEM_HOST, &array_ptr));
  CeedScalar(*values)[num_comp];
  *((CeedScalar**)&values) = array_ptr;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt e = 0; e < boundary->num_edges; ++e) {
      boundary_data->values[c][e] = values[e][c];
    }
  }
  // restore the array pointer immediately after copying
  PetscCallCEED(CeedVectorRestoreArray(boundary->flux_accumulated, &array_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ExtractPetscOperatorBoundaryFluxes(Operator* op, RDyBoundary boundary, Vec vec, OperatorData* boundary_data) {
  PetscFunctionBegin;

  // get array pointer and copy out operator data
  PetscReal* data;
  PetscCall(VecGetArray(vec, &data));
  PetscInt num_comp = boundary_data->num_components;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt e = 0; e < boundary.num_edges; ++e) {
      boundary_data->values[c][e] = data[num_comp * e + c];
    }
  }
  // restore the array pointer immediately after copying
  PetscCall(VecRestoreArray(vec, &data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Writes values directly into the CEED q_dirichlet vector for the given boundary,
///        filling components [comp_offset, comp_offset + num_comp) for each edge.
///        The source array @p values is in strided layout values[num_comp * e + c].
/// @param [in] op          the operator whose boundary data is set
/// @param [in] boundary    the boundary whose Dirichlet values are to be set
/// @param [in] comp_offset the index of the first component to fill
/// @param [in] num_comp    the number of components to fill
/// @param [in] num_edges   the number of boundary edges
/// @param [in] values      source values in strided layout values[num_comp * e + c]
static PetscErrorCode SetCeedOperatorBoundaryData(Operator* op, RDyBoundary boundary, PetscInt comp_offset, PetscInt num_comp, PetscInt num_edges,
                                                  PetscReal* values) {
  PetscFunctionBegin;

  // get the relevant boundary sub-operator
  // In the standard (1st-order) composite: sub_ops[0] is the interior sub-op,
  // boundary sub-ops start at index 1.
  // In the MUSCL composite: the interior sub-op is applied separately, so
  // boundary sub-ops start at index 0.
  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.flux, &sub_ops));
  PetscInt     boundary_offset = op->ceed.use_slope_reconstruction ? 0 : 1;
  CeedOperator sub_op          = sub_ops[boundary_offset + boundary.index];

  // fetch the q_dirichlet vector
  CeedOperatorField field;
  PetscCallCEED(CeedOperatorGetFieldByName(sub_op, "q_dirichlet", &field));
  CeedVector vec;
  PetscCallCEED(CeedOperatorFieldGetVector(field, &vec));

  // write directly into the target component slice
  PetscInt    total_comp = op->num_components;
  CeedScalar* ptr;
  PetscCallCEED(CeedVectorGetArray(vec, CEED_MEM_HOST, &ptr));
  CeedScalar(*arr)[total_comp];
  *((CeedScalar**)&arr) = ptr;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt e = 0; e < num_edges; ++e) {
      arr[e][comp_offset + c] = values[num_comp * e + c];
    }
  }
  PetscCallCEED(CeedVectorRestoreArray(vec, &ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Writes values directly into the PETSc boundary_values vector for the given boundary,
///        filling components [comp_offset, comp_offset + num_comp) for each edge.
///        The source array @p values is in strided layout values[num_comp * e + c].
/// @param [in] op          the operator whose boundary data is set
/// @param [in] boundary    the boundary whose Dirichlet values are to be set
/// @param [in] comp_offset the index of the first component to fill
/// @param [in] num_comp    the number of components to fill
/// @param [in] num_edges   the number of boundary edges
/// @param [in] values      source values in strided layout values[num_comp * e + c]
static PetscErrorCode SetPetscOperatorBoundaryData(Operator* op, RDyBoundary boundary, PetscInt comp_offset, PetscInt num_comp, PetscInt num_edges,
                                                   PetscReal* values) {
  PetscFunctionBegin;

  PetscInt   total_comp = op->num_components;
  PetscReal* data;
  PetscCall(VecGetArray(op->petsc.boundary_values[boundary.index], &data));
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt e = 0; e < num_edges; ++e) {
      data[total_comp * e + comp_offset + c] = values[num_comp * e + c];
    }
  }
  PetscCall(VecRestoreArray(op->petsc.boundary_values[boundary.index], &data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets a contiguous range of components [comp_offset, comp_offset + num_comp) of the
/// operator's Dirichlet boundary values for the given boundary, reading from the flat
/// strided array values[num_comp * e + c]. Writes directly into the underlying
/// q_dirichlet (CEED) or boundary_values (PETSc) array without a full copy-out.
/// @param [in] op          the operator for which values are set
/// @param [in] boundary    the boundary whose Dirichlet values are to be set
/// @param [in] comp_offset the index of the first component to fill
/// @param [in] num_comp    the number of components to fill
/// @param [in] num_edges   the number of boundary edges (must equal boundary.num_edges)
/// @param [in] values      source values in the strided layout values[num_comp * e + c]
PetscErrorCode SetOperatorBoundaryValues(Operator* op, RDyBoundary boundary, PetscInt comp_offset, PetscInt num_comp, PetscInt num_edges,
                                         PetscReal* values) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCheck(boundary.num_edges == num_edges, comm, PETSC_ERR_USER,
             "num_edges (% " PetscInt_FMT ") does not match boundary.num_edges (% " PetscInt_FMT ")", num_edges, boundary.num_edges);

  if (CeedEnabled()) {
    PetscCall(SetCeedOperatorBoundaryData(op, boundary, comp_offset, num_comp, num_edges, values));
  } else {
    PetscCall(SetPetscOperatorBoundaryData(op, boundary, comp_offset, num_comp, num_edges, values));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Reads values out of the CEED q_dirichlet vector for the given boundary,
///        extracting components [comp_offset, comp_offset + num_comp) for each edge.
/// @param [in]  op          the operator whose boundary data is read
/// @param [in]  boundary    the boundary whose Dirichlet values are read
/// @param [in]  comp_offset the index of the first component to read
/// @param [in]  num_comp    the number of components to read
/// @param [in]  num_edges   the number of boundary edges
/// @param [out] values      destination values in strided layout values[num_comp * e + c]
static PetscErrorCode GetCeedOperatorBoundaryData(Operator* op, RDyBoundary boundary, PetscInt comp_offset, PetscInt num_comp, PetscInt num_edges,
                                                  PetscReal* values) {
  PetscFunctionBegin;

  // get the relevant boundary sub-operator (see SetCeedOperatorBoundaryData for
  // the sub-operator ordering convention)
  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.flux, &sub_ops));
  PetscInt     boundary_offset = op->ceed.use_slope_reconstruction ? 0 : 1;
  CeedOperator sub_op          = sub_ops[boundary_offset + boundary.index];

  // fetch the q_dirichlet vector
  CeedOperatorField field;
  PetscCallCEED(CeedOperatorGetFieldByName(sub_op, "q_dirichlet", &field));
  CeedVector vec;
  PetscCallCEED(CeedOperatorFieldGetVector(field, &vec));

  // read directly from the requested component slice
  PetscInt          total_comp = op->num_components;
  const CeedScalar* ptr;
  PetscCallCEED(CeedVectorGetArrayRead(vec, CEED_MEM_HOST, &ptr));
  const CeedScalar(*arr)[total_comp];
  *((const CeedScalar**)&arr) = ptr;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt e = 0; e < num_edges; ++e) {
      values[num_comp * e + c] = arr[e][comp_offset + c];
    }
  }
  PetscCallCEED(CeedVectorRestoreArrayRead(vec, &ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// @brief Reads values out of the PETSc boundary_values vector for the given boundary,
///        extracting components [comp_offset, comp_offset + num_comp) for each edge.
/// @param [in]  op          the operator whose boundary data is read
/// @param [in]  boundary    the boundary whose Dirichlet values are read
/// @param [in]  comp_offset the index of the first component to read
/// @param [in]  num_comp    the number of components to read
/// @param [in]  num_edges   the number of boundary edges
/// @param [out] values      destination values in strided layout values[num_comp * e + c]
static PetscErrorCode GetPetscOperatorBoundaryData(Operator* op, RDyBoundary boundary, PetscInt comp_offset, PetscInt num_comp, PetscInt num_edges,
                                                   PetscReal* values) {
  PetscFunctionBegin;

  PetscInt           total_comp = op->num_components;
  const PetscScalar* data;
  PetscCall(VecGetArrayRead(op->petsc.boundary_values[boundary.index], &data));
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt e = 0; e < num_edges; ++e) {
      values[num_comp * e + c] = data[total_comp * e + comp_offset + c];
    }
  }
  PetscCall(VecRestoreArrayRead(op->petsc.boundary_values[boundary.index], &data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Retrieves a contiguous range of components [comp_offset, comp_offset + num_comp) of
/// the operator's Dirichlet boundary values for the given boundary, writing them into
/// the flat strided array values[num_comp * e + c]. This is the read-side counterpart of
/// SetOperatorBoundaryValues, and reads from the underlying q_dirichlet (CEED) or
/// boundary_values (PETSc) array.
/// @param [in]  op          the operator from which values are read
/// @param [in]  boundary    the boundary whose Dirichlet values are read
/// @param [in]  comp_offset the index of the first component to read
/// @param [in]  num_comp    the number of components to read
/// @param [in]  num_edges   the number of boundary edges (must equal boundary.num_edges)
/// @param [out] values      destination values in the strided layout values[num_comp * e + c]
PetscErrorCode GetOperatorBoundaryValues(Operator* op, RDyBoundary boundary, PetscInt comp_offset, PetscInt num_comp, PetscInt num_edges,
                                         PetscReal* values) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCheck(boundary.num_edges == num_edges, comm, PETSC_ERR_USER,
             "num_edges (% " PetscInt_FMT ") does not match boundary.num_edges (% " PetscInt_FMT ")", num_edges, boundary.num_edges);

  if (CeedEnabled()) {
    PetscCall(GetCeedOperatorBoundaryData(op, boundary, comp_offset, num_comp, num_edges, values));
  } else {
    PetscCall(GetPetscOperatorBoundaryData(op, boundary, comp_offset, num_comp, num_edges, values));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Extracts boundary flux data from the operator for a given boundary, handling
/// memory transfers (e.g., GPU to CPU for CEED) automatically. The extracted data
/// is copied into the provided OperatorData structure.
/// @param [in]  op the operator from which boundary flux data is extracted
/// @param [in]  boundary the boundary for which to extract flux data
/// @param [out] boundary_flux_data extracted boundary flux data (allocated by this function, must be freed by caller)
PetscErrorCode ExtractOperatorBoundaryFluxes(Operator* op, RDyBoundary* boundary, OperatorData* boundary_flux_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCall(CheckOperatorBoundary(op, *boundary, comm));

  PetscCall(CreateOperatorBoundaryData(op, *boundary, boundary_flux_data));
  boundary_flux_data->num_components = op->num_components;

  if (CeedEnabled()) {
    PetscCall(ExtractCeedOperatorBoundaryFluxes(op, boundary, boundary_flux_data));
  } else {  // petsc
    PetscCall(ExtractPetscOperatorBoundaryFluxes(op, *boundary, op->petsc.boundary_fluxes_accum[boundary->index], boundary_flux_data));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

//----------------------------------------
// Regional (Cell-Centered) Operator Data
//----------------------------------------

static PetscErrorCode CheckOperatorRegion(Operator* op, RDyRegion region, MPI_Comm comm) {
  PetscFunctionBegin;

  PetscCheck(region.index >= 0 && region.index < op->num_regions, comm, PETSC_ERR_USER, "Invalid region for source data (index: %" PetscInt_FMT ")",
             region.index);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateOperatorRegionData(Operator* op, RDyRegion region, PetscInt num_comp, OperatorData* data) {
  PetscFunctionBegin;
  data->num_components = num_comp;
  PetscCall(PetscCalloc1(num_comp, &data->values));
  for (PetscInt c = 0; c < num_comp; ++c) {
    PetscCall(PetscCalloc1(region.num_owned_cells, &data->values[c]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode GetCeedSourceOperatorRegionData(Operator* op, RDyRegion region, const char* field_name, OperatorData* region_data) {
  PetscFunctionBegin;

  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &sub_ops));
  CeedOperator source_op = sub_ops[0];

  // fetch the relevant vector
  CeedOperatorField field;
  PetscCallCEED(CeedOperatorGetFieldByName(source_op, field_name, &field));
  CeedVector vec;
  PetscCallCEED(CeedOperatorFieldGetVector(field, &vec));

  // copy out operator data
  PetscInt num_comp = region_data->num_components;
  PetscCallCEED(CeedVectorGetArray(vec, CEED_MEM_HOST, &region_data->array_pointer));
  CeedScalar(*values)[num_comp];
  *((CeedScalar**)&values) = region_data->array_pointer;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt i = 0; i < region.num_owned_cells; ++i) {
      PetscInt owned_cell_id    = region.owned_cell_global_ids[i];
      region_data->values[c][i] = values[owned_cell_id][c];
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RestoreCeedSourceOperatorRegionData(Operator* op, RDyRegion region, const char* field_name, OperatorData* region_data) {
  PetscFunctionBegin;

  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &sub_ops));
  CeedOperator source_op = sub_ops[0];

  // copy the data into place
  PetscInt num_comp = region_data->num_components;
  CeedScalar(*values)[num_comp];
  *((CeedScalar**)&values) = region_data->array_pointer;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt i = 0; i < region.num_owned_cells; ++i) {
      PetscInt owned_cell_id   = region.owned_cell_global_ids[i];
      values[owned_cell_id][c] = region_data->values[c][i];
    }
  }

  // release the array
  CeedOperatorField field;
  PetscCallCEED(CeedOperatorGetFieldByName(source_op, field_name, &field));
  CeedVector vec;
  PetscCallCEED(CeedOperatorFieldGetVector(field, &vec));
  PetscCallCEED(CeedVectorRestoreArray(vec, &region_data->array_pointer));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode GetPetscSourceOperatorRegionData(Operator* op, RDyRegion region, Vec vec, OperatorData* region_data) {
  PetscFunctionBegin;

  PetscReal* data;
  PetscCall(VecGetArray(vec, &data));
  PetscInt num_comp = region_data->num_components;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt ce = 0; ce < region.num_owned_cells; ++ce) {
      PetscInt owned_cell_id     = region.owned_cell_global_ids[ce];
      region_data->values[c][ce] = data[num_comp * owned_cell_id + c];
    }
  }
  region_data->array_pointer = data;

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RestorePetscSourceOperatorRegionData(Operator* op, RDyRegion region, Vec vec, OperatorData* region_data) {
  PetscFunctionBegin;

  PetscInt   num_comp = region_data->num_components;
  PetscReal* data     = region_data->array_pointer;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt ce = 0; ce < region.num_owned_cells; ++ce) {
      PetscInt owned_cell_id             = region.owned_cell_global_ids[ce];
      data[num_comp * owned_cell_id + c] = region_data->values[c][ce];
    }
  }
  PetscCall(VecRestoreArray(vec, &data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Provides read-write access to the operator's external source array data for
/// a given region.
/// @param [in]  op the operator for which data access is provided
/// @param [in]  region the region for which access to source data is provided
/// @param [out] source_data the array data to which access is provided
PetscErrorCode GetOperatorRegionalExternalSource(Operator* op, RDyRegion region, OperatorData* source_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCall(CheckOperatorRegion(op, region, comm));

  PetscCall(CreateOperatorRegionData(op, region, op->num_components, source_data));
  if (CeedEnabled()) {
    PetscCall(GetCeedSourceOperatorRegionData(op, region, "ext_src", source_data));
  } else {  // petsc
    PetscCall(GetPetscSourceOperatorRegionData(op, region, op->petsc.external_sources, source_data));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Releases access to the operator's external source array data for a region
/// for which access was provided via @ref GetOperatorRegionalExternalSource. This
/// operation can cause data to be copied between memory spaces.
/// @param [in]  op the operator for which data access is released
/// @param [in]  region the region for which access to source data is released
/// @param [out] source_data the array data for which access is released
PetscErrorCode RestoreOperatorRegionalExternalSource(Operator* op, RDyRegion region, OperatorData* source_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCall(CheckOperatorRegion(op, region, comm));

  if (CeedEnabled()) {
    PetscCallCEED(RestoreCeedSourceOperatorRegionData(op, region, "ext_src", source_data));
  } else {
    PetscCallCEED(RestorePetscSourceOperatorRegionData(op, region, op->petsc.external_sources, source_data));
  }
  PetscCall(DestroyOperatorData(source_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

//------------------------------------------
// Regional Material Property Operator Data
//------------------------------------------

/// Provides read-write access to the operator's material properties array data
/// for a given region.
/// @param [in]  op the operator for which data access is provided
/// @param [in]  region the region for which access to material propety data is provided
/// @param [out] property_data the array data to which access is provided
PetscErrorCode GetOperatorRegionalMaterialProperties(Operator* op, RDyRegion region, OperatorData* property_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCall(CheckOperatorRegion(op, region, comm));

  PetscCall(CreateOperatorRegionData(op, region, NUM_MATERIAL_PROPERTIES, property_data));
  if (CeedEnabled()) {
    PetscCall(GetCeedSourceOperatorRegionData(op, region, "mat_props", property_data));
  } else {
    PetscCall(GetPetscSourceOperatorRegionData(op, region, op->petsc.material_properties, property_data));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Releases access to the operator's regional material properties array data
/// for which access was provided via @ref GetOperatorRegionalMaterialProperty.
/// This operation can cause data to be copied between memory spaces.
/// @param [in]  op the operator for which data access is released
/// @param [in]  region the region for which access to material propety data is released
/// @param [out] property_data the array data for which access is released
PetscErrorCode RestoreOperatorRegionalMaterialProperties(Operator* op, RDyRegion region, OperatorData* property_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));
  PetscCall(CheckOperatorRegion(op, region, comm));

  if (CeedEnabled()) {
    PetscCall(RestoreCeedSourceOperatorRegionData(op, region, "mat_props", property_data));
  } else {
    PetscCall(RestorePetscSourceOperatorRegionData(op, region, op->petsc.material_properties, property_data));
  }
  PetscCall(DestroyOperatorData(property_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

//--------------------------------------
// Domain (Cell-Centered) Operator Data
//--------------------------------------

static PetscErrorCode CreateOperatorDomainData(Operator* op, PetscInt num_comp, OperatorData* data) {
  PetscFunctionBegin;
  data->num_components = num_comp;
  PetscCall(PetscCalloc1(num_comp, &data->values));
  for (PetscInt c = 0; c < num_comp; ++c) {
    PetscCall(PetscCalloc1(op->mesh->num_owned_cells, &data->values[c]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode GetCeedSourceOperatorDomainData(Operator* op, const char* field_name, OperatorData* domain_data) {
  PetscFunctionBegin;

  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &sub_ops));
  CeedOperator source_op = sub_ops[0];

  // fetch the relevant vector
  CeedOperatorField field;
  PetscCallCEED(CeedOperatorGetFieldByName(source_op, field_name, &field));
  CeedVector vec;
  PetscCallCEED(CeedOperatorFieldGetVector(field, &vec));

  // copy out operator data
  PetscInt num_comp = domain_data->num_components;
  PetscCallCEED(CeedVectorGetArray(vec, CEED_MEM_HOST, &domain_data->array_pointer));
  CeedScalar(*values)[num_comp];
  *((CeedScalar**)&values) = domain_data->array_pointer;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt i = 0; i < op->mesh->num_owned_cells; ++i) {
      domain_data->values[c][i] = values[i][c];
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RestoreCeedSourceOperatorDomainData(Operator* op, const char* field_name, OperatorData* domain_data) {
  PetscFunctionBegin;

  CeedOperator* sub_ops;
  PetscCallCEED(CeedOperatorCompositeGetSubList(op->ceed.source, &sub_ops));
  CeedOperator source_op = sub_ops[0];

  // copy the data into place
  PetscInt num_comp = domain_data->num_components;
  CeedScalar(*values)[num_comp];
  *((CeedScalar**)&values) = domain_data->array_pointer;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt i = 0; i < op->mesh->num_owned_cells; ++i) {
      values[i][c] = domain_data->values[c][i];
    }
  }

  // release the array
  CeedOperatorField field;
  PetscCallCEED(CeedOperatorGetFieldByName(source_op, field_name, &field));
  CeedVector vec;
  PetscCallCEED(CeedOperatorFieldGetVector(field, &vec));
  PetscCallCEED(CeedVectorRestoreArray(vec, &domain_data->array_pointer));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode GetPetscSourceOperatorDomainData(Operator* op, Vec vec, OperatorData* domain_data) {
  PetscFunctionBegin;

  PetscReal* data;
  PetscCall(VecGetArray(vec, &data));
  PetscInt num_comp = domain_data->num_components;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt i = 0; i < op->mesh->num_owned_cells; ++i) {
      domain_data->values[c][i] = data[num_comp * i + c];
    }
  }
  domain_data->array_pointer = data;

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RestorePetscSourceOperatorDomainData(Operator* op, Vec vec, OperatorData* domain_data) {
  PetscFunctionBegin;

  PetscInt   num_comp = domain_data->num_components;
  PetscReal* data     = domain_data->array_pointer;
  for (PetscInt c = 0; c < num_comp; ++c) {
    for (PetscInt i = 0; i < op->mesh->num_owned_cells; ++i) {
      data[num_comp * i + c] = domain_data->values[c][i];
    }
  }
  PetscCall(VecRestoreArray(vec, &data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Provides read-write access to the operator's external source array data for
/// the entire domain.
/// @param [in]  op the operator for which data access is provided
/// @param [out] source_data the array data to which access is provided
PetscErrorCode GetOperatorDomainExternalSource(Operator* op, OperatorData* source_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));

  PetscCall(CreateOperatorDomainData(op, op->num_components, source_data));
  if (CeedEnabled()) {
    PetscCall(GetCeedSourceOperatorDomainData(op, "ext_src", source_data));
  } else {  // petsc
    PetscCall(GetPetscSourceOperatorDomainData(op, op->petsc.external_sources, source_data));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Releases access to the operator's external source array data for the entire
/// domain for which access was provided via @ref GetOperatorDomainExternalSource.
/// This operation can cause data to be copied between memory spaces.
/// @param [in]  op the operator for which data access is released
/// @param [out] source_data the array data for which access is released
PetscErrorCode RestoreOperatorDomainExternalSource(Operator* op, OperatorData* source_data) {
  PetscFunctionBegin;

  MPI_Comm comm;
  PetscCall(PetscObjectGetComm((PetscObject)op->dm, &comm));

  if (CeedEnabled()) {
    PetscCallCEED(RestoreCeedSourceOperatorDomainData(op, "ext_src", source_data));
  } else {
    PetscCallCEED(RestorePetscSourceOperatorDomainData(op, op->petsc.external_sources, source_data));
  }
  PetscCall(DestroyOperatorData(source_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Provides read-write access to the operator's material properties array data,
/// in which each component is a material property.
/// @param [in]  op the operator for which data access is provided
/// @param [out] property_data the array data to which access is provided
PetscErrorCode GetOperatorDomainMaterialProperties(Operator* op, OperatorData* property_data) {
  PetscFunctionBegin;

  PetscCall(CreateOperatorDomainData(op, NUM_MATERIAL_PROPERTIES, property_data));
  if (CeedEnabled()) {
    PetscCallCEED(GetCeedSourceOperatorDomainData(op, "mat_props", property_data));
  } else {
    PetscCall(GetPetscSourceOperatorDomainData(op, op->petsc.material_properties, property_data));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Releases access to the operator's material properties array data
/// for which access was provided via @ref GetOperatorDomainMaterialProperty.
/// This operation can cause data to be copied between memory spaces.
/// @param [in]  op the operator for which data access is released
/// @param [out] property_data the array data for which access is released
PetscErrorCode RestoreOperatorDomainMaterialProperties(Operator* op, OperatorData* property_data) {
  PetscFunctionBegin;

  if (CeedEnabled()) {
    PetscCall(RestoreCeedSourceOperatorDomainData(op, "mat_props", property_data));
  } else {
    PetscCall(RestorePetscSourceOperatorDomainData(op, op->petsc.material_properties, property_data));
  }
  PetscCall(DestroyOperatorData(property_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop
