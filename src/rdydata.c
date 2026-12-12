#include <private/rdycoreimpl.h>
#include <private/rdyoperatorimpl.h>
#include <private/rdysweimpl.h>
#include <rdycore.h>

PetscErrorCode RDyGetNumGlobalCells(RDy rdy, PetscInt *num_cells_global) {
  PetscFunctionBegin;
  *num_cells_global = rdy->mesh.num_cells_global;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetNumOwnedCells(RDy rdy, PetscInt *num_cells) {
  PetscFunctionBegin;
  *num_cells = rdy->mesh.num_owned_cells;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// The cells this rank holds, ghosts included. Subtracting the owned count
/// gives the halo, which is the cheap proxy for a partition's edge cut.
PetscErrorCode RDyGetNumLocalCells(RDy rdy, PetscInt *num_cells) {
  PetscFunctionBegin;
  *num_cells = rdy->mesh.num_cells;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetNumBoundaryConditions(RDy rdy, PetscInt *num_bnd_conds) {
  PetscFunctionBegin;
  *num_bnd_conds = rdy->num_boundaries;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckBoundaryConditionIndex(RDy rdy, const PetscInt boundary_index) {
  PetscFunctionBegin;
  PetscCheck(boundary_index < rdy->num_boundaries, rdy->comm, PETSC_ERR_USER,
             "Boundary condition index (%" PetscInt_FMT ") exceeds the max number of boundary conditions (%" PetscInt_FMT ")", boundary_index,
             rdy->num_boundaries);
  PetscCheck(boundary_index >= 0, rdy->comm, PETSC_ERR_USER, "Boundary condition index (%" PetscInt_FMT ") cannot be less than zero.",
             boundary_index);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckBoundaryNumEdges(RDy rdy, const PetscInt boundary_index, const PetscInt num_edges) {
  PetscFunctionBegin;

  RDyBoundary boundary = rdy->boundaries[boundary_index];

  PetscCheck(boundary.num_edges == num_edges, rdy->comm, PETSC_ERR_USER,
             "The given number of edges (%" PetscInt_FMT ") for boundary with index %" PetscInt_FMT " is incorrect (should be %" PetscInt_FMT ")",
             num_edges, boundary_index, boundary.num_edges);

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckRegionIndex(RDy rdy, const PetscInt region_index) {
  PetscFunctionBegin;
  PetscCheck(region_index < rdy->num_regions, rdy->comm, PETSC_ERR_USER,
             "Region index (%" PetscInt_FMT ") exceeds the max number of regions (%" PetscInt_FMT ")", region_index, rdy->num_regions);
  PetscCheck(region_index >= 0, rdy->comm, PETSC_ERR_USER, "Region index (%" PetscInt_FMT ") cannot be less than zero.", region_index);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckNumOwnedCells(RDy rdy, const PetscInt size) {
  PetscFunctionBegin;
  PetscAssert(rdy->mesh.num_owned_cells == size, PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ, "The size of array is not equal to the number of owned cells");
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetNumBoundaryEdges(RDy rdy, const PetscInt boundary_index, PetscInt *num_edges) {
  PetscFunctionBegin;
  PetscCall(CheckBoundaryConditionIndex(rdy, boundary_index));
  RDyBoundary *boundary = &rdy->boundaries[boundary_index];
  *num_edges            = boundary->num_edges;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryConditionFlowType(RDy rdy, const PetscInt boundary_index, PetscInt *bc_type) {
  PetscFunctionBegin;
  PetscCall(CheckBoundaryConditionIndex(rdy, boundary_index));
  RDyCondition *boundary_cond = &rdy->boundary_conditions[boundary_index];
  *bc_type                    = boundary_cond->flow->type;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckBoundaryParameters(RDy rdy, const PetscInt boundary_index, PetscInt num_edges) {
  PetscFunctionBegin;
  PetscCall(CheckBoundaryConditionIndex(rdy, boundary_index));

  RDyBoundary boundary = rdy->boundaries[boundary_index];
  PetscCheck(boundary.num_edges == num_edges, rdy->comm, PETSC_ERR_USER,
             "The given number of edges (%" PetscInt_FMT ") for boundary with index %" PetscInt_FMT " is incorrect (should be %" PetscInt_FMT ")",
             num_edges, boundary_index, boundary.num_edges);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// sets Dirichlet boundary values using the data in the strided array values[num_edges * ndof]
PetscErrorCode RDySetFlowDirichletBoundaryValues(RDy rdy, const PetscInt boundary_index, const PetscInt num_edges, const PetscInt ndof,
                                                 PetscReal *values) {
  PetscFunctionBegin;

  PetscCall(CheckBoundaryParameters(rdy, boundary_index, num_edges));

  PetscCheck(ndof == 3, rdy->comm, PETSC_ERR_USER, "The number of DOFs (%" PetscInt_FMT ") for the boundary condition need to be three.", ndof);

  RDyBoundary  boundary      = rdy->boundaries[boundary_index];
  RDyCondition boundary_cond = rdy->boundary_conditions[boundary_index];
  PetscCheck(boundary_cond.flow->type == CONDITION_DIRICHLET, rdy->comm, PETSC_ERR_USER,
             "Trying to set dirichlet values for boundary with index %" PetscInt_FMT ", but it has a different type (%u)", boundary_index,
             boundary_cond.flow->type);

  PetscInt comp_offset = 0;
  PetscCall(SetOperatorBoundaryValues(rdy->operator, boundary, comp_offset, ndof, num_edges, values));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetSedimentDirichletBoundaryValues(RDy rdy, const PetscInt boundary_index, const PetscInt num_edges, const PetscInt num_classes,
                                                     PetscReal *values) {
  PetscFunctionBegin;

  PetscCheck(num_classes == rdy->config.physics.sediment.num_classes, rdy->comm, PETSC_ERR_USER,
             "Mismatch in number of sediment classes (%" PetscInt_FMT ", should be %" PetscInt_FMT ")", num_classes,
             rdy->config.physics.sediment.num_classes);

  PetscCall(CheckBoundaryParameters(rdy, boundary_index, num_edges));

  RDyBoundary  boundary      = rdy->boundaries[boundary_index];
  RDyCondition boundary_cond = rdy->boundary_conditions[boundary_index];
  PetscCheck(boundary_cond.sediment->type == CONDITION_DIRICHLET, rdy->comm, PETSC_ERR_USER,
             "Trying to set dirichlet values for sediment on boundary %" PetscInt_FMT ", but it has a different type (%u)", boundary_index,
             boundary_cond.sediment->type);

  PetscInt comp_offset = 3;
  PetscCheck(rdy->config.physics.flow.mode == FLOW_SWE, PETSC_COMM_WORLD, PETSC_ERR_USER, "Extend the code to set offset correctly");
  PetscCall(SetOperatorBoundaryValues(rdy->operator, boundary, comp_offset, num_classes, num_edges, values));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetSalinityDirichletBoundaryValues(RDy rdy, const PetscInt boundary_index, const PetscInt num_edges, PetscReal *values) {
  PetscFunctionBegin;

  PetscCheck(rdy->config.physics.salinity, rdy->comm, PETSC_ERR_USER, "Trying to set salinity dirichlet values, but salinity is disabled");
  PetscCall(CheckBoundaryParameters(rdy, boundary_index, num_edges));

  RDyBoundary  boundary      = rdy->boundaries[boundary_index];
  RDyCondition boundary_cond = rdy->boundary_conditions[boundary_index];
  PetscCheck(boundary_cond.salinity->type == CONDITION_DIRICHLET, rdy->comm, PETSC_ERR_USER,
             "Trying to set dirichlet values for salinity on boundary %" PetscInt_FMT ", but it has a different type (%u)", boundary_index,
             boundary_cond.salinity->type);

  PetscInt num_classes = rdy->config.physics.sediment.num_classes;
  PetscInt comp_offset = 3 + num_classes;
  PetscCheck(rdy->config.physics.flow.mode == FLOW_SWE, PETSC_COMM_WORLD, PETSC_ERR_USER, "Extend the code to set offset correctly");
  PetscCall(SetOperatorBoundaryValues(rdy->operator, boundary, comp_offset, 1, num_edges, values));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetTemperatureDirichletBoundaryValues(RDy rdy, const PetscInt boundary_index, const PetscInt num_edges, PetscReal *values) {
  PetscFunctionBegin;

  PetscCheck(rdy->config.physics.heat, rdy->comm, PETSC_ERR_USER, "Trying to set temperature dirichlet values, but heat transfer is disabled");
  PetscCall(CheckBoundaryParameters(rdy, boundary_index, num_edges));

  RDyBoundary  boundary      = rdy->boundaries[boundary_index];
  RDyCondition boundary_cond = rdy->boundary_conditions[boundary_index];
  PetscCheck(boundary_cond.temperature->type == CONDITION_DIRICHLET, rdy->comm, PETSC_ERR_USER,
             "Trying to set dirichlet values for temperature on boundary %" PetscInt_FMT ", but it has a different type (%u)", boundary_index,
             boundary_cond.temperature->type);

  PetscInt num_classes = rdy->config.physics.sediment.num_classes;
  PetscInt comp_offset = 3 + num_classes + (rdy->config.physics.salinity ? 1 : 0);
  PetscCheck(rdy->config.physics.flow.mode == FLOW_SWE, PETSC_COMM_WORLD, PETSC_ERR_USER, "Extend the code to set offset correctly");
  PetscCall(SetOperatorBoundaryValues(rdy->operator, boundary, comp_offset, 1, num_edges, values));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RDyGetPrognosticVariableOfOwnedCell(RDy rdy, PetscInt idof, PetscReal *values) {
  PetscFunctionBegin;

  PetscReal *u;
  PetscCall(VecGetArrayRead(rdy->u_global, (const PetscReal **)&u));
  for (PetscInt i = 0; i < rdy->mesh.num_owned_cells; ++i) {
    values[i] = u[3 * i + idof];
  }
  PetscCall(VecRestoreArrayRead(rdy->u_global, (const PetscReal **)&u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The following functions retrieve single-component solution data on local
// cells, placing them into the values array (of length size)

PetscErrorCode RDyGetOwnedCellHeights(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(CheckNumOwnedCells(rdy, size));
  PetscCall(RDyGetPrognosticVariableOfOwnedCell(rdy, 0, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellXMomenta(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(CheckNumOwnedCells(rdy, size));
  PetscCall(RDyGetPrognosticVariableOfOwnedCell(rdy, 1, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellYMomenta(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(CheckNumOwnedCells(rdy, size));
  PetscCall(RDyGetPrognosticVariableOfOwnedCell(rdy, 2, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// given a region ID, find its index in the array storing information about regions
/// @brief Fails if no region in the configuration carries this ID.
///
/// A rank holds only some of the domain's regions, so the lookup below is
/// allowed to come back empty and the caller skips. An ID that no region
/// anywhere declares is a different thing: it means the caller passed
/// something that is not a region ID at all, and used to be indistinguishable
/// from "not on this rank" -- silence, and no source term.
static PetscErrorCode CheckRegionIDIsDeclared(RDy rdy, PetscInt region_id) {
  PetscFunctionBegin;
  for (PetscInt r = 0; r < rdy->config.num_regions; ++r) {
    if (rdy->config.regions[r].grid_region_id == region_id) PetscFunctionReturn(PETSC_SUCCESS);
  }
  SETERRQ(rdy->comm, PETSC_ERR_ARG_OUTOFRANGE,
          "No region has ID %" PetscInt_FMT ". Regional sources are addressed by a region's grid_region_id, not by its position in any list.",
          region_id);
}

static PetscErrorCode GetRegionIndexFromID(RDy rdy, PetscInt region_id, PetscInt *region_idx) {
  PetscFunctionBegin;

  // initialize it to zero
  *region_idx = -1;

  for (PetscInt r = 0; r < rdy->num_regions; ++r) {
    RDyRegion *region = &rdy->regions[r];
    if (region->id == region_id) {
      *region_idx = r;
      break;
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetRegionalSourceComponent(RDy rdy, const PetscInt region_id, PetscInt component, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;

  PetscCall(CheckRegionIDIsDeclared(rdy, region_id));
  PetscInt region_idx;
  PetscCall(GetRegionIndexFromID(rdy, region_id, &region_idx));

  if (region_idx > -1) {
    RDyRegion region = rdy->regions[region_idx];
    PetscCheck(size == region.num_owned_cells, rdy->comm, PETSC_ERR_USER,
               "Wrong size (%" PetscInt_FMT ") for owned cells in region %" PetscInt_FMT " (%" PetscInt_FMT ")", size, region_idx,
               region.num_owned_cells);

    if (region.num_owned_cells) {
      OperatorData source_data;
      PetscCall(GetOperatorRegionalExternalSource(rdy->operator, region, &source_data));
      for (PetscInt c = 0; c < region.num_owned_cells; ++c) {
        source_data.values[component][c] = values[c];
      }
      PetscCall(RestoreOperatorRegionalExternalSource(rdy->operator, region, &source_data));
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external water source term on the region with the given ID to
/// the values in the given array (whose length is equal to the number of owned
/// cells in that region).
PetscErrorCode RDySetRegionalWaterSource(RDy rdy, const PetscInt region_id, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetRegionalSourceComponent(rdy, region_id, 0, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external x-momentum term on the region with the given ID to
/// the values in the given array (whose length is equal to the number of owned
/// cells in that region).
PetscErrorCode RDySetRegionalXMomentumSource(RDy rdy, const PetscInt region_id, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetRegionalSourceComponent(rdy, region_id, 1, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external y-momentum term on the region with the given ID to
/// the values in the given array (whose length is equal to the number of owned
/// cells in that region).
PetscErrorCode RDySetRegionalYMomentumSource(RDy rdy, const PetscInt region_id, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetRegionalSourceComponent(rdy, region_id, 2, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetRegionalSedimentSource(RDy rdy, const PetscInt region_id, PetscInt sediment_class, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetRegionalSourceComponent(rdy, region_id, 3 + sediment_class, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetHomogeneousRegionalSourceComponent(RDy rdy, const PetscInt region_id, PetscInt component, PetscReal value) {
  PetscFunctionBegin;
  PetscCall(CheckRegionIDIsDeclared(rdy, region_id));

  PetscInt region_idx;
  PetscCall(GetRegionIndexFromID(rdy, region_id, &region_idx));

  if (region_idx > -1) {
    RDyRegion region = rdy->regions[region_idx];
    if (region.num_owned_cells) {
      OperatorData source_data;
      PetscCall(GetOperatorRegionalExternalSource(rdy->operator, region, &source_data));
      for (PetscInt c = 0; c < region.num_owned_cells; ++c) {
        source_data.values[component][c] = value;
      }
      PetscCall(RestoreOperatorRegionalExternalSource(rdy->operator, region, &source_data));
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external water source term on the region with the given ID to
/// the single (homogeneous) value.
PetscErrorCode RDySetHomogeneousRegionalWaterSource(RDy rdy, const PetscInt region_id, PetscReal value) {
  PetscFunctionBegin;
  PetscCall(SetHomogeneousRegionalSourceComponent(rdy, region_id, 0, value));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external x-momentum source term on the region with the given ID
/// to the single (homogeneous) value.
PetscErrorCode RDySetHomogeneousRegionalXMomentumSource(RDy rdy, const PetscInt region_id, PetscReal value) {
  PetscFunctionBegin;
  PetscCall(SetHomogeneousRegionalSourceComponent(rdy, region_id, 1, value));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external y-momentum source term on the region with the given ID
/// to the single (homogeneous) value.
PetscErrorCode RDySetHomogeneousRegionalYMomentumSource(RDy rdy, const PetscInt region_id, PetscReal value) {
  PetscFunctionBegin;
  PetscCall(SetHomogeneousRegionalSourceComponent(rdy, region_id, 2, value));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetDomainSourceComponent(RDy rdy, PetscInt component, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCheck(size == rdy->mesh.num_owned_cells, rdy->comm, PETSC_ERR_USER,
             "Wrong size (%" PetscInt_FMT ") for owned cells in domain (%" PetscInt_FMT ")", size, rdy->mesh.num_owned_cells);
  OperatorData source_data;
  PetscCall(GetOperatorDomainExternalSource(rdy->operator, &source_data));
  for (PetscInt c = 0; c < rdy->mesh.num_owned_cells; ++c) {
    source_data.values[component][c] = values[c];
  }
  PetscCall(RestoreOperatorDomainExternalSource(rdy->operator, &source_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external water source term on the entire domain to the values in
/// the given array (whose length is equal to the number of owned cells in the
/// domain).
PetscErrorCode RDySetDomainWaterSource(RDy rdy, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetDomainSourceComponent(rdy, 0, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external x-momentum term on the entire domain to the values in the
/// given array (whose length is equal to the number of owned cells in the
/// domain).
PetscErrorCode RDySetDomainXMomentumSource(RDy rdy, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetDomainSourceComponent(rdy, 1, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Sets the external y-momentum term on the entire domain to the values in the
/// given array (whose length is equal to the number of owned cells in the
/// domain).
PetscErrorCode RDySetDomainYMomentumSource(RDy rdy, PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(SetDomainSourceComponent(rdy, 2, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellXCentroids(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(RDyMeshGetOwnedCellXCentroids(&rdy->mesh, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellYCentroids(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(RDyMeshGetOwnedCellYCentroids(&rdy->mesh, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellZCentroids(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(RDyMeshGetOwnedCellZCentroids(&rdy->mesh, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellAreas(RDy rdy, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscCall(RDyMeshGetOwnedCellAreas(&rdy->mesh, size, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Returns the water the domain holds, sum(h * area) over owned cells, reduced
/// over every rank. A closed domain's volume moves only by what its sources add
/// and what crosses its boundaries, which is what makes this worth asserting on.
/// @param [in]  rdy    the RDycore simulator
/// @param [out] volume the global water volume (m^3), valid on every rank
PetscErrorCode RDyGetTotalWaterVolume(RDy rdy, PetscReal *volume) {
  PetscFunctionBegin;

  PetscInt   n = rdy->mesh.num_owned_cells;
  PetscReal *h, *area;
  PetscCall(PetscCalloc2(n, &h, n, &area));
  PetscCall(RDyMeshGetOwnedCellAreas(&rdy->mesh, n, area));
  PetscCall(RDyGetOwnedCellHeights(rdy, n, h));

  PetscReal local = 0.0;
  for (PetscInt c = 0; c < n; ++c) local += h[c] * area[c];
  PetscCall(PetscFree2(h, area));
  PetscCallMPI(MPI_Allreduce(&local, volume, 1, MPIU_REAL, MPI_SUM, rdy->comm));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Prints a deterministic, rank-invariant summary of the current state:
/// step index, simulation time, global cell count, total water volume, and
/// area-weighted L1, L2 and Linf norms of (h, hu, hv).
PetscErrorCode RDyPrintStateSummary(RDy rdy) {
  PetscFunctionBegin;

  PetscInt    step = 0, ncells_global = 0, n = rdy->mesh.num_owned_cells;
  RDyTimeUnit time_unit;
  PetscReal   time = 0.0;
  PetscCall(RDyGetStep(rdy, &step));
  PetscCall(RDyGetTimeUnit(rdy, &time_unit));
  PetscCall(RDyGetTime(rdy, time_unit, &time));
  PetscCall(RDyGetNumGlobalCells(rdy, &ncells_global));

  PetscReal *h, *hu, *hv, *area;
  PetscCall(PetscCalloc4(n, &h, n, &hu, n, &hv, n, &area));
  PetscCall(RDyMeshGetOwnedCellAreas(&rdy->mesh, n, area));
  PetscCall(RDyGetOwnedCellHeights(rdy, n, h));
  PetscCall(RDyGetOwnedCellXMomenta(rdy, n, hu));
  PetscCall(RDyGetOwnedCellYMomenta(rdy, n, hv));

  PetscReal local_sums[7] = {0.0}, global_sums[7] = {0.0};
  PetscReal local_max[3] = {0.0}, global_max[3] = {0.0};
  for (PetscInt c = 0; c < n; ++c) {
    PetscReal a  = area[c];
    PetscReal vc = h[c], uxc = hu[c], uyc = hv[c];
    local_sums[0] += vc * a;
    local_sums[1] += PetscAbsReal(vc) * a;
    local_sums[2] += vc * vc * a;
    local_sums[3] += PetscAbsReal(uxc) * a;
    local_sums[4] += uxc * uxc * a;
    local_sums[5] += PetscAbsReal(uyc) * a;
    local_sums[6] += uyc * uyc * a;
    local_max[0] = PetscMax(local_max[0], PetscAbsReal(vc));
    local_max[1] = PetscMax(local_max[1], PetscAbsReal(uxc));
    local_max[2] = PetscMax(local_max[2], PetscAbsReal(uyc));
  }
  PetscCall(PetscFree4(h, hu, hv, area));

  PetscCallMPI(MPI_Allreduce(local_sums, global_sums, 7, MPIU_REAL, MPI_SUM, rdy->comm));
  PetscCallMPI(MPI_Allreduce(local_max, global_max, 3, MPIU_REAL, MPI_MAX, rdy->comm));

  PetscCall(PetscPrintf(rdy->comm, "RDy summary: step=%" PetscInt_FMT " t=%.6g cells=%" PetscInt_FMT " volume=%.12g\n", step, (double)time,
                        ncells_global, (double)global_sums[0]));
  PetscCall(PetscPrintf(rdy->comm, "  h : L1=%.8e L2=%.8e Linf=%.8e\n", (double)global_sums[1], (double)PetscSqrtReal(global_sums[2]),
                        (double)global_max[0]));
  PetscCall(PetscPrintf(rdy->comm, "  hu: L1=%.8e L2=%.8e Linf=%.8e\n", (double)global_sums[3], (double)PetscSqrtReal(global_sums[4]),
                        (double)global_max[1]));
  PetscCall(PetscPrintf(rdy->comm, "  hv: L1=%.8e L2=%.8e Linf=%.8e\n", (double)global_sums[5], (double)PetscSqrtReal(global_sums[6]),
                        (double)global_max[2]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Evaluates the exact 1D Stoker wet-bed Riemann solution (dam at x = x0 with
/// initial depths h_l > h_r on a flat frictionless bed) at the current
/// simulation time and compares the computed 2D solution against it:
///   - area-weighted L1 error in h and hu,
///   - physical Rankine-Hugoniot shock speed and downstream volume growth rate.
PetscErrorCode RDyVerifyStokerSolution(RDy rdy, PetscReal h_l, PetscReal h_r, PetscReal x0, PetscReal *l1_h_out, PetscReal *l1_hu_out,
                                       PetscReal *shock_speed_num_out, PetscReal *shock_speed_exact_out) {
  PetscFunctionBegin;
  PetscCheck(h_l > h_r && h_r > 0.0, rdy->comm, PETSC_ERR_ARG_OUTOFRANGE, "Stoker verification requires h_l > h_r > 0, got h_l=%g h_r=%g",
             (double)h_l, (double)h_r);

  const PetscReal g = 9.806;  // matches GRAVITY in src/swe/swe_types_petsc.h
  RDyTimeUnit     time_unit;
  PetscReal       time          = 0.0;
  PetscInt        ncells_global = 0;
  PetscCall(RDyGetTimeUnit(rdy, &time_unit));
  PetscCall(RDyGetTime(rdy, time_unit, &time));
  PetscCall(RDyGetNumGlobalCells(rdy, &ncells_global));
  PetscCheck(time > 0.0, rdy->comm, PETSC_ERR_ARG_WRONGSTATE, "Stoker verification requires simulation time t > 0, got t=%g", (double)time);

  // Solve for star-region depth h_m by bisection on the Riemann-invariant /
  // Rankine-Hugoniot jump relation:
  //   2 (sqrt(g h_l) - sqrt(g h_m)) = (h_m - h_r) sqrt(g (h_m + h_r) / (2 h_m h_r))
  PetscReal lo = h_r, hi = h_l;
  for (PetscInt it = 0; it < 200; ++it) {
    PetscReal mid         = 0.5 * (lo + hi);
    PetscReal rarefaction = 2.0 * (PetscSqrtReal(g * h_l) - PetscSqrtReal(g * mid));
    PetscReal shock       = (mid - h_r) * PetscSqrtReal(g * (mid + h_r) / (2.0 * mid * h_r));
    if (rarefaction - shock > 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  PetscReal h_m         = 0.5 * (lo + hi);
  PetscReal u_m         = 2.0 * (PetscSqrtReal(g * h_l) - PetscSqrtReal(g * h_m));
  PetscReal shock_speed = (h_m * u_m) / (h_m - h_r);
  PetscReal head        = -PetscSqrtReal(g * h_l);
  PetscReal tail        = u_m - PetscSqrtReal(g * h_m);

  PetscInt   n = rdy->mesh.num_owned_cells;
  PetscReal *h, *hu, *xc, *yc, *area;
  PetscCall(PetscCalloc5(n, &h, n, &hu, n, &xc, n, &yc, n, &area));
  PetscCall(RDyGetOwnedCellHeights(rdy, n, h));
  PetscCall(RDyGetOwnedCellXMomenta(rdy, n, hu));
  PetscCall(RDyGetOwnedCellXCentroids(rdy, n, xc));
  PetscCall(RDyGetOwnedCellYCentroids(rdy, n, yc));
  PetscCall(RDyMeshGetOwnedCellAreas(&rdy->mesh, n, area));

  // Accumulate L1 errors and downstream (x > x0) excess volume to measure the
  // numerical shock propagation speed / volume growth rate.
  PetscReal local_vals[4] = {0.0}, global_vals[4] = {0.0};
  PetscReal local_ymin = 1e30, local_ymax = -1e30;
  for (PetscInt c = 0; c < n; ++c) {
    PetscReal xi = (xc[c] - x0) / time;
    PetscReal h_ex, u_ex;
    if (xi <= head) {
      h_ex = h_l;
      u_ex = 0.0;
    } else if (xi < tail) {
      PetscReal c_fan = (2.0 * PetscSqrtReal(g * h_l) - xi) / 3.0;
      h_ex            = (c_fan * c_fan) / g;
      u_ex            = 2.0 * (PetscSqrtReal(g * h_l) + xi) / 3.0;
    } else if (xi <= shock_speed) {
      h_ex = h_m;
      u_ex = u_m;
    } else {
      h_ex = h_r;
      u_ex = 0.0;
    }
    PetscReal hu_ex = h_ex * u_ex;
    local_vals[0] += PetscAbsReal(h[c] - h_ex) * area[c];
    local_vals[1] += PetscAbsReal(hu[c] - hu_ex) * area[c];
    local_vals[2] += area[c];
    if (xc[c] > x0) {
      local_vals[3] += (h[c] - h_r) * area[c];
    }
    local_ymin = PetscMin(local_ymin, yc[c]);
    local_ymax = PetscMax(local_ymax, yc[c]);
  }
  PetscCall(PetscFree5(h, hu, xc, yc, area));

  PetscCallMPI(MPI_Allreduce(local_vals, global_vals, 4, MPIU_REAL, MPI_SUM, rdy->comm));
  PetscReal l1_h  = global_vals[0] / global_vals[2];
  PetscReal l1_hu = global_vals[1] / global_vals[2];

  // For the rectangular channel (total area = Lx * Ly, with x0 at the midpoint
  // so downstream area is 0.5 * total_area and downstream length is x0), the
  // channel width is Ly = total_area / (2 * x0). Across x = x0 the state is the
  // constant star state (h_m, u_m) whenever tail = u_m - c_m <= 0, so the
  // downstream excess volume is Ly * (h_m - h_r) * S * t.
  PetscReal ly              = global_vals[2] / (2.0 * x0);
  PetscReal shock_speed_num = global_vals[3] / (ly * (h_m - h_r) * time);
  PetscReal speed_rel_err   = PetscAbsReal(shock_speed_num - shock_speed) / shock_speed;

  PetscCall(PetscPrintf(rdy->comm, "RDy Stoker verification: t=%.6g cells=%" PetscInt_FMT "\n", (double)time, ncells_global));
  PetscCall(PetscPrintf(rdy->comm, "  star state  : h_m=%.8f u_m=%.8f shock_speed=%.8f m/s\n", (double)h_m, (double)u_m, (double)shock_speed));
  PetscCall(PetscPrintf(rdy->comm, "  L1 error    : h=%.6e m, hu=%.6e m^2/s\n", (double)l1_h, (double)l1_hu));
  PetscCall(PetscPrintf(rdy->comm, "  shock speed : numeric=%.6f m/s, exact=%.6f m/s, rel_err=%.3e\n", (double)shock_speed_num, (double)shock_speed,
                        (double)speed_rel_err));

  if (l1_h_out) *l1_h_out = l1_h;
  if (l1_hu_out) *l1_hu_out = l1_hu;
  if (shock_speed_num_out) *shock_speed_num_out = shock_speed_num;
  if (shock_speed_exact_out) *shock_speed_exact_out = shock_speed;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Runs end-of-simulation verification checks requested on the command line:
///   -rdy_summary                print state norms, cell count, and water volume
///   -stoker_check <hl,hr,x0>    compare against exact 1D Stoker Riemann solution
///   -stoker_h_l1_tol <tol>      gate on area-weighted L1 depth error (m)
///   -stoker_shock_speed_tol <t> gate on relative Rankine-Hugoniot shock speed error
///   -stoker_conv_levels <n>     run n uniform mesh refinements at constant CFL and verify L1 convergence order
///   -stoker_conv_min_rate <r>   minimum required L1 convergence order (default 0.75)
PetscErrorCode RDyRunVerificationFromOptions(RDy rdy) {
  PetscFunctionBegin;

  PetscBool summary       = PETSC_FALSE;
  PetscReal stoker[3]     = {2.0, 1.0, 25.0};
  PetscInt  nstoker       = 3;
  PetscBool stoker_set    = PETSC_FALSE;
  PetscReal h_l1_tol      = 0.0;
  PetscBool h_l1_tol_set  = PETSC_FALSE;
  PetscReal speed_tol     = 0.0;
  PetscBool speed_tol_set = PETSC_FALSE;
  PetscInt  conv_levels   = 0;
  PetscReal conv_min_rate = 0.70;

  PetscOptionsBegin(rdy->comm, NULL, "RDycore verification options", "");
  {
    PetscCall(PetscOptionsBool("-rdy_summary", "Print deterministic state summary (cell count, water volume, L1/L2/Linf norms)", "", summary,
                               &summary, NULL));
    PetscCall(PetscOptionsRealArray("-stoker_check", "Compare against exact 1D Stoker Riemann solution with parameters hl,hr,x0", "", stoker,
                                    &nstoker, &stoker_set));
    PetscCall(PetscOptionsReal("-stoker_h_l1_tol", "Maximum allowed L1 depth error (m) against the exact Stoker solution", "", h_l1_tol, &h_l1_tol,
                               &h_l1_tol_set));
    PetscCall(PetscOptionsReal("-stoker_shock_speed_tol", "Maximum allowed relative error in Rankine-Hugoniot shock propagation speed", "", speed_tol,
                               &speed_tol, &speed_tol_set));
    PetscCall(PetscOptionsInt("-stoker_conv_levels", "Number of additional uniform mesh refinements for Stoker L1 convergence study", "", conv_levels,
                              &conv_levels, NULL));
    PetscCall(PetscOptionsReal("-stoker_conv_min_rate", "Minimum required L1 spatial convergence rate for Stoker study", "", conv_min_rate,
                               &conv_min_rate, NULL));
  }
  PetscOptionsEnd();

  if (summary) PetscCall(RDyPrintStateSummary(rdy));

  if (stoker_set) {
    PetscCheck(nstoker == 3, rdy->comm, PETSC_ERR_USER, "-stoker_check requires 3 values hl,hr,x0, got %" PetscInt_FMT, nstoker);
    PetscReal l1_h = 0.0, l1_hu = 0.0, s_num = 0.0, s_ex = 0.0;
    PetscCall(RDyVerifyStokerSolution(rdy, stoker[0], stoker[1], stoker[2], &l1_h, &l1_hu, &s_num, &s_ex));
    if (h_l1_tol_set) {
      PetscCheck(l1_h <= h_l1_tol, rdy->comm, PETSC_ERR_NOT_CONVERGED, "Stoker L1 depth error %.6e m exceeds tolerance %.6e m", (double)l1_h,
                 (double)h_l1_tol);
    }
    if (speed_tol_set) {
      PetscReal rel = PetscAbsReal(s_num - s_ex) / s_ex;
      PetscCheck(rel <= speed_tol, rdy->comm, PETSC_ERR_NOT_CONVERGED,
                 "Stoker shock propagation speed relative error %.3e (numeric %.6f vs exact %.6f m/s) exceeds tolerance %.3e", (double)rel,
                 (double)s_num, (double)s_ex, (double)speed_tol);
    }

    if (conv_levels > 0) {
      PetscCheck(conv_levels <= 6, rdy->comm, PETSC_ERR_ARG_OUTOFRANGE, "-stoker_conv_levels %" PetscInt_FMT " exceeds max 6", conv_levels);
      PetscReal err_h[7] = {0.0}, err_hu[7] = {0.0}, s_rel[7] = {0.0}, log_h_scale[7] = {0.0}, log_eh[7] = {0.0}, log_ehu[7] = {0.0};
      PetscInt  ncells[7] = {0};

      PetscCall(RDyGetNumGlobalCells(rdy, &ncells[0]));
      err_h[0]       = l1_h;
      err_hu[0]      = l1_hu;
      s_rel[0]       = PetscAbsReal(s_num - s_ex) / s_ex;
      log_h_scale[0] = -0.5 * PetscLog10Real((PetscReal)ncells[0]);
      log_eh[0]      = PetscLog10Real(err_h[0]);
      log_ehu[0]     = PetscLog10Real(err_hu[0]);

      for (PetscInt lev = 1; lev <= conv_levels; ++lev) {
        char      ref_str[16], dt_str[64];
        PetscReal dt_fine = rdy->dt / (PetscReal)(1 << lev);
        snprintf(ref_str, sizeof(ref_str), "%" PetscInt_FMT, lev);
        snprintf(dt_str, sizeof(dt_str), "%.15g", (double)dt_fine);
        PetscCall(PetscOptionsSetValue(NULL, "-dm_refine", ref_str));
        PetscCall(PetscOptionsSetValue(NULL, "-dm_plex_transform_label_match_strata", "1"));
        PetscCall(PetscOptionsSetValue(NULL, "-dt", dt_str));

        RDy rdy_fine;
        PetscCall(RDyCreate(rdy->comm, rdy->config_file, &rdy_fine));
        PetscCall(RDySetup(rdy_fine));
        rdy_fine->config.output.enable = PETSC_FALSE;
        rdy_fine->config.logging.level = LOG_WARNING;
        rdy_fine->config.time.stop_n   = rdy->config.time.stop_n * (1 << lev);
        PetscCall(TSSetMaxSteps(rdy_fine->ts, rdy_fine->config.time.stop_n));

        while (!RDyFinished(rdy_fine)) {
          PetscCall(RDyAdvance(rdy_fine));
        }

        PetscReal sn = 0.0, se = 0.0;
        PetscCall(RDyGetNumGlobalCells(rdy_fine, &ncells[lev]));
        PetscCall(RDyVerifyStokerSolution(rdy_fine, stoker[0], stoker[1], stoker[2], &err_h[lev], &err_hu[lev], &sn, &se));
        s_rel[lev]       = PetscAbsReal(sn - se) / se;
        log_h_scale[lev] = -0.5 * PetscLog10Real((PetscReal)ncells[lev]);
        log_eh[lev]      = PetscLog10Real(err_h[lev]);
        log_ehu[lev]     = PetscLog10Real(err_hu[lev]);
        PetscCall(RDyDestroy(&rdy_fine));
      }

      PetscCall(PetscOptionsClearValue(NULL, "-dm_refine"));
      PetscCall(PetscOptionsClearValue(NULL, "-dm_plex_transform_label_match_strata"));
      PetscCall(PetscOptionsClearValue(NULL, "-dt"));

      PetscReal rate_h = 0.0, rate_hu = 0.0, intercept = 0.0;
      PetscCall(PetscLinearRegression(conv_levels + 1, log_h_scale, log_eh, &rate_h, &intercept));
      PetscCall(PetscLinearRegression(conv_levels + 1, log_h_scale, log_ehu, &rate_hu, &intercept));

      PetscCall(PetscPrintf(rdy->comm, "RDy Stoker convergence study (levels=%" PetscInt_FMT "):\n", conv_levels + 1));
      for (PetscInt lev = 0; lev <= conv_levels; ++lev) {
        if (lev == 0) {
          PetscCall(PetscPrintf(
              rdy->comm, "  level %" PetscInt_FMT ": cells=%-6" PetscInt_FMT " L1(h)=%.6e (rate  ---) L1(hu)=%.6e (rate  ---) shock_speed_err=%.3e\n",
              lev, ncells[lev], (double)err_h[lev], (double)err_hu[lev], (double)s_rel[lev]));
        } else {
          PetscReal denom = log_h_scale[lev - 1] - log_h_scale[lev];
          PetscReal ph    = (log_eh[lev - 1] - log_eh[lev]) / denom;
          PetscReal phu   = (log_ehu[lev - 1] - log_ehu[lev]) / denom;
          PetscCall(PetscPrintf(
              rdy->comm, "  level %" PetscInt_FMT ": cells=%-6" PetscInt_FMT " L1(h)=%.6e (rate %.2f) L1(hu)=%.6e (rate %.2f) shock_speed_err=%.3e\n",
              lev, ncells[lev], (double)err_h[lev], (double)ph, (double)err_hu[lev], (double)phu, (double)s_rel[lev]));
        }
      }
      PetscCall(PetscPrintf(rdy->comm, "  regression rates: L1(h)=%.2f, L1(hu)=%.2f (min_rate=%.2f)\n", (double)rate_h, (double)rate_hu,
                            (double)conv_min_rate));
      PetscCheck(rate_h >= conv_min_rate && rate_hu >= conv_min_rate, rdy->comm, PETSC_ERR_NOT_CONVERGED,
                 "Stoker L1 convergence rate (h=%.2f, hu=%.2f) below minimum required %.2f", (double)rate_h, (double)rate_hu, (double)conv_min_rate);
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetOwnedCellNaturalIDs(RDy rdy, const PetscInt size, PetscInt *values) {
  PetscFunctionBegin;

  PetscCall(CheckNumOwnedCells(rdy, size));

  RDyCells *cells = &rdy->mesh.cells;

  PetscInt count = 0;
  for (PetscInt icell = 0; icell < rdy->mesh.num_cells; ++icell) {
    if (cells->is_owned[icell]) {
      values[count++] = cells->natural_ids[icell];
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode RDyGetIDimCentroidOfBoundaryEdgeOrCell(RDy rdy, const PetscInt boundary_index, const PetscInt num_edges,
                                                             PetscBool data_for_edge, PetscInt idim, PetscReal *x) {
  PetscFunctionBegin;

  PetscCall(CheckBoundaryConditionIndex(rdy, boundary_index));
  PetscCall(CheckBoundaryNumEdges(rdy, boundary_index, num_edges));

  RDyBoundary boundary = rdy->boundaries[boundary_index];
  RDyEdges   *edges    = &rdy->mesh.edges;

  if (data_for_edge) {
    for (PetscInt e = 0; e < boundary.num_edges; ++e) {
      PetscInt iedge = boundary.edge_ids[e];
      x[e]           = edges->centroids[iedge].X[idim];
    }
  } else {
    RDyCells *cells = &rdy->mesh.cells;
    for (PetscInt e = 0; e < boundary.num_edges; ++e) {
      PetscInt iedge = boundary.edge_ids[e];
      PetscInt icell = edges->cell_ids[2 * iedge];
      x[e]           = cells->centroids[icell].X[idim];
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryID(RDy rdy, const PetscInt boundary_index, PetscInt *id) {
  PetscFunctionBegin;
  PetscCall(CheckBoundaryConditionIndex(rdy, boundary_index));
  *id = rdy->boundaries[boundary_index].id;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryEdgeXCentroids(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscBool data_for_edge = PETSC_TRUE;
  PetscInt  idim          = 0;  // x-dim
  PetscCall(RDyGetIDimCentroidOfBoundaryEdgeOrCell(rdy, boundary_index, size, data_for_edge, idim, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryEdgeYCentroids(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscBool data_for_edge = PETSC_TRUE;
  PetscInt  idim          = 1;  // y-dim
  PetscCall(RDyGetIDimCentroidOfBoundaryEdgeOrCell(rdy, boundary_index, size, data_for_edge, idim, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryEdgeZCentroids(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscBool data_for_edge = PETSC_TRUE;
  PetscInt  idim          = 2;  // z-dim
  PetscCall(RDyGetIDimCentroidOfBoundaryEdgeOrCell(rdy, boundary_index, size, data_for_edge, idim, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryCellXCentroids(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscBool data_for_edge = PETSC_FALSE;
  PetscInt  idim          = 0;  // x-dim
  PetscCall(RDyGetIDimCentroidOfBoundaryEdgeOrCell(rdy, boundary_index, size, data_for_edge, idim, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryCellYCentroids(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscBool data_for_edge = PETSC_FALSE;
  PetscInt  idim          = 1;  // y-dim
  PetscCall(RDyGetIDimCentroidOfBoundaryEdgeOrCell(rdy, boundary_index, size, data_for_edge, idim, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryCellZCentroids(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscReal *values) {
  PetscFunctionBegin;
  PetscBool data_for_edge = PETSC_FALSE;
  PetscInt  idim          = 2;  // z-dim
  PetscCall(RDyGetIDimCentroidOfBoundaryEdgeOrCell(rdy, boundary_index, size, data_for_edge, idim, values));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyGetBoundaryCellNaturalIDs(RDy rdy, const PetscInt boundary_index, const PetscInt size, PetscInt *values) {
  PetscFunctionBegin;
  PetscCall(CheckBoundaryConditionIndex(rdy, boundary_index));
  PetscCall(CheckBoundaryNumEdges(rdy, boundary_index, size));

  RDyBoundary boundary = rdy->boundaries[boundary_index];
  RDyCells   *cells    = &rdy->mesh.cells;
  RDyEdges   *edges    = &rdy->mesh.edges;

  for (PetscInt e = 0; e < boundary.num_edges; ++e) {
    PetscInt iedge = boundary.edge_ids[e];
    PetscInt icell = edges->cell_ids[2 * iedge];
    values[e]      = cells->natural_ids[icell];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetRegionalManningsN(RDy rdy, const PetscInt region_index, const PetscInt size, PetscReal *n_values) {
  PetscFunctionBegin;

  PetscCall(CheckRegionIndex(rdy, region_index));
  RDyRegion region = rdy->regions[region_index];
  PetscCheck(size == region.num_owned_cells, rdy->comm, PETSC_ERR_USER,
             "Wrong size (%" PetscInt_FMT ") for owned cells in region %" PetscInt_FMT " (%" PetscInt_FMT ")", size, region_index,
             region.num_owned_cells);

  OperatorData property_data;
  PetscCall(GetOperatorRegionalMaterialProperties(rdy->operator, region, &property_data));
  for (PetscInt c = 0; c < region.num_owned_cells; ++c) {
    property_data.values[MATERIAL_PROPERTY_MANNINGS][c] = n_values[c];
  }
  PetscCall(RestoreOperatorRegionalMaterialProperties(rdy->operator, region, &property_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetDomainManningsN(RDy rdy, const PetscInt size, PetscReal *n_values) {
  PetscFunctionBegin;

  PetscCheck(size == rdy->mesh.num_owned_cells, rdy->comm, PETSC_ERR_USER,
             "Wrong size (%" PetscInt_FMT ") for owned cells in domain (%" PetscInt_FMT ")", size, rdy->mesh.num_owned_cells);

  OperatorData property_data;
  PetscCall(GetOperatorDomainMaterialProperties(rdy->operator, &property_data));
  for (PetscInt c = 0; c < rdy->mesh.num_owned_cells; ++c) {
    property_data.values[MATERIAL_PROPERTY_MANNINGS][c] = n_values[c];
  }
  PetscCall(RestoreOperatorDomainMaterialProperties(rdy->operator, &property_data));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDySetInitialConditions(RDy rdy, Vec ic) {
  PetscFunctionBegin;
  PetscCall(VecCopy(ic, rdy->u_global));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyCreatePrognosticVec(RDy rdy, Vec *prog_vec) {
  PetscFunctionBegin;
  PetscCall(VecDuplicate(rdy->u_global, prog_vec));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyCreateOneDOFGlobalVec(RDy rdy, Vec *global) {
  PetscFunctionBegin;
  PetscCall(DMCreateGlobalVector(rdy->dm_1dof, global));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyWriteOneDOFGlobalVecToBinaryFile(RDy rdy, const char filename[], Vec *global) {
  PetscFunctionBegin;

  // create a naturally-ordered vector with a stride equal to the number of
  Vec natural;
  PetscCall(DMPlexCreateNaturalVector(rdy->dm_1dof, &natural));

  // scatter global-to-natural
  PetscCall(DMPlexGlobalToNaturalBegin(rdy->dm_1dof, *global, natural));
  PetscCall(DMPlexGlobalToNaturalEnd(rdy->dm_1dof, *global, natural));

  // write the data to file
  PetscViewer viewer;
  PetscCall(PetscViewerBinaryOpen(rdy->comm, filename, FILE_MODE_WRITE, &viewer));
  PetscCall(VecView(natural, viewer));

  // free up memory
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(VecDestroy(&natural));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// reads data for a single DOF from a binary file into a global Vec
PetscErrorCode RDyReadOneDOFGlobalVecFromBinaryFile(RDy rdy, const char filename[], Vec *global) {
  PetscFunctionBegin;

  PetscViewer viewer;
  PetscCall(PetscViewerBinaryOpen(rdy->comm, filename, FILE_MODE_READ, &viewer));

  // create a naturally-ordered vector with a stride equal to the number of
  Vec natural;

  PetscCall(DMPlexCreateNaturalVector(rdy->dm_1dof, &natural));
  PetscCall(DMCreateGlobalVector(rdy->dm_1dof, global));

  // load the properties into the vector and copy them into place
  PetscCall(VecLoad(natural, viewer));
  PetscCall(PetscViewerDestroy(&viewer));

  // scatter natural-to-global
  PetscCall(DMPlexNaturalToGlobalBegin(rdy->dm_1dof, natural, *global));
  PetscCall(DMPlexNaturalToGlobalEnd(rdy->dm_1dof, natural, *global));

  PetscCall(VecDestroy(&natural));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// reads data for a single DOF from a binary file into a local Vec
PetscErrorCode RDyReadOneDOFLocalVecFromBinaryFile(RDy rdy, const char filename[], Vec *local) {
  PetscFunctionBegin;

  Vec global;
  PetscCall(RDyReadOneDOFGlobalVecFromBinaryFile(rdy, filename, &global));

  PetscCall(DMCreateLocalVector(rdy->dm_1dof, local));

  // scatter global-to-local
  PetscCall(DMGlobalToLocalBegin(rdy->dm_1dof, global, INSERT_VALUES, *local));
  PetscCall(DMGlobalToLocalEnd(rdy->dm_1dof, global, INSERT_VALUES, *local));

  PetscCall(VecDestroy(&global));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// reads data for a single DOF from a binary file into a global Vec
PetscErrorCode RDyReadAMRScalarGlobalVecLevel0FromBinary(RDy rdy, const char filename[], Vec *global) {
  PetscFunctionBegin;

  PetscViewer viewer;
  PetscCall(PetscViewerBinaryOpen(rdy->comm, filename, FILE_MODE_READ, &viewer));

  // create a naturally-ordered vector with a stride equal to the number of
  Vec natural;

  PetscCall(DMPlexCreateNaturalVector(rdy->amr.dm_1dof_base, &natural));
  PetscCall(DMCreateGlobalVector(rdy->amr.dm_1dof_base, global));

  // load the properties into the vector and copy them into place
  PetscCall(VecLoad(natural, viewer));
  PetscCall(PetscViewerDestroy(&viewer));

  // scatter natural-to-global
  PetscCall(DMPlexNaturalToGlobalBegin(rdy->amr.dm_1dof_base, natural, *global));
  PetscCall(DMPlexNaturalToGlobalEnd(rdy->amr.dm_1dof_base, natural, *global));

  PetscCall(VecDestroy(&natural));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// maps a single-DOF global vector defined on the level-0 mesh to a single-DOF
// global vector defined on the current mesh
PetscErrorCode RDyMapAMRScalarGlobalVecLevel0ToCurrentLevel(RDy rdy, Vec global_base, Vec *global_current) {
  PetscFunctionBegin;

  Vec local_base;
  PetscCall(DMCreateLocalVector(rdy->amr.dm_1dof_base, &local_base));

  PetscCall(DMGlobalToLocalBegin(rdy->amr.dm_1dof_base, global_base, INSERT_VALUES, local_base));
  PetscCall(DMGlobalToLocalEnd(rdy->amr.dm_1dof_base, global_base, INSERT_VALUES, local_base));

  Vec local_current;
  PetscCall(DMCreateLocalVector(rdy->dm_1dof, &local_current));
  PetscCall(MatMult(rdy->amr.BaseToCurrentMat1Dof, local_base, local_current));

  PetscCall(DMCreateGlobalVector(rdy->dm_1dof, global_current));
  PetscCall(DMLocalToGlobalBegin(rdy->dm_1dof, local_current, INSERT_VALUES, *global_current));
  PetscCall(DMLocalToGlobalEnd(rdy->dm_1dof, local_current, INSERT_VALUES, *global_current));

  PetscCall(VecDestroy(&local_base));
  PetscCall(VecDestroy(&local_current));

  PetscFunctionReturn(PETSC_SUCCESS);
}
