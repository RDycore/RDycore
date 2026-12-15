#include <ceed/ceed.h>
#include <muParserDLL.h>
#include <petscdmceed.h>
#include <private/rdycoreimpl.h>
#include <private/rdyheatimpl.h>
#include <private/rdymathimpl.h>

// CEED uses C99 VLA features for shaping multidimensional arrays, which don't
// have the same drawbacks as VLA allocations.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvla"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wvla"

#include "heat_sources_ceed.h"

// physical constants, mirroring those used by the PETSc backend in heat_petsc.c
static const PetscReal WATER_ALBEDO             = 0.08;
static const PetscReal WATER_EMISSIVITY         = 0.97;
static const PetscReal STEFAN_BOLTZMANN         = 5.670374419e-8;
static const PetscReal DENSITY_OF_AIR           = 1.225;
static const PetscReal SPECIFIC_HEAT_OF_AIR     = 1005.0;
static const PetscReal LATENT_HEAT_VAPORIZATION = 2.5e6;
static const PetscReal DENSITY_OF_WATER         = 1000.0;
static const PetscReal SPECIFIC_HEAT_OF_WATER   = 4186.0;
static const PetscReal STANDARD_AIR_PRESSURE    = 101325.0;
static const PetscReal WATER_VAPOR_EPSILON      = 0.622;
static const PetscReal CELSIUS_TO_KELVIN        = 273.15;

static inline CeedMemType MemTypeP2C(PetscMemType mem_type) { return PetscMemTypeDevice(mem_type) ? CEED_MEM_DEVICE : CEED_MEM_HOST; }

// frees a data context allocated using PETSc, returning a libCEED error code
static int FreeContextPetsc(void *data) {
  if (PetscFree(data)) return CeedError(NULL, CEED_ERROR_ACCESS, "PetscFree failed");
  return CEED_ERROR_SUCCESS;
}

// Creates the Q-function context shared by the heat IFunction and IJacobian
// Q-functions. The "time shift" and "use direct source" fields are registered so
// that they can be updated between solves without rebuilding the operators.
static PetscErrorCode CreateHeatQFunctionContext(Ceed ceed, RDy rdy, CeedQFunctionContext *qf_context) {
  PetscFunctionBeginUser;

  HeatContext heat_ctx;
  PetscCall(PetscCalloc1(1, &heat_ctx));

  heat_ctx->tiny_h                   = rdy->config.physics.flow.tiny_h;
  heat_ctx->shift                    = 0.0;
  heat_ctx->dt                       = 0.0;
  heat_ctx->water_albedo             = WATER_ALBEDO;
  heat_ctx->water_emissivity         = WATER_EMISSIVITY;
  heat_ctx->stefan_boltzmann         = STEFAN_BOLTZMANN;
  heat_ctx->density_of_air           = DENSITY_OF_AIR;
  heat_ctx->specific_heat_of_air     = SPECIFIC_HEAT_OF_AIR;
  heat_ctx->latent_heat_vaporization = LATENT_HEAT_VAPORIZATION;
  heat_ctx->density_of_water         = DENSITY_OF_WATER;
  heat_ctx->specific_heat_of_water   = SPECIFIC_HEAT_OF_WATER;
  heat_ctx->standard_air_pressure    = STANDARD_AIR_PRESSURE;
  heat_ctx->water_vapor_epsilon      = WATER_VAPOR_EPSILON;
  heat_ctx->celsius_to_kelvin        = CELSIUS_TO_KELVIN;
  heat_ctx->heat_comp                = (CeedInt)rdy->heat_context->heat_comp;
  heat_ctx->num_comp                 = (CeedInt)(3 + rdy->num_tracers);  // NOTE: SWE assumed!

  PetscCallCEED(CeedQFunctionContextCreate(ceed, qf_context));
  PetscCallCEED(CeedQFunctionContextSetData(*qf_context, CEED_MEM_HOST, CEED_USE_POINTER, sizeof(*heat_ctx), heat_ctx));
  PetscCallCEED(CeedQFunctionContextSetDataDestroy(*qf_context, CEED_MEM_HOST, FreeContextPetsc));

  PetscCallCEED(CeedQFunctionContextRegisterDouble(*qf_context, "time shift", offsetof(struct HeatContext_, shift), 1,
                                                   "Shift dU/dUdot supplied by the TS to its IJacobian callback"));
  PetscCallCEED(CeedQFunctionContextRegisterDouble(*qf_context, "time step", offsetof(struct HeatContext_, dt), 1,
                                                   "Step size the heat TS is attempting, which bounds the evaporative mass loss"));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Creates the CEED operators backing the implicit atmospheric heat source step,
/// along with the CeedVectors used to wrap PETSc data during their application.
///
/// Both operators are pointwise over owned cells, so they use strided element
/// restrictions and require no basis evaluation or neighbor coupling:
///
///  * the IFunction operator maps the active state `q` to the active residual,
///    reading `q_dot` and the per-cell atmospheric `forcing` passively
///  * the IJacobian operator maps the active state `q` to the active Jacobian
///    blocks -- one dense num_comp x num_comp block per cell, in the row-major
///    order expected by heat_jac's COO pattern -- reading `forcing` passively
///
/// @param [inout] rdy the RDycore simulation context (must have heat enabled)
/// @return 0 on success, or a non-zero error code on failure
PetscErrorCode CreateCeedHeatOperators(RDy rdy) {
  PetscFunctionBegin;

  Ceed    ceed            = CeedContext();
  RDyHeat heat            = rdy->heat_context;
  CeedInt num_comp        = (CeedInt)(3 + rdy->num_tracers);  // NOTE: SWE assumed!
  CeedInt num_owned_cells = (CeedInt)rdy->mesh.num_owned_cells;

  // the Q-function context is shared by both Q-functions so that a single
  // update of "time shift"/"use direct source" is seen by both operators
  CeedQFunctionContext qf_context;
  PetscCall(CreateHeatQFunctionContext(ceed, rdy, &qf_context));

  // NOTE: the order in which inputs and outputs are added below determines their
  // NOTE: indexing within the Q-function implementations
  CeedQFunction qf_ifunction_prescribed, qf_ifunction_atmospheric, qf_ijacobian;
  PetscCallCEED(CeedQFunctionCreateInterior(ceed, 1, HeatIFunctionPrescribedSourceQF, HeatIFunctionPrescribedSourceQF_loc, &qf_ifunction_prescribed));
  PetscCallCEED(CeedQFunctionAddInput(qf_ifunction_prescribed, "q", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddInput(qf_ifunction_prescribed, "q_dot", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddInput(qf_ifunction_prescribed, "forcing", NUM_HEAT_FORCINGS, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddOutput(qf_ifunction_prescribed, "residual", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionSetContext(qf_ifunction_prescribed, qf_context));

  PetscCallCEED(
      CeedQFunctionCreateInterior(ceed, 1, HeatIFunctionAtmosphericSourceQF, HeatIFunctionAtmosphericSourceQF_loc, &qf_ifunction_atmospheric));
  PetscCallCEED(CeedQFunctionAddInput(qf_ifunction_atmospheric, "q", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddInput(qf_ifunction_atmospheric, "q_dot", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddInput(qf_ifunction_atmospheric, "forcing", NUM_HEAT_FORCINGS, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddOutput(qf_ifunction_atmospheric, "residual", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionSetContext(qf_ifunction_atmospheric, qf_context));

  // NOTE: no prescribed-source Jacobian Q-function: that Jacobian is shift*I, and
  // NOTE: HeatIJacobianPrescribedSource() handles it for both backends
  PetscCallCEED(CeedQFunctionCreateInterior(ceed, 1, HeatIJacobianAtmosphericSourceQF, HeatIJacobianAtmosphericSourceQF_loc, &qf_ijacobian));
  PetscCallCEED(CeedQFunctionAddInput(qf_ijacobian, "q", num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddInput(qf_ijacobian, "forcing", NUM_HEAT_FORCINGS, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionAddOutput(qf_ijacobian, "jacobian", num_comp * num_comp, CEED_EVAL_NONE));
  PetscCallCEED(CeedQFunctionSetContext(qf_ijacobian, qf_context));

  PetscCallCEED(CeedQFunctionContextDestroy(&qf_context));

  // the heat TS operates on global vectors, whose local portions hold exactly
  // the owned cells in block-interleaved order, so strided restrictions suffice
  CeedElemRestriction restrict_state, restrict_forcing, restrict_jacobian;
  CeedInt             num_block_comp     = num_comp * num_comp;
  CeedInt             strides_state[]    = {num_comp, 1, num_comp};
  CeedInt             strides_forcing[]  = {NUM_HEAT_FORCINGS, 1, NUM_HEAT_FORCINGS};
  CeedInt             strides_jacobian[] = {num_block_comp, 1, num_block_comp};
  PetscCallCEED(CeedElemRestrictionCreateStrided(ceed, num_owned_cells, 1, num_comp, num_owned_cells * num_comp, strides_state, &restrict_state));
  PetscCallCEED(CeedElemRestrictionCreateStrided(ceed, num_owned_cells, 1, NUM_HEAT_FORCINGS, num_owned_cells * NUM_HEAT_FORCINGS, strides_forcing,
                                                 &restrict_forcing));
  // the Jacobian restriction lays each cell's block out contiguously, so the
  // CeedVector's values arrive in the cell-major, row-major order that
  // PreallocateHeatJacobianBlocks() used to build heat_jac's COO pattern
  PetscCallCEED(CeedElemRestrictionCreateStrided(ceed, num_owned_cells, 1, num_block_comp, num_owned_cells * num_block_comp, strides_jacobian,
                                                 &restrict_jacobian));

  // CeedVectors used to wrap PETSc arrays during operator application; their
  // arrays are attached and detached on every callback
  PetscCallCEED(CeedElemRestrictionCreateVector(restrict_state, &heat->ceed.u, NULL));
  PetscCallCEED(CeedElemRestrictionCreateVector(restrict_state, &heat->ceed.u_dot, NULL));
  PetscCallCEED(CeedElemRestrictionCreateVector(restrict_state, &heat->ceed.residual, NULL));
  PetscCallCEED(CeedElemRestrictionCreateVector(restrict_jacobian, &heat->ceed.jacobian, NULL));

  // the forcing vector is owned by us and refreshed by UpdateCeedHeatForcing()
  PetscCallCEED(CeedElemRestrictionCreateVector(restrict_forcing, &heat->ceed.forcing, NULL));
  PetscCallCEED(CeedVectorSetValue(heat->ceed.forcing, 0.0));

  PetscCallCEED(CeedOperatorCreate(ceed, qf_ifunction_prescribed, NULL, NULL, &heat->ceed.ifunction_prescribed_op));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_prescribed_op, "q", restrict_state, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_prescribed_op, "q_dot", restrict_state, CEED_BASIS_NONE, heat->ceed.u_dot));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_prescribed_op, "forcing", restrict_forcing, CEED_BASIS_NONE, heat->ceed.forcing));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_prescribed_op, "residual", restrict_state, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));

  PetscCallCEED(CeedOperatorCreate(ceed, qf_ifunction_atmospheric, NULL, NULL, &heat->ceed.ifunction_atmospheric_op));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_atmospheric_op, "q", restrict_state, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_atmospheric_op, "q_dot", restrict_state, CEED_BASIS_NONE, heat->ceed.u_dot));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_atmospheric_op, "forcing", restrict_forcing, CEED_BASIS_NONE, heat->ceed.forcing));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ifunction_atmospheric_op, "residual", restrict_state, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));

  PetscCallCEED(CeedOperatorCreate(ceed, qf_ijacobian, NULL, NULL, &heat->ceed.ijacobian_op));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ijacobian_op, "q", restrict_state, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ijacobian_op, "forcing", restrict_forcing, CEED_BASIS_NONE, heat->ceed.forcing));
  PetscCallCEED(CeedOperatorSetField(heat->ceed.ijacobian_op, "jacobian", restrict_jacobian, CEED_BASIS_NONE, CEED_VECTOR_ACTIVE));

  // cache the context field labels used to update the shift and the step size between
  // solves. The context itself is shared, but labels are per-operator, so the two
  // operators that read "time step" each need their own.
  PetscCallCEED(CeedOperatorGetContextFieldLabel(heat->ceed.ijacobian_op, "time shift", &heat->ceed.shift_label));
  PetscCallCEED(CeedOperatorGetContextFieldLabel(heat->ceed.ijacobian_op, "time step", &heat->ceed.ijacobian_dt_label));
  PetscCallCEED(CeedOperatorGetContextFieldLabel(heat->ceed.ifunction_atmospheric_op, "time step", &heat->ceed.ifunction_dt_label));

  PetscCallCEED(CeedElemRestrictionDestroy(&restrict_state));
  PetscCallCEED(CeedElemRestrictionDestroy(&restrict_forcing));
  PetscCallCEED(CeedElemRestrictionDestroy(&restrict_jacobian));
  PetscCallCEED(CeedQFunctionDestroy(&qf_ifunction_prescribed));
  PetscCallCEED(CeedQFunctionDestroy(&qf_ifunction_atmospheric));
  PetscCallCEED(CeedQFunctionDestroy(&qf_ijacobian));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Destroys the CEED operators and vectors created by CreateCeedHeatOperators().
/// @param [inout] rdy the RDycore simulation context
/// @return 0 on success, or a non-zero error code on failure
PetscErrorCode DestroyCeedHeatOperators(RDy rdy) {
  PetscFunctionBegin;

  RDyHeat heat = rdy->heat_context;
  if (!heat) PetscFunctionReturn(PETSC_SUCCESS);

  if (heat->ceed.ifunction_prescribed_op) PetscCallCEED(CeedOperatorDestroy(&heat->ceed.ifunction_prescribed_op));
  if (heat->ceed.ifunction_atmospheric_op) PetscCallCEED(CeedOperatorDestroy(&heat->ceed.ifunction_atmospheric_op));
  if (heat->ceed.ijacobian_op) PetscCallCEED(CeedOperatorDestroy(&heat->ceed.ijacobian_op));
  if (heat->ceed.u) PetscCallCEED(CeedVectorDestroy(&heat->ceed.u));
  if (heat->ceed.u_dot) PetscCallCEED(CeedVectorDestroy(&heat->ceed.u_dot));
  if (heat->ceed.residual) PetscCallCEED(CeedVectorDestroy(&heat->ceed.residual));
  if (heat->ceed.jacobian) PetscCallCEED(CeedVectorDestroy(&heat->ceed.jacobian));
  if (heat->ceed.forcing) PetscCallCEED(CeedVectorDestroy(&heat->ceed.forcing));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Copies the host-side atmospheric forcing arrays into the interleaved CeedVector
/// read by the heat Q-functions. This must be called after any change to
/// RDyHeatForcing and before the heat TS is advanced.
/// @param [inout] rdy the RDycore simulation context
/// @return 0 on success, or a non-zero error code on failure
PetscErrorCode UpdateCeedHeatForcing(RDy rdy) {
  PetscFunctionBegin;

  RDyHeat  heat            = rdy->heat_context;
  PetscInt num_owned_cells = rdy->mesh.num_owned_cells;

  CeedScalar(*f)[NUM_HEAT_FORCINGS];
  PetscCallCEED(CeedVectorGetArray(heat->ceed.forcing, CEED_MEM_HOST, (CeedScalar **)&f));
  for (PetscInt c = 0; c < num_owned_cells; ++c) {
    f[c][HEAT_FORCING_DOWNWELLING_SHORTWAVE] = heat->forcing.downwelling_shortwave[c];
    f[c][HEAT_FORCING_DOWNWELLING_LONGWAVE]  = heat->forcing.downwelling_longwave[c];
    f[c][HEAT_FORCING_WIND_SPEED]            = heat->forcing.wind_speed[c];
    f[c][HEAT_FORCING_AIR_TEMPERATURE]       = heat->forcing.air_temperature[c];
    f[c][HEAT_FORCING_SPECIFIC_HUMIDITY]     = heat->forcing.specific_humidity[c];
    f[c][HEAT_FORCING_DIRECT_SOURCE]         = heat->forcing.direct_source[c];
  }
  PetscCallCEED(CeedVectorRestoreArray(heat->ceed.forcing, (CeedScalar **)&f));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// Applies one of the heat IFunction CeedOperators, wrapping the PETSc vectors
// without copying. The two source treatments differ only in which operator runs.
static PetscErrorCode ApplyCeedHeatIFunction(RDy rdy, CeedOperator op, Vec U, Vec Udot, Vec F) {
  PetscFunctionBegin;

  RDyHeat heat = rdy->heat_context;

  const PetscScalar *u_ptr, *udot_ptr;
  PetscScalar       *f_ptr;
  PetscMemType       u_mem_type, udot_mem_type, f_mem_type;
  PetscCall(VecGetArrayReadAndMemType(U, &u_ptr, &u_mem_type));
  PetscCall(VecGetArrayReadAndMemType(Udot, &udot_ptr, &udot_mem_type));
  PetscCall(VecGetArrayAndMemType(F, &f_ptr, &f_mem_type));

  PetscCallCEED(CeedVectorSetArray(heat->ceed.u, MemTypeP2C(u_mem_type), CEED_USE_POINTER, (CeedScalar *)u_ptr));
  PetscCallCEED(CeedVectorSetArray(heat->ceed.u_dot, MemTypeP2C(udot_mem_type), CEED_USE_POINTER, (CeedScalar *)udot_ptr));
  PetscCallCEED(CeedVectorSetArray(heat->ceed.residual, MemTypeP2C(f_mem_type), CEED_USE_POINTER, f_ptr));

  PetscCall(PetscLogGpuTimeBegin());
  PetscCallCEED(CeedOperatorApply(op, heat->ceed.u, heat->ceed.residual, CEED_REQUEST_IMMEDIATE));
  PetscCall(PetscLogGpuTimeEnd());

  PetscCallCEED(CeedVectorTakeArray(heat->ceed.residual, MemTypeP2C(f_mem_type), &f_ptr));
  PetscCallCEED(CeedVectorTakeArray(heat->ceed.u_dot, MemTypeP2C(udot_mem_type), (CeedScalar **)&udot_ptr));
  PetscCallCEED(CeedVectorTakeArray(heat->ceed.u, MemTypeP2C(u_mem_type), (CeedScalar **)&u_ptr));

  PetscCall(VecRestoreArrayAndMemType(F, &f_ptr));
  PetscCall(VecRestoreArrayReadAndMemType(Udot, &udot_ptr));
  PetscCall(VecRestoreArrayReadAndMemType(U, &u_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// A prescribed Q_net does not depend on temperature, so the residual reduces to
// Udot and its Jacobian is exactly shift*I for every DOF. That needs no state and
// no per-cell work, which is why this callback is shared by both backends.
static PetscErrorCode HeatIJacobianPrescribedSource(TS ts, PetscReal t, Vec U, Vec Udot, PetscReal shift, Mat J, Mat P, void* ctx) {
  (void)ts;
  (void)t;
  (void)U;
  (void)Udot;
  (void)ctx;
  PetscFunctionBegin;

  PetscCall(MatZeroEntries(P));
  PetscCall(MatShift(P, shift));
  PetscCall(MatAssemblyBegin(P, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(P, MAT_FINAL_ASSEMBLY));
  if (J != P) {
    PetscCall(MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// Installs the IFunction/IJacobian pair matching the active source treatment and
// backend.
//
// NOTE: use_direct_source is not fixed for the lifetime of the TS - the MMS driver
// NOTE: raises it around every RDyHeatAdvance() and lowers it afterwards - so this
// NOTE: runs immediately before each solve rather than only at setup.
static PetscErrorCode SetHeatTSCallbacks(RDy rdy) {
  PetscFunctionBegin;
  RDyHeat heat = rdy->heat_context;

  TSIFunctionFn* ifunction;
  TSIJacobianFn* ijacobian;
  if (heat->use_direct_source) {
    ifunction = HeatIFunctionCeedPrescribedSource;
    ijacobian = HeatIJacobianPrescribedSource;  // shift*I, so no backend-specific variant
  } else {
    ifunction = HeatIFunctionCeedAtmosphericSource;
    ijacobian = HeatIJacobianCeedAtmosphericSource;
  }

  PetscCall(TSSetIFunction(rdy->heat_ts, NULL, ifunction, rdy));
  PetscCall(TSSetIJacobian(rdy->heat_ts, rdy->heat_jac, rdy->heat_jac, ijacobian, rdy));

  PetscFunctionReturn(PETSC_SUCCESS);
}

// The implicit heat Jacobian is block diagonal in the global DOF numbering: each cell
// couples only to itself, through T = hT/h and the capped evaporative flux (see
// HeatIJacobianAtmosphericSource(), HeatIJacobianPrescribedSource(), and
// HeatIJacobianCeedAtmosphericSource()). heat_jac is therefore preallocated with a
// COO pattern of one dense n_dof x n_dof block per owned cell, rather than the wider
// FV-stencil sparsity DMCreateMatrix() would otherwise give it -- heat_jac is
// dedicated to the heat TS, so narrowing its sparsity doesn't affect anything else
// built from rdy->dm.
//
// A COO preallocation also lets the CEED backend write Jacobian values with
// MatSetValuesCOO(), which (unlike MatSetValues()/MatShift()/MatDiagonalSet()) has a
// device-native implementation for GPU Mat types, so the block values it computes on
// the GPU never have to round-trip through the host.
//
// NOTE: the entry ordering below -- cell-major, then row, then column within the
// NOTE: block -- is a contract with the CEED Jacobian Q-function, whose output field
// NOTE: carries n_dof*n_dof components per cell laid out in exactly this order. The
// NOTE: two must be changed together.
static PetscErrorCode PreallocateHeatJacobianBlocks(Mat heat_jac, PetscInt n_dof) {
  PetscFunctionBegin;

  PetscInt start, end;
  PetscCall(MatGetOwnershipRange(heat_jac, &start, &end));
  PetscCheck((end - start) % n_dof == 0, PETSC_COMM_SELF, PETSC_ERR_PLIB,
             "Heat Jacobian row range [%" PetscInt_FMT ", %" PetscInt_FMT ") is not a whole number of %" PetscInt_FMT "-component cells", start, end,
             n_dof);

  PetscCount n_coo = (PetscCount)(end - start) * n_dof;

  PetscInt *rows, *cols;
  PetscCall(PetscMalloc2(n_coo, &rows, n_coo, &cols));
  PetscCount k = 0;
  for (PetscInt cell = start; cell < end; cell += n_dof) {
    for (PetscInt r = 0; r < n_dof; ++r) {
      for (PetscInt c = 0; c < n_dof; ++c, ++k) {
        rows[k] = cell + r;
        cols[k] = cell + c;
      }
    }
  }
  PetscCall(MatSetPreallocationCOO(heat_jac, n_coo, rows, cols));
  PetscCall(PetscFree2(rows, cols));

  // MatSetPreallocationCOO() alone leaves the matrix unassembled (mat->assembled ==
  // PETSC_FALSE) until values are written with MatSetValuesCOO(), which the plain
  // PETSc Jacobian callbacks (HeatIJacobianPrescribedSource(), MatShift() in
  // particular) don't do -- they require an already-assembled matrix. DMCreateMatrix()
  // used to hand back an assembled (all-zero) matrix; restore that guarantee here so
  // heat_jac is usable by either the COO or the MatShift()/MatSetValues() write path,
  // whichever runs first.
  PetscCall(MatAssemblyBegin(heat_jac, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(heat_jac, MAT_FINAL_ASSEMBLY));

  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FillForcingFromSources(RDy rdy) {
  PetscFunctionBegin;
  RDyHeat heat = rdy->heat_context;

  // In MMS mode, sources are not set up; nothing to do
  if (!rdy->sources) PetscFunctionReturn(PETSC_SUCCESS);

  for (PetscInt r = 0; r < rdy->num_regions; ++r) {
    RDyRegion    region = rdy->regions[r];
    RDyCondition src    = rdy->sources[r];
    PetscCheck(src.heat, rdy->comm, PETSC_ERR_USER, "Region '%s' has no heat source condition!", region.name);

    // If heat_flux is specified, use direct_source instead of the atmospheric parameterization
    if (src.heat->heat_flux) {
      PetscReal qnet = mupEval(src.heat->heat_flux);
      for (PetscInt c = 0; c < region.num_owned_cells; ++c) {
        PetscInt owned_cell                     = region.owned_cell_global_ids[c];
        heat->forcing.direct_source[owned_cell] = qnet;
      }
      heat->use_direct_source = PETSC_TRUE;
      continue;
    }

    PetscReal downwelling_shortwave = mupEval(src.heat->downwelling_shortwave);
    PetscReal downwelling_longwave  = mupEval(src.heat->downwelling_longwave);
    PetscReal wind_speed            = mupEval(src.heat->wind_speed);
    PetscReal air_temperature       = mupEval(src.heat->air_temperature);
    PetscReal specific_humidity     = mupEval(src.heat->specific_humidity);

    for (PetscInt c = 0; c < region.num_owned_cells; ++c) {
      PetscInt owned_cell                             = region.owned_cell_global_ids[c];
      heat->forcing.downwelling_shortwave[owned_cell] = downwelling_shortwave;
      heat->forcing.downwelling_longwave[owned_cell]  = downwelling_longwave;
      heat->forcing.wind_speed[owned_cell]            = wind_speed;
      heat->forcing.air_temperature[owned_cell]       = air_temperature;
      heat->forcing.specific_humidity[owned_cell]     = specific_humidity;
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/// TS IFunction callback for the implicit heat source step with a prescribed net
/// heat flux, evaluated with the CEED backend. Equivalent to
/// HeatIFunctionPrescribedSource() in heat_petsc.c.
PetscErrorCode HeatIFunctionCeedPrescribedSource(TS ts, PetscReal t, Vec U, Vec Udot, Vec F, void *ctx) {
  (void)ts;
  (void)t;
  PetscFunctionBegin;
  RDy rdy = ctx;
  PetscCall(ApplyCeedHeatIFunction(rdy, rdy->heat_context->ceed.ifunction_prescribed_op, U, Udot, F));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// TS IFunction callback for the implicit heat source step with the atmospheric
/// Q_net parameterization, evaluated with the CEED backend. Equivalent to
/// HeatIFunctionAtmosphericSource() in heat_petsc.c.
PetscErrorCode HeatIFunctionCeedAtmosphericSource(TS ts, PetscReal t, Vec U, Vec Udot, Vec F, void *ctx) {
  (void)t;
  PetscFunctionBegin;
  RDy     rdy  = ctx;
  RDyHeat heat = rdy->heat_context;

  // the evaporation cap bounds how much water one step may remove, so the Q-function
  // needs the length of the step being attempted
  PetscReal dt;
  PetscCall(TSGetTimeStep(ts, &dt));
  double ceed_dt = (double)dt;
  PetscCallCEED(CeedOperatorSetContextDouble(heat->ceed.ifunction_atmospheric_op, heat->ceed.ifunction_dt_label, &ceed_dt));

  PetscCall(ApplyCeedHeatIFunction(rdy, heat->ceed.ifunction_atmospheric_op, U, Udot, F));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// TS IJacobian callback for the implicit heat source step with the atmospheric
/// Q_net parameterization, evaluated with the CEED backend. The residual is
/// pointwise, so the Jacobian is block diagonal: the CEED operator produces one dense
/// num_comp x num_comp block per cell into a CEED-owned CeedVector, and
/// MatSetValuesCOO() writes them straight into P using the block COO layout
/// PreallocateHeatJacobianBlocks() (heat_petsc.c) installed on heat_jac. Unlike
/// MatSetValues(), MatSetValuesCOO() has a device-native implementation for GPU Mat
/// types, so on a GPU run the block values never leave the device between being
/// computed by the CEED operator and being written into P. Equivalent to
/// HeatIJacobianAtmosphericSource() in heat_petsc.c.
PetscErrorCode HeatIJacobianCeedAtmosphericSource(TS ts, PetscReal t, Vec U, Vec Udot, PetscReal shift, Mat J, Mat P, void *ctx) {
  (void)t;
  (void)Udot;
  PetscFunctionBegin;

  RDy     rdy  = ctx;
  RDyHeat heat = rdy->heat_context;

  PetscReal dt;
  PetscCall(TSGetTimeStep(ts, &dt));

  double ceed_shift = (double)shift;
  double ceed_dt    = (double)dt;
  PetscCallCEED(CeedOperatorSetContextDouble(heat->ceed.ijacobian_op, heat->ceed.shift_label, &ceed_shift));
  PetscCallCEED(CeedOperatorSetContextDouble(heat->ceed.ijacobian_op, heat->ceed.ijacobian_dt_label, &ceed_dt));

  const PetscScalar *u_ptr;
  PetscMemType       u_mem_type;
  PetscCall(VecGetArrayReadAndMemType(U, &u_ptr, &u_mem_type));
  PetscCallCEED(CeedVectorSetArray(heat->ceed.u, MemTypeP2C(u_mem_type), CEED_USE_POINTER, (CeedScalar *)u_ptr));

  PetscCall(PetscLogGpuTimeBegin());
  PetscCallCEED(CeedOperatorApply(heat->ceed.ijacobian_op, heat->ceed.u, heat->ceed.jacobian, CEED_REQUEST_IMMEDIATE));
  PetscCall(PetscLogGpuTimeEnd());

  PetscCallCEED(CeedVectorTakeArray(heat->ceed.u, MemTypeP2C(u_mem_type), (CeedScalar **)&u_ptr));
  PetscCall(VecRestoreArrayReadAndMemType(U, &u_ptr));

  // heat->ceed.jacobian is CEED-owned (its array was never overridden above), so this
  // reads its data where the CEED operator left it -- device memory for a GPU backend --
  // and MatSetValuesCOO() detects that memory type itself, so no host round trip occurs.
  const CeedScalar *block_values;
  PetscCallCEED(CeedVectorGetArrayRead(heat->ceed.jacobian, MemTypeP2C(u_mem_type), &block_values));
  PetscCall(MatSetValuesCOO(P, (const PetscScalar *)block_values, INSERT_VALUES));
  PetscCallCEED(CeedVectorRestoreArrayRead(heat->ceed.jacobian, &block_values));

  if (J != P) {
    PetscCall(MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}
PetscErrorCode RDyHeatCreate(RDy rdy) {
  PetscFunctionBegin;
  PetscCall(PetscCalloc1(1, &rdy->heat_context));
  RDyHeat heat    = rdy->heat_context;
  heat->mesh      = &rdy->mesh;
  heat->config    = &rdy->config;
  heat->heat_comp = 3 + rdy->config.physics.sediment.num_classes + (rdy->config.physics.salinity ? 1 : 0);
  heat->dt        = rdy->dt;

  PetscCall(DMCreateMatrix(rdy->dm, &rdy->heat_jac));
  PetscCall(PreallocateHeatJacobianBlocks(rdy->heat_jac, 3 + rdy->num_tracers));

  PetscInt num_owned_cells = rdy->mesh.num_owned_cells;
  PetscCall(PetscCalloc1(num_owned_cells, &heat->forcing.downwelling_shortwave));
  PetscCall(PetscCalloc1(num_owned_cells, &heat->forcing.downwelling_longwave));
  PetscCall(PetscCalloc1(num_owned_cells, &heat->forcing.wind_speed));
  PetscCall(PetscCalloc1(num_owned_cells, &heat->forcing.air_temperature));
  PetscCall(PetscCalloc1(num_owned_cells, &heat->forcing.specific_humidity));
  PetscCall(PetscCalloc1(num_owned_cells, &heat->forcing.direct_source));
  PetscCall(FillForcingFromSources(rdy));

  PetscCall(TSCreate(rdy->comm, &rdy->heat_ts));
  PetscCall(TSSetType(rdy->heat_ts, TSBEULER));
  PetscCall(CreateCeedHeatOperators(rdy));
  PetscCall(SetHeatTSCallbacks(rdy));
  PetscCall(TSSetOptionsPrefix(rdy->heat_ts, "heat_"));
  PetscCall(TSSetFromOptions(rdy->heat_ts));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyHeatDestroy(RDy rdy) {
  PetscFunctionBegin;
  if (rdy->heat_ts) PetscCall(TSDestroy(&rdy->heat_ts));
  if (rdy->heat_jac) PetscCall(MatDestroy(&rdy->heat_jac));
  if (rdy->heat_context) {
    RDyHeat heat = rdy->heat_context;
    PetscCall(DestroyCeedHeatOperators(rdy));
    PetscCall(PetscFree(heat->forcing.downwelling_shortwave));
    PetscCall(PetscFree(heat->forcing.downwelling_longwave));
    PetscCall(PetscFree(heat->forcing.wind_speed));
    PetscCall(PetscFree(heat->forcing.air_temperature));
    PetscCall(PetscFree(heat->forcing.specific_humidity));
    PetscCall(PetscFree(heat->forcing.direct_source));
    PetscCall(PetscFree(rdy->heat_context));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyHeatUpdateForcing(RDy rdy, PetscReal time) {
  PetscFunctionBegin;
  (void)time;
  rdy->heat_context->dt = rdy->dt;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode RDyHeatAdvance(RDy rdy, PetscReal start_time, PetscReal end_time) {
  PetscFunctionBegin;
  PetscCheck(end_time > start_time, rdy->comm, PETSC_ERR_ARG_OUTOFRANGE, "Heat end time %g must be greater than start time %g", (double)end_time,
             (double)start_time);

  // the source treatment may have changed since the last solve, so pick the
  // matching callbacks and push any forcing updates through to the CEED operators
  PetscCall(SetHeatTSCallbacks(rdy));
  PetscCall(UpdateCeedHeatForcing(rdy));

  PetscReal interval = end_time - start_time;
  PetscCall(TSSetTime(rdy->heat_ts, start_time));
  PetscCall(TSSetMaxTime(rdy->heat_ts, end_time));
  PetscCall(TSSetExactFinalTime(rdy->heat_ts, TS_EXACTFINALTIME_MATCHSTEP));
  PetscCall(TSSetTimeStep(rdy->heat_ts, interval));
  PetscCall(TSSolve(rdy->heat_ts, rdy->u_global));

  PetscFunctionReturn(PETSC_SUCCESS);
}

#pragma GCC diagnostic   pop
#pragma clang diagnostic pop
