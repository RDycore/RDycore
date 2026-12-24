#----------------------------------------------------------
# Tests for the shallow water equations using a roe solver
#----------------------------------------------------------

find_program(H5DIFF h5diff REQUIRED
             PATHS ${PETSC_DIR}/${PETSC_ARCH}/bin)
set(rdycore_c_driver ${rdycore_driver})
set(mms_c_driver ${mms_driver})

# arguments for specific configurations ("basic" config has no options)
set(ceed_args -ceed /cpu/self)
set(preload_args -preload)

# Dirichlet BC test
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/ex2b_dirichlet_bc.yaml ${MESH_DIR}/planar_dam_10x5.msh
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2) # test on 1, 2 processes
  foreach(config basic ceed)
    foreach(lang ${supported_languages})
      add_test(swe_roe_ex2b_dirichlet_bc_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ex2b_dirichlet_bc.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()


# Additional tests for CGNS output
foreach(np 1 2) # test on 1, 2 processes
  set(cgns_output_args -ts_monitor_solution cgns:output/ex2b-%d.cgns -viewer_cgns_batch_size 20 -ts_monitor_solution_interval 100)
  foreach(config basic ceed preload)
    foreach(lang ${supported_languages})
      add_test(swe_roe_ex2b_cgns_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ex2b.yaml ${cgns_output_args} ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Checkpoint/restart tests
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/ex2b.yaml ${MESH_DIR}/planar_dam_10x5.msh
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2) # test on 1, 2 processes
  foreach(config basic ceed preload)
    foreach(lang ${supported_languages})
      foreach(chkpt_fmt binary hdf5)
        if (chkpt_fmt STREQUAL "binary")
          set(chkpt_sfx "bin")
        else()
          set(chkpt_sfx "h5")
        endif()

        # run the original simulation
        add_test(swe_roe_ex2b_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ex2b.yaml ${${config}_args} -checkpoint_format ${chkpt_fmt})

        # stash the original ex2b simulation's final HDF5 output
        add_test(swe_roe_ex2b_reference_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config} mv output/ex2b-0.h5 ex2b-ref.h5)
        set_tests_properties(swe_roe_ex2b_reference_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config}
          PROPERTIES DEPENDS "swe_roe_ex2b_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config}")

        # restart from timestep 100
        add_test(swe_roe_ex2b_restart_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ex2b.yaml ${${config}_args} -restart checkpoints/ex2b.rdycore.r.0100.${chkpt_sfx})
        set_tests_properties(swe_roe_ex2b_restart_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config}
          PROPERTIES DEPENDS "swe_roe_ex2b_reference_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config}")

        # compare restarted results with the reference output we stashed
        add_test(swe_roe_ex2b_compare_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config} ${H5DIFF} ex2b-ref.h5 output/ex2b-0.h5 "/900 4.500000E-03 hr")
        set_tests_properties(swe_roe_ex2b_compare_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config}
          PROPERTIES DEPENDS "swe_roe_ex2b_restart_${lang}_chkpt_${chkpt_fmt}_np_${np}_${config}")
      endforeach()
    endforeach()
  endforeach()
endforeach()

# ex2b with ICs specified by a file
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/ex2b_ic_file.yaml
     ${MESH_DIR}/DamBreak_grid5x10.exo
     ${CONDITION_DIR}/DamBreak_grid5x10_wetdownstream.ic.${PETSC_ID_TYPE}.bin
     ${MATERIALS_DIR}/manning_grid5x10.${PETSC_ID_TYPE}.bin
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2) # test on 1, 2 processes
  foreach(config basic ceed preload)
    foreach(lang ${supported_languages})
      add_test(swe_roe_ex2b_ic_file_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ex2b_ic_file.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# ex2b ensemble test
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/ex2b-ensemble.yaml
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(lang ${supported_languages})
  foreach(config basic ceed preload)
    add_test(swe_ensemble_${lang}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n 2 ${rdycore_${lang}_driver} ex2b-ensemble.yaml ${${config}_args})
  endforeach()
endforeach()

# four_mounds_60x24
file (COPY
      ${CMAKE_CURRENT_SOURCE_DIR}/four_mounds_60x24.yaml
      ${MESH_DIR}/four_mounds_60x24.exo
      ${CONDITION_DIR}/four_mounds_60x24.ic.${PETSC_ID_TYPE}.bin
      ${MATERIALS_DIR}/manning_four_mound_60x24.${PETSC_ID_TYPE}.bin
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2)
  foreach(config basic ceed preload)
    foreach(lang ${supported_languages})
      add_test(swe_roe_four_mounds_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} four_mounds_60x24.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# houston-harvey test with spatially homogeneous rainfall
file (COPY
      ${CMAKE_CURRENT_SOURCE_DIR}/Houston1km.DirichletBC.yaml
      ${MESH_DIR}/Houston1km_with_z.exo
      ${CONDITION_DIR}/Houston1km.ic.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/Houston1km.bc.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/Houston1km.rain.${PETSC_ID_TYPE}.bin
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2)
  foreach(config basic ceed)
    foreach(lang ${supported_languages})
      add_test(houston_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} Houston1km.DirichletBC.yaml -homogeneous_rain_file Houston1km.rain.${PETSC_ID_TYPE}.bin -homogeneous_bc_file Houston1km.bc.${PETSC_ID_TYPE}.bin -temporally_interpolate_bc ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# houston-harvey test with spatially homogeneous rainfall with adaptive timestepping
file (COPY
      ${CMAKE_CURRENT_SOURCE_DIR}/Houston1km.DirichletBC.adaptive_timestep.yaml
      ${MESH_DIR}/Houston1km_with_z.exo
      ${CONDITION_DIR}/Houston1km.ic.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/Houston1km.bc.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/Houston1km.rain.${PETSC_ID_TYPE}.bin
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2)
  foreach(config basic)
    foreach(lang ${supported_languages})
      add_test(houston_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} Houston1km.DirichletBC.adaptive_timestep.yaml -homogeneous_rain_file Houston1km.rain.${PETSC_ID_TYPE}.bin -homogeneous_bc_file Houston1km.bc.${PETSC_ID_TYPE}.bin -temporally_interpolate_bc ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# houston-harvey test with spatially heterogeneous rainfall
file (COPY
      ${CONDITION_DIR}/2017-08-26:00-00.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/2017-08-26:01-00.${PETSC_ID_TYPE}.bin
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1)
  foreach(config basic ceed)
    foreach(lang ${supported_languages})
      add_test(houston_hetero_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} Houston1km.DirichletBC.yaml -raster_rain_start_date 2017,8,26,0,0 -raster_rain_dir ./ -raster_rain_write_map_file houston_raster.${PETSC_ID_TYPE}.map ./ ${${config}_args})
    endforeach()
  endforeach()
endforeach()
foreach(np 2)
  foreach(config basic ceed)
    add_test(houston_hetero_c_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_driver} Houston1km.DirichletBC.yaml -raster_rain_start_date 2017,8,26,0,0 -raster_rain_dir ./ -raster_rain_read_map_file houston_raster.${PETSC_ID_TYPE}.map ./ ${${config}_args})
  endforeach()
endforeach()

# mms driver (C and Fortran)
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_single_run.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_conv_study.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_conv_study_second_order.yaml
     ${MESH_DIR}/mms_triangles_dx1.exo
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2) # test on 1, 2 processes
  foreach(config basic ceed)
    foreach(lang ${supported_languages})
      add_test(swe_mms_single_run_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_${lang}_driver} mms_single_run.yaml ${${config}_args})
      add_test(swe_mms_conv_study_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_${lang}_driver} mms_conv_study.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Second-order MUSCL convergence study (CEED only, requires -second_order flag)
set(second_order_args -ceed /cpu/self -second_order)
foreach(np 1 2) # test on 1, 2 processes
  foreach(lang ${supported_languages})
    add_test(swe_mms_conv_study_second_order_${lang}_np_${np} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_${lang}_driver} mms_conv_study_second_order.yaml ${second_order_args})
  endforeach()
endforeach()

# Exodus II mesh with mixed element types (quads and triangles), IC specified by a binary file, and material property specified by a binary file
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/mixed_elements_ic_file.yaml
     ${MESH_DIR}/DamBreak_grid5x10_mixed_elements.exo
     ${CONDITION_DIR}/DamBreak_grid5x10_mixed_elements_wetdownstream.ic.${PETSC_ID_TYPE}.bin
     ${MATERIALS_DIR}/manning_grid5x10_mixed_elements.${PETSC_ID_TYPE}.bin
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2) # test on 1 processes
  foreach(config basic ceed preload)
    foreach(lang ${supported_languages})
      add_test(swe_roe_mixed_elements_ic_file_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} mixed_elements_ic_file.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/simons-bc-${PETSC_ID_TYPE})
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/simons-ss-${PETSC_ID_TYPE})
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/Simons.OceanDirichletBC.yaml
     ${MESH_DIR}/simons.exo
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY
      ${CONDITION_DIR}/simons-bc/2011-08-27:14-00.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/simons-bc/simons_bc_x_y.${PETSC_ID_TYPE}.bin
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/simons-bc-${PETSC_ID_TYPE})
file(COPY
      ${CONDITION_DIR}/simons-ss/2011-08-27:14-00.${PETSC_ID_TYPE}.bin
      ${CONDITION_DIR}/simons-ss/simons_forcing_x_y.${PETSC_ID_TYPE}.bin
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/simons-ss-${PETSC_ID_TYPE})

foreach(np 1) # test on 1 processes
  foreach(config basic)
    foreach(lang ${supported_languages})
      add_test(simons_write_map_np_${np}_${config}_${lang} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} Simons.OceanDirichletBC.yaml -unstructured_bc_dir simons-bc-${PETSC_ID_TYPE} -unstructured_bc_start_date 2011,08,27,14,0 -unstructured_bc_mesh_file simons-bc-${PETSC_ID_TYPE}/simons_bc_x_y.${PETSC_ID_TYPE}.bin -unstructured_rain_dir simons-ss-${PETSC_ID_TYPE} -unstructured_rain_start_date 2011,08,27,14,0 -unstructured_rain_mesh_file simons-ss-${PETSC_ID_TYPE}/simons_forcing_x_y.${PETSC_ID_TYPE}.bin -unstructured_bc_write_map_for_debugging -unstructured_rain_write_map_file simons_unstructured_map.${PETSC_ID_TYPE}.bin ${${config}_args})
      add_test(simons_read_map_np_${np}_${config}_${lang} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} Simons.OceanDirichletBC.yaml -unstructured_bc_dir simons-bc-${PETSC_ID_TYPE} -unstructured_bc_start_date 2011,08,27,14,0 -unstructured_bc_mesh_file simons-bc-${PETSC_ID_TYPE}/simons_bc_x_y.${PETSC_ID_TYPE}.bin -unstructured_rain_dir simons-ss-${PETSC_ID_TYPE} -unstructured_rain_start_date 2011,08,27,14,0 -unstructured_rain_mesh_file simons-ss-${PETSC_ID_TYPE}/simons_forcing_x_y.${PETSC_ID_TYPE}.bin -unstructured_bc_write_map_for_debugging -unstructured_rain_read_map_file simons_unstructured_map.${PETSC_ID_TYPE}.bin ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Test for specifying multi-homogeneous boundary and source-sink files
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/quad_tri_mesh.yaml
     ${MESH_DIR}/quad_tri_mesh.exo
     ${CONDITION_DIR}/Houston1km.bc.${PETSC_ID_TYPE}.bin
     ${CONDITION_DIR}/Houston1km.rain.${PETSC_ID_TYPE}.bin
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1) # test on 1 processes
  foreach(config basic ceed preload)
    foreach(lang ${supported_languages})
      add_test(swe_roe_quad_tri_mesh_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} quad_tri_mesh.yaml -homogeneous_rain_files Houston1km.rain.${PETSC_ID_TYPE}.bin,Houston1km.rain.${PETSC_ID_TYPE}.bin -homogeneous_rain_region_ids 1,3 -homogeneous_bc_files Houston1km.bc.${PETSC_ID_TYPE}.bin,Houston1km.bc.${PETSC_ID_TYPE}.bin,Houston1km.bc.${PETSC_ID_TYPE}.bin -homogeneous_bc_region_ids   1,2,4 ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Test Bradford-Sanders 2002 correction
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/parabolic_bowl.yaml
     ${MESH_DIR}/parabolic_bowl.exo
     ${CONDITION_DIR}/parabolic_bowl.ic.${PETSC_ID_TYPE}.bin
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 2)
  foreach(config ceed)
    foreach(lang ${supported_languages})
      add_test(swe_bs2002_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} parabolic_bowl.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Test Hydrostatic Reconstruction correction
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/levee.hr.yaml
     ${MESH_DIR}/levee.exo
     ${MESH_DIR}/levee_elevation.${PETSC_ID_TYPE}.bin
     ${CONDITION_DIR}/levee_ic.${PETSC_ID_TYPE}.bin
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 2)
  foreach(config petsc ceed)
    foreach(lang ${supported_languages})
      add_test(swe_hr_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} levee.hr.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Augmented Roe solver: levee test (counterpart of the HR test above)
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/levee.aug.yaml
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 2)
  foreach(config petsc ceed)
    foreach(lang ${supported_languages})
      add_test(swe_augroe_levee_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} levee.aug.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Augmented Roe solver: lake at rest over a smooth bump (submerged, and
# emerged as an island with a stationary shoreline) on quad, triangle, and
# mixed meshes must be preserved to round-off. Each run gets its own copy of
# the input with its own output directory so that runs don't clobber each other.
foreach(mesh quads tris mixed)
  foreach(case submerged island)
    set(name lake_at_rest_${mesh}_${case})
    file(COPY
         ${MESH_DIR}/lake_at_rest_${mesh}.exo
         ${CONDITION_DIR}/${name}.ic.${PETSC_ID_TYPE}.bin
         DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${name}.yaml yaml_contents)
    foreach(np 1 2 4)
      foreach(config petsc ceed)
        foreach(lang ${supported_languages})
          set(test_name swe_augroe_${name}_${lang}_np_${np}_${config})
          set(output_dir output_${test_name})
          string(REPLACE "output:\n" "output:\n  directory: ${output_dir}\n" test_yaml "${yaml_contents}")
          file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.yaml "${test_yaml}")
          add_test(${test_name} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ${test_name}.yaml ${${config}_args})
          set_tests_properties(${test_name} PROPERTIES FIXTURES_SETUP ${test_name})
          add_test(${test_name}_compare ${CMAKE_COMMAND} -DH5DIFF=${H5DIFF} -DTOL=1e-12
                   -DINITIAL=${output_dir}/${test_name}-000.h5 -DFINAL=${output_dir}/${test_name}-200.h5
                   "-DINITIAL_GROUP=/0 0.000000E+00 sec" "-DFINAL_GROUP=/200 1.000000E+00 sec"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/compare_lake_at_rest.cmake)
          set_tests_properties(${test_name}_compare PROPERTIES FIXTURES_REQUIRED ${test_name})
        endforeach()
      endforeach()
    endforeach()
  endforeach()
endforeach()

# Augmented Roe solver: MMS convergence study (first order)
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_conv_study_augmented_roe.yaml
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(np 1 2)
  foreach(config petsc ceed)
    foreach(lang ${supported_languages})
      add_test(swe_augroe_mms_conv_study_${lang}_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_${lang}_driver}
               mms_conv_study_augmented_roe.yaml ${${config}_args})
    endforeach()
  endforeach()
endforeach()

# Augmented Roe solver: 1D dam breaks over dry (Ritter) and wet (Stoker) beds,
# checked against the analytic solutions (relative L1 depth error, h >= 0).
# Mesh and initial conditions: tools/preprocessing/lake-at-rest/generate_dam_break.py
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_program(H5DUMP h5dump REQUIRED PATHS ${PETSC_DIR}/${PETSC_ARCH}/bin)
file(COPY ${MESH_DIR}/dam_break_strip.exo DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(case dry wet)
  if (case STREQUAL "dry")
    set(h_right 0)
  else()
    set(h_right 0.1)
  endif()
  set(name dam_break_${case})
  file(COPY ${CONDITION_DIR}/dam_break_strip_${case}.ic.${PETSC_ID_TYPE}.bin DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${name}.yaml yaml_contents)
  foreach(np 1 2)
    foreach(config petsc ceed)
      foreach(lang ${supported_languages})
        set(test_name swe_augroe_${name}_${lang}_np_${np}_${config})
        set(output_dir output_${test_name})
        string(REPLACE "output:\n" "output:\n  directory: ${output_dir}\n" test_yaml "${yaml_contents}")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.yaml "${test_yaml}")
        add_test(${test_name} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ${test_name}.yaml ${${config}_args})
        set_tests_properties(${test_name} PROPERTIES FIXTURES_SETUP ${test_name})
        add_test(NAME ${test_name}_check
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_dam_break.py ${H5DUMP} ${output_dir}/${test_name}-grid.h5
                         ${output_dir}/${test_name}-300.h5 "/300 6.000000E+00 sec" 6 1 ${h_right} 50 0.015
                 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(${test_name}_check PROPERTIES FIXTURES_REQUIRED ${test_name})
      endforeach()
    endforeach()
  endforeach()
endforeach()

# Implicit (backward Euler) dam breaks over dry (Ritter) and wet (Stoker) beds at
# dt = 0.1 s (front CFL ~ 2.5, 5x the explicit test's dt) for plain Roe, hydrostatic
# reconstruction (with the Roe and HLLC fluxes) and augmented Roe, checked against the analytic solutions
# (relative L1 depth error, h >= 0). The moving wet/dry front needs the ANUGA
# velocity desingularization (h_anuga_reg_parameter > 0) for Newton to converge
# at CFL > 1, which implicit runs get by default (1e-3); the inputs are
# generated from the explicit dam-break YAML files.
foreach(case dry wet)
  if (case STREQUAL "dry")
    set(h_right 0)
  else()
    set(h_right 0.1)
  endif()
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/dam_break_${case}.yaml yaml_contents)
  foreach(wb none hydrostatic_reconstruction hydrostatic_reconstruction_hllc augmented_roe)
    foreach(np 1 2)
      foreach(config basic ceed)
        set(test_name swe_implicit_dam_break_${case}_${wb}_np_${np}_${config})
        set(output_dir output_${test_name})
        string(REGEX REPLACE "_hllc$" "" well_balancing ${wb})
        string(REPLACE "well_balancing: augmented_roe" "well_balancing: ${well_balancing}" test_yaml "${yaml_contents}")
        if (wb MATCHES "_hllc$")
          string(REPLACE "riemann: roe" "riemann: hllc" test_yaml "${test_yaml}")
        endif()
        string(REPLACE "temporal: euler" "temporal: beuler" test_yaml "${test_yaml}")
        string(REPLACE "stop_n: 300" "stop_n: 60" test_yaml "${test_yaml}")
        string(REPLACE "output_interval: 300" "output_interval: 60" test_yaml "${test_yaml}")
        string(REPLACE "level: debug" "level: none" test_yaml "${test_yaml}")
        string(REPLACE "output:\n" "output:\n  directory: ${output_dir}\n" test_yaml "${test_yaml}")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.yaml "${test_yaml}")
        add_test(${test_name} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_c_driver} ${test_name}.yaml ${${config}_args})
        set_tests_properties(${test_name} PROPERTIES FIXTURES_SETUP ${test_name})
        add_test(NAME ${test_name}_check
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_dam_break.py ${H5DUMP} ${output_dir}/${test_name}-grid.h5
                         ${output_dir}/${test_name}-60.h5 "/60 6.000000E+00 sec" 6 1 ${h_right} 50 0.02
                 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(${test_name}_check PROPERTIES FIXTURES_REQUIRED ${test_name})
      endforeach()
    endforeach()
  endforeach()
endforeach()

# Steady flow over a bump (Goutal and Maurel) with the augmented Roe solver,
# checked against the analytic solution: relative L1 depth error and largest
# relative deviation of the discharge.
# Mesh and initial conditions: tools/preprocessing/lake-at-rest/generate_transcritical_bump.py
file(COPY ${MESH_DIR}/bump_channel.exo DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
foreach(case subcritical transcritical shock)
  if (case STREQUAL "subcritical")
    set(thresholds 1e-4 1e-10)
  elseif (case STREQUAL "transcritical")
    set(thresholds 5e-3 2e-3)
  else()
    set(thresholds 5e-3 1e-2)
  endif()
  set(name transcritical_bump_${case})
  file(COPY ${CONDITION_DIR}/bump_channel_${case}.ic.${PETSC_ID_TYPE}.bin DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${name}.yaml yaml_contents)
  foreach(np 1 2)
    foreach(config petsc ceed)
      foreach(lang ${supported_languages})
        set(test_name swe_augroe_${name}_${lang}_np_${np}_${config})
        set(output_dir output_${test_name})
        string(REPLACE "output:\n" "output:\n  directory: ${output_dir}\n" test_yaml "${yaml_contents}")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.yaml "${test_yaml}")
        add_test(${test_name} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_${lang}_driver} ${test_name}.yaml ${${config}_args})
        set_tests_properties(${test_name} PROPERTIES FIXTURES_SETUP ${test_name})
        add_test(NAME ${test_name}_check
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_transcritical_bump.py ${H5DUMP} ${output_dir}/${test_name}-grid.h5
                         ${output_dir}/${test_name}-20000.h5 "/20000 2.000000E+02 sec" ${case} 0.125 ${thresholds}
                 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(${test_name}_check PROPERTIES FIXTURES_REQUIRED ${test_name})
      endforeach()
    endforeach()
  endforeach()
endforeach()

# Fully implicit Roe-type solvers (TS beuler/cn/bdf with the analytic Jacobian;
# plain Roe, hydrostatic reconstruction, augmented Roe)
#  - time-only MMS (spatially uniform state, mesh fixed, dt halved per level):
#    expected temporal orders 1 (beuler) and 2 (cn, bdf)
#  - space-time MMS (sinusoidal state with bed slope and friction, dt ~ dx)
#  - CEED vs host Jacobian check (-rdy_jacobian_compare errors if they differ)
file(COPY
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_time_beuler.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_time_cn.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_time_bdf.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_spacetime_beuler.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_jacobian_check.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_spacetime_beuler_hr.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_spacetime_beuler_augroe.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_jacobian_check_hr.yaml
     ${CMAKE_CURRENT_SOURCE_DIR}/mms_implicit_jacobian_check_augroe.yaml
     ${MESH_DIR}/mms_triangles_dx1.exo
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
# the HLLC inputs differ from the hydrostatic-reconstruction ones in the Riemann solver only
foreach(name mms_implicit_spacetime_beuler_hr mms_implicit_jacobian_check_hr)
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${name}.yaml yaml_contents)
  string(REGEX REPLACE "riemann *: roe" "riemann: hllc" test_yaml "${yaml_contents}")
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${name}_hllc.yaml "${test_yaml}")
endforeach()
foreach(np 1 2)
  foreach(config basic ceed)
    foreach(method beuler cn bdf)
      add_test(swe_implicit_mms_time_${method}_c_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_c_driver}
               mms_implicit_time_${method}.yaml ${${config}_args})
    endforeach()
    add_test(swe_implicit_mms_spacetime_beuler_c_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_c_driver}
             mms_implicit_spacetime_beuler.yaml ${${config}_args})
  endforeach()
  add_test(swe_implicit_jacobian_ceed_vs_host_np_${np} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_c_driver}
           mms_implicit_jacobian_check.yaml -ceed /cpu/self -rdy_jacobian_compare)
  # hydrostatic reconstruction (Roe and HLLC) and augmented Roe interior fluxes
  foreach(wb hr hr_hllc augroe)
    foreach(config basic ceed)
      add_test(swe_implicit_mms_spacetime_beuler_${wb}_c_np_${np}_${config} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_c_driver}
               mms_implicit_spacetime_beuler_${wb}.yaml ${${config}_args})
    endforeach()
    add_test(swe_implicit_jacobian_ceed_vs_host_${wb}_np_${np} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${mms_c_driver}
             mms_implicit_jacobian_check_${wb}.yaml -ceed /cpu/self -rdy_jacobian_compare)
  endforeach()
endforeach()

# Implicit (backward Euler, 4 steps of 0.25 s) lake at rest over a smooth bump,
# submerged and as an island with a still shoreline, for hydrostatic
# reconstruction (with the Roe and HLLC fluxes) and augmented Roe: the state must
# be preserved to round-off. The inputs are generated from the explicit lake-at-rest YAML files.
foreach(case submerged island)
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/lake_at_rest_tris_${case}.yaml yaml_contents)
  foreach(wb hydrostatic_reconstruction hydrostatic_reconstruction_hllc augmented_roe)
    foreach(np 1 2)
      foreach(config basic ceed)
        set(test_name swe_implicit_lake_at_rest_tris_${case}_${wb}_np_${np}_${config})
        set(output_dir output_${test_name})
        string(REGEX REPLACE "_hllc$" "" well_balancing ${wb})
        string(REPLACE "well_balancing: augmented_roe" "well_balancing: ${well_balancing}" test_yaml "${yaml_contents}")
        if (wb MATCHES "_hllc$")
          string(REPLACE "riemann: roe" "riemann: hllc" test_yaml "${test_yaml}")
        endif()
        string(REPLACE "temporal: euler" "temporal: beuler" test_yaml "${test_yaml}")
        string(REPLACE "stop_n: 200" "stop_n: 4" test_yaml "${test_yaml}")
        string(REPLACE "output_interval: 200" "output_interval: 4" test_yaml "${test_yaml}")
        string(REPLACE "level: debug" "level: none" test_yaml "${test_yaml}")
        string(REPLACE "output:\n" "output:\n  directory: ${output_dir}\n" test_yaml "${test_yaml}")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.yaml "${test_yaml}")
        add_test(${test_name} ${MPIEXEC} ${MPIEXEC_FLAGS} -n ${np} ${rdycore_c_driver} ${test_name}.yaml ${${config}_args})
        set_tests_properties(${test_name} PROPERTIES FIXTURES_SETUP ${test_name})
        add_test(${test_name}_compare ${CMAKE_COMMAND} -DH5DIFF=${H5DIFF} -DTOL=1e-12
                 -DINITIAL=${output_dir}/${test_name}-0.h5 -DFINAL=${output_dir}/${test_name}-4.h5
                 "-DINITIAL_GROUP=/0 0.000000E+00 sec" "-DFINAL_GROUP=/4 1.000000E+00 sec"
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/compare_lake_at_rest.cmake)
        set_tests_properties(${test_name}_compare PROPERTIES FIXTURES_REQUIRED ${test_name})
      endforeach()
    endforeach()
  endforeach()
endforeach()
