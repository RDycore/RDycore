# PETSc-style output verification helper for RDycore tests.
#
# Usage:
#   add_rdy_test(NAME <test_name>
#                [OUTPUT <path/to/output/file.out>]
#                [WORKDIR <dir>]
#                [RTOL <float>]
#                [ATOL <float>]
#                [KEEP_REGEX <regex>]
#                [DROP_REGEX <regex>]
#                [DEPENDS <test1;test2...>]
#                COMMAND <exe> [args...])
#
# By default, OUTPUT is "${CMAKE_CURRENT_SOURCE_DIR}/output/${NAME}.out" and
# WORKDIR is "${CMAKE_CURRENT_BINARY_DIR}". Running `RDY_TEST_REPLACE=1 ctest`
# (or `REPLACE=1 ctest`) updates the reference `.out` files in place.

find_package(Python3 COMPONENTS Interpreter REQUIRED)

function(add_rdy_test)
  set(options "")
  set(oneValueArgs NAME OUTPUT WORKDIR RTOL ATOL KEEP_REGEX DROP_REGEX)
  set(multiValueArgs COMMAND DEPENDS LABELS)
  cmake_parse_arguments(RDY_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if (NOT RDY_TEST_NAME)
    message(FATAL_ERROR "add_rdy_test requires NAME")
  endif()
  if (NOT RDY_TEST_COMMAND)
    message(FATAL_ERROR "add_rdy_test(${RDY_TEST_NAME}) requires COMMAND")
  endif()

  if (NOT RDY_TEST_OUTPUT)
    set(RDY_TEST_OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/output/${RDY_TEST_NAME}.out")
  endif()
  if (NOT RDY_TEST_WORKDIR)
    set(RDY_TEST_WORKDIR "${CMAKE_CURRENT_BINARY_DIR}")
  endif()

  set(diff_args
      "${PROJECT_SOURCE_DIR}/tools/rdy_diff.py"
      --output "${RDY_TEST_OUTPUT}"
      --workdir "${RDY_TEST_WORKDIR}")

  if (RDY_TEST_RTOL)
    list(APPEND diff_args --rtol "${RDY_TEST_RTOL}")
  endif()
  if (RDY_TEST_ATOL)
    list(APPEND diff_args --atol "${RDY_TEST_ATOL}")
  endif()
  if (RDY_TEST_KEEP_REGEX)
    list(APPEND diff_args --keep-regex "${RDY_TEST_KEEP_REGEX}")
  endif()
  if (RDY_TEST_DROP_REGEX)
    list(APPEND diff_args --drop-regex "${RDY_TEST_DROP_REGEX}")
  endif()

  add_test(NAME "${RDY_TEST_NAME}"
           COMMAND "${Python3_EXECUTABLE}" ${diff_args} -- ${RDY_TEST_COMMAND})

  if (RDY_TEST_DEPENDS)
    set_tests_properties("${RDY_TEST_NAME}" PROPERTIES DEPENDS "${RDY_TEST_DEPENDS}")
  endif()
  if (RDY_TEST_LABELS)
    set_tests_properties("${RDY_TEST_NAME}" PROPERTIES LABELS "${RDY_TEST_LABELS}")
  endif()
endfunction()
