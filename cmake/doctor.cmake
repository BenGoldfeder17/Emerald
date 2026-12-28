# cmake/doctor.cmake - `basalt doctor` (src/program/cli/doctor*.cpp), the checks `basalt serve` also runs first, and its
# tests. Included after the `basalt` target is made.
target_sources(basalt PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_run.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_report.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_report_run.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/config_check.cpp)
target_link_libraries(basalt PRIVATE cublas_library)

# The least NVIDIA driver release the build runs on (docs/platforms.md), for doctor.hpp. On Windows on Arm the first with
# CUDA for the RTX Spark; elsewhere data/min-driver.txt, which the release manifest names too.
if(WIN32 AND BASALT_ARM64)
  set(BASALT_MIN_DRIVER "616.41")
else()
  file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/../data/min-driver.txt BASALT_MIN_DRIVER LIMIT_COUNT 1)
endif()
target_compile_definitions(basalt PRIVATE BASALT_MIN_DRIVER="${BASALT_MIN_DRIVER}")

# The model files `basalt doctor --report` may name: the installer's (tools/test_offered_packs.py holds the two equal).
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/../data/offered-packs.txt)
file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/../data/offered-packs.txt _offered_packs)
list(JOIN _offered_packs "|" _offered_packs)
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_report.cpp PROPERTIES
                            COMPILE_DEFINITIONS "BASALT_OFFERED_PACKS=\"${_offered_packs}\"")

if(BUILD_TESTING)
  # the judgements over a made-up machine: driver versions, card tables
  add_executable(doctor_test ${CMAKE_CURRENT_LIST_DIR}/../tests/program/doctor_test.cpp
                             ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp)
  target_include_directories(doctor_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli)
  target_link_libraries(doctor_test PRIVATE warnings)
  target_compile_definitions(doctor_test PRIVATE BASALT_MIN_DRIVER="${BASALT_MIN_DRIVER}")
  basalt_cpu_test(NAME doctor_test COMMAND doctor_test)
  # the text of `basalt doctor --report` for a made-up computer, config, plan and log: nothing private may be in it
  add_executable(doctor_report_test ${CMAKE_CURRENT_LIST_DIR}/../tests/program/doctor_report_test.cpp
                                    ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_report.cpp)
  target_include_directories(doctor_report_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli)
  target_link_libraries(doctor_report_test PRIVATE warnings engine_session)
  basalt_cpu_test(NAME doctor_report_test COMMAND doctor_report_test)
  # the program itself: it reports on whatever the computer is, and the path it was given is not in the text
  basalt_cpu_test(NAME doctor_report_run_test COMMAND basalt doctor --report --config ${CMAKE_BINARY_DIR}/no-such.json)
  set_tests_properties(doctor_report_run_test PROPERTIES
    PASS_REGULAR_EXPRESSION "Report about Emerald on one laptop.*RAM left for Windows: [0-9.]+ GB.*the settings file cannot be read"
    FAIL_REGULAR_EXPRESSION "no-such")
  # a model named behind --report, as the help has it: the report is about that one, not about basalt_config.json
  basalt_cpu_test(NAME doctor_report_model_test COMMAND basalt doctor --report ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_report_model_test PROPERTIES
    PASS_REGULAR_EXPRESSION "Models set up: 1\\..*another model[\r\n]+  settings: none, all as Emerald chooses[\r\n]+  its file is not there"
    FAIL_REGULAR_EXPRESSION "no-such")
  # the same with --json: the document is about the file that was named
  basalt_cpu_test(NAME doctor_json_model_test COMMAND basalt doctor --json ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_json_model_test PROPERTIES PASS_REGULAR_EXPRESSION "file not found: [^\"]*no-such\\.basalt")
  # a command line that cannot be read is a failed check of the document: whoever asked for --json reads nothing else
  basalt_cpu_test(NAME doctor_json_arguments_test COMMAND basalt doctor --json ${CMAKE_BINARY_DIR}/no-such.basalt second.basalt)
  set_tests_properties(doctor_json_arguments_test PROPERTIES
    PASS_REGULAR_EXPRESSION "\"id\": \"arguments\",[\r\n ]+\"status\": \"fail\",[\r\n ]+\"message\": \"[^\"]*second\\.basalt")
  add_executable(platform_cublas_library_test ${CMAKE_CURRENT_LIST_DIR}/../tests/platform/cublas_library_test.cpp)
  target_link_libraries(platform_cublas_library_test PRIVATE cublas_library)
  basalt_embed_manifest(platform_cublas_library_test)
  basalt_cpu_test(NAME platform_cublas_library_test COMMAND platform_cublas_library_test)
  # The program itself on a path that names no file: it starts whatever the machine has (no cuBLAS, no driver), and its
  # Python half (the interpreter `basalt serve` would use) names the path with its fix; the exit code is 1.
  basalt_cpu_test(NAME doctor_missing_model_test COMMAND basalt doctor --model ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_missing_model_test PROPERTIES WILL_FAIL ON)
  basalt_cpu_test(NAME doctor_missing_model_line_test COMMAND basalt doctor --model ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_missing_model_line_test PROPERTIES PASS_REGULAR_EXPRESSION
    "basalt doctor: error: model: file not found: [^\n]*no-such\\.basalt \\(--model\\): give the path of an existing \\.basalt model file")

  # A source build finds the cuBLAS of the toolkit it was built with through its RUNPATH (cmake/cublas.cmake): the
  # program carries the folder, and doctor loads cuBLAS from it with LD_LIBRARY_PATH unset and the loader's cache off
  # (the dynamic loader run by hand with --inhibit-cache), so ld.so.conf cannot be what found it.
  if(BASALT_CUDA_RUNPATH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(REGEX REPLACE "([][+.*()^$?|\\\\])" "\\\\\\1" _cuda_lib_re "${CUDAToolkit_LIBRARY_DIR}")
    basalt_cpu_test(NAME runpath_readelf_test COMMAND ${CMAKE_READELF} -d $<TARGET_FILE:basalt>)
    set_tests_properties(runpath_readelf_test PROPERTIES PASS_REGULAR_EXPRESSION "\\(RUNPATH\\)[^\n]*\\[${_cuda_lib_re}\\]")
    find_file(BASALT_LD_SO NAMES ld-linux-x86-64.so.2 ld-linux-aarch64.so.1 PATHS /lib64 /lib /usr/lib64 /usr/lib
              NO_DEFAULT_PATH NO_CACHE)
    basalt_cpu_test(NAME runpath_cublas_test
                    COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH
                            ${BASALT_LD_SO} --inhibit-cache $<TARGET_FILE:basalt> doctor)
    set_tests_properties(runpath_cublas_test PROPERTIES PASS_REGULAR_EXPRESSION
      "basalt doctor: cuBLAS [0-9.]+ \\(${_cuda_lib_re}/libcublas\\.so\\.[0-9]+\\)")
  endif()
endif()
