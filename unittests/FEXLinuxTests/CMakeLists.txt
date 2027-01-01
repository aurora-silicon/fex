include(ExternalProject)
ExternalProject_Add(FEXLinuxTests
  PREFIX FEXLinuxTests
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/FEXLinuxTests_64"
  CMAKE_ARGS
  "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
  "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=${X86_64_TOOLCHAIN_FILE}"
  "-DENABLE_CLANG_THUNKS=True"
  "-DBITNESS=64"
  INSTALL_COMMAND ""
  BUILD_ALWAYS ON)

ExternalProject_Add(FEXLinuxTests_32
  PREFIX FEXLinuxTests_32
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/FEXLinuxTests_32"
  CMAKE_ARGS
  "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
  "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=${X86_32_TOOLCHAIN_FILE}"
  "-DENABLE_CLANG_THUNKS=True"
  "-DBITNESS=32"
  INSTALL_COMMAND ""
  BUILD_ALWAYS ON)

# this kind of sucks, but reglob
file(GLOB_RECURSE TESTS CONFIGURE_DEPENDS tests/*.cpp)
file(GLOB_RECURSE TESTS_64_ONLY CONFIGURE_DEPENDS tests/*.64.cpp)
file(GLOB_RECURSE TESTS_32_ONLY CONFIGURE_DEPENDS tests/*.32.cpp)

# Apply bitness-specific exclude lists
list(REMOVE_ITEM TESTS ${TESTS_64_ONLY})
list(REMOVE_ITEM TESTS ${TESTS_32_ONLY})

function(AddTests Tests BinDirectory Bitness)
  foreach(TEST ${Tests})
    get_filename_component(TEST_NAME ${TEST} NAME_WE)
    set(BIN_PATH "${CMAKE_CURRENT_BINARY_DIR}/${BinDirectory}/${TEST_NAME}.${Bitness}")
    set(TEST_CASE "${TEST_NAME}.${Bitness}")

    if(TEST_NAME STREQUAL "thunk_testlib" OR TEST_NAME STREQUAL "vulkan_procaddr")
      # Test thunking only if thunks are enabled and supported
      if(NOT BUILD_THUNKS OR ENABLE_GLIBC_ALLOCATOR_HOOK_FAULT)
        continue()
      endif()
    endif()

    # Add jit test case
    set(JIT_TEST_COMMAND
      ${PYTHON_TEST_RUNNER} "${CMAKE_SOURCE_DIR}/Scripts/guest_test_runner.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/Known_Failures"
      "${CMAKE_CURRENT_SOURCE_DIR}/Expected_Output"
      "${CMAKE_CURRENT_SOURCE_DIR}/Disabled_Tests"
      "${CMAKE_CURRENT_SOURCE_DIR}/Flake_Tests"
      "${TEST_CASE}"
      "guest"
      "$<TARGET_FILE:FEX>"
      "${BIN_PATH}")
    set(JIT_TEST_ENVIRONMENT "FEX_OUTPUTLOG=stderr;FEX_SILENTLOG=0;FEX_MAXINST=500")
    add_test(NAME "${TEST_CASE}.jit.flt" COMMAND ${JIT_TEST_COMMAND})

    set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "${JIT_TEST_ENVIRONMENT}")
    if(TEST_NAME STREQUAL "concurrent_compile")
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_PROFILESTATS=1")
    endif()
    if(TEST_NAME STREQUAL "thread_exit_mremap")
      # The smallest size, to have code buffers get full as often as possible
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_MAXCODEBUFFERSIZE=16777216")
    endif()

    if(TEST_NAME MATCHES "^code_buffer_(reuse|reuse_mt|thread)$")
      # The smallest size, to have the first code buffer get full early
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_INITIALCODEBUFFERSIZE=16777216")
    endif()

    if(TEST_NAME STREQUAL "thunk_testlib")
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_THUNKCONFIG=${CMAKE_SOURCE_DIR}/Data/CI/FEXLinuxTestsThunks.json")
    endif()

    if(TEST_NAME STREQUAL "execveat_memfd")
      # The test installs seccomp filters. Even if FEX is installed, its programs should run in the FEX under test.
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_NEEDSSECCOMP=1;FEX_PORTABLE=1")
    endif()

    if(TEST_NAME STREQUAL "execve_elf_interpreter" OR TEST_NAME STREQUAL "execve_elf_interpreter_type")
      # Even if FEX is installed, the programs of the test should run in the FEX under test.
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_PORTABLE=1")
    endif()

    if(TEST_NAME STREQUAL "rdrand")
      # Force use of the software fallback to exercise that path
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_HOSTFEATURES=disablerng;FEX_SOFTWARERNG=1")
    endif()

    if(TEST_NAME STREQUAL "lookup_cache_shrink")
      # The dispatcher only writes to L1 with the L2 cache
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_DISABLEL2CACHE=0")
    endif()

    if(TEST_NAME STREQUAL "syscall_exit")
      # The disk cache has a thread in FEX, which must not keep the process alive
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_DISKCACHE=1")
    endif()

    if(TEST_NAME STREQUAL "diskcache-gap")
      # The test needs blocks stored in the disk cache
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_DISKCACHE=1")
    endif()

    if(TEST_NAME STREQUAL "diskcache-mapped-file")
      # By default, a release build of FEX doesn't read the start of the file
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_DISKCACHE=1")
    endif()

    if(TEST_NAME STREQUAL "diskcache-hits")
      # The test needs blocks from the disk cache, and reads FEX's count of them
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_DISKCACHE=1;FEX_PROFILESTATS=1")
    endif()

    if(TEST_NAME STREQUAL "call_padding")
      # The test reads FEX's compile count. The first translation leaves the code after a call for later.
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_PROFILESTATS=1;FEX_HOTCOUNT=0")
    endif()

    if(TEST_NAME STREQUAL "seccomp_filter")
      # FEX only emulates seccomp with this option
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_NEEDSSECCOMP=1")
    endif()

    if(TEST_NAME STREQUAL "code_buffer_reuse")
      # The test reads FEX's compile count and translation size. Only code from the second step moves to a new code buffer.
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_PROFILESTATS=1;FEX_HOTCOUNT=0")
    endif()

    if(TEST_NAME STREQUAL "smc-inline")
      # The test reads FEX's SMC fault count and translation size
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_PROFILESTATS=1")
    endif()

    if(TEST_NAME STREQUAL "l1_size_in_handler")
      # Only the code for the L2 cache writes to the L1 cache with the size that is in the CPU state
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_DISABLEL2CACHE=0")
    endif()

    if(TEST_NAME STREQUAL "x87_rounding_at_fault")
      # With this option, x87 uses the rounding mode of the host
      add_test(NAME "${TEST_CASE}.reduced_precision.jit.flt" COMMAND ${JIT_TEST_COMMAND})
      set_property(TEST "${TEST_CASE}.reduced_precision.jit.flt" APPEND PROPERTY ENVIRONMENT
        "${JIT_TEST_ENVIRONMENT};FEX_X87REDUCEDPRECISION=1")
      set_property(TEST "${TEST_CASE}.reduced_precision.jit.flt" APPEND PROPERTY SKIP_RETURN_CODE 125)
    endif()

    if(TEST_NAME STREQUAL "unaligned_atomic_faults")
      # The faults have to release the lock of this option
      add_test(NAME "${TEST_CASE}.strict_split_locks.jit.flt" COMMAND ${JIT_TEST_COMMAND})
      set_property(TEST "${TEST_CASE}.strict_split_locks.jit.flt" APPEND PROPERTY ENVIRONMENT
        "${JIT_TEST_ENVIRONMENT};FEX_STRICTINPROCESSSPLITLOCKS=1")
      set_property(TEST "${TEST_CASE}.strict_split_locks.jit.flt" APPEND PROPERTY SKIP_RETURN_CODE 125)
    endif()

    if(TEST_NAME STREQUAL "fork_thread_exit")
      # Each case waits 30 seconds before it reports a hang
      set_property(TEST "${TEST_CASE}.jit.flt" PROPERTY TIMEOUT 302)
    endif()

    if(TEST_NAME STREQUAL "vulkan_procaddr")
      set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY ENVIRONMENT
        "FEX_THUNKCONFIG=${CMAKE_SOURCE_DIR}/Data/CI/VulkanThunks.json;FEX_THUNKHOSTLIBS=${HOSTLIBS_DATA_DIRECTORY}/HostThunks;FEX_THUNKGUESTLIBS=${CMAKE_INSTALL_PREFIX}/share/fex-emu/GuestThunks")
    endif()

    if (ARCHITECTURE_x86_64 AND NOT TEST_NAME STREQUAL "thunk_testlib" AND NOT TEST_NAME STREQUAL "vulkan_procaddr")
      # Add host test case
      add_test(NAME "${TEST_CASE}.host.flt"
        COMMAND ${PYTHON_TEST_RUNNER} "${CMAKE_SOURCE_DIR}/Scripts/guest_test_runner.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/Known_Failures_Host"
        "${CMAKE_CURRENT_SOURCE_DIR}/Expected_Output"
        "${CMAKE_CURRENT_SOURCE_DIR}/Disabled_Tests_Host"
        "${CMAKE_CURRENT_SOURCE_DIR}/Flake_Tests"
        "${TEST_CASE}"
        "host"
        "${BIN_PATH}")
      set_property(TEST "${TEST_CASE}.host.flt" APPEND PROPERTY SKIP_RETURN_CODE 125)
    endif()
    set_property(TEST "${TEST_CASE}.jit.flt" APPEND PROPERTY SKIP_RETURN_CODE 125)
  endforeach()
endfunction()

# Execute combined 32-bit and 64-bit tests.
AddTests("${TESTS}" "FEXLinuxTests_64" 64)
AddTests("${TESTS}" "FEXLinuxTests_32" 32)
# Execute tests that are only 64-bit.
AddTests("${TESTS_64_ONLY}" "FEXLinuxTests_64" 64)
# Execute tests that are only 32-bit.
AddTests("${TESTS_32_ONLY}" "FEXLinuxTests_32" 32)

if(TEST thunk_testlib.64.jit.flt)
  # Ensure libfex_thunk_test is found even when using an uncommon install prefix
  set_property(TEST "thunk_testlib.32.jit.flt" APPEND PROPERTY ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_INSTALL_PREFIX}/lib")
  set_property(TEST "thunk_testlib.64.jit.flt" APPEND PROPERTY ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_INSTALL_PREFIX}/lib")
endif()

# Only emulated
add_custom_target(fex_linux_tests
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  USES_TERMINAL
  COMMAND "ctest" "--output-on-failure" "--timeout" "30" ${TEST_JOB_FLAG} "-R" "\.*\.jit\.flt$$"
  DEPENDS FEXLinuxTests FEXLinuxTests_32 FEX)

# Only host
add_custom_target(fex_linux_tests_host
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  USES_TERMINAL
  COMMAND "ctest" "--output-on-failure" "--timeout" "30" ${TEST_JOB_FLAG} "-R" "\.*\.host\.flt$$"
  DEPENDS FEXLinuxTests FEXLinuxTests_32)

# Both host and emulated
add_custom_target(fex_linux_tests_all
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  USES_TERMINAL
  COMMAND "ctest" "--output-on-failure" "--timeout" "30" ${TEST_JOB_FLAG} "-R" "\.*\.flt$$"
  DEPENDS FEXLinuxTests FEXLinuxTests_32 FEX)

foreach(EXEC_FD_BITNESS 64 32)
  set(EXEC_FD_CHAIN_BIN "${CMAKE_CURRENT_BINARY_DIR}/FEXLinuxTests_${EXEC_FD_BITNESS}/exec_fd_chain.${EXEC_FD_BITNESS}")
  add_test(NAME "exec_fd_chain.${EXEC_FD_BITNESS}.jit.flt"
    COMMAND "$<TARGET_FILE:FEX>" "${EXEC_FD_CHAIN_BIN}")
  # Force the self-reexec fallback. FEX_ROOTFS still comes from the caller environment.
  set_property(TEST "exec_fd_chain.${EXEC_FD_BITNESS}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_PORTABLE=1")
  set_property(TEST "exec_fd_chain.${EXEC_FD_BITNESS}.jit.flt" APPEND PROPERTY ENVIRONMENT "FEX_OUTPUTLOG=stderr")
endforeach()
