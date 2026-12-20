if (NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")
  message(WARNING "GuestCompat Xwayland XKB shims require Clang; skipping GuestCompat build")
  return()
endif()

find_program(FEX_GUEST_COMPAT_LLD ld.lld)
if (NOT FEX_GUEST_COMPAT_LLD)
  message(WARNING "GuestCompat Xwayland XKB shims require ld.lld; skipping GuestCompat build")
  return()
endif()

set(XKB_COMPAT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/XkbCompat.c")
set(LIBDL_STUB_SRC "${CMAKE_CURRENT_BINARY_DIR}/libdl_stub.c")
set(LIBDL_STUB_CONTENT "void* dlsym(void* handle, const char* symbol) {\n  (void)handle;\n  (void)symbol;\n  return (void*)0;\n}\n")

set(_WRITE_STUB TRUE)
if (EXISTS "${LIBDL_STUB_SRC}")
  file(READ "${LIBDL_STUB_SRC}" _EXISTING_STUB)
  if (_EXISTING_STUB STREQUAL "${LIBDL_STUB_CONTENT}")
    set(_WRITE_STUB FALSE)
  endif()
endif()
if (_WRITE_STUB)
  file(WRITE "${LIBDL_STUB_SRC}" "${LIBDL_STUB_CONTENT}")
endif()

function(probe_guest_compat_target ARCH TARGET_TRIPLE OUT_VAR)
  set(_CACHE_VAR "FEX_GUEST_COMPAT_SUPPORTED_${ARCH}")
  if (NOT DEFINED ${_CACHE_VAR})
    set(_PROBE_DIR "${CMAKE_CURRENT_BINARY_DIR}/probe/${ARCH}")
    file(MAKE_DIRECTORY "${_PROBE_DIR}")
    set(_PROBE_SRC "${_PROBE_DIR}/probe.c")
    set(_PROBE_SO "${_PROBE_DIR}/probe.so")
    file(WRITE "${_PROBE_SRC}" "void fex_probe(void) {}\n")
    execute_process(
      COMMAND "${CMAKE_C_COMPILER}"
        "--target=${TARGET_TRIPLE}"
        "--ld-path=${FEX_GUEST_COMPAT_LLD}"
        -nostdlib -shared -fPIC
        -Wl,-z,noexecstack
        -o "${_PROBE_SO}"
        "${_PROBE_SRC}"
      RESULT_VARIABLE _PROBE_RC
      OUTPUT_QUIET
      ERROR_VARIABLE _PROBE_ERR)
    if (_PROBE_RC EQUAL 0 AND EXISTS "${_PROBE_SO}")
      set(${_CACHE_VAR} TRUE CACHE INTERNAL "Clang + ld.lld can link freestanding ${ARCH} guest shims")
    else()
      set(${_CACHE_VAR} FALSE CACHE INTERNAL "Clang + ld.lld can link freestanding ${ARCH} guest shims")
      message(WARNING "GuestCompat ${ARCH} (${TARGET_TRIPLE}) probe failed; skipping ${ARCH} shim: ${_PROBE_ERR}")
    endif()
  endif()
  set(${OUT_VAR} "${${_CACHE_VAR}}" PARENT_SCOPE)
endfunction()

set(GUEST_COMPAT_OUTPUTS)

function(add_guest_xkb_compat ARCH TARGET_TRIPLE)
  probe_guest_compat_target("${ARCH}" "${TARGET_TRIPLE}" _SUPPORTED)
  if (NOT _SUPPORTED)
    return()
  endif()

  set(STUB_SO "${CMAKE_CURRENT_BINARY_DIR}/${ARCH}/libdl.so.2")
  set(OUT_DIR "${CMAKE_BINARY_DIR}/Bin/GuestCompat/${ARCH}")
  set(OUT_SO "${OUT_DIR}/libfex_xkb_compat.so")

  add_custom_command(
    OUTPUT "${STUB_SO}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${ARCH}"
    COMMAND "${CMAKE_C_COMPILER}"
      "--target=${TARGET_TRIPLE}"
      "--ld-path=${FEX_GUEST_COMPAT_LLD}"
      -nostdlib -shared -fPIC
      -Wl,-soname,libdl.so.2
      -Wl,-z,noexecstack
      -o "${STUB_SO}"
      "${LIBDL_STUB_SRC}"
    DEPENDS "${LIBDL_STUB_SRC}"
    COMMENT "Building ${ARCH} libdl stub for GuestCompat"
    VERBATIM)

  add_custom_command(
    OUTPUT "${OUT_SO}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${OUT_DIR}"
    COMMAND "${CMAKE_C_COMPILER}"
      "--target=${TARGET_TRIPLE}"
      "--ld-path=${FEX_GUEST_COMPAT_LLD}"
      -O2 -Wall -Wextra -Werror
      -fPIC -nostdlib -shared
      -Wl,--no-as-needed
      -Wl,-soname,libfex_xkb_compat.so
      -Wl,-z,noexecstack
      -o "${OUT_SO}"
      "${XKB_COMPAT_SRC}"
      "${STUB_SO}"
    DEPENDS "${XKB_COMPAT_SRC}" "${STUB_SO}"
    COMMENT "Building ${ARCH} Xwayland XKB compatibility shim"
    VERBATIM)

  install(FILES "${OUT_SO}"
    DESTINATION "${DATA_DIRECTORY}/GuestCompat/${ARCH}/"
    COMPONENT Runtime)

  list(APPEND GUEST_COMPAT_OUTPUTS "${OUT_SO}")
  set(GUEST_COMPAT_OUTPUTS "${GUEST_COMPAT_OUTPUTS}" PARENT_SCOPE)
endfunction()

add_guest_xkb_compat(x86_64 x86_64-linux-gnu)
add_guest_xkb_compat(i386 i386-linux-gnu)

if (GUEST_COMPAT_OUTPUTS)
  add_custom_target(GuestCompat ALL DEPENDS ${GUEST_COMPAT_OUTPUTS})
endif()
