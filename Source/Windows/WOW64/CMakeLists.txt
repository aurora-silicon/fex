add_library(wow64fex SHARED
  Module.cpp
  libwow64fex.def
  $<TARGET_OBJECTS:FEXCore_object>)

patch_library_wine(wow64fex)
check_imports(wow64fex ntdll.dll wow64.dll)

target_include_directories(wow64fex PRIVATE
  "${CMAKE_SOURCE_DIR}/Source/Windows/include/"
  "${CMAKE_SOURCE_DIR}/Source/Windows/"
  "${CMAKE_SOURCE_DIR}/Source/")

# Windows ntdll!RtlUnwind / Wow64KiUserCallbackDispatcher -> NtCallbackReturn
# unwinds directly through HandleSyscallImpl -> SEHFrameTrampoline1Args.
# Root CMakeLists disables async unwind tables globally on Clang >= 22.1 MinGW
# for preserve_all fallbacks in FEXCore, which strips .pdata from Module.cpp
# and breaks 32-bit WoW64 GUI callback unwinding.
target_compile_options(wow64fex PRIVATE -fasynchronous-unwind-tables)

target_link_libraries(wow64fex PRIVATE
  FEXCore_Base
  Common
  CommonTools
  CommonWindows
  CommonWindowsRuntime
  wow64_ex
  ntdll_ex)

target_link_options(wow64fex PRIVATE -static -nostdlib -nostartfiles -nodefaultlibs -lc++ -lc++abi -lunwind)
target_link_libraries(wow64fex PRIVATE ${LIBGCC_PATH})
install(TARGETS wow64fex RUNTIME
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
  COMPONENT Runtime)
