# This has its own copy of rpmalloc, which gives pages back like the one in the Windows DLLs. So it can't link FEXCore, which has another.
if (ENABLE_FEX_ALLOCATOR)
  add_executable(FEXCore_Tests_KeptPages KeptPages.cpp Heap.c)
  target_link_libraries(FEXCore_Tests_KeptPages PRIVATE Catch2::Catch2WithMain)
  target_include_directories(FEXCore_Tests_KeptPages PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../Source/"
    "${CMAKE_SOURCE_DIR}/External/rpmalloc/")
  target_compile_definitions(FEXCore_Tests_KeptPages PRIVATE ENABLE_OVERRIDE=0)
  set_target_properties(FEXCore_Tests_KeptPages PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/FEXCore_Tests")
  catch_discover_tests(FEXCore_Tests_KeptPages TEST_SUFFIX ".KeptPages.FEXCore_Tests")
endif()
