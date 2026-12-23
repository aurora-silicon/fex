# Fails if a DLL imports from other DLLs than the allowed ones.
# Usage: cmake -DOBJDUMP=<llvm-objdump> -DDLL=<file> "-DALLOWED=<name>,<name>" -P check_dll_imports.cmake

# "cmake -P" does not get the policies of the project. IN_LIST needs one before CMake 4.
cmake_policy(VERSION 3.14)

execute_process(COMMAND "${OBJDUMP}" -p "${DLL}"
  OUTPUT_VARIABLE HEADERS
  RESULT_VARIABLE RESULT)
if (NOT RESULT EQUAL 0)
  message(FATAL_ERROR "Can not read the imports of ${DLL}")
endif()

string(REGEX MATCHALL "DLL Name: [^\r\n]+" IMPORTS "${HEADERS}")
if (NOT IMPORTS)
  message(FATAL_ERROR "Found no imports in ${DLL}")
endif()

string(REPLACE "," ";" ALLOWED "${ALLOWED}")
foreach(IMPORT ${IMPORTS})
  string(REPLACE "DLL Name: " "" IMPORT "${IMPORT}")
  string(STRIP "${IMPORT}" IMPORT)
  if (NOT IMPORT IN_LIST ALLOWED)
    file(REMOVE "${DLL}")
    message(FATAL_ERROR "${DLL} imports from ${IMPORT}. Wine loads this DLL before that one. "
      "Implement the function in Source/Windows/Common/WinAPI instead. \"${OBJDUMP} -p\" shows which one it is.")
  endif()
endforeach()
