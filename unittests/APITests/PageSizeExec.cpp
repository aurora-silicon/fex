// SPDX-License-Identifier: MIT
#include "Common/Linux/PageSizeExec.h"

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

namespace {
std::vector<std::string> Build(std::vector<std::string> Env, unsigned long FD, const char* Path) {
  std::vector<char*> In;
  for (auto& Entry : Env) {
    In.push_back(Entry.data());
  }
  In.push_back(nullptr);

  // Exactly the room the caller has to give.
  std::vector<char*> Out(Env.size() + 3, reinterpret_cast<char*>(~0ULL));
  char FDEntry[40];
  FEX::PageSizeExec::BuildEnvironment(In.data(), FD, Path, FDEntry, Out.data());

  std::vector<std::string> Result;
  for (size_t i = 0; Out.at(i); ++i) {
    Result.emplace_back(Out[i]);
  }
  return Result;
}
using Strings = std::vector<std::string>;
} // namespace

TEST_CASE("PageSizeExec - started by name") {
  CHECK(Build({}, 0, nullptr) == Strings {});
  // A parent FEX's fds stay as they are.
  CHECK(Build({"A=1", "FEX_EXECVEFD=7", "FEX_SECCOMPFD=8"}, 0, "/bin/x") == Strings {"A=1", "FEX_EXECVEFD=7", "FEX_SECCOMPFD=8"});
}

TEST_CASE("PageSizeExec - started by binfmt_misc") {
  CHECK(Build({"A=1", "B="}, 3, "./x") == Strings {"A=1", "B=", "FEX_EXECVEFD=3", "FEX_EXECVEFD_PATH=1"});
  // The kernel's program wins over one in the environment.
  CHECK(Build({"FEX_EXECVEFD_PATH=1", "FEX_EXECVEFD=9", "A=1"}, 3, "/bin/x") == Strings {"A=1", "FEX_EXECVEFD=3", "FEX_EXECVEFD_PATH=1"});
  CHECK(Build({"FEX_EXECVEFDX=9"}, 3, "/bin/x") == Strings {"FEX_EXECVEFDX=9", "FEX_EXECVEFD=3", "FEX_EXECVEFD_PATH=1"});
  CHECK(Build({}, 1048575, "x") == Strings {"FEX_EXECVEFD=1048575", "FEX_EXECVEFD_PATH=1"});
  CHECK(Build({}, 10, "x") == Strings {"FEX_EXECVEFD=10", "FEX_EXECVEFD_PATH=1"});
  // A program without a path.
  CHECK(Build({"FEX_EXECVEFD_PATH=1"}, 3, "/dev/fd/3") == Strings {"FEX_EXECVEFD=3"});
}
