// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace FEXServer::Config {
struct FEXServerOptions {
  bool Kill;
  bool Foreground;
  bool Wait;
  // An x86 program or FEXServerManager started this FEXServer and waits until it is ready.
  bool StartedByProgram;
  uint32_t PersistentTimeout;
};

FEXServerOptions Load(int argc, char** argv);
} // namespace FEXServer::Config
