// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/LookupCache.h"

#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

// Skips the test when the JIT can't log its disassembly.
inline void RequireDisassembly() {
#ifndef VIXL_DISASSEMBLER
  SKIP("Needs a build with ENABLE_VIXL_DISASSEMBLER");
#endif
}

// Collects the disassembly that the JIT logs, one line per instruction. Lines holds the last compiled block.
// Direct exits still have data after their branch, such as the guest address of the target, and it can look like any instruction.
// In a block with direct exits, only check that something is absent in the lines before the branch, or pick text that the fixed
// low 12 bits of the address can't match.
class DisasmCapture {
public:
  fextl::vector<fextl::string> Lines;

  DisasmCapture() {
    Active = this;
    LogMan::Msg::InstallHandler(HandleMessage);
  }

  ~DisasmCapture() {
    LogMan::Msg::UnInstallHandler();
    Active = nullptr;
  }

  DisasmCapture(const DisasmCapture&) = delete;
  DisasmCapture& operator=(const DisasmCapture&) = delete;

  // Compiles GuestRIP and captures its disassembly. MaxInst 0 means no limit.
  void Compile(FEXCore::Context::Context& CTX, FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst = 0) {
    Lines.clear();
    CTX.CompileRIPCount(Thread, GuestRIP, MaxInst);
#ifdef VIXL_DISASSEMBLER
    DropExitLinkerAddress(Thread, GuestRIP);
#endif
  }

private:
  // The disassembly ends with the address of the exit linker, and an address can look like any instruction. Verifies the
  // address before it drops the two words, so that a layout change can't hide real instructions.
  void DropExitLinkerAddress(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) {
    const auto HostCode = Thread->LookupCache->FindBlock(Thread, GuestRIP);
    REQUIRE(HostCode != 0);
    const auto Linker = Thread->CurrentFrame->Pointers.ExitFunctionLinker;
    constexpr size_t AddressWords = sizeof(Linker) / sizeof(uint32_t);
    REQUIRE(Lines.size() >= AddressWords);
    const size_t CodeWords = Lines.size() - AddressWords;
    REQUIRE(std::memcmp(reinterpret_cast<const void*>(HostCode + CodeWords * sizeof(uint32_t)), &Linker, sizeof(Linker)) == 0);
    Lines.resize(CodeWords);
  }

  static void HandleMessage(LogMan::DebugLevels, const char* Message) {
    const std::string_view View {Message};
    if (View.find("Disassemble Begin") != std::string_view::npos) {
      Active->Lines.clear();
      Active->Capturing = true;
    } else if (View.find("Disassemble End") != std::string_view::npos) {
      Active->Capturing = false;
    } else if (Active->Capturing) {
      Active->Lines.emplace_back(View);
    }
  }

  inline static DisasmCapture* Active {};
  bool Capturing {};
};

inline size_t CountContaining(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  return std::ranges::count_if(Lines, [Needle](const auto& Line) { return Line.find(Needle) != fextl::string::npos; });
}

inline std::optional<size_t> FindFirstContaining(const fextl::vector<fextl::string>& Lines, std::string_view Needle, size_t Start = 0) {
  for (size_t i = Start; i < Lines.size(); ++i) {
    if (Lines[i].find(Needle) != fextl::string::npos) {
      return i;
    }
  }
  return std::nullopt;
}
