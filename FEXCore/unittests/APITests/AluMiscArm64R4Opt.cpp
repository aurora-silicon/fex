// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <aarch64/disasm-aarch64.h>
#ifdef VIXL_SIMULATOR
#include <aarch64/simulator-aarch64.h>
#ifdef __x86_64__
#include <immintrin.h>
#endif
#endif
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace {
namespace X86 = FEXCore::X86State;

struct EmptyLayer final : FEXCore::Config::Layer {
  EmptyLayer()
    : Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

struct Signals final : FEXCore::SignalDelegator { };

struct Syscalls final : FEXCore::HLE::SyscallHandler {
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

#ifdef VIXL_SIMULATOR
#ifdef __x86_64__
__attribute__((target("bmi2"))) uint64_t Native(bool Deposit, bool Wide, uint64_t Input, uint64_t Mask) {
  if (!Wide) {
    return Deposit ? _pdep_u32(Input, Mask) : _pext_u32(Input, Mask);
  }
  return Deposit ? _pdep_u64(Input, Mask) : _pext_u64(Input, Mask);
}
#endif

uint64_t Reference(bool Deposit, bool Wide, uint64_t Input, uint64_t Mask) {
#ifdef __x86_64__
  if (__builtin_cpu_supports("bmi2")) {
    return Native(Deposit, Wide, Input, Mask);
  }
#endif
  if (!Wide) {
    Mask = static_cast<uint32_t>(Mask);
  }
  uint64_t Result = 0;
  for (uint64_t Bit = 1; Mask; Bit <<= 1, Mask &= Mask - 1) {
    const uint64_t Selected = Mask & -Mask;
    if (Input & (Deposit ? Bit : Selected)) {
      Result |= Deposit ? Selected : Bit;
    }
  }
  return Result;
}
#endif

struct BMI2Test {
  Signals SignalHandler;
  Syscalls SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> Context;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  alignas(4096) std::array<uint8_t, 4096> Code {};
  size_t Cursor {};
  vixl::aarch64::Decoder Decoder;
  vixl::aarch64::Disassembler Disasm;
#ifdef VIXL_SIMULATOR
  vixl::aarch64::Decoder SimDecoder;
  vixl::aarch64::Simulator Sim {&SimDecoder, stdout, vixl::aarch64::SimStack(64 * 1024).Allocate()};
#endif

  explicit BMI2Test(bool PMULL) {
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::HostFeatures Features {};
    Features.IsInstCountCI = true;
    Features.ProcessFeatures.SupportsAVX = true;
    Features.SupportsPMULL_128Bit = PMULL;
    Context = FEXCore::Context::Context::CreateNewContext(Features);
    Context->SetSignalDelegator(&SignalHandler);
    Context->SetSyscallHandler(&SyscallHandler);
    REQUIRE(Context->InitCore());
    Thread = Context->CreateThread();
    REQUIRE(Thread);
    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    Thread->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Thread->CurrentFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    Decoder.AppendVisitor(&Disasm);
  }

  ~BMI2Test() {
    Context->DestroyThread(Thread);
    Context.reset();
    FEXCore::Config::Shutdown();
  }

  std::span<const uint32_t> Compile(bool Deposit, bool Wide, uint64_t Mask, unsigned Dst, unsigned Count) {
    // movabs rcx, mask; pdep/pext dst, rax, rcx (or the corresponding W=0 operation).
    REQUIRE(Cursor + 16 <= Code.size());
    uint8_t* Guest = Code.data() + Cursor;
    Cursor += 16;
    Guest[0] = 0x48;
    Guest[1] = 0xB9;
    std::memcpy(Guest + 2, &Mask, sizeof(Mask));
    const uint8_t Op[] = {
      0xC4, 0xE2, static_cast<uint8_t>((Wide ? 0x80 : 0) | (Deposit ? 0x7B : 0x7A)), 0xF5, static_cast<uint8_t>(0xC1 | (Dst << 3)), 0xCC};
    std::memcpy(Guest + 10, Op, sizeof(Op));
    const auto RIP = reinterpret_cast<uint64_t>(Guest);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, Count, false, false);
    auto Block = static_cast<FEXCore::Context::ContextImpl*>(Context.get())->CompileCode(Thread, RIP, Count);
    const auto& Compiled = Block.CompiledCode;
    REQUIRE(Compiled.EntryPoints.contains(RIP));
    const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Compiled.BlockBegin);
    const auto* Entry = Compiled.EntryPoints.at(RIP);
    const auto* End = Compiled.BlockBegin + Header->OffsetToBlockTail;
    REQUIRE(End > Entry);
    const std::span<const uint32_t> Words {reinterpret_cast<const uint32_t*>(Entry), static_cast<size_t>(End - Entry) / 4};
    // IsInstCountCI terminates the body with UDF #0x420f.
    const auto Exit = std::ranges::find(Words, 0x420FU);
    REQUIRE(Exit != Words.end());
    return Words.first(Exit - Words.begin());
  }

  void Check(bool Deposit, bool Wide, uint64_t Mask, size_t Expected, std::string_view Mnemonic) {
    const auto MovCount = Compile(Deposit, Wide, Mask, X86::REG_RBX, 1).size();
    for (unsigned Dst : {X86::REG_RBX, X86::REG_RAX, X86::REG_RCX}) {
      CAPTURE(Deposit, Wide, Mask, Dst);
      const auto Words = Compile(Deposit, Wide, Mask, Dst, 2);
      std::string Listing;
      for (const auto& Word : Words) {
        Decoder.Decode(reinterpret_cast<const vixl::aarch64::Instruction*>(&Word));
        Listing += Disasm.GetOutput();
        Listing += '\n';
      }
      INFO(Listing);
      if (Dst == X86::REG_RBX && Expected) {
        CHECK(Words.size() == MovCount + Expected);
        CHECK(Listing.find(Mnemonic) != std::string::npos);
      }
      CHECK((Listing.find("pmull ") != std::string::npos) == (Mnemonic == "pmull "));
#ifdef VIXL_SIMULATOR
      const auto Mapping = static_cast<FEXCore::Context::ContextImpl*>(Context.get())->Dispatcher->MakeSignalDelegatorConfig().SRAGPRMapping;
      uint64_t Random = 0x9E37'79B9'7F4A'7C15ULL;
      const auto Run = [&](uint64_t Input) {
        CAPTURE(Input);
        Sim.WriteXRegister(Mapping[Dst], -1);
        Sim.WriteXRegister(Mapping[X86::REG_RAX], Input);
        const unsigned Flags = Input & 15;
        Sim.ReadNzcv().SetFlags(Flags);
        Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(Words.data()));
        for (size_t i = 0; i < Words.size(); ++i) {
          Sim.ExecuteInstruction();
        }
        CHECK(static_cast<uint64_t>(Sim.ReadXRegister(Mapping[Dst])) == Reference(Deposit, Wide, Input, Mask));
        CHECK(Sim.ReadNzcv().GetFlags() == Flags);
        if (Dst != X86::REG_RAX) {
          CHECK(static_cast<uint64_t>(Sim.ReadXRegister(Mapping[X86::REG_RAX])) == Input);
        }
        if (Dst != X86::REG_RCX) {
          CHECK(static_cast<uint64_t>(Sim.ReadXRegister(Mapping[X86::REG_RCX])) == Mask);
        }
      };
      for (uint64_t Input : {0ULL, ~0ULL, 0x8000'0000ULL, 0x7FFF'FFFFULL, 1ULL << 63, (1ULL << 63) - 1, 0xDEAD'BEEF'FFFF'FFFFULL}) {
        Run(Input);
      }
      for (unsigned Shift : {0, 31, 32, 63, 64}) {
        Run(std::rotl(0xFF00'5501'A55A'8001ULL, Shift));
      }
      for (unsigned i = 0; i < 32; ++i) {
        Random ^= Random << 13;
        Random ^= Random >> 7;
        Random ^= Random << 17;
        Run(Random);
      }
#endif
    }
  }
};
} // namespace

TEST_CASE("BMI2: polynomial squares spread only the selected bits of a Morton lane") {
  BMI2Test Env(true);
  for (bool Wide : {false, true}) {
    Env.Check(true, Wide, 0x5555'5555'5555'5555ULL, 3, "pmull ");
    Env.Check(true, Wide, 0xAAAA'AAAA'AAAA'AAAAULL, 4, "pmull ");
    Env.Check(true, Wide, 0x5555, 3, "pmull ");
    Env.Check(true, Wide, 0x5555'5555, 3, "pmull ");
    Env.Check(true, Wide, 0x5555'5554, 4, "pmull ");
    Env.Check(true, Wide, 0x5555'4555, 0, ""); // A missing interior bit must disqualify a lane.
    Env.Check(true, Wide, 0x1555, 0, "");      // A short lane stays scalar.
  }
  for (unsigned Shift : {31, 32}) {
    Env.Check(true, true, 0x5555ULL << Shift, 4, "pmull ");
  }
  // Every supported lane length, with the highest destination bit exactly at bit 63.
  for (unsigned Bits = 8; Bits <= 32; ++Bits) {
    Env.Check(true, true, 0xAAAA'AAAA'AAAA'AAAAULL << (64 - 2 * Bits), 4, "pmull ");
  }
  Env.Check(true, true, 0xD555'5555'5555'5555ULL, 0, "");
}

TEST_CASE("BMI2: constant PDEP and PEXT work without PMULL") {
  BMI2Test Env(false);
  Env.Check(true, true, 0x5555'5555'5555'5555ULL, 11, "orr ");
  Env.Check(false, true, 0x8000'0000'0000'0001ULL, 2, "bfxil ");
  Env.Check(false, true, 0xFFFF'FFFF'FFFF'FEFFULL, 2, "bfxil ");
  Env.Check(false, true, 0x07FE'0000'0000'03F0ULL, 2, "bfxil ");
  Env.Check(false, false, 0xFFFF'FFFF'8000'7FFFULL, 2, "bfxil ");
  Env.Check(false, false, 0x00FF'00FFULL, 2, "bfxil ");
}
