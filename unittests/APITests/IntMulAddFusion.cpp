// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct MulAddTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;

  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 2;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'9123ULL;

  explicit MulAddTestEnv(bool EnableDisasm = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    // Force AdvSIMD + 256-bit AVX128 split (no SVE) so both scalar and 128/256-bit
    // AdvSIMD MLA/MLS paths are exercised deterministically on all hosts.
    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.IsInstCountCI = EnableDisasm;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~MulAddTestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }

  uint8_t* DataPage() const {
    return Mem + PageSize;
  }

  uint8_t* StackTop() const {
    return Mem + PageSize + 2048;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  void LoadCode(std::span<const uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  // Compiles Bytes without a trailing `ret` (0xC3) and returns the hot disassembly lines before `udf #0x420f`.
  fextl::vector<fextl::string> CompileHotDisasm(std::span<const uint8_t> BytesWithRet, uint64_t InstCount) {
    REQUIRE(Capture.has_value());
    REQUIRE(!BytesWithRet.empty());
    REQUIRE(BytesWithRet.back() == 0xC3);
    LoadCode(BytesWithRet.first(BytesWithRet.size() - 1));
    Capture->Compile(*CTX, Thread, CodeRIP(), InstCount);
    const auto EndIdx = FindFirstContaining(Capture->Lines, "udf #0x420f");
    REQUIRE(EndIdx.has_value());
    return fextl::vector<fextl::string>(Capture->Lines.begin(), Capture->Lines.begin() + *EndIdx);
  }

  void ResetState() {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.xmm.sse.data, 0, sizeof(State.xmm.sse.data));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));
    State.flags[FEXCore::X86State::RFLAG_CF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_PF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_AF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_ZF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_SF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_OF_RAW_LOC] = 0;
  }

  void RunGuest(std::span<const uint8_t> Bytes) {
    LoadCode(Bytes);
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }

  void SetYMM32(size_t Reg, const std::array<uint32_t, 8>& Lanes) {
    auto& State = Thread->CurrentFrame->State;
    std::memcpy(&State.xmm.sse.data[Reg][0], Lanes.data(), 16);
    std::memcpy(&State.avx_high[Reg][0], Lanes.data() + 4, 16);
    Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
  }

  std::array<uint32_t, 8> GetYMM32(size_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    std::array<uint32_t, 8> Lanes {};
    std::memcpy(Lanes.data(), &State.xmm.sse.data[Reg][0], 16);
    std::memcpy(Lanes.data() + 4, &State.avx_high[Reg][0], 16);
    return Lanes;
  }

  void SetYMM16(size_t Reg, const std::array<uint16_t, 16>& Lanes) {
    auto& State = Thread->CurrentFrame->State;
    std::memcpy(&State.xmm.sse.data[Reg][0], Lanes.data(), 16);
    std::memcpy(&State.avx_high[Reg][0], Lanes.data() + 8, 16);
  }

  std::array<uint16_t, 16> GetYMM16(size_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    std::array<uint16_t, 16> Lanes {};
    std::memcpy(Lanes.data(), &State.xmm.sse.data[Reg][0], 16);
    std::memcpy(Lanes.data() + 8, &State.avx_high[Reg][0], 16);
    return Lanes;
  }
};

// x86-64 test snippets (assembled with nasm, all ending with ret = 0xC3):
// madd32: imul eax, ecx; add eax, edx; test rsi, rdi; ret
constexpr std::array<uint8_t, 9> kMadd32 = {0x0F, 0xAF, 0xC1, 0x01, 0xD0, 0x48, 0x85, 0xFE, 0xC3};
// madd64: imul rax, rcx; add rax, rdx; test rsi, rdi; ret
constexpr std::array<uint8_t, 11> kMadd64 = {0x48, 0x0F, 0xAF, 0xC1, 0x48, 0x01, 0xD0, 0x48, 0x85, 0xFE, 0xC3};
// lea32: imul eax, ecx; lea eax, [eax + edx]; test rsi, rdi; ret
constexpr std::array<uint8_t, 11> kLea32 = {0x0F, 0xAF, 0xC1, 0x67, 0x8D, 0x04, 0x10, 0x48, 0x85, 0xFE, 0xC3};
// lea64addr_32dst: imul eax, ecx; lea eax, [rax + rdx]; test rsi, rdi; ret
constexpr std::array<uint8_t, 10> kLea64Addr32Dst = {0x0F, 0xAF, 0xC1, 0x8D, 0x04, 0x10, 0x48, 0x85, 0xFE, 0xC3};
// lea64: imul rax, rcx; lea rax, [rax + rdx]; test rsi, rdi; ret
constexpr std::array<uint8_t, 12> kLea64 = {0x48, 0x0F, 0xAF, 0xC1, 0x48, 0x8D, 0x04, 0x10, 0x48, 0x85, 0xFE, 0xC3};
// horner32: imul eax, ecx; add eax, edx; imul eax, r8d; add eax, r9d; test rsi, rdi; ret
constexpr std::array<uint8_t, 16> kHorner32 = {0x0F, 0xAF, 0xC1, 0x01, 0xD0, 0x41, 0x0F, 0xAF,
                                               0xC0, 0x44, 0x01, 0xC8, 0x48, 0x85, 0xFE, 0xC3};
// msub32: imul eax, ecx; sub edx, eax; mov eax, ebx; test rsi, rdi; ret
constexpr std::array<uint8_t, 11> kMsub32 = {0x0F, 0xAF, 0xC1, 0x29, 0xC2, 0x89, 0xD8, 0x48, 0x85, 0xFE, 0xC3};
// msub64: imul rax, rcx; sub rdx, rax; mov rax, rbx; test rsi, rdi; ret
constexpr std::array<uint8_t, 14> kMsub64 = {0x48, 0x0F, 0xAF, 0xC1, 0x48, 0x29, 0xC2, 0x48, 0x89, 0xD8, 0x48, 0x85, 0xFE, 0xC3};
// sub_noncomm32: imul eax, ecx; sub eax, edx; test rsi, rdi; ret
constexpr std::array<uint8_t, 9> kSubNonComm32 = {0x0F, 0xAF, 0xC1, 0x29, 0xD0, 0x48, 0x85, 0xFE, 0xC3};
// sub_noncomm64: imul rax, rcx; sub rax, rdx; test rsi, rdi; ret
constexpr std::array<uint8_t, 11> kSubNonComm64 = {0x48, 0x0F, 0xAF, 0xC1, 0x48, 0x29, 0xD0, 0x48, 0x85, 0xFE, 0xC3};
// mneg32: imul eax, ecx; neg eax; test rsi, rdi; ret
constexpr std::array<uint8_t, 9> kMneg32 = {0x0F, 0xAF, 0xC1, 0xF7, 0xD8, 0x48, 0x85, 0xFE, 0xC3};
// mneg64: imul rax, rcx; neg rax; test rsi, rdi; ret
constexpr std::array<uint8_t, 11> kMneg64 = {0x48, 0x0F, 0xAF, 0xC1, 0x48, 0xF7, 0xD8, 0x48, 0x85, 0xFE, 0xC3};
// sub_zero32: xor edx, edx; imul eax, ecx; sub edx, eax; mov eax, ebx; test rsi, rdi; ret
constexpr std::array<uint8_t, 13> kSubZero32 = {0x31, 0xD2, 0x0F, 0xAF, 0xC1, 0x29, 0xC2, 0x89, 0xD8, 0x48, 0x85, 0xFE, 0xC3};
// smaddl: movsxd rax, ecx; movsxd rdx, ebx; imul rax, rdx; add r8, rax; xor edx, edx; mov eax, 1; ret
constexpr std::array<uint8_t, 21> kSMaddL = {0x48, 0x63, 0xC1, 0x48, 0x63, 0xD3, 0x48, 0x0F, 0xAF, 0xC2, 0x49,
                                             0x01, 0xC0, 0x31, 0xD2, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
// smsubl: movsxd rax, ecx; movsxd rdx, ebx; imul rax, rdx; sub r8, rax; xor edx, edx; mov eax, 1; ret
constexpr std::array<uint8_t, 21> kSMsubL = {0x48, 0x63, 0xC1, 0x48, 0x63, 0xD3, 0x48, 0x0F, 0xAF, 0xC2, 0x49,
                                             0x29, 0xC0, 0x31, 0xD2, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
// smnegl: movsxd rax, ecx; movsxd rdx, ebx; imul rax, rdx; neg rax; xor edx, edx; ret
constexpr std::array<uint8_t, 16> kSMnegL = {0x48, 0x63, 0xC1, 0x48, 0x63, 0xD3, 0x48, 0x0F,
                                             0xAF, 0xC2, 0x48, 0xF7, 0xD8, 0x31, 0xD2, 0xC3};
// umaddl: mov eax, ecx; mov edx, ebx; imul rax, rdx; add r8, rax; xor edx, edx; mov eax, 1; ret
constexpr std::array<uint8_t, 19> kUMaddL = {0x89, 0xC8, 0x89, 0xDA, 0x48, 0x0F, 0xAF, 0xC2, 0x49, 0x01,
                                             0xC0, 0x31, 0xD2, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
// umsubl: mov eax, ecx; mov edx, ebx; imul rax, rdx; sub r8, rax; xor edx, edx; mov eax, 1; ret
constexpr std::array<uint8_t, 19> kUMsubL = {0x89, 0xC8, 0x89, 0xDA, 0x48, 0x0F, 0xAF, 0xC2, 0x49, 0x29,
                                             0xC0, 0x31, 0xD2, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
// umnegl: mov eax, ecx; mov edx, ebx; imul rax, rdx; neg rax; xor edx, edx; ret
constexpr std::array<uint8_t, 14> kUMnegL = {0x89, 0xC8, 0x89, 0xDA, 0x48, 0x0F, 0xAF, 0xC2, 0x48, 0xF7, 0xD8, 0x31, 0xD2, 0xC3};
// sxtw_mul32_guard: imul eax, ecx; movsxd rax, eax; add r8, rax; xor eax, eax; test rsi, rdi; ret
constexpr std::array<uint8_t, 14> kSxtwMul32Guard = {0x0F, 0xAF, 0xC1, 0x48, 0x98, 0x49, 0x01, 0xC0, 0x31, 0xC0, 0x48, 0x85, 0xFE, 0xC3};
// uxtw_mul32_guard: imul eax, ecx; add r8, rax; xor eax, eax; test rsi, rdi; ret
constexpr std::array<uint8_t, 12> kUxtwMul32Guard = {0x0F, 0xAF, 0xC1, 0x49, 0x01, 0xC0, 0x31, 0xC0, 0x48, 0x85, 0xFE, 0xC3};
// smaddl_square: movsxd rax, ecx; imul rax, rax; add r8, rax; xor eax, eax; test rsi, rdi; ret
constexpr std::array<uint8_t, 16> kSMaddLSquare = {0x48, 0x63, 0xC1, 0x48, 0x0F, 0xAF, 0xC0, 0x49,
                                                   0x01, 0xC0, 0x31, 0xC0, 0x48, 0x85, 0xFE, 0xC3};
// umaddl_square: mov eax, ecx; imul rax, rax; add r8, rax; xor eax, eax; test rsi, rdi; ret
constexpr std::array<uint8_t, 15> kUMaddLSquare = {0x89, 0xC8, 0x48, 0x0F, 0xAF, 0xC0, 0x49, 0x01,
                                                   0xC0, 0x31, 0xC0, 0x48, 0x85, 0xFE, 0xC3};
// live_interm: imul eax, ecx; add edx, eax; test rsi, rdi; ret
constexpr std::array<uint8_t, 9> kLiveInterm = {0x0F, 0xAF, 0xC1, 0x01, 0xC2, 0x48, 0x85, 0xFE, 0xC3};
// live_add_flags: imul eax, ecx; add eax, edx; pushfq; pop r11; ret
constexpr std::array<uint8_t, 9> kLiveAddFlags = {0x0F, 0xAF, 0xC1, 0x01, 0xD0, 0x9C, 0x41, 0x5B, 0xC3};
// live_imul_flags_lea: imul eax, ecx; lea eax, [eax + edx]; pushfq; pop r11; ret
constexpr std::array<uint8_t, 11> kLiveImulFlagsLea = {0x0F, 0xAF, 0xC1, 0x67, 0x8D, 0x04, 0x10, 0x9C, 0x41, 0x5B, 0xC3};
// sra_clobber: imul r8d, eax; mov eax, 99; add r8d, edx; test rsi, rdi; ret
constexpr std::array<uint8_t, 16> kSraClobber = {0x44, 0x0F, 0xAF, 0xC0, 0xB8, 0x63, 0x00, 0x00,
                                                 0x00, 0x41, 0x01, 0xD0, 0x48, 0x85, 0xFE, 0xC3};
// mem_load_add: imul eax, ecx; add eax, dword [rbx]; test rsi, rdi; ret
constexpr std::array<uint8_t, 9> kMemLoadAdd = {0x0F, 0xAF, 0xC1, 0x03, 0x03, 0x48, 0x85, 0xFE, 0xC3};
// avx2_vpmulld_vpaddd: vpmulld ymm0, ymm1, ymm2; vpaddd ymm3, ymm3, ymm0; vpxor ymm0, ymm0, ymm0; ret
constexpr std::array<uint8_t, 14> kAvx2VpmulldVpaddd = {0xC4, 0xE2, 0x75, 0x40, 0xC2, 0xC5, 0xE5, 0xFE, 0xD8, 0xC5, 0xFD, 0xEF, 0xC0, 0xC3};
// avx2_vpmulld_vpsubd: vpmulld ymm0, ymm1, ymm2; vpsubd ymm3, ymm3, ymm0; vpxor ymm0, ymm0, ymm0; ret
constexpr std::array<uint8_t, 14> kAvx2VpmulldVpsubd = {0xC4, 0xE2, 0x75, 0x40, 0xC2, 0xC5, 0xE5, 0xFA, 0xD8, 0xC5, 0xFD, 0xEF, 0xC0, 0xC3};
// avx2_vpmullw_vpaddw: vpmullw ymm0, ymm1, ymm2; vpaddw ymm3, ymm3, ymm0; vpxor ymm0, ymm0, ymm0; ret
constexpr std::array<uint8_t, 13> kAvx2VpmullwVpaddw = {0xC5, 0xF5, 0xD5, 0xC2, 0xC5, 0xE5, 0xFD, 0xD8, 0xC5, 0xFD, 0xEF, 0xC0, 0xC3};
// avx2_vpmullw_vpsubw: vpmullw ymm0, ymm1, ymm2; vpsubw ymm3, ymm3, ymm0; vpxor ymm0, ymm0, ymm0; ret
constexpr std::array<uint8_t, 13> kAvx2VpmullwVpsubw = {0xC5, 0xF5, 0xD5, 0xC2, 0xC5, 0xE5, 0xF9, 0xD8, 0xC5, 0xFD, 0xEF, 0xC0, 0xC3};
// avx128_live_addend: vpmulld xmm0, xmm1, xmm2; vpaddd xmm0, xmm0, xmm3; ret
constexpr std::array<uint8_t, 10> kAvx128LiveAddend = {0xC4, 0xE2, 0x71, 0x40, 0xC2, 0xC5, 0xF9, 0xFE, 0xC3, 0xC3};
// avx128_live_minuend: vpmulld xmm0, xmm1, xmm2; vpsubd xmm0, xmm3, xmm0; ret
constexpr std::array<uint8_t, 10> kAvx128LiveMinuend = {0xC4, 0xE2, 0x71, 0x40, 0xC2, 0xC5, 0xE1, 0xFA, 0xC0, 0xC3};
// avx128_alias_acc_a: vpmulld xmm0, xmm1, xmm2; vpaddd xmm1, xmm1, xmm0; vpxor xmm0, xmm0, xmm0; ret
constexpr std::array<uint8_t, 14> kAvx128AliasAccA = {0xC4, 0xE2, 0x71, 0x40, 0xC2, 0xC5, 0xF1, 0xFE, 0xC8, 0xC5, 0xF9, 0xEF, 0xC0, 0xC3};
// avx128_alias_acc_b: vpmulld xmm0, xmm1, xmm2; vpaddd xmm2, xmm2, xmm0; vpxor xmm0, xmm0, xmm0; ret
constexpr std::array<uint8_t, 14> kAvx128AliasAccB = {0xC4, 0xE2, 0x71, 0x40, 0xC2, 0xC5, 0xE9, 0xFE, 0xD0, 0xC5, 0xF9, 0xEF, 0xC0, 0xC3};
// avx128_alias_all: vpmulld xmm0, xmm1, xmm1; vpaddd xmm1, xmm1, xmm0; vpxor xmm0, xmm0, xmm0; ret
constexpr std::array<uint8_t, 14> kAvx128AliasAll = {0xC4, 0xE2, 0x71, 0x40, 0xC1, 0xC5, 0xF1, 0xFE, 0xC8, 0xC5, 0xF9, 0xEF, 0xC0, 0xC3};
// avx128_noncomm_sub: vpmulld xmm0, xmm1, xmm2; vpsubd xmm0, xmm0, xmm3; ret
constexpr std::array<uint8_t, 10> kAvx128NonCommSub = {0xC4, 0xE2, 0x71, 0x40, 0xC2, 0xC5, 0xF9, 0xFA, 0xC3, 0xC3};
// avx2_fpr_clobber: vpmulld ymm0, ymm1, ymm2; vpxor ymm1, ymm1, ymm1; vpaddd ymm3, ymm3, ymm0; vpxor ymm0, ymm0, ymm0; ret
constexpr std::array<uint8_t, 18> kAvx2FprClobber = {0xC4, 0xE2, 0x75, 0x40, 0xC2, 0xC5, 0xF5, 0xEF, 0xC9,
                                                     0xC5, 0xE5, 0xFE, 0xD8, 0xC5, 0xFD, 0xEF, 0xC0, 0xC3};
} // namespace

TEST_CASE("Scalar madd, lea, and chained Horner multiply-accumulate execute accurately", "[IntMulAddFusion]") {
  MulAddTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;

  constexpr std::array<std::array<uint64_t, 3>, 6> Cases = {{
    {0xDEAD'BEEF'0000'0007ULL, 0xCAFE'BABE'0000'0005ULL, 0x1234'5678'0000'0064ULL},
    {0xFFFF'FFFF'8000'0000ULL, 0x0000'0001'FFFF'FFFFULL, 0xAAAA'BBBB'0000'0001ULL},
    {0x0000'0000'7FFF'FFFFULL, 0x0000'0000'7FFF'FFFFULL, 0x0000'0000'8000'0000ULL},
    {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL},
    {0x8000'0000'0000'0000ULL, 0x0000'0000'0000'0003ULL, 0x7FFF'FFFF'FFFF'FFFFULL},
    {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3211ULL, 0x0F0E'0D0C'0B0A'0908ULL},
  }};

  for (const auto& [A, B, C] : Cases) {
    const uint32_t Exp32 = static_cast<uint32_t>(static_cast<uint32_t>(A) * static_cast<uint32_t>(B) + static_cast<uint32_t>(C));
    const uint64_t Exp64 = A * B + C;

    for (const std::span<const uint8_t> Code :
         {std::span<const uint8_t>(kMadd32), std::span<const uint8_t>(kLea32), std::span<const uint8_t>(kLea64Addr32Dst)}) {
      Env.ResetState();
      Regs[FEXCore::X86State::REG_RAX] = A;
      Regs[FEXCore::X86State::REG_RCX] = B;
      Regs[FEXCore::X86State::REG_RDX] = C;
      Env.RunGuest(Code);
      CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp32));
    }

    for (const std::span<const uint8_t> Code : {std::span<const uint8_t>(kMadd64), std::span<const uint8_t>(kLea64)}) {
      Env.ResetState();
      Regs[FEXCore::X86State::REG_RAX] = A;
      Regs[FEXCore::X86State::REG_RCX] = B;
      Regs[FEXCore::X86State::REG_RDX] = C;
      Env.RunGuest(Code);
      CHECK(Regs[FEXCore::X86State::REG_RAX] == Exp64);
    }

    // Chained Horner/dot-product: ((a * b + c) * r8 + r9) mod 2^32
    constexpr uint32_t R8 = 0x1357'9BDFU;
    constexpr uint32_t R9 = 0x8000'0005U;
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_RDX] = C;
    Regs[FEXCore::X86State::REG_R8] = 0x5555'5555'0000'0000ULL | R8;
    Regs[FEXCore::X86State::REG_R9] = 0xAAAA'AAAA'0000'0000ULL | R9;
    Env.RunGuest(kHorner32);
    const uint32_t ExpHorner = static_cast<uint32_t>(Exp32 * R8 + R9);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(ExpHorner));
  }
}

TEST_CASE("Scalar msub, non-commutative sub, and mneg execute accurately", "[IntMulAddFusion]") {
  MulAddTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;

  constexpr std::array<std::array<uint64_t, 3>, 5> Cases = {{
    {0xDEAD'0000'0000'0007ULL, 0xBEEF'0000'0000'0005ULL, 0x1111'0000'0000'0064ULL},
    {0x0000'0000'8000'0000ULL, 0x0000'0000'0000'0001ULL, 0x0000'0000'0000'0000ULL},
    {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0x0000'0000'0000'0000ULL},
    {0x8000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x8000'0000'0000'0000ULL},
    {0x1234'5678'9ABC'DEF0ULL, 0x0FED'CBA9'8765'4321ULL, 0x55AA'55AA'55AA'55AAULL},
  }};

  for (const auto& [A, B, Acc] : Cases) {
    const uint32_t A32 = static_cast<uint32_t>(A);
    const uint32_t B32 = static_cast<uint32_t>(B);
    const uint32_t Acc32 = static_cast<uint32_t>(Acc);
    constexpr uint64_t SentinelRBX = 0x1357'2468'9ABC'DEF0ULL;

    // msub32: edx = edx - eax * ecx; eax = ebx
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_RDX] = Acc;
    Regs[FEXCore::X86State::REG_RBX] = SentinelRBX;
    Env.RunGuest(kMsub32);
    CHECK(Regs[FEXCore::X86State::REG_RDX] == static_cast<uint64_t>(static_cast<uint32_t>(Acc32 - A32 * B32)));
    CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<uint32_t>(SentinelRBX)));

    // msub64: rdx = rdx - rax * rcx; rax = rbx
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_RDX] = Acc;
    Regs[FEXCore::X86State::REG_RBX] = SentinelRBX;
    Env.RunGuest(kMsub64);
    CHECK(Regs[FEXCore::X86State::REG_RDX] == (Acc - A * B));
    CHECK(Regs[FEXCore::X86State::REG_RAX] == SentinelRBX);

    // Non-commutative guard (32-bit): eax = eax * ecx - edx (NOT edx - eax * ecx)
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_RDX] = Acc;
    Env.RunGuest(kSubNonComm32);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<uint32_t>(A32 * B32 - Acc32)));

    // Non-commutative guard (64-bit): rax = rax * rcx - rdx
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_RDX] = Acc;
    Env.RunGuest(kSubNonComm64);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (A * B - Acc));

    // mneg32: eax = -(eax * ecx)
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Env.RunGuest(kMneg32);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<uint32_t>(0U - A32 * B32)));

    // mneg64: rax = -(rax * rcx)
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Env.RunGuest(kMneg64);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (0ULL - A * B));

    // sub from zero: edx = 0 - eax * ecx
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_RBX] = SentinelRBX;
    Env.RunGuest(kSubZero32);
    CHECK(Regs[FEXCore::X86State::REG_RDX] == static_cast<uint64_t>(static_cast<uint32_t>(0U - A32 * B32)));
  }
}

TEST_CASE("Widening smaddl/smsubl/smnegl/umaddl/umsubl/umnegl and 32-bit truncation guards execute accurately", "[IntMulAddFusion]") {
  MulAddTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;

  constexpr std::array<std::array<uint64_t, 3>, 6> Cases = {{
    {0xDEAD'BEEF'0001'0000ULL, 0xCAFE'BABE'0001'0000ULL, 0x0000'0000'0000'0005ULL},
    {0x1111'2222'7FFF'FFFFULL, 0x3333'4444'0000'0002ULL, 0x0000'0000'0000'0000ULL},
    {0xAAAA'BBBB'8000'0000ULL, 0xCCCC'DDDD'8000'0000ULL, 0x1000'0000'0000'0007ULL},
    {0x5555'6666'FFFF'FFFFULL, 0x7777'8888'FFFF'FFFFULL, 0x0000'0000'0000'0009ULL},
    {0x9999'0000'FFFF'FFFBULL, 0x8888'0000'0000'000DULL, 0x0000'0001'0000'0000ULL},
    {0xFFFF'FFFF'7FFF'FFFFULL, 0xFFFF'FFFF'7FFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL},
  }};

  for (const auto& [A, B, Acc] : Cases) {
    const int64_t SA = static_cast<int32_t>(static_cast<uint32_t>(A));
    const int64_t SB = static_cast<int32_t>(static_cast<uint32_t>(B));
    const uint64_t UA = static_cast<uint32_t>(A);
    const uint64_t UB = static_cast<uint32_t>(B);
    const uint64_t SProd = static_cast<uint64_t>(SA * SB);
    const uint64_t UProd = UA * UB;

    // smaddl
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_RBX] = B;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kSMaddL);
    CHECK(Regs[FEXCore::X86State::REG_R8] == (Acc + SProd));
    CHECK(Regs[FEXCore::X86State::REG_RDX] == 0);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 1);

    // smsubl
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_RBX] = B;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kSMsubL);
    CHECK(Regs[FEXCore::X86State::REG_R8] == (Acc - SProd));

    // smnegl
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_RBX] = B;
    Env.RunGuest(kSMnegL);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (0ULL - SProd));
    CHECK(Regs[FEXCore::X86State::REG_RDX] == 0);

    // umaddl
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_RBX] = B;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kUMaddL);
    CHECK(Regs[FEXCore::X86State::REG_R8] == (Acc + UProd));
    CHECK(Regs[FEXCore::X86State::REG_RDX] == 0);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 1);

    // umsubl
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_RBX] = B;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kUMsubL);
    CHECK(Regs[FEXCore::X86State::REG_R8] == (Acc - UProd));

    // umnegl
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_RBX] = B;
    Env.RunGuest(kUMnegL);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (0ULL - UProd));

    // Squaring (same operand on both inputs)
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kSMaddLSquare);
    CHECK(Regs[FEXCore::X86State::REG_R8] == (Acc + static_cast<uint64_t>(SA * SA)));

    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = A;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kUMaddLSquare);
    CHECK(Regs[FEXCore::X86State::REG_R8] == (Acc + UA * UA));

    // CRITICAL NEGATIVE GUARD 1: SXTW(Mul32(a, b)) + acc MUST truncate product to 32 bits before sign-extending!
    const uint32_t Prod32 = static_cast<uint32_t>(UA * UB);
    const uint64_t ExpSxtwMul32 = Acc + static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Prod32)));
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kSxtwMul32Guard);
    CHECK(Regs[FEXCore::X86State::REG_R8] == ExpSxtwMul32);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 0);

    // CRITICAL NEGATIVE GUARD 2: UXTW(Mul32(a, b)) + acc MUST truncate product to 32 bits before zero-extending!
    const uint64_t ExpUxtwMul32 = Acc + static_cast<uint64_t>(Prod32);
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = A;
    Regs[FEXCore::X86State::REG_RCX] = B;
    Regs[FEXCore::X86State::REG_R8] = Acc;
    Env.RunGuest(kUxtwMul32Guard);
    CHECK(Regs[FEXCore::X86State::REG_R8] == ExpUxtwMul32);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 0);
  }
}

TEST_CASE("Scalar guards: live intermediate, live flags, SRA clobber, and memory load boundary", "[IntMulAddFusion]") {
  MulAddTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;

  // 1. Live intermediate product must be preserved in RAX while RDX gets RDX + RAX*RCX.
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 17;
  Regs[FEXCore::X86State::REG_RCX] = 23;
  Regs[FEXCore::X86State::REG_RDX] = 100;
  Env.RunGuest(kLiveInterm);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 391ULL);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == 491ULL);

  // 2. Live ADD flags must remain exact.
  constexpr uint64_t kCF = 1ULL << 0;
  constexpr uint64_t kPF = 1ULL << 2;
  constexpr uint64_t kAF = 1ULL << 4;
  constexpr uint64_t kZF = 1ULL << 6;
  constexpr uint64_t kSF = 1ULL << 7;
  constexpr uint64_t kOF = 1ULL << 11;

  struct AddFlagCase {
    uint32_t A, B, D;
    bool CF, ZF, SF, OF, AF, PF;
  };
  constexpr std::array<AddFlagCase, 4> AddCases = {{
    // 0x7FFFFFFF * 1 + 1 = 0x80000000 -> SF=1, OF=1, AF=1, PF=1, CF=0, ZF=0
    {0x7FFF'FFFFU, 1U, 1U, false, false, true, true, true, true},
    // 0xFFFFFFFF * 1 + 1 = 0x00000000 -> CF=1, ZF=1, AF=1, PF=1, SF=0, OF=0
    {0xFFFF'FFFFU, 1U, 1U, true, true, false, false, true, true},
    // 3 * 5 + 7 = 22 (0x16, low byte has 3 ones -> PF=0)
    {3U, 5U, 7U, false, false, false, false, true, false},
    // 0x80000000 * 1 + 0x80000000 = 0 -> CF=1, ZF=1, OF=1, PF=1, SF=0, AF=0
    {0x8000'0000U, 1U, 0x8000'0000U, true, true, false, true, false, true},
  }};
  for (const auto& C : AddCases) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = C.A;
    Regs[FEXCore::X86State::REG_RCX] = C.B;
    Regs[FEXCore::X86State::REG_RDX] = C.D;
    Env.RunGuest(kLiveAddFlags);
    const uint32_t Exp = static_cast<uint32_t>(C.A * C.B + C.D);
    const uint64_t RFlags = Regs[FEXCore::X86State::REG_R11];
    CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp));
    CHECK(((RFlags & kCF) != 0) == C.CF);
    CHECK(((RFlags & kZF) != 0) == C.ZF);
    CHECK(((RFlags & kSF) != 0) == C.SF);
    CHECK(((RFlags & kOF) != 0) == C.OF);
    CHECK(((RFlags & kAF) != 0) == C.AF);
    CHECK(((RFlags & kPF) != 0) == C.PF);
  }

  // 3. Live IMUL flags across LEA must remain exact (LEA must not clobber IMUL CF/OF).
  {
    // Non-overflowing signed 32-bit multiply: 3 * 4 = 12 -> CF=0, OF=0
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = 3;
    Regs[FEXCore::X86State::REG_RCX] = 4;
    Regs[FEXCore::X86State::REG_RDX] = 100;
    Env.RunGuest(kLiveImulFlagsLea);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 112ULL);
    CHECK((Regs[FEXCore::X86State::REG_R11] & (kCF | kOF)) == 0);

    // Overflowing signed 32-bit multiply: 0x40000000 * 4 = 0 (truncated) -> CF=1, OF=1
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = 0x4000'0000U;
    Regs[FEXCore::X86State::REG_RCX] = 4;
    Regs[FEXCore::X86State::REG_RDX] = 77;
    Env.RunGuest(kLiveImulFlagsLea);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 77ULL);
    CHECK((Regs[FEXCore::X86State::REG_R11] & (kCF | kOF)) == (kCF | kOF));
  }

  // 4. SRA input clobber between multiply and add must preserve the pre-clobber input value.
  Env.ResetState();
  Regs[FEXCore::X86State::REG_R8] = 11;
  Regs[FEXCore::X86State::REG_RAX] = 7;
  Regs[FEXCore::X86State::REG_RDX] = 5;
  Env.RunGuest(kSraClobber);
  CHECK(Regs[FEXCore::X86State::REG_R8] == 82ULL); // 11 * 7 + 5, NOT 11 * 99 + 5
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 99ULL);

  // 5. Memory load between multiply and add executes accurately.
  uint32_t MemOperand = 0x1234'5678U;
  std::memcpy(Env.DataPage(), &MemOperand, sizeof(MemOperand));
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 19;
  Regs[FEXCore::X86State::REG_RCX] = 31;
  Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Env.DataPage());
  Env.RunGuest(kMemLoadAdd);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<uint32_t>(19U * 31U + MemOperand)));
}

TEST_CASE("AdvSIMD 128-bit and 256-bit AVX2 vmla/vmls execution and aliasing", "[IntMulAddFusion]") {
  MulAddTestEnv Env;

  constexpr std::array<uint32_t, 8> VecA = {3U, 0xFFFF'FFFEU, 0x8000'0000U, 100U, 7U, 0x7FFF'FFFFU, 0U, 0xDEAD'BEEFU};
  constexpr std::array<uint32_t, 8> VecB = {5U, 9U, 3U, 0xFFFF'FFF9U, 11U, 2U, 42U, 17U};
  constexpr std::array<uint32_t, 8> VecAcc = {1000U, 20U, 1U, 500U, 0xFFFF'FFFFU, 10U, 99U, 0x1234'5678U};
  constexpr std::array<uint32_t, 8> Zero32 = {};

  // 256-bit vpmulld + vpaddd
  {
    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.SetYMM32(3, VecAcc);
    Env.RunGuest(kAvx2VpmulldVpaddd);
    const auto Out = Env.GetYMM32(3);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(Out[i] == static_cast<uint32_t>(VecAcc[i] + VecA[i] * VecB[i]));
    }
    CHECK(Env.GetYMM32(0) == Zero32);
  }

  // 256-bit vpmulld + vpsubd
  {
    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.SetYMM32(3, VecAcc);
    Env.RunGuest(kAvx2VpmulldVpsubd);
    const auto Out = Env.GetYMM32(3);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(Out[i] == static_cast<uint32_t>(VecAcc[i] - VecA[i] * VecB[i]));
    }
    CHECK(Env.GetYMM32(0) == Zero32);
  }

  // 256-bit vpmullw + vpaddw and vpsubw (16-bit lanes)
  {
    std::array<uint16_t, 16> A16 {}, B16 {}, Acc16 {};
    for (size_t i = 0; i < 16; ++i) {
      A16[i] = static_cast<uint16_t>(0x7FF0U + i * 73U);
      B16[i] = static_cast<uint16_t>(0xFFFCU - i * 11U);
      Acc16[i] = static_cast<uint16_t>(100U + i * 1021U);
    }

    Env.ResetState();
    Env.SetYMM16(1, A16);
    Env.SetYMM16(2, B16);
    Env.SetYMM16(3, Acc16);
    Env.RunGuest(kAvx2VpmullwVpaddw);
    const auto OutAdd = Env.GetYMM16(3);
    for (size_t i = 0; i < 16; ++i) {
      CHECK(OutAdd[i] == static_cast<uint16_t>(Acc16[i] + A16[i] * B16[i]));
    }

    Env.ResetState();
    Env.SetYMM16(1, A16);
    Env.SetYMM16(2, B16);
    Env.SetYMM16(3, Acc16);
    Env.RunGuest(kAvx2VpmullwVpsubw);
    const auto OutSub = Env.GetYMM16(3);
    for (size_t i = 0; i < 16; ++i) {
      CHECK(OutSub[i] == static_cast<uint16_t>(Acc16[i] - A16[i] * B16[i]));
    }
  }

  // 128-bit live addend (Dst != Addend) and live minuend (Dst != Minuend)
  {
    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.SetYMM32(3, VecAcc);
    Env.RunGuest(kAvx128LiveAddend);
    const auto Out = Env.GetYMM32(0);
    const auto LiveAcc = Env.GetYMM32(3);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(Out[i] == static_cast<uint32_t>(VecA[i] * VecB[i] + VecAcc[i]));
      CHECK(Out[i + 4] == 0U);
      CHECK(LiveAcc[i] == VecAcc[i]);
    }

    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.SetYMM32(3, VecAcc);
    Env.RunGuest(kAvx128LiveMinuend);
    const auto OutSub = Env.GetYMM32(0);
    const auto LiveMin = Env.GetYMM32(3);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(OutSub[i] == static_cast<uint32_t>(VecAcc[i] - VecA[i] * VecB[i]));
      CHECK(OutSub[i + 4] == 0U);
      CHECK(LiveMin[i] == VecAcc[i]);
    }
  }

  // 128-bit aliasing: acc == a, acc == b, acc == a == b, and non-commutative a*b - acc
  {
    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.RunGuest(kAvx128AliasAccA);
    const auto OutA = Env.GetYMM32(1);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(OutA[i] == static_cast<uint32_t>(VecA[i] + VecA[i] * VecB[i]));
    }

    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.RunGuest(kAvx128AliasAccB);
    const auto OutB = Env.GetYMM32(2);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(OutB[i] == static_cast<uint32_t>(VecB[i] + VecA[i] * VecB[i]));
    }

    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.RunGuest(kAvx128AliasAll);
    const auto OutAll = Env.GetYMM32(1);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(OutAll[i] == static_cast<uint32_t>(VecA[i] + VecA[i] * VecA[i]));
    }

    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.SetYMM32(3, VecAcc);
    Env.RunGuest(kAvx128NonCommSub);
    const auto OutNonComm = Env.GetYMM32(0);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(OutNonComm[i] == static_cast<uint32_t>(VecA[i] * VecB[i] - VecAcc[i]));
    }
  }

  // 256-bit FPR SRA clobber guard: ymm1 is zeroed between vpmulld and vpaddd.
  {
    Env.ResetState();
    Env.SetYMM32(1, VecA);
    Env.SetYMM32(2, VecB);
    Env.SetYMM32(3, VecAcc);
    Env.RunGuest(kAvx2FprClobber);
    const auto Out = Env.GetYMM32(3);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(Out[i] == static_cast<uint32_t>(VecAcc[i] + VecA[i] * VecB[i]));
    }
    CHECK(Env.GetYMM32(1) == Zero32);
    CHECK(Env.GetYMM32(0) == Zero32);
  }
}

TEST_CASE("Disassembly verifies scalar madd/msub/mneg/smaddl/umaddl and AdvSIMD mla/mls fusion and guards", "[IntMulAddFusion]") {
  RequireDisassembly();
  MulAddTestEnv Env(true);

  CHECK(CountContaining(Env.CompileHotDisasm(kMadd32, 3), "madd w") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kMadd64, 3), "madd x") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kLea32, 3), "madd w") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kLea64Addr32Dst, 3), "madd w") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kLea64, 3), "madd x") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kHorner32, 5), "madd w") == 2);

  CHECK(CountContaining(Env.CompileHotDisasm(kMsub32, 4), "msub w") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kMsub64, 4), "msub x") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kSubNonComm32, 3), "msub") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kSubNonComm64, 3), "msub") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kMneg32, 3), "mneg w") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kMneg64, 3), "mneg x") == 1);

  CHECK(CountContaining(Env.CompileHotDisasm(kSMaddL, 6), "smaddl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kSMsubL, 6), "smsubl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kSMnegL, 5), "smnegl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kUMaddL, 6), "umaddl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kUMsubL, 6), "umsubl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kUMnegL, 5), "umnegl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kSMaddLSquare, 5), "smaddl ") == 1);
  CHECK(CountContaining(Env.CompileHotDisasm(kUMaddLSquare, 5), "umaddl ") == 1);

  // Negative widening and guard disassembly checks
  CHECK(CountContaining(Env.CompileHotDisasm(kSxtwMul32Guard, 5), "smaddl") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kUxtwMul32Guard, 4), "umaddl") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kLiveInterm, 3), "madd") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kLiveAddFlags, 2), "madd") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kLiveImulFlagsLea, 2), "madd") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kSraClobber, 4), "madd") == 0);
  CHECK(CountContaining(Env.CompileHotDisasm(kMemLoadAdd, 3), "madd") == 0);

  // 256-bit AVX2 vpmulld + vpaddd / vpsubd fold BOTH 128-bit halves into mla / mls
  CHECK(CountContaining(Env.CompileHotDisasm(kAvx2VpmulldVpaddd, 3), "mla v") == 2);
  CHECK(CountContaining(Env.CompileHotDisasm(kAvx2VpmulldVpsubd, 3), "mls v") == 2);
  CHECK(CountContaining(Env.CompileHotDisasm(kAvx2VpmullwVpaddw, 3), "mla v") == 2);
  CHECK(CountContaining(Env.CompileHotDisasm(kAvx2VpmullwVpsubw, 3), "mls v") == 2);

  // 128-bit live addend / minuend must emit mul + add / mul + sub (ZERO mov + mla / mov + mls)
  {
    const auto AddLines = Env.CompileHotDisasm(kAvx128LiveAddend, 2);
    CHECK(CountContaining(AddLines, "mla ") == 0);
    CHECK(CountContaining(AddLines, "mul v") == 1);
    CHECK(CountContaining(AddLines, "add v") == 1);

    const auto SubLines = Env.CompileHotDisasm(kAvx128LiveMinuend, 2);
    CHECK(CountContaining(SubLines, "mls ") == 0);
    CHECK(CountContaining(SubLines, "mul v") == 1);
    CHECK(CountContaining(SubLines, "sub v") == 1);
  }
}
