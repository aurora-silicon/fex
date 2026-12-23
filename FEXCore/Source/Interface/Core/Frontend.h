// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/IR/IR.h"
#include "Utils/crc32.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/fextl/robin_map.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace FEXCore::Context {
class ContextImpl;
}

namespace FEXCore::Frontend {
// Persistent flat sorted-unique set of uint64_t values backed by fextl::vector.
// Retains capacity across clear() calls so steady-state compiles avoid heap allocations.
class FlatOrderedSet final {
public:
  using value_type = uint64_t;
  using iterator = fextl::vector<uint64_t>::iterator;
  using const_iterator = fextl::vector<uint64_t>::const_iterator;
  using reverse_iterator = fextl::vector<uint64_t>::reverse_iterator;
  using const_reverse_iterator = fextl::vector<uint64_t>::const_reverse_iterator;

  void clear() {
    Values.clear();
  }
  bool empty() const {
    return Values.empty();
  }
  size_t size() const {
    return Values.size();
  }
  void reserve(size_t Capacity) {
    Values.reserve(Capacity);
  }

  iterator begin() {
    return Values.begin();
  }
  iterator end() {
    return Values.end();
  }
  const_iterator begin() const {
    return Values.begin();
  }
  const_iterator end() const {
    return Values.end();
  }
  const_iterator cbegin() const {
    return Values.cbegin();
  }
  const_iterator cend() const {
    return Values.cend();
  }
  const_reverse_iterator rbegin() const {
    return Values.rbegin();
  }
  const_reverse_iterator rend() const {
    return Values.rend();
  }

  std::pair<iterator, bool> insert(uint64_t Value) {
    if (Values.empty() || Value > Values.back()) {
      Values.push_back(Value);
      return {Values.end() - 1, true};
    }
    if (Value == Values.back()) {
      return {Values.end() - 1, false};
    }
    auto It = std::lower_bound(Values.begin(), Values.end(), Value);
    if (It != Values.end() && *It == Value) {
      return {It, false};
    }
    return {Values.insert(It, Value), true};
  }

  std::pair<iterator, bool> emplace(uint64_t Value) {
    return insert(Value);
  }

  bool contains(uint64_t Value) const {
    if (Values.empty() || Value > Values.back() || Value < Values.front()) {
      return false;
    }
    auto It = std::lower_bound(Values.begin(), Values.end(), Value);
    return It != Values.end() && *It == Value;
  }

private:
  fextl::vector<uint64_t> Values;
};

// Persistent flat descending-sorted unique set of uint64_t values backed by fextl::vector.
// Stores the minimum element at back() so peek-min and pop-min are O(1) without shifting.
class FlatDescendingSet final {
public:
  using value_type = uint64_t;
  using iterator = fextl::vector<uint64_t>::iterator;
  using const_iterator = fextl::vector<uint64_t>::const_iterator;

  void clear() {
    Values.clear();
  }
  bool empty() const {
    return Values.empty();
  }
  size_t size() const {
    return Values.size();
  }
  void reserve(size_t Capacity) {
    Values.reserve(Capacity);
  }

  void Reset(uint64_t Value) {
    Values.clear();
    Values.push_back(Value);
  }

  uint64_t Min() const {
    return Values.back();
  }

  uint64_t PopMin() {
    const uint64_t MinVal = Values.back();
    Values.pop_back();
    return MinVal;
  }

  std::pair<iterator, bool> insert(uint64_t Value) {
    if (Values.empty() || Value < Values.back()) {
      Values.push_back(Value);
      return {Values.end() - 1, true};
    }
    if (Value == Values.back()) {
      return {Values.end() - 1, false};
    }
    auto It = std::lower_bound(Values.begin(), Values.end(), Value, std::greater<uint64_t> {});
    if (It != Values.end() && *It == Value) {
      return {It, false};
    }
    return {Values.insert(It, Value), true};
  }

  void MergeFrom(const FlatOrderedSet& Source) {
    // Iterate descending so newly discovered targets below the current minimum
    // append in O(1) via push_back().
    for (auto It = Source.rbegin(); It != Source.rend(); ++It) {
      insert(*It);
    }
  }

  bool contains(uint64_t Value) const {
    if (Values.empty() || Value < Values.back() || Value > Values.front()) {
      return false;
    }
    auto It = std::lower_bound(Values.begin(), Values.end(), Value, std::greater<uint64_t> {});
    return It != Values.end() && *It == Value;
  }

  const_iterator begin() const {
    return Values.begin();
  }
  const_iterator end() const {
    return Values.end();
  }

private:
  fextl::vector<uint64_t> Values;
};

class Decoder final {
public:
  static constexpr size_t MAX_INST_SIZE = 15;
  static constexpr size_t MAX_INLINED_LEAF_BODY_INSNS = 4;

  // CRC of the bytes an SMC check validates for Inst, which starts at GuestCode: the decoder's CRC of its own copy, or for an
  // instruction too long for that copy (a FEX thunk), whose InstCRC is 0, the CRC of the guest bytes.
  static uint32_t InstructionCRC(const X86Tables::DecodedInst& Inst, const uint8_t* GuestCode) {
    return Inst.ValidateSize <= MAX_INST_SIZE ? Inst.InstCRC : FEXCore::Utils::crc32(GuestCode, Inst.ValidateSize);
  }

  enum class DecodedBlockStatus {
    SUCCESS,
    INVALID_INST,
    NOEXEC_INST,
    PARTIAL_DECODE_INST,
    BAD_RELOCATION,
    UNIMPLEMENTED_INST,
    BREAKPOINT_0,
    BREAKPOINT_1,
    BREAKPOINT_2,
    BREAKPOINT_3,
  };

  // New code is translated in two steps, as most of the code that a program can reach never runs.
  enum class UnitKind : uint8_t {
    // All code that can be reached from the entry
    Whole,
    // The first step: only the block at the entry. The unit counts how often it is entered. Every branch leaves it, also one to its
    // own start, so that a loop counts as well.
    Counted,
    // The second step, once the count is used up: like Whole. It starts where the function does, as far as that is known, and has the
    // code that used up its count as a second entry, because a loop in there can run for a long time before the function is called again.
    // Also for code that is missing in a function that began with the first step, once a process makes no more counted units.
    Hot,
  };

  enum class DataMaskType : uint8_t { NONE, MOV, BRANCH, DISP, NOP };

  struct DataMask final {
    uint64_t FieldAddress;
    DataMaskType Type;
    uint8_t ValueSize;
  };

  // New Frontend decoding
  struct DecodedBlocks final {
    uint64_t Entry {};
    uint64_t Size {};
    uint64_t NumInstructions {};
    FEXCore::X86Tables::DecodedInst* DecodedInstructions;
    DecodedBlockStatus BlockStatus;
    bool IsEntryPoint {};
    bool ForceFullSMCDetection {};
    fextl::vector<DataMask> DataMasks;
  };

  struct InlinedLeafCall final {
    uint64_t TargetRIP {};
    uint64_t Size {};
    uint8_t NumBodyInstructions {};
    bool HasMemoryAccess {};
    bool IsDiskCacheWindowed {};
    std::array<FEXCore::X86Tables::DecodedInst, MAX_INLINED_LEAF_BODY_INSNS> BodyInstructions {};
  };

  struct DecodedBlockInformation final {
    uint64_t TotalInstructionCount;
    bool Is64BitMode {};
    bool HasNonDiskCacheableInline {};
    fextl::vector<DecodedBlocks> Blocks;
    FlatOrderedSet EntryPoints;
    FlatOrderedSet CodePages; // Start addresses of all pages touching the block
    fextl::robin_map<uint64_t, InlinedLeafCall> InlinedLeaves;
    // The last call or jump that is translated together with code that isn't between it and the end of the block's address range: a small
    // function or a retpoline. 0 if there is none. If an instruction changes such code, its address doesn't show that this code runs next,
    // so all instructions up to here have to leave the block at once if they change code.
    uint64_t LastFoldedBranch {};
  };

  Decoder(FEXCore::Core::InternalThreadState* Thread);
  bool CheckIfCacheable(FEXCore::Core::InternalThreadState&, const uint8_t* InstStream, uint64_t PC, uint64_t MaxInst);

  // Protect: write-protect each page the block decodes from before reading it, for blocks whose pages get added to the
  // lookup cache.
  // IsFileBacked: true when the entry resides in a file-backed executable mapping rather than anonymous JIT memory.
  bool IsCurrentBlockFileBacked() const {
    return IsFileBacked;
  }

  bool IsProtectingCodePages() const {
    return ProtectCodePages;
  }

  void SetAllowTinyLeafInlining(bool Allow) {
    AllowTinyLeafInlining = Allow;
  }
  // SecondEntry: Another address behind PC to enter the unit at, only for UnitKind::Hot. It isn't in the unit if that gets too long.
  void SetupDecodeInstructionsAtEntry(FEXCore::Core::InternalThreadState* Thread, uint64_t PC, uint64_t MaxInst, bool Protect = false,
                                      bool IsFileBacked = false, UnitKind Kind = UnitKind::Whole, uint64_t SecondEntry = 0);
  UnitKind GetUnitKind() const {
    return Kind;
  }
  uint64_t GetSecondEntry() const {
    return SecondEntry;
  }
  // Where a counted unit goes on in the same function, for a unit that starts at FunctionStart. If it ends in a call, that's where the
  // call returns to.
  template<typename F>
  void ForEachSuccessor(uint64_t FunctionStart, F&& Func) const {
    for (size_t i = 0; i < NumSuccessors; ++i) {
      if (Successors[i] >= FunctionStart && Successors[i] < DecodedMaxAddress + MAX_FORWARD_BRANCH_DIST) {
        Func(Successors[i]);
      }
    }
  }
  void DecodeLoop(const uint8_t* InstStream, uint64_t GuestPause = 0);
  // If SetupDecodeInstructionsAtEntry got Protect: write-protects the page, unless that has happened since then or it has code.
  void ProtectCodePage(uint64_t Page);

  const DecodedBlockInformation* GetDecodedBlockInfo() const {
    return &BlockInfo;
  }

  uint64_t DecodedMinAddress {};
  uint64_t DecodedMaxAddress {~0ULL};

  void SetExternalBranches(fextl::set<uint64_t>* v) {
    ExternalBranches = v;
  }

  void DelayedDisownBuffer() {
    PoolObject.DelayedDisownBuffer();
  }

  void ValidateDisownedOrFree() const {
    PoolObject.ValidateDisownedOrFree();
  }

  void ResetExecutableRangeCache() {
    ExecutableRangeBase = ExecutableRangeEnd = 0;
  }

private:
  // To pass any information from instruction prefixes
  // down into the actual instruction handling machinery.
  struct DecodedHeader {
    uint8_t vvvv; // Encoded operand in a VEX prefix.
    bool w;       // VEX.W bit.
    bool L;       // VEX.L bit (if set then 256 bit operation, if unset then scalar or 128-bit operation)
  };

  FEXCore::Core::InternalThreadState* Thread;
  FEXCore::Context::ContextImpl* CTX;

  FEX_CONFIG_OPT(EnableCodeCacheValidation, ENABLECODECACHEVALIDATION);

  // Returns the next entry of DecodedBuffer, writable and empty.
  FEXCore::X86Tables::DecodedInst* ClearNextInstruction();
  DecodedBlockStatus DecodeInstructionImpl(uint64_t PC);
  // Fetched: FetchInstruction has just succeeded for this instruction.
  DecodedBlockStatus DecodeInstruction(uint64_t PC, bool Fetched = false);

  // Copies the instruction at InstStream to `Instruction`, before it's known how long it is. Returns false if that could read something
  // that the instruction doesn't have, or miss something that has to be checked for each of its bytes.
  bool FetchInstruction();
  // Decodes the instruction that FetchInstruction has copied, if it has one of the forms that nearly all instructions have. Otherwise, it
  // changes nothing and returns false, and DecodeInstructionImpl has to decode the instruction. It would do the same for the common forms.
  bool DecodeCommonInstruction(uint64_t PC);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  DecodedBlockStatus CheckCommonInstruction(uint64_t PC);
#endif

  void BranchTargetInMultiblockRange();
  bool TryRewriteRetpoline(const uint8_t* BaseInstStream, uint64_t BranchPC, uint64_t TargetRIP, bool IsCall,
                           bool WantsDataMasks, bool BlockForceFullSMC, DecodedBlocks& Block);
  bool TryInlineTinyLeafCall(const uint8_t* BaseInstStream, uint64_t CallPC, uint64_t NextRIP, uint64_t TargetRIP,
                             bool WantsDataMasks, bool BlockForceFullSMC);
  bool IsBranchMonoTailcall(uint64_t NumInstructions) const;
  bool InstCanContinue() const;

  void AddBranchTarget(uint64_t Target);

  // The first block that starts at Address or after it
  fextl::vector<DecodedBlocks>::iterator FirstBlockFrom(uint64_t Address);

  void DetectDataMasks(uint64_t OpAddress, DecodedBlocks& Block);
  void PruneInlinedBranchDataMasks();

  // Check for the number of bytes that are able to be decoded as executable
  // Size: Returns Size if able to decode all bytes.
  // Negative: Number of bytes that failed to decode.
  int32_t CheckRangeExecutable(uint64_t Address, uint64_t Size);
  int32_t CheckRangeExecutableSlow(uint64_t Address, uint64_t Size);

  void RecordCodePage(uint64_t Page);

  uint8_t ReadByte();
  std::optional<uint8_t> PeekByte(uint8_t Offset);
  std::pair<uint64_t, bool> ReadData(uint8_t Size);

  void SkipBytes(uint8_t Size) {
    InstructionSize += Size;
  }

  DecodedBlockStatus NormalOp(const FEXCore::X86Tables::X86InstInfo* Info, uint16_t Op, DecodedHeader Options = {});
  DecodedBlockStatus NormalOpHeader(const FEXCore::X86Tables::X86InstInfo* Info, uint16_t Op);

  void DecodeREXIfValid(int8_t ExpectedOffset = -1);

  static constexpr size_t DefaultDecodedBufferSize = 0x10000;
  static constexpr uint64_t MAX_FORWARD_BRANCH_DIST = FEXCore::Utils::FEX_PAGE_SIZE * 4;
  FEXCore::X86Tables::DecodedInst* DecodedBuffer {};
  // How many entries of DecodedBuffer are writable
  size_t DecodedBufferWritable {};
  Utils::PoolBufferWithTimedRetirement<FEXCore::X86Tables::DecodedInst*, 5000, 500> PoolObject;
  size_t DecodedSize {};
  uint64_t TotalInstructions {};
  uint64_t CurrentCodePage {~0ULL};
  uint64_t LastRecordedCodePage {~0ULL};
  bool ProtectCodePages {};
  bool IsFileBacked {};
  bool AllowTinyLeafInlining {true};
  UnitKind Kind {};
  uint64_t SecondEntry {};
  std::array<uint64_t, 2> Successors {};
  size_t NumSuccessors {};
  FlatOrderedSet ProtectedCodePages;
  bool EntryBlock {};
  bool FinalInstruction {};
  uint64_t MaxInst {};
  bool Paused {};
  int64_t BlockResume = -1;
  uint64_t PCOffset {};
  uint64_t BlockStartOffset {};
  bool EraseBlock {};

  uint8_t LastFieldReadOffset {};
  uint8_t LastFieldReadSize {};

  uint64_t ExecutableRangeBase {};
  uint64_t ExecutableRangeEnd {};
  bool ExecutableRangeWritable {};
  bool ExecutableRangeNeedsInlineSMCChecks {};
  // Set when any byte of the current instruction came from a range that needs inline SMC checks
  bool HitInlineSMCCheckRange {};
  bool HitNonExecutableRange {};
  bool HitBadRelocation {};
  uint32_t HitBreakpoint {~0U};

  struct DecodeStream {
    // Original instruction stream RIP location.
    const uint8_t* InstStream;

    // Adjusted location for FEX actually decodes from.
    const uint8_t* AdjustedInstStream;

    DecodeStream& operator-=(size_t offset) noexcept {
      InstStream -= offset;
      AdjustedInstStream -= offset;
      return *this;
    }

    DecodeStream& operator+=(size_t offset) noexcept {
      InstStream += offset;
      AdjustedInstStream += offset;
      return *this;
    }
  };

  DecodeStream InstStream;
  IR::OpSize GetGPROpSize() const {
    return BlockInfo.Is64BitMode ? IR::OpSize::i64Bit : IR::OpSize::i32Bit;
  }

  uint8_t InstructionSize {};
  // Contains the full decoded instruction, unless it is a `Thunk` instruction. After FetchInstruction, it also has the bytes that follow.
  // Has room to load 8 bytes from any place in the instruction.
  std::array<uint8_t, 24> Instruction;
  uint8_t LastEscapePrefix {};
  FEXCore::X86Tables::DecodedInst* DecodeInst;

  // This is for multiblock data tracking
  uint64_t EntryPoint {};
  uint64_t MaxCondBranchForward {};
  uint64_t MaxCondBranchBackwards {~0ULL};
  uint64_t SectionMaxAddress {~0ULL};
  uint64_t SectionMinAddress {};
  uint64_t NextBlockStartAddress {~0ULL};

  DecodedBlockInformation BlockInfo;
  FlatOrderedSet CurrentBlockTargets;
  FlatDescendingSet BlocksToDecode;
  FlatOrderedSet VisitedBlocks;
  fextl::set<uint64_t>* ExternalBranches {nullptr};

  const fextl::robin_map<uint32_t, GuestRelocationType>* Relocations {nullptr};

  // ModRM rm decoding
  using DecodeModRMPtr = void (FEXCore::Frontend::Decoder::*)(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM);
  void DecodeModRM_16(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM);
  void DecodeModRM_64(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM);

  static constexpr std::array<DecodeModRMPtr, 2> DecodeModRMs_Disp {
    &FEXCore::Frontend::Decoder::DecodeModRM_64,
    &FEXCore::Frontend::Decoder::DecodeModRM_16,
  };

  const std::array<X86Tables::X86InstInfo, X86Tables::MAX_X87_TABLE_SIZE>* X87Table;

  const std::array<X86Tables::X86InstInfo, X86Tables::MAX_VEX_TABLE_SIZE>* VEXTable {};
  const std::array<X86Tables::X86InstInfo, X86Tables::MAX_VEX_GROUP_TABLE_SIZE>* VEXTableGroup {};

  const DecodeStream AdjustAddrForSpecialRegion(const uint8_t* _InstStream, uint64_t EntryPoint, uint64_t RIP);
};
} // namespace FEXCore::Frontend
