// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/IR/IR.h"
#include "Utils/crc32.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/X86Enums.h>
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
  const uint64_t* data() const {
    return Values.data();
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
    const size_t SrcSize = Source.size();
    if (SrcSize == 0) {
      return;
    }
    if (Values.empty()) {
      Values.assign(Source.rbegin(), Source.rend());
      return;
    }
    if (SrcSize <= 2) {
      // Iterate descending so newly discovered targets below the current minimum
      // append in O(1) via push_back().
      for (auto It = Source.rbegin(); It != Source.rend(); ++It) {
        insert(*It);
      }
      return;
    }

    // O(N + M) descending two-pointer merge without repeated vector::insert shifts.
    const uint64_t* const SrcData = Source.data();
    const size_t OldSize = Values.size();
    const size_t MaxOut = OldSize + SrcSize;
    auto MergeInto = [&](uint64_t* Out) -> size_t {
      size_t i = 0;
      size_t j = SrcSize;
      size_t OutSize = 0;
      while (i < OldSize && j > 0) {
        const uint64_t A = Values[i];
        const uint64_t B = SrcData[j - 1];
        if (A > B) {
          Out[OutSize++] = A;
          ++i;
        } else if (B > A) {
          Out[OutSize++] = B;
          --j;
        } else {
          Out[OutSize++] = A;
          ++i;
          --j;
        }
      }
      while (i < OldSize) {
        Out[OutSize++] = Values[i++];
      }
      while (j > 0) {
        Out[OutSize++] = SrcData[--j];
      }
      return OutSize;
    };

    if (MaxOut <= 128) {
      std::array<uint64_t, 128> Scratch;
      const size_t OutSize = MergeInto(Scratch.data());
      Values.assign(Scratch.begin(), Scratch.begin() + OutSize);
    } else {
      fextl::vector<uint64_t> Scratch(MaxOut);
      const size_t OutSize = MergeInto(Scratch.data());
      Scratch.resize(OutSize);
      Values.swap(Scratch);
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
  static constexpr size_t MAX_INLINED_LEAF_BODY_INSNS = 32;
  static constexpr size_t MAX_INLINED_LEAF_BLOCKS = 6;
  static constexpr size_t MAX_INLINED_LEAF_SPAN = 256;
  static constexpr int64_t MAX_INLINED_STACK_FRAME = 4096;
  static constexpr size_t MIN_SWITCH_JUMP_TABLE_CASES = 3;
  static constexpr size_t MAX_SWITCH_JUMP_TABLE_CASES = 64;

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

  enum class InlinedLeafTerm : uint8_t {
    Ret,
    CondJump,
    Jump,
    Fallthrough,
  };

  struct InlinedLeafBlock final {
    uint64_t EntryPC {};
    uint64_t EndPC {};
    uint32_t BodyStartIndex {};
    uint8_t NumBodyInstructions {};
    InlinedLeafTerm Term {InlinedLeafTerm::Ret};
    uint8_t TrueBlockIndex {};
    uint8_t FalseBlockIndex {};
    FEXCore::X86Tables::DecodedInst TermInst {};
  };

  struct InlinedLeafCall final {
    uint64_t TargetRIP {};
    uint64_t Size {};
    uint64_t TailTargetRIP {};
    uint64_t TailSize {};
    uint32_t BodyStartIndex {};
    uint32_t BlockStartIndex {};
    uint8_t NumBodyInstructions {};
    uint8_t NumTotalInstructions {};
    uint8_t NumBlocks {};
    bool HasMemoryAccess {};
    bool HasMemoryWrite {};
    bool UsesRSP {};
    bool NeedsReturnAddrCheck {};
    // Whether the function and its tail are in the address range of the block, where IsAddressInCurrentBlock finds writes to them
    bool IsInBlockRange {};
    bool HasLoopOrNestedCall {};
  };

  struct SwitchJumpTable final {
    uint64_t JmpPC {};
    uint64_t LoadPC {};
    uint64_t TableAddr {};
    uint64_t ExpectedBase {};
    IR::OpSize IndexSize {IR::OpSize::i64Bit};
    uint8_t IndexReg {FEXCore::X86State::REG_INVALID};
    uint8_t TargetReg {FEXCore::X86State::REG_INVALID};
    uint8_t GuardBaseReg {FEXCore::X86State::REG_INVALID};
    uint16_t Count {};
    bool IsMemIndirectJmp {};
    bool BaseIsRIPRelative {};
    bool IndexOverwrittenBeforeJmp {};
    bool BaseOverwrittenBeforeJmp {};
    std::array<uint64_t, MAX_SWITCH_JUMP_TABLE_CASES> CaseTargets {};
  };

  // Guest bytes from elsewhere that decided what a block was translated to: an inlined function or a jump table.
  // The index file of the disk cache has these too.
  struct __attribute__((packed)) FoldedRange final {
    int64_t Offset; // From the entry point of the block
    uint32_t Size;
    uint8_t IsCode;

    bool operator==(const FoldedRange&) const = default;
  };

  struct DecodedBlockInformation final {
    uint64_t TotalInstructionCount;
    bool Is64BitMode {};
    bool HasNonDiskCacheableInline {};
    bool HasLiveSMCCandidate {};
    bool UsedLiveSMC {};
    fextl::vector<DecodedBlocks> Blocks;
    FlatOrderedSet EntryPoints;
    FlatOrderedSet CodePages; // Start addresses of all pages touching the block
    fextl::robin_map<uint64_t, InlinedLeafCall> InlinedLeaves;
    fextl::vector<FEXCore::X86Tables::DecodedInst> InlinedLeafInstructions;
    fextl::vector<InlinedLeafBlock> InlinedLeafBlocks;
    fextl::robin_map<uint64_t, SwitchJumpTable> SwitchTables;
    // For the disk cache. A range stays in here if the call or jump that needed it is dropped later: that can only cost a hit.
    fextl::vector<FoldedRange> FoldedRanges;
    // Devirtualized constant-address indirect CALL/JMP targets resolved from read-only IAT/GOT
    // slots (and on ARM64EC, 1-hop collapsed through unmodified read-only `.hexpthk` FFS stubs).
    fextl::robin_map<uint64_t, uint64_t> DevirtualizedBranches;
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
  // Records a proven read-only data page referenced by hoisted loads without write-protecting non-exec memory.
  void RecordReadOnlyDataPage(uint64_t Page) {
    RecordCodePage(Page);
  }
  void MarkNonDiskCacheable() {
    BlockInfo.HasNonDiskCacheableInline = true;
  }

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
    FastBufAddr = FastBufEnd = 0;
    FastPtr = nullptr;
    FastLimit = 0;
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

  DecodedBlockStatus DecodeInstructionImpl(uint64_t PC);
  DecodedBlockStatus DecodeInstruction(uint64_t PC, bool BlockForceFullSMC = false);

  void BackfillInstBytes();
  void BackfillBlockInstCRCs(const uint8_t* BaseInstStream, DecodedBlocks& Block, uint64_t Count);
  void RefillFastBuf(uint64_t PC);

  void BranchTargetInMultiblockRange(const uint8_t* BaseInstStream);
  bool TryDiscoverSwitchJumpTable(const uint8_t* BaseInstStream);
  bool TryDevirtualizeIndirectBranch(const uint8_t* BaseInstStream);
  bool TryRewriteRetpoline(const uint8_t* BaseInstStream, uint64_t BranchPC, uint64_t TargetRIP, bool IsCall, bool BlockForceFullSMC,
                           DecodedBlocks& Block);
  bool TryInlineTinyLeafCall(const uint8_t* BaseInstStream, uint64_t CallPC, uint64_t NextRIP, uint64_t TargetRIP,
                             bool WantsDataMasks, bool BlockForceFullSMC);
  bool IsBranchMonoTailcall(uint64_t NumInstructions) const;
  bool InstCanContinue() const;

  void AddBranchTarget(uint64_t Target);

  void DetectDataMasks(uint64_t OpAddress, DecodedBlocks& Block);
  void PruneInlinedBranchDataMasks();

  // Check for the number of bytes that are able to be decoded as executable
  // Size: Returns Size if able to decode all bytes.
  // Negative: Number of bytes that failed to decode.
  int32_t CheckRangeExecutable(uint64_t Address, uint64_t Size);
  int32_t CheckRangeExecutableSlow(uint64_t Address, uint64_t Size);

  void RecordCodePage(uint64_t Page);
  void AddFoldedRange(uint64_t Address, uint64_t Size, bool IsCode);
  bool ExtendBlockRange(uint64_t Address, uint64_t Size);

  uint8_t ReadByte();
  uint8_t ReadByteSlow();
  std::optional<uint8_t> PeekByte(uint8_t Offset);
  std::pair<uint64_t, bool> ReadData(uint8_t Size);
  std::pair<uint64_t, bool> ReadDataSlow(uint8_t Size);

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
  bool HotMutatedSMCRIP {};
  bool HasInlineSMCBlock {};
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

  uint8_t LastFieldReadOffset;
  uint8_t LastFieldReadSize;

  uint64_t ExecutableRangeBase {};
  uint64_t ExecutableRangeEnd {};
  bool ExecutableRangeWritable {};
  bool ExecutableRangeNeedsInlineSMCChecks {};
  // Set when any byte of the current instruction came from a range that needs inline SMC checks
  bool HitInlineSMCCheckRange {};
  bool HitNonExecutableRange {};
  bool HitBadRelocation {};
  bool RecordInstBytes {};
  bool FullSMCChecks {};
  bool HasDebugBreakpoints {};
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
  // Contains the full decoded instruction when SMC checks require byte capture.
  std::array<uint8_t, MAX_INST_SIZE> Instruction;
  uint8_t LastEscapePrefix {};
  uint8_t REXByte {};
  uint8_t FastLimit {};
  const uint8_t* FastPtr {};
  uint64_t FastBufAddr {};
  uint64_t FastBufEnd {};
  std::array<uint8_t, 256> FastBuf;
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
  FlatOrderedSet SwitchCaseTargets;
  FlatOrderedSet FailedInlineLeafTargets;
  struct SwitchLocalBase final {
    uint64_t TableBaseDefPC {};
    uint64_t TableBaseVal {};
    uint64_t AddBaseDefPC {};
    uint64_t AddBaseVal {};
    uint8_t TableBaseReg {FEXCore::X86State::REG_INVALID};
    uint8_t AddBaseReg {FEXCore::X86State::REG_INVALID};
    bool TableBaseIsRIPRel {};
    bool TableBaseOverwrittenBeforeJmp {};
    bool AddBaseIsRIPRel {};
    bool AddBaseOverwrittenBeforeAdd {};
    bool AddBaseOverwrittenBeforeJmp {};
  };
  fextl::robin_map<uint64_t, SwitchLocalBase> SwitchLocalBases;
  fextl::set<uint64_t>* ExternalBranches {nullptr};

  const fextl::robin_map<uint32_t, GuestRelocationType>* Relocations {nullptr};

  // ModRM rm decoding
  void DecodeModRM_16(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM);
  void DecodeModRM_64(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM);

  const std::array<X86Tables::X86InstInfo, X86Tables::MAX_X87_TABLE_SIZE>* X87Table;

  const std::array<X86Tables::X86InstInfo, X86Tables::MAX_VEX_TABLE_SIZE>* VEXTable {};
  const std::array<X86Tables::X86InstInfo, X86Tables::MAX_VEX_GROUP_TABLE_SIZE>* VEXTableGroup {};

  const DecodeStream AdjustAddrForSpecialRegion(const uint8_t* _InstStream, uint64_t EntryPoint, uint64_t RIP);
};
} // namespace FEXCore::Frontend
