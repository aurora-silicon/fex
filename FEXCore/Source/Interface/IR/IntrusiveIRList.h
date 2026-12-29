// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IR.h"

#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

namespace FEXCore::IR {
/**
 * @brief This is purely an intrusive allocator
 * This doesn't support any form of ordering at all
 * Just provides a chunk of memory for allocating IR nodes from
 *
 * Can potentially support reallocation if we are smart and make sure to invalidate anything holding a true pointer
 */
class DualIntrusiveAllocator {
public:
  [[nodiscard]]
  bool DataCheckSize(size_t Size) const noexcept {
    return Size <= MemorySize - DataCurrentOffset;
  }

  [[nodiscard]]
  bool ListCheckSize(size_t Size) const noexcept {
    return Size <= MemorySize - ListCurrentOffset;
  }

  [[nodiscard]]
  uint32_t DataAllocateOffset(size_t Size) {
    return static_cast<uint32_t>(DataAllocateOffsetRaw(Size));
  }

  [[nodiscard]]
  uint32_t ListAllocateOffset(size_t Size) {
    return static_cast<uint32_t>(ListAllocateOffsetRaw(Size));
  }

  [[nodiscard]]
  void* DataAllocate(size_t Size) {
    return reinterpret_cast<void*>(Data + DataAllocateOffsetRaw(Size));
  }

  [[nodiscard]]
  void* ListAllocate(size_t Size) {
    return reinterpret_cast<void*>(List + ListAllocateOffsetRaw(Size));
  }

  [[nodiscard]]
  size_t DataSize() const noexcept {
    return DataCurrentOffset;
  }
  [[nodiscard]]
  size_t DataBackingSize() const noexcept {
    return MemorySize;
  }

  [[nodiscard]]
  size_t ListSize() const noexcept {
    return ListCurrentOffset;
  }
  [[nodiscard]]
  size_t ListBackingSize() const noexcept {
    return MemorySize;
  }

  [[nodiscard]]
  uintptr_t DataBegin() const noexcept {
    return Data;
  }
  [[nodiscard]]
  uintptr_t ListBegin() const noexcept {
    return List;
  }

  void Reset() noexcept {
    DataCurrentOffset = 0;
    ListCurrentOffset = 0;
  }

  void CopyData(const DualIntrusiveAllocator& rhs) {
    DataCurrentOffset = rhs.DataCurrentOffset;
    ListCurrentOffset = rhs.ListCurrentOffset;
    if (DataCurrentOffset > DataWritable) [[unlikely]] {
      GrowDataWritable(DataCurrentOffset);
    }
    if (ListCurrentOffset > ListWritable) [[unlikely]] {
      GrowListWritable(ListCurrentOffset);
    }
    if (DataCurrentOffset != 0) {
      memcpy(reinterpret_cast<void*>(Data), reinterpret_cast<const void*>(rhs.Data), DataCurrentOffset);
    }
    if (ListCurrentOffset != 0) {
      memcpy(reinterpret_cast<void*>(List), reinterpret_cast<const void*>(rhs.List), ListCurrentOffset);
    }
  }

protected:
  DualIntrusiveAllocator(size_t Size)
    : MemorySize {Size} {}

  // Makes at least the first Size bytes of Data or List writable. Returns how many there are.
  virtual size_t MakeWritable(uintptr_t Memory, size_t Size) = 0;

  [[nodiscard]]
  size_t DataAllocateOffsetRaw(size_t Size) {
    LOGMAN_THROW_A_FMT(DataCheckSize(Size), "Ran out of space in DualIntrusiveAllocator during allocation");
    const size_t Offset = DataCurrentOffset;
    const size_t NewOffset = Offset + Size;
    if (NewOffset > DataWritable) [[unlikely]] {
      GrowDataWritable(NewOffset);
    }
    DataCurrentOffset = NewOffset;
    return Offset;
  }

  [[nodiscard]]
  size_t ListAllocateOffsetRaw(size_t Size) {
    LOGMAN_THROW_A_FMT(ListCheckSize(Size), "Ran out of space in DualIntrusiveAllocator during allocation");
    const size_t Offset = ListCurrentOffset;
    const size_t NewOffset = Offset + Size;
    if (NewOffset > ListWritable) [[unlikely]] {
      GrowListWritable(NewOffset);
    }
    ListCurrentOffset = NewOffset;
    return Offset;
  }

  [[gnu::noinline, gnu::cold]] void GrowDataWritable(size_t NewOffset) {
    DataWritable = MakeWritable(Data, NewOffset);
  }

  [[gnu::noinline, gnu::cold]] void GrowListWritable(size_t NewOffset) {
    ListWritable = MakeWritable(List, NewOffset);
  }

  uintptr_t Data {};
  uintptr_t List {};
  size_t DataCurrentOffset {0};
  size_t ListCurrentOffset {0};
  size_t DataWritable {0};
  size_t ListWritable {0};
  size_t MemorySize {};
};

class DualIntrusiveAllocatorMalloc final : public DualIntrusiveAllocator {
public:
  DualIntrusiveAllocatorMalloc(size_t Size)
    : DualIntrusiveAllocator {Size} {
    Data = reinterpret_cast<uintptr_t>(FEXCore::Allocator::malloc(Size * 2));
    List = reinterpret_cast<uintptr_t>(Data + Size);
    DataWritable = Size;
    ListWritable = Size;
  }

  ~DualIntrusiveAllocatorMalloc() {
    FEXCore::Allocator::free(reinterpret_cast<void*>(Data));
  }

private:
  size_t MakeWritable(uintptr_t, size_t) override {
    return MemorySize;
  }
};

class DualIntrusiveAllocatorThreadPool final : public DualIntrusiveAllocator {
public:
  DualIntrusiveAllocatorThreadPool(FEXCore::Utils::IntrusivePooledAllocator& ThreadAllocator, size_t Size)
    : DualIntrusiveAllocator {Size}
    , PoolObject {ThreadAllocator, Size * 2} {}
  void ReownOrClaimBuffer() {
    Data = PoolObject.ReownOrClaimBuffer();
    List = Data + MemorySize;
    DataWritable = PoolObject.GetWritableSize(0);
    ListWritable = PoolObject.GetWritableSize(1);
  }

  void DelayedDisownBuffer() {
    PoolObject.DelayedDisownBuffer();
  }

  void ValidateDisownedOrFree() const {
    PoolObject.ValidateDisownedOrFree();
  }

private:
  size_t MakeWritable(uintptr_t Memory, size_t Size) override {
    return PoolObject.MakeWritable(Memory == Data ? 0 : 1, Memory - Data, MemorySize, Size);
  }

  Utils::PoolBufferWithTimedRetirement<uintptr_t, 5000, 500> PoolObject;
};

class IRListView final {
public:
  IRListView() = delete;

  IRListView(DualIntrusiveAllocator* Data) noexcept
    : IRDataInternal(Data->DataBegin())
    , ListDataInternal(Data->ListBegin())
    , DataSize(Data->DataSize())
    , ListSize(Data->ListSize()) { }

  IRListView(IRListView* Old) noexcept
    : IRDataInternal(Old->IRDataInternal)
    , ListDataInternal(Old->ListDataInternal)
    , DataSize(Old->DataSize)
    , ListSize(Old->ListSize) { }

  IRListView(void* IRData_, void* ListData_, size_t DataSize_, size_t ListSize_) noexcept
    : IRDataInternal(reinterpret_cast<uintptr_t>(IRData_))
    , ListDataInternal(reinterpret_cast<uintptr_t>(ListData_))
    , DataSize(DataSize_)
    , ListSize(ListSize_) { }

  [[nodiscard]]
  size_t GetDataSize() const noexcept {
    return DataSize;
  }
  [[nodiscard]]
  size_t GetListSize() const noexcept {
    return ListSize;
  }
  [[nodiscard]]
  size_t GetSSACount() const noexcept {
    return ListSize / sizeof(OrderedNode);
  }

  [[nodiscard]]
  NodeID GetID(const Ref Node) const noexcept {
    return Node->Wrapped(ListDataInternal).ID();
  }

  [[nodiscard]]
  Ref GetHeaderNode() const noexcept {
    return reinterpret_cast<Ref>(ListDataInternal + sizeof(OrderedNode));
  }

  [[nodiscard]]
  IROp_IRHeader* GetHeader() const noexcept {
    return GetOp<IROp_IRHeader>(GetHeaderNode());
  }

  [[nodiscard]]
  bool PostRA() const noexcept {
    return GetHeader()->PostRA;
  }

  [[nodiscard]]
  uint32_t SpillSlots() const noexcept {
    return GetHeader()->SpillSlots;
  }

  template<typename T>
  [[nodiscard]]
  T* GetOp(Ref Node) const noexcept {
    auto OpHeader = Node->Op(IRDataInternal);
    auto Op = OpHeader->template CW<T>();

    // If we are casting to something narrower than just the header, check the opcode.
    if constexpr (!std::is_same<T, IROp_Header>::value) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      if (Op->OPCODE != Op->Header.Op) [[unlikely]] {
        ReportOpMismatch(Op->OPCODE, Op->Header.Op);
      }
#endif
    }

    return Op;
  }

  template<typename T>
  [[nodiscard]]
  T* GetOp(OrderedNodeWrapper Wrapper) const noexcept {
    auto Node = Wrapper.GetNode(ListDataInternal);
    return GetOp<T>(Node);
  }

  [[nodiscard]]
  Ref GetNode(OrderedNodeWrapper Wrapper) const noexcept {
    return Wrapper.GetNode(ListDataInternal);
  }

  ///< Gets an OrderedNode from the IRListView as an OrderedNodeWrapper.
  [[nodiscard]]
  OrderedNodeWrapper WrapNode(Ref Node) const noexcept {
    return Node->Wrapped(ListDataInternal);
  }

  [[nodiscard]]
  std::span<const OrderedNodeWrapper> GetSwitchJumpTargets(const IROp_SwitchJump* Op) const {
    const size_t Offset = Op->TableOffset;
    const size_t Bytes = static_cast<size_t>(Op->Count) * sizeof(OrderedNodeWrapper);
    LOGMAN_THROW_A_FMT((Offset % alignof(OrderedNodeWrapper)) == 0 && Offset <= DataSize && Bytes <= DataSize - Offset,
                       "SwitchJump target table out of bounds (Offset={}, Count={}, DataSize={})", Offset, Op->Count, DataSize);
    return {reinterpret_cast<const OrderedNodeWrapper*>(IRDataInternal + Offset), Op->Count};
  }

private:
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  [[noreturn, gnu::noinline, gnu::cold]] static void ReportOpMismatch(IROps Expected, IROps Actual) {
    LOGMAN_THROW_A_FMT(false, "Expected Node to be '{}'. Found '{}' instead", GetName(Expected), GetName(Actual));
    FEX_UNREACHABLE;
  }
#endif

  struct BlockRange {
    using iterator = NodeIterator;
    const IRListView* View;

    BlockRange(const IRListView* parent) noexcept
      : View(parent) { }

    [[nodiscard]]
    iterator begin() const noexcept {
      auto Header = View->GetHeader();
      return iterator(View->GetListData(), View->GetData(), Header->Blocks);
    }

    [[nodiscard]]
    iterator end() const noexcept {
      // NodeIterator::operator== compares only NodeOffset (0 for sentinel), so avoid
      // reloading View pointers on every loop termination check.
      return iterator(0, 0);
    }
  };

  struct CodeRange {
    using iterator = NodeIterator;
    const IRListView* View;
    const Ref BlockNode;

    CodeRange(const IRListView* parent, Ref block) noexcept
      : View(parent)
      , BlockNode(block) { }

    [[nodiscard]]
    iterator begin() const noexcept {
      auto Block = View->GetOp<IROp_CodeBlock>(BlockNode);
      return iterator(View->GetListData(), View->GetData(), Block->Begin);
    }

    [[nodiscard]]
    iterator end() const noexcept {
      return iterator(0, 0);
    }
  };

  struct AllCodeRange {
    using iterator = AllNodesIterator; // Diffrent Iterator
    const IRListView* View;

    AllCodeRange(const IRListView* parent) noexcept
      : View(parent) { }

    [[nodiscard]]
    iterator begin() const noexcept {
      auto Header = View->GetHeader();
      return iterator(View->GetListData(), View->GetData(), Header->Blocks);
    }

    [[nodiscard]]
    iterator end() const noexcept {
      return iterator(0, 0);
    }
  };

public:
  using iterator = NodeIterator;

  [[nodiscard]]
  BlockRange GetBlocks() const noexcept {
    return BlockRange(this);
  }

  [[nodiscard]]
  CodeRange GetCode(const Ref block) const noexcept {
    return CodeRange(this, block);
  }

  [[nodiscard]]
  AllCodeRange GetAllCode() const noexcept {
    return AllCodeRange(this);
  }

  [[nodiscard]]
  iterator begin() const noexcept {
    OrderedNodeWrapper Wrapped;
    Wrapped.NodeOffset = sizeof(OrderedNode);
    return iterator(ListDataInternal, IRDataInternal, Wrapped);
  }

  /**
   * @brief This is not an iterator that you can reverse iterator through!
   *
   * @return Our iterator sentinel to ensure ending correctly
   */
  [[nodiscard]]
  iterator end() const noexcept {
    return iterator(0, 0);
  }

  /**
   * @brief Convert a OrderedNodeWrapper to an interator that we can iterate over
   * @return Iterator for this op
   */
  [[nodiscard]]
  iterator at(OrderedNodeWrapper Wrapped) const noexcept {
    return iterator(ListDataInternal, IRDataInternal, Wrapped);
  }

  [[nodiscard]]
  iterator at(NodeID ID) const noexcept {
    OrderedNodeWrapper Wrapped;
    Wrapped.NodeOffset = ID.Value * sizeof(OrderedNode);
    return iterator(ListDataInternal, IRDataInternal, Wrapped);
  }

  [[nodiscard]]
  iterator at(const Ref Node) const noexcept {
    auto Wrapped = Node->Wrapped(ListDataInternal);
    return iterator(ListDataInternal, IRDataInternal, Wrapped);
  }

  [[nodiscard]]
  uintptr_t GetData() const noexcept {
    return IRDataInternal;
  }

  [[nodiscard]]
  uintptr_t GetListData() const noexcept {
    return ListDataInternal;
  }

private:
  uintptr_t IRDataInternal;
  uintptr_t ListDataInternal;
  size_t DataSize;
  size_t ListSize;
};

} // namespace FEXCore::IR
