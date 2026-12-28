// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
desc: relocation logic of the arm64 splatter backend
$end_info$
*/
#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/JITClass.h"

#include <FEXCore/Core/Thunks.h>

namespace FEXCore::CPU {
uint64_t GetNamedSymbolLiteral(FEXCore::Context::ContextImpl& CTX, FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol Op) {
  switch (Op) {
  case FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER:
    return CTX.Dispatcher->GetExitFunctionLinkerAddress();

  default: ERROR_AND_DIE_FMT("Unknown named symbol literal: {}", static_cast<uint32_t>(Op));
  }
}

void Arm64JITCore::InsertNamedThunkRelocation(ARMEmitter::Register Reg, const IR::SHA256Sum& Sum) {
  const uint64_t Pointer = reinterpret_cast<uint64_t>(EmitterCTX->ThunkHandler->LookupThunk(Sum));

  if (!SupportCodeRelocations || HotCount) {
    LoadConstant(ARMEmitter::Size::i64Bit, Reg, Pointer, FEXCore::CPU::Arm64Emitter::PadType::NOPAD);
    return;
  }

  const uint64_t Offset = GetCursorOffset();

  // Pointers are required to fit within 48-bit VA space.
  // TODO: Force 6-byte `MaxSize`, with zext extension to 64-bit. Current code not smart enough to handle negatives.
  LoadConstant(ARMEmitter::Size::i64Bit, Reg, Pointer, FEXCore::CPU::Arm64Emitter::PadType::DOPAD);

  auto& MoveABI = Relocations.emplace_back(Relocation::Default());
  MoveABI.NamedThunkMove.Header = {.Offset = Offset, .Type = FEXCore::CPU::RelocationTypes::RELOC_NAMED_THUNK_MOVE};
  MoveABI.NamedThunkMove.Symbol = Sum;
  MoveABI.NamedThunkMove.RegisterIndex = Reg.Idx();
}

Arm64JITCore::NamedSymbolLiteralPair Arm64JITCore::InsertNamedSymbolLiteral(FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol Op) {
  uint64_t Pointer = GetNamedSymbolLiteral(*CTX, Op);

  NamedSymbolLiteralPair Lit {
    .Lit = Pointer,
    .MoveABI =
      {
        .NamedSymbolLiteral =
          {
            .Header =
              {
                .Offset = 0, // Set by PlaceNamedSymbolLiteral
                .Type = FEXCore::CPU::RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL,
              },
            .Symbol = Op,
          },
      },
  };
  return Lit;
}

void Arm64JITCore::PlaceNamedSymbolLiteral(NamedSymbolLiteralPair Lit) {
  switch (Lit.MoveABI.Header.Type) {
  case RelocationTypes::RELOC_NAMED_SYMBOL_LITERAL:
  case RelocationTypes::RELOC_GUEST_RIP_LITERAL:
  case RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_LITERAL: break;

  default: ERROR_AND_DIE_FMT("Unknown relocation type for {}", __FUNCTION__);
  }

  const uint64_t Offset = GetCursorOffset();
  BindOrRestart(&Lit.Loc);
  dc64(Lit.Lit);

  if (SupportCodeRelocations && !HotCount) {
    Lit.MoveABI.Header.Offset = Offset;
    Relocations.emplace_back(Lit.MoveABI);
  }
}

auto Arm64JITCore::InsertGuestRIPLiteral(uint64_t GuestRIP) -> NamedSymbolLiteralPair {
  return {
    .Lit = GuestRIP,
    .MoveABI =
      {
        .GuestRIP = {.Header =
                       {
                         .Offset = 0, // Set by PlaceNamedSymbolLiteral
                         .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL,
                       },
                     // NOTE: Cache serialization will subtract the guest binary base address later to produce consistency results
                     .GuestRIP = GuestRIP},
      },
  };
}

void Arm64JITCore::InsertGuestRIPMove(ARMEmitter::Register Reg, uint64_t Constant) {
  if (HotCount) {
    // The shortest way to make the constant takes longer to find than this unit can make up for. Units that count aren't stored either,
    // so there is nothing to relocate.
    const bool Below = Constant < Entry;
    const uint64_t Distance = Below ? Entry - Constant : Constant - Entry;
    // The load reaches back 1 MiB. The code of a very long block can be longer.
    const bool InReach = GetCursorAddress<uint8_t*>() - EntryRIP.Location <= 1024 * 1024;
    if (InReach && Distance < (1U << 24)) {
      const auto Move = [&](uint32_t Imm, bool LSL12) {
        if (Below) {
          sub(ARMEmitter::Size::i64Bit, Reg, Reg, Imm, LSL12);
        } else {
          add(ARMEmitter::Size::i64Bit, Reg, Reg, Imm, LSL12);
        }
      };
      ldr(Reg.X(), &EntryRIP);
      if (Distance >> 12) {
        Move(Distance >> 12, true);
      }
      if (Distance & 0xFFF) {
        Move(Distance & 0xFFF, false);
      }
      return;
    }

    // Units that count aren't stored in code/disk caches, so skip padding and relocation recording.
    LoadConstant(ARMEmitter::Size::i64Bit, Reg, Constant, FEXCore::CPU::Arm64Emitter::PadType::NOPAD);
    return;
  }

  if (!SupportCodeRelocations) {
    LoadConstant(ARMEmitter::Size::i64Bit, Reg, Constant, FEXCore::CPU::Arm64Emitter::PadType::NOPAD);
    return;
  }

  const uint64_t Offset = GetCursorOffset();

  // Pointers are required to fit within 48-bit VA space.
  // TODO: Force 6-byte `MaxSize`, with sign extension to 64-bit. Current code not smart enough to handle negatives.
  // 48-bit sign extension works because x86-64 guests only receive 47-bit VA space, with 48-bit being reserved for kernel.
  // Additional quirk, "canonical" 48-bit pointers on x86-64, sign extend the 48-bit as well (Which is why kernel pointers are negative).
  LoadConstant(ARMEmitter::Size::i64Bit, Reg, Constant, FEXCore::CPU::Arm64Emitter::PadType::DOPAD);

  auto& MoveABI = Relocations.emplace_back(Relocation::Default());
  MoveABI.GuestRIP.Header = {.Offset = Offset, .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE};
  // NOTE: Cache serialization will subtract the guest binary base address later to produce consistency results
  MoveABI.GuestRIP.GuestRIP = Constant;
  MoveABI.GuestRIP.RegisterIndex = Reg.Idx();
}

auto Arm64JITCore::InsertGuestPatchableRIPLiteral(uint64_t GuestRIP, uint64_t SiteAddress, uint8_t ValueSize) -> NamedSymbolLiteralPair {
  return {
    .Lit = GuestRIP,
    .MoveABI =
      {
        .GuestPatchableData = {.Header =
                                 {
                                   .Offset = 0, // Set by PlaceNamedSymbolLiteral
                                   .Type = FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_LITERAL,
                                 },
                               .RegisterIndex = 0, // unused
                               .ValueSize = ValueSize,
                               // NOTE: Cache serialization will subtract the unit entry address later
                               .SiteAddress = SiteAddress},
      },
  };
}

void Arm64JITCore::InsertGuestPatchableMove(FEXCore::CPU::RelocationTypes Type, ARMEmitter::Register Reg, uint64_t Value,
                                            uint64_t SiteAddress, uint8_t ValueSize) {
  if (Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE) {
    Value = SignExtendPatchableData(Value, ValueSize);
  }

  // Counted tier-1 units and non-relocatable compiles are never serialized or patched on load,
  // so skip fixed-width NOP-padded patchable slots and relocation recording.
  if (HotCount && Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE) {
    InsertGuestRIPMove(Reg, Value);
    return;
  }
  if (!SupportCodeRelocations || HotCount) {
    LoadConstant(ARMEmitter::Size::i64Bit, Reg, Value, FEXCore::CPU::Arm64Emitter::PadType::NOPAD);
    return;
  }

  // This might get patched on disk cache load.
  const uint8_t MaxInsns = GetPatchableMoveInsns(Type, ValueSize);
  if (!CanLoadPatchableConstant(Value, MaxInsns)) {
    ERROR_AND_DIE_FMT("InsertGuestPatchableMove value {:#x} (type {}, size {}) exceeds {} patchable insns", Value,
                      static_cast<uint32_t>(Type), ValueSize, MaxInsns);
  }

  const uint64_t Offset = GetCursorOffset();
  LoadPatchableConstant(Reg, Value, MaxInsns);

  auto& MoveABI = Relocations.emplace_back(Relocation::Default());
  MoveABI.GuestPatchableData.Header = {.Offset = Offset, .Type = Type};
  MoveABI.GuestPatchableData.RegisterIndex = Reg.Idx();
  MoveABI.GuestPatchableData.ValueSize = ValueSize;
  MoveABI.GuestPatchableData.SiteAddress = SiteAddress;
}

fextl::vector<FEXCore::CPU::Relocation> Arm64JITCore::TakeRelocations(uint64_t GuestBaseAddress) {
  if (Relocations.empty()) {
    return {};
  }

  // Rebase relocations to library base address
  if (GuestBaseAddress != 0) {
    for (auto& Relocation : Relocations) {
      switch (Relocation.Header.Type) {
      case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE:
      case FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL: {
        Relocation.GuestRIP.GuestRIP -= GuestBaseAddress;
        break;
      }
      default:;
      }
    }
  }

  return std::move(Relocations);
}

} // namespace FEXCore::CPU
