// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 Crypto instructions to IR
$end_info$
*/

#include "Interface/Core/X86Tables/X86Tables.h"

#include <FEXCore/Utils/LogManager.h>
#include "Interface/Core/OpcodeDispatcher.h"

#include <cstdint>

namespace FEXCore::IR {
class OrderedNode;

#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

namespace {
  // Only inspect the latest complete definition of an XMM register. Scalar
  // moves and loads clear the high half, unlike an insertion into a live XMM.
  template<typename IsZeroFn>
  bool ClearsHighQword(const IROp_Header* Def, IsZeroFn&& IsZeroArg) {
    switch (Def->Op) {
    case OP_VCASTFROMGPR: return Def->ElementSize <= OpSize::i64Bit;
    case OP_VMOV: return Def->Size <= OpSize::i64Bit;
    case OP_LOADMEM: return Def->Size <= OpSize::i64Bit && Def->C<IROp_LoadMem>()->Class == RegClass::FPR;
    case OP_LOADMEMTSO: return Def->Size <= OpSize::i64Bit && Def->C<IROp_LoadMemTSO>()->Class == RegClass::FPR;
    case OP_VEXTR: {
      if (Def->Size != OpSize::i128Bit) {
        return false;
      }
      const auto* ExtrOp = Def->C<IROp_VExtr>();
      const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(Def->ElementSize);
      // PSRLDQ by >= 8 bytes: shifts 8/12/14/15 use Index=16+Shift (>= 24); shifts 9/10/11/13
      // extract from [ZeroVec : Src] with ShiftBytes in [8, 15].
      return ShiftBytes >= 24 || (ShiftBytes >= 8 && ShiftBytes < 16 && IsZeroArg(ExtrOp->VectorLower));
    }
    default: return false;
    }
  }

  template<typename IsZeroFn>
  bool ClearsLowQword(const IROp_Header* Def, IsZeroFn&& IsZeroArg) {
    if (Def->Op == OP_VEXTR && Def->Size == OpSize::i128Bit) {
      const auto* ExtrOp = Def->C<IROp_VExtr>();
      const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(Def->ElementSize);
      // PSLLDQ by >= 8 bytes extracts from [Src : ZeroVec] with ShiftBytes in [1, 8].
      return ShiftBytes <= 8 && IsZeroArg(ExtrOp->VectorUpper);
    }
    return false;
  }

  Ref EmitAESRoundIR(IREmitter& Emit, IROps Kind, Ref State, Ref Key, Ref PreXor) {
    if (State == PreXor) {
      // Equal inputs cancel. SubBytes(0) is uniform, so ShiftRows and
      // MixColumns (also their inverses) leave the substituted bytes unchanged.
      const bool Decrypt = Kind == OP_VAESDEC || Kind == OP_VAESDECLAST;
      Ref Substituted = Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, Decrypt ? 0x52 : 0x63);
      if (Key == Emit.Invalid()) {
        return Substituted;
      }
      return Emit._VXor(OpSize::i128Bit, Substituted, Key);
    }
    switch (Kind) {
    case OP_VAESENC: return Emit._VAESEnc(OpSize::i128Bit, State, Key, PreXor);
    case OP_VAESENCLAST: return Emit._VAESEncLast(OpSize::i128Bit, State, Key, PreXor);
    case OP_VAESDEC: return Emit._VAESDec(OpSize::i128Bit, State, Key, PreXor);
    case OP_VAESDECLAST: return Emit._VAESDecLast(OpSize::i128Bit, State, Key, PreXor);
    default: FEX_UNREACHABLE;
    }
  }
} // namespace

Ref OpDispatchBuilder::GetSHA1Words(uint32_t XMM) {
  if (Ref Inner = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + XMM])) {
    return Inner;
  }
  return GetVectorPart(FPR0Index + XMM, VectorPart::SHADataShuffle, [this, XMM]() { return SHADataShuffle(LoadXMMRegister(XMM)); });
}

Ref OpDispatchBuilder::TakeSHA1Dest(OpcodeArgs) {
  const int32_t DestIndex = VectorOperandIndex(Op->Dest);
  const Ref Def = RegCache.LastDef[DestIndex];
  if (Ref Inner = UnwrapSHADataShuffle(Def)) {
    // With 256-bit registers, only the store of a VEX shuffle gets here, and that also has to clear the upper half.
    if (GetGuestVectorLength() == OpSize::i128Bit) {
      RemoveOverwrittenStore(Def, DestIndex - FPR0Index);
    }
    return Inner;
  }
  if (Ref Part = FindVectorPart(DestIndex, VectorPart::SHADataShuffle)) {
    return Part;
  }
  return SHADataShuffle(LoadSourceFPR(Op, Op->Dest, Op->Flags));
}

void OpDispatchBuilder::SHA1NEXTEOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }

  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;

  // If Dest (or the register it was copied from via movdqa) was produced by SHADataShuffle(Inner),
  // Dest.s[3] == Inner.s[0], so ARMv8 SHA1H can read lane 0 of Inner directly without a DUP.
  Ref Sha1HInput = nullptr;
  Ref CopyLoad = nullptr;
  Ref OrigDef = nullptr;
  Ref PrevNextE = nullptr;
  uint32_t OrigXMM = XMMValue::NoReg;
  if (DestXMM >= 0) {
    Ref DestDef = RegCache.LastDef[FPR0Index + DestXMM];
    PrevNextE = RegCache.XMMWrites[DestXMM][1].Def;
    if (DestDef) {
      OrigXMM = GetLoadedXMM(DestDef);
      if (OrigXMM != XMMValue::NoReg) {
        CopyLoad = DestDef;
        DestDef = GetLoadedDef(CopyLoad);
      }
      OrigDef = DestDef;
      Sha1HInput = UnwrapSHADataShuffle(DestDef);
    }
  }

  // In standard SHA-1 loops (`movdqa e1, abcd; sha1rnds4 abcd, e0, k; sha1nexte e1, w`),
  // once SHA1NEXTE reads Inner(abcd) directly and overwrites e1, we can elide:
  // 1. The dead `movdqa e1, abcd` copy,
  // 2. The now-unreferenced prior `SHADataShuffle` on abcd (if already overwritten by sha1rnds4),
  // 3. The dead prior `sha1nexte` VAdd+VExtr on e1 (which sha1rnds4 bypassed via direct Sn forwarding).
  if (GetGuestVectorLength() == OpSize::i128Bit && Sha1HInput && CopyLoad && SrcXMM >= 0 && SrcXMM != DestXMM &&
      OrigXMM != static_cast<uint32_t>(DestXMM) && RemoveOverwrittenStore(CopyLoad, DestXMM)) {
    RemoveLoadIfUnused(CopyLoad);

    auto FindSoleStore = [this](Ref Producer, uint8_t PhysRaw) -> Ref {
      Ref Scan = Producer;
      for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
        Scan = UnwrapNode(Scan->Header.Next);
        const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
        if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == PhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Producer)) {
          return Scan;
        }
        if (!IsNonFaultingOp(ScanHdr->Op)) {
          break;
        }
      }
      return nullptr;
    };

    if (HasSingleUse(OrigDef)) {
      const uint8_t OrigPhysRaw = PhysicalRegister(RegClass::FPRFixed, OrigXMM).Raw;
      if (Ref OrigStore = FindSoleStore(OrigDef, OrigPhysRaw)) {
        Ref Cursor = OrigStore;
        Ref End = GetWriteCursor();
        bool Overwritten = false;
        for (uint32_t Steps = 0; Steps < 64; ++Steps) {
          if (Cursor == End || Cursor->Header.Next.IsInvalid()) {
            break;
          }
          Cursor = UnwrapNode(Cursor->Header.Next);
          const auto* Hdr = GetOpHeader(WrapNode(Cursor));
          if (!IsNonFaultingOp(Hdr->Op)) {
            break;
          }
          if (IsValueLoadRegister(WrapNode(Cursor), RegClass::FPR, OrigXMM)) {
            break;
          }
          if (Hdr->Op == OP_STOREREGISTER && Cursor->Reg == OrigPhysRaw) {
            Overwritten = true;
            break;
          }
        }
        if (Overwritten) {
          Remove(OrigStore);
          RemoveIfUnused(OrigDef);
        }
      }
    }

    if (PrevNextE) {
      const auto* AddHdr = GetOpHeader(WrapNode(PrevNextE));
      if (AddHdr->Op == OP_VADD && AddHdr->Size == OpSize::i128Bit && AddHdr->ElementSize == OpSize::i32Bit) {
        const auto* AddOp = AddHdr->C<IR::IROp_VAdd>();
        auto IsSha1HRot = [this](OrderedNodeWrapper Candidate) -> bool {
          const auto* Hdr = GetOpHeader(Candidate);
          if (Hdr->Op == OP_VEXTR && Hdr->Size == OpSize::i128Bit) {
            const auto* ExtrOp = Hdr->C<IR::IROp_VExtr>();
            return ExtrOp->Index * IR::OpSizeToSize(Hdr->ElementSize) == 4 && ExtrOp->VectorLower == ExtrOp->VectorUpper &&
                   GetOpHeader(ExtrOp->VectorLower)->Op == OP_VSHA1H;
          }
          return false;
        };
        Ref ExtrNode = nullptr;
        Ref OtherArg = nullptr;
        if (IsSha1HRot(AddOp->Vector2)) {
          ExtrNode = UnwrapNode(AddOp->Vector2);
          OtherArg = UnwrapNode(AddOp->Vector1);
        } else if (IsSha1HRot(AddOp->Vector1)) {
          ExtrNode = UnwrapNode(AddOp->Vector1);
          OtherArg = UnwrapNode(AddOp->Vector2);
        }
        if (ExtrNode && RemoveOverwrittenStore(PrevNextE, DestXMM)) {
          RemoveIfUnused(PrevNextE);
          RemoveIfUnused(ExtrNode);
          RemoveLoadIfUnused(OtherArg);
        }
      }
    }
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  if (!Sha1HInput) {
    Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
    // SHA1NEXTE adds only the rotated high dword of Dest to Src.
    const Ref Def = DestXMM >= 0 ? RegCache.LastDef[FPR0Index + DestXMM] : nullptr;
    if (IsVectorKnownZero(Dest) ||
        (Def && ClearsHighQword(GetOpHeader(WrapNode(Def)), [this](OrderedNodeWrapper W) { return IsVectorKnownZero(UnwrapNode(W)); }))) {
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
      return;
    }
    Sha1HInput = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Dest, 3);
  }

  // ARMv8 SHA1H rotates lane 0 left by 30 and architecturally zeros bits [127:32].
  // If Sha1HInput is a pure SSA value feeding a preceding destructive SHA1C/M/P in
  // this block, emit VSha1H immediately before it so Sha1HInput dies at SHA1C/M/P
  // and RA can coalesce Dst == Src1 without an extra vector MOV.
  Ref Sha1HRotated {};
  if (GetOpHeader(WrapNode(Sha1HInput))->Op != OP_LOADREGISTER) {
    Ref RndNode = nullptr;
    Ref Scan = GetWriteCursor();
    for (uint32_t Steps = 0; Steps < 32 && Scan; ++Steps) {
      const auto* Hdr = GetOpHeader(WrapNode(Scan));
      if (Hdr->Op == OP_BEGINBLOCK || Scan == Sha1HInput) {
        break;
      }
      if ((Hdr->Op == OP_VSHA1C || Hdr->Op == OP_VSHA1M || Hdr->Op == OP_VSHA1P) && Hdr->Args[0] == WrapNode(Sha1HInput)) {
        RndNode = Scan;
        break;
      }
      if (Scan->Header.Previous.IsInvalid()) {
        break;
      }
      Scan = UnwrapNode(Scan->Header.Previous);
    }
    if (RndNode) {
      Ref SavedCursor = GetWriteCursor();
      SetWriteCursorBefore(RndNode);
      Sha1HRotated = _VSha1H(Sha1HInput);
      SetWriteCursor(SavedCursor);
    }
  }
  if (!Sha1HRotated) {
    Sha1HRotated = _VSha1H(Sha1HInput);
  }
  // Rotating the 128-bit vector right by 1 32-bit lane (EXT #4) places that result
  // in lane 3 with lanes 0..2 zeroed, so a single vector add updates lane 3 only.
  auto RotatedLane3 = _VExtr(OpSize::i128Bit, OpSize::i32Bit, Sha1HRotated, Sha1HRotated, 1);
  Ref Result = _VAdd(OpSize::i128Bit, OpSize::i32Bit, Src, RotatedLane3);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::SHA1MSG1Op(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref NewVec = _VExtr(OpSize::i128Bit, OpSize::i64Bit, Dest, Src, 1);

  // [W0, W1, W2, W3] ^ [W2, W3, W4, W5]
  Ref Result = _VXor(OpSize::i128Bit, Dest, NewVec);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::SHA1MSG2Op(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }

  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;

  // Fuse `sha1msg1 msg0, msg1; pxor/vpxor msg0, msg2; sha1msg2 msg0, msg3` into
  // ARMv8 `SHA1SU0(Rev(msg0), Rev(msg1), Rev(msg2))` + `SHA1SU1(..., Rev(msg3))`.
  if (GetGuestVectorLength() == OpSize::i128Bit && DestXMM >= 0 && SrcXMM >= 0 && DestXMM != SrcXMM) {
    Ref XorNode = RegCache.LastDef[FPR0Index + DestXMM];
    Ref Msg1Node = RegCache.XMMWrites[DestXMM][1].Def;
    if (XorNode && Msg1Node && HasSingleUse(XorNode) && HasSingleUse(Msg1Node)) {
      const auto* XorHdr = GetOpHeader(WrapNode(XorNode));
      const auto* Msg1Hdr = GetOpHeader(WrapNode(Msg1Node));
      if (XorHdr->Op == OP_VXOR && XorHdr->Size == OpSize::i128Bit && Msg1Hdr->Op == OP_VXOR && Msg1Hdr->Size == OpSize::i128Bit) {
        const auto* XorOp = XorHdr->C<IR::IROp_VXor>();
        Ref XorDestLoad = nullptr;
        Ref XorMsg2Load = nullptr;
        if (IsValueLoadRegister(XorOp->Vector1, RegClass::FPR, DestXMM)) {
          XorDestLoad = UnwrapNode(XorOp->Vector1);
          XorMsg2Load = UnwrapNode(XorOp->Vector2);
        } else if (IsValueLoadRegister(XorOp->Vector2, RegClass::FPR, DestXMM)) {
          XorDestLoad = UnwrapNode(XorOp->Vector2);
          XorMsg2Load = UnwrapNode(XorOp->Vector1);
        }

        const uint32_t Msg2XMM = XorMsg2Load ? GetLoadedXMM(XorMsg2Load) : XMMValue::NoReg;

        const auto* Msg1Op = Msg1Hdr->C<IR::IROp_VXor>();
        Ref Msg1DestLoad = nullptr;
        Ref ExtrNode = nullptr;
        if (IsValueLoadRegister(Msg1Op->Vector1, RegClass::FPR, DestXMM)) {
          Msg1DestLoad = UnwrapNode(Msg1Op->Vector1);
          ExtrNode = UnwrapNode(Msg1Op->Vector2);
        } else if (IsValueLoadRegister(Msg1Op->Vector2, RegClass::FPR, DestXMM)) {
          Msg1DestLoad = UnwrapNode(Msg1Op->Vector2);
          ExtrNode = UnwrapNode(Msg1Op->Vector1);
        }

        const uint32_t Msg0XMM = DestXMM;
        Ref Msg1LowerLoad = nullptr;
        Ref Msg1SrcLoad = nullptr;
        uint32_t Msg1XMM = XMMValue::NoReg;
        if (Msg2XMM != XMMValue::NoReg && Msg2XMM != Msg0XMM && ExtrNode && HasSingleUse(ExtrNode)) {
          const auto* ExtrHdr = GetOpHeader(WrapNode(ExtrNode));
          if (ExtrHdr->Op == OP_VEXTR && ExtrHdr->Size == OpSize::i128Bit) {
            const auto* ExtrOp = ExtrHdr->C<IR::IROp_VExtr>();
            if (ExtrOp->Index * IR::OpSizeToSize(ExtrHdr->ElementSize) == 8 && IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, DestXMM)) {
              Msg1LowerLoad = UnwrapNode(ExtrOp->VectorLower);
              Msg1SrcLoad = UnwrapNode(ExtrOp->VectorUpper);
              Msg1XMM = GetLoadedXMM(Msg1SrcLoad);
            }
          }
        }

        // The merged instructions load the registers again. The operands can be older than their instructions, see GetLoadedDef.
        const bool HasCurrentOperands = Msg1XMM != XMMValue::NoReg && GetLoadedDef(XorDestLoad) == Msg1Node &&
                                        CanReload(XorMsg2Load, XorNode) && CanReload(Msg1DestLoad, Msg1Node) &&
                                        CanReload(Msg1SrcLoad, Msg1Node) && CanReload(Msg1LowerLoad, Msg1Node);
        // Nothing else can read what SHA1MSG1 wrote, as that store goes away.
        if (HasCurrentOperands && HasSingleUse(XorDestLoad)) {
          const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
          const uint8_t Msg1PhysRaw = PhysicalRegister(RegClass::FPRFixed, Msg1XMM).Raw;
          const uint8_t Msg2PhysRaw = PhysicalRegister(RegClass::FPRFixed, Msg2XMM).Raw;

          auto FindSoleStore = [this](Ref Producer, uint8_t PhysRaw) -> Ref {
            Ref Scan = Producer;
            for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
              Scan = UnwrapNode(Scan->Header.Next);
              const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
              if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == PhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Producer)) {
                return Scan;
              }
              if (!IsNonFaultingOp(ScanHdr->Op)) {
                break;
              }
            }
            return nullptr;
          };

          Ref Msg1Store = FindSoleStore(Msg1Node, DestPhysRaw);
          Ref XorStore = FindSoleStore(XorNode, DestPhysRaw);
          if (Msg1Store && XorStore) {
            Ref Cursor = Msg1Node;
            Ref End = GetWriteCursor();
            bool Safe = false;
            bool SeenXor = false;
            Ref FirstMsg1Overwrite = nullptr;
            Ref FirstMsg2Overwrite = nullptr;
            for (uint32_t Steps = 0; Steps < 256; ++Steps) {
              if (Cursor == End) {
                Safe = true;
                break;
              }
              if (Cursor->Header.Next.IsInvalid()) {
                break;
              }
              Cursor = UnwrapNode(Cursor->Header.Next);
              if (Cursor == XorNode) {
                SeenXor = true;
              }
              const auto* Hdr = GetOpHeader(WrapNode(Cursor));
              if (!IsNonFaultingOp(Hdr->Op)) {
                break;
              }
              if (IsValueLoadRegister(WrapNode(Cursor), RegClass::FPR, Msg0XMM) && Cursor != XorDestLoad) {
                break;
              }
              if (Hdr->Op == OP_STOREREGISTER && Cursor != Msg1Store && Cursor != XorStore) {
                if (Cursor->Reg == DestPhysRaw) {
                  break;
                }
                if (Msg1XMM != Msg0XMM && Cursor->Reg == Msg1PhysRaw && !FirstMsg1Overwrite) {
                  FirstMsg1Overwrite = Cursor;
                }
                if (SeenXor && Cursor->Reg == Msg2PhysRaw && !FirstMsg2Overwrite) {
                  FirstMsg2Overwrite = Cursor;
                }
              }
            }

            // If an interleaved schedule (such as OpenSSL/Linux/BoringSSL SHA-1) overwrote
            // Msg1 or Msg2 before sha1msg2 ran, recover the pre-overwrite shuffled pure-SSA
            // value (either unwrapped from a prior sha1msg2/shuffle store or an already-emitted
            // SHADataShuffle VTBL1). Abort fusion if no pre-overwrite pure-SSA value exists.
            auto FindShuffledRegBefore = [this](Ref StopNode, uint32_t TargetXMM, uint8_t TargetPhysRaw) -> Ref {
              Ref Back = StopNode;
              Ref FoundTbl = nullptr;
              for (uint32_t Steps = 0; Steps < 256 && !Back->Header.Previous.IsInvalid(); ++Steps) {
                Back = UnwrapNode(Back->Header.Previous);
                const auto* Hdr = GetOpHeader(WrapNode(Back));
                if (Hdr->Op == OP_BEGINBLOCK) {
                  break;
                }
                if (Hdr->Op == OP_STOREREGISTER && Back->Reg == TargetPhysRaw) {
                  Ref StoredVal = UnwrapNode(Hdr->C<IR::IROp_StoreRegister>()->Value);
                  if (Ref Unwrapped = UnwrapSHADataShuffle(StoredVal)) {
                    return Unwrapped;
                  }
                  return FoundTbl;
                }
                if (!FoundTbl && Hdr->Op == OP_VTBL1 && Hdr->Size == OpSize::i128Bit) {
                  const auto* TblOp = Hdr->C<IR::IROp_VTBL1>();
                  const auto* IdxHdr = GetOpHeader(TblOp->VectorIndices);
                  if (IdxHdr->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT &&
                      IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>()->Constant == FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD &&
                      IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>()->Index == (0b00'01'10'11U * 16U) &&
                      IsValueLoadRegister(TblOp->VectorTable, RegClass::FPR, TargetXMM)) {
                    FoundTbl = Back;
                  }
                }
              }
              return FoundTbl;
            };

            Ref ShuffledMsg1 = nullptr;
            if (Safe && Msg1XMM != Msg0XMM) {
              if (FirstMsg1Overwrite) {
                ShuffledMsg1 = FindShuffledRegBefore(FirstMsg1Overwrite, Msg1XMM, Msg1PhysRaw);
                if (!ShuffledMsg1) {
                  Safe = false;
                }
              } else {
                ShuffledMsg1 = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + Msg1XMM]);
              }
            }
            Ref ShuffledMsg2 = nullptr;
            if (Safe) {
              if (FirstMsg2Overwrite) {
                ShuffledMsg2 = FindShuffledRegBefore(FirstMsg2Overwrite, Msg2XMM, Msg2PhysRaw);
                if (!ShuffledMsg2) {
                  Safe = false;
                }
              } else {
                ShuffledMsg2 = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + Msg2XMM]);
              }
            }

            if (Safe) {
              // Walk backward from Msg1Node to find the pre-sha1msg1 definition of DestXMM.
              Ref ShuffledMsg0 = nullptr;
              Ref OldMsg0 = nullptr;
              Ref OldMsg0Store = nullptr;
              bool CanRemoveOldMsg0 = false;
              {
                Ref Back = Msg1Node;
                bool NonFaultingBack = true;
                bool OtherReadBack = false;
                for (uint32_t Steps = 0; Steps < 256 && !Back->Header.Previous.IsInvalid(); ++Steps) {
                  Back = UnwrapNode(Back->Header.Previous);
                  const auto* Hdr = GetOpHeader(WrapNode(Back));
                  if (Hdr->Op == OP_BEGINBLOCK) {
                    break;
                  }
                  if (Hdr->Op == OP_STOREREGISTER && Back->Reg == DestPhysRaw) {
                    OldMsg0Store = Back;
                    OldMsg0 = UnwrapNode(Hdr->C<IR::IROp_StoreRegister>()->Value);
                    if (Ref Unwrapped = UnwrapSHADataShuffle(OldMsg0)) {
                      ShuffledMsg0 = Unwrapped;
                      CanRemoveOldMsg0 = HasSingleUse(OldMsg0) && NonFaultingBack && !OtherReadBack;
                    }
                    break;
                  }
                  if (!ShuffledMsg0 && Hdr->Op == OP_VTBL1 && Hdr->Size == OpSize::i128Bit) {
                    const auto* TblOp = Hdr->C<IR::IROp_VTBL1>();
                    const auto* IdxHdr = GetOpHeader(TblOp->VectorIndices);
                    if (IdxHdr->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT &&
                        IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>()->Constant ==
                          FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD &&
                        IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>()->Index == (0b00'01'10'11U * 16U) &&
                        IsValueLoadRegister(TblOp->VectorTable, RegClass::FPR, DestXMM)) {
                      ShuffledMsg0 = Back;
                    }
                  }
                  if (!IsNonFaultingOp(Hdr->Op)) {
                    NonFaultingBack = false;
                    if (Hdr->Op != OP_LOADMEM && Hdr->Op != OP_LOADMEMTSO && Hdr->Op != OP_STOREMEM && Hdr->Op != OP_STOREMEMTSO &&
                        Hdr->Op != OP_LOADMEMPAIR && Hdr->Op != OP_STOREMEMPAIR) {
                      break;
                    }
                  }
                  if (IsValueLoadRegister(WrapNode(Back), RegClass::FPR, Msg0XMM) && Back != Msg1DestLoad && Back != Msg1SrcLoad) {
                    OtherReadBack = true;
                  }
                }
              }

              Ref ShuffledSrc = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + SrcXMM]);

              Remove(XorStore);
              RemoveIfUnused(XorNode);
              RemoveLoadsIfUnused(XorDestLoad, XorMsg2Load);
              Remove(Msg1Store);
              RemoveIfUnused(Msg1Node);
              RemoveIfUnused(ExtrNode);
              // If one of these loads stays, it needs the old store.
              CanRemoveOldMsg0 &= IsUnused(Msg1DestLoad) && (Msg1XMM != Msg0XMM || IsUnused(Msg1SrcLoad));
              RemoveLoadsIfUnused(Msg1DestLoad, Msg1SrcLoad);
              if (CanRemoveOldMsg0) {
                Remove(OldMsg0Store);
                RemoveIfUnused(OldMsg0);
              }

              if (!ShuffledMsg0) {
                ShuffledMsg0 = SHADataShuffle(LoadXMMRegister(DestXMM));
              }
              if (Msg1XMM == Msg0XMM) {
                ShuffledMsg1 = ShuffledMsg0;
              } else if (!ShuffledMsg1) {
                ShuffledMsg1 = GetSHA1Words(Msg1XMM);
              }
              if (!ShuffledMsg2) {
                ShuffledMsg2 = GetSHA1Words(Msg2XMM);
              }
              if (!ShuffledSrc) {
                ShuffledSrc = GetSHA1Words(SrcXMM);
              }

              Ref Su0 = _VSha1SU0(ShuffledMsg0, ShuffledMsg1, ShuffledMsg2);
              Ref Result = SHADataShuffle(_VSha1SU1(Su0, ShuffledSrc));
              StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
              return;
            }
          }
        }
      }
    }
  }

  // ARM SHA1 mostly matches x86 semantics, except the input and outputs are both flipped from elements 0,1,2,3 to 3,2,1,0.
  // Bypass SHADataShuffle when an input register already holds a SHADataShuffle(Inner) SSA value.
  Ref Src2 = SrcXMM >= 0 ? GetSHA1Words(SrcXMM) : SHADataShuffle(LoadSourceFPR(Op, Op->Src[0], Op->Flags));
  Ref Src1 = TakeSHA1Dest(Op);

  // The result is swizzled differently than expected
  auto Result = SHADataShuffle(_VSha1SU1(Src1, Src2));

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::SHA1RNDS4Op(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }
  const uint64_t Imm8 = Op->Src[1].Literal() & 0b11;

  Ref ConstantVector {};
  switch (Imm8) {
  case 0:
    ConstantVector = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_SHA1RNDS_K0);
    break;
  case 1:
    ConstantVector = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_SHA1RNDS_K1);
    break;
  case 2:
    ConstantVector = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_SHA1RNDS_K2);
    break;
  case 3:
    ConstantVector = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_SHA1RNDS_K3);
    break;
  }

  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;

  // Match SHA1NEXTE output in Src: VAdd(Msg, VExtr(Sha1H, Sha1H, 1)).
  // SHADataShuffle moves lane 3 to lane 0 and ARMv8 SHA1C/M/P adds Sn (E) into Vm.s[0]
  // during round 0, so passing Sha1H directly as Sn eliminates ZeroRegister and lets
  // SHADataShuffle(Msg) cancel against a preceding SHA1MSG2.
  Ref EReg = nullptr;
  Ref ShuffledMsg = nullptr;
  if (SrcXMM >= 0) {
    const Ref SrcLast = RegCache.LastDef[FPR0Index + SrcXMM];
    if (SrcLast) {
      const auto* SrcHdr = GetOpHeader(WrapNode(SrcLast));
      if (SrcHdr->Op == OP_VADD && SrcHdr->Size == OpSize::i128Bit && SrcHdr->ElementSize == OpSize::i32Bit) {
        const auto* AddOp = SrcHdr->C<IR::IROp_VAdd>();
        auto MatchSha1HRot = [this](OrderedNodeWrapper Candidate) -> Ref {
          const auto* Hdr = GetOpHeader(Candidate);
          if (Hdr->Op == OP_VEXTR && Hdr->Size == OpSize::i128Bit) {
            const auto* ExtrOp = Hdr->C<IR::IROp_VExtr>();
            if (ExtrOp->Index * IR::OpSizeToSize(Hdr->ElementSize) == 4 && ExtrOp->VectorLower == ExtrOp->VectorUpper &&
                GetOpHeader(ExtrOp->VectorLower)->Op == OP_VSHA1H) {
              return UnwrapNode(ExtrOp->VectorLower);
            }
          }
          return nullptr;
        };
        Ref MatchedSha1H = nullptr;
        Ref MsgArg = nullptr;
        if (Ref H = MatchSha1HRot(AddOp->Vector2)) {
          MatchedSha1H = H;
          MsgArg = UnwrapNode(AddOp->Vector1);
        } else if (Ref H = MatchSha1HRot(AddOp->Vector1)) {
          MatchedSha1H = H;
          MsgArg = UnwrapNode(AddOp->Vector2);
        }
        if (MatchedSha1H && CanReload(MsgArg)) {
          EReg = MatchedSha1H;
          const uint32_t MsgXMM = GetLoadedXMM(MsgArg);
          ShuffledMsg = MsgXMM == XMMValue::NoReg ? SHADataShuffle(MsgArg) : GetSHA1Words(MsgXMM);
        }
      }
    }
  }

  if (!ShuffledMsg) {
    ShuffledMsg = SrcXMM >= 0 ? GetSHA1Words(SrcXMM) : SHADataShuffle(LoadSourceFPR(Op, Op->Src[0], Op->Flags));
  }
  if (!EReg) {
    EReg = LoadZeroVector(OpSize::i128Bit);
  }

  Ref Src1 = TakeSHA1Dest(Op);
  Ref Src2 = _VAdd(OpSize::i128Bit, OpSize::i32Bit, ShuffledMsg, ConstantVector);

  Ref Result {};
  switch (Imm8) {
  case 0: Result = SHADataShuffle(_VSha1C(Src1, EReg, Src2)); break;
  case 2: Result = SHADataShuffle(_VSha1M(Src1, EReg, Src2)); break;
  case 1:
  case 3: Result = SHADataShuffle(_VSha1P(Src1, EReg, Src2)); break;
  }

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::SHA256MSG1Op(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto Result = _VSha256U0(Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::SHA256MSG2Op(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }

  // Fuse `palignr tmp, msg2, 4; paddd msg0, tmp; sha256msg2 msg0, msg3`
  // (or VEX `vpalignr tmp, msg3, msg2, 4; vpaddd msg0, msg0, tmp; sha256msg2 msg0, msg3`)
  // into a single ARM64 SHA256SU1(Vd=msg0, Vn=msg2, Vm=msg3).
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15 &&
      Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) {
    const uint32_t DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;

    if (DestXMM != SrcXMM) {
      Ref AddNode = RegCache.LastDef[FPR0Index + DestXMM];
      if (AddNode && HasSingleUse(AddNode) && !AddNode->Header.Next.IsInvalid()) {
        const auto* AddHdr = GetOpHeader(WrapNode(AddNode));
        const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
        auto FindSoleStore = [this](Ref Producer, uint8_t PhysRaw) -> Ref {
          Ref Scan = Producer;
          for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
            Scan = UnwrapNode(Scan->Header.Next);
            const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
            if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == PhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Producer)) {
              return Scan;
            }
            if (!IsNonFaultingOp(ScanHdr->Op)) {
              break;
            }
          }
          return nullptr;
        };

        Ref AddStore = (AddHdr->Op == OP_VADD && AddHdr->Size == OpSize::i128Bit && AddHdr->ElementSize == OpSize::i32Bit) ?
                         FindSoleStore(AddNode, DestPhysRaw) :
                         nullptr;
        if (AddStore) {
          const auto* AddOp = AddHdr->C<IR::IROp_VAdd>();
          Ref DestArg = nullptr;
          Ref TmpArg = nullptr;
          if (IsValueLoadRegister(AddOp->Vector1, RegClass::FPR, DestXMM)) {
            DestArg = UnwrapNode(AddOp->Vector1);
            TmpArg = UnwrapNode(AddOp->Vector2);
          } else if (IsValueLoadRegister(AddOp->Vector2, RegClass::FPR, DestXMM)) {
            DestArg = UnwrapNode(AddOp->Vector2);
            TmpArg = UnwrapNode(AddOp->Vector1);
          }

          if (TmpArg && CanReload(DestArg, AddNode)) {
            const uint32_t TmpXMM = GetLoadedXMM(TmpArg);
            if (TmpXMM != XMMValue::NoReg && TmpXMM != DestXMM && TmpXMM != SrcXMM) {
              const bool TmpOverwritten = !CanReload(TmpArg);
              Ref ExtrNode = GetLoadedDef(TmpArg);

              if (ExtrNode) {
                const auto* ExtrHdr = GetOpHeader(WrapNode(ExtrNode));
                if (ExtrHdr->Op == OP_VEXTR && ExtrHdr->Size == OpSize::i128Bit) {
                  const auto* ExtrOp = ExtrHdr->C<IR::IROp_VExtr>();
                  Ref ExtrLower = UnwrapNode(ExtrOp->VectorLower);
                  Ref ExtrUpper = UnwrapNode(ExtrOp->VectorUpper);
                  const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(ExtrHdr->ElementSize);
                  const uint8_t TmpPhysRaw = PhysicalRegister(RegClass::FPRFixed, TmpXMM).Raw;

                  // The palignr can also read msg3 from a copy in tmp.
                  Ref CopyLoad = GetLoadedXMM(ExtrLower) == TmpXMM ? GetLoadedDef(ExtrLower) : nullptr;
                  Ref Msg3Load = CopyLoad ? CopyLoad : ExtrLower;

                  if (ShiftBytes == 4 && GetLoadedXMM(Msg3Load) == SrcXMM && CanReload(Msg3Load)) {
                    const uint32_t Msg2XMM = GetLoadedXMM(ExtrUpper);
                    if (Msg2XMM != XMMValue::NoReg && CanReload(ExtrUpper)) {
                      // From the sum and not from its store, as there can be other writes in between, see GetLoadedDef.
                      if (IsXMMUntouchedSince(AddNode, DestXMM, AddStore)) {
                        Remove(AddStore);
                        RemoveIfUnused(AddNode);
                        RemoveLoadsIfUnused(DestArg, TmpArg);

                        // If TmpXMM was overwritten by a non-faulting op after paddd and is now
                        // unread after removing AddNode, elide the dead palignr (and its movdqa).
                        if (TmpOverwritten && GetGuestVectorLength() == OpSize::i128Bit && HasSingleUse(ExtrNode)) {
                          if (Ref ExtrStore = FindSoleStore(ExtrNode, TmpPhysRaw)) {
                            Ref Walk = ExtrStore;
                            Ref WalkEnd = GetWriteCursor();
                            bool ExtrOverwritten = false;
                            for (uint32_t Steps = 0; Steps < 64; ++Steps) {
                              if (Walk == WalkEnd || Walk->Header.Next.IsInvalid()) {
                                break;
                              }
                              Walk = UnwrapNode(Walk->Header.Next);
                              const auto* WHdr = GetOpHeader(WrapNode(Walk));
                              if (!IsNonFaultingOp(WHdr->Op)) {
                                break;
                              }
                              if (IsValueLoadRegister(WrapNode(Walk), RegClass::FPR, TmpXMM)) {
                                break;
                              }
                              if (WHdr->Op == OP_STOREREGISTER && Walk->Reg == TmpPhysRaw) {
                                ExtrOverwritten = true;
                                break;
                              }
                            }
                            if (ExtrOverwritten) {
                              Remove(ExtrStore);
                              RemoveIfUnused(ExtrNode);
                              RemoveLoadsIfUnused(ExtrLower, ExtrUpper);
                              Ref CopyStore = CopyLoad && HasSingleUse(CopyLoad) ? FindSoleStore(CopyLoad, TmpPhysRaw) : nullptr;
                              if (CopyStore) {
                                Ref CWalk = CopyStore;
                                Ref CEnd = GetWriteCursor();
                                bool CopyOverwritten = false;
                                for (uint32_t Steps = 0; Steps < 64; ++Steps) {
                                  if (CWalk == CEnd || CWalk->Header.Next.IsInvalid()) {
                                    break;
                                  }
                                  CWalk = UnwrapNode(CWalk->Header.Next);
                                  const auto* CHdr = GetOpHeader(WrapNode(CWalk));
                                  if (!IsNonFaultingOp(CHdr->Op)) {
                                    break;
                                  }
                                  if (IsValueLoadRegister(WrapNode(CWalk), RegClass::FPR, TmpXMM)) {
                                    break;
                                  }
                                  if (CHdr->Op == OP_STOREREGISTER && CWalk->Reg == TmpPhysRaw) {
                                    CopyOverwritten = true;
                                    break;
                                  }
                                }
                                if (CopyOverwritten) {
                                  Remove(CopyStore);
                                  RemoveLoadIfUnused(CopyLoad);
                                }
                              }
                            }
                          }
                        }

                        Ref Base = LoadXMMRegister(DestXMM);
                        Ref Msg3 = LoadXMMRegister(SrcXMM);
                        Ref Msg2 = LoadXMMRegister(Msg2XMM);
                        auto Result = _VSha256U1(Base, Msg3, Msg2);
                        if (GetGuestVectorLength() == OpSize::i256Bit) {
                          // On SVE256 hosts, matching a direct 128-bit OP_VADD -> OP_STOREREGISTER means
                          // the elided add was a 128-bit VEX vpaddd that zeroed ymm[255:128]. Store via
                          // StoreResultFPR instead of StoreResult_WithAVXInsert(SSE) to preserve zeroing.
                          StoreResultFPR(Op, Result);
                        } else {
                          StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
                        }
                        return;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  // SHA256SU1 also adds three words from its middle operand and the low
  // word of its last operand. Standalone SHA256MSG2 needs all four to be
  // zero. Share the zero vector across updates and reuse the shuffle
  // until the source register is written again.
  Ref Zero = LoadZeroVector(OpSize::i128Bit);
  const int32_t SrcIndex = VectorOperandIndex(Op->Src[0]);
  Ref Msg = GetVectorPart(SrcIndex, VectorPart::SHA256Msg2High, [&]() {
    const Ref Def = SrcIndex >= 0 ? RegCache.LastDef[SrcIndex] : nullptr;
    if (Def && ClearsHighQword(GetOpHeader(WrapNode(Def)), [this](OrderedNodeWrapper W) { return IsVectorKnownZero(UnwrapNode(W)); })) {
      return Zero;
    }
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    return IsVectorKnownZero(Src) ? Zero : _VZip2(OpSize::i128Bit, OpSize::i64Bit, Zero, Src);
  });
  auto Result = _VSha256U1(Dest, Msg, Zero);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

// Matches `pshufd` with an immediate of 0x?e except 0xbe, `psrldq 8`, `punpckhqdq`, and `movhlps`.
Ref OpDispatchBuilder::GetHighHalfSource(Ref Node) {
  if (!Node) {
    return nullptr;
  }
  const auto* Header = GetOpHeader(WrapNode(Node));
  if (Header->Size != OpSize::i128Bit) {
    return nullptr;
  }
  const bool Is64BitElement = Header->ElementSize == OpSize::i64Bit;
  switch (Header->Op) {
  case OP_VEXTR: {
    // The bytes from Index on of both vectors in a row, with VectorUpper as the first 16
    const auto* Extr = Header->C<IR::IROp_VExtr>();
    const auto ShiftInBytes = Extr->Index * IR::OpSizeToSize(Header->ElementSize);
    return ShiftInBytes == 8 ? UnwrapNode(Extr->VectorUpper) : ShiftInBytes == 24 ? UnwrapNode(Extr->VectorLower) : nullptr;
  }
  case OP_VDUPELEMENT: {
    const auto* Dup = Header->C<IR::IROp_VDupElement>();
    return Is64BitElement && Dup->Index == 1 ? UnwrapNode(Dup->Vector) : nullptr;
  }
  case OP_VZIP2: return Is64BitElement ? UnwrapNode(Header->C<IR::IROp_VZip2>()->VectorLower) : nullptr;
  case OP_VINSELEMENT: {
    const auto* Ins = Header->C<IR::IROp_VInsElement>();
    return Is64BitElement && Ins->DestIdx == 0 && Ins->SrcIdx == 1 ? UnwrapNode(Ins->SrcVector) : nullptr;
  }
  case OP_VTBL1: {
    // The index is the offset of a 16-byte table for each immediate of PSHUFD. The immediate's low half selects the low half.
    const auto* Tbl = Header->C<IR::IROp_VTBL1>();
    const auto* Indices = GetOpHeader(Tbl->VectorIndices);
    if (Indices->Op != OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
      return nullptr;
    }
    const auto* Table = Indices->C<IR::IROp_LoadNamedVectorIndexedConstant>();
    const bool IsHighHalf = Table->Constant == FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD &&
                            Table->Index % 16U == 0 && ((Table->Index / 16U) & 0x0FU) == 0x0EU;
    return IsHighHalf ? UnwrapNode(Tbl->VectorTable) : nullptr;
  }
  default: return nullptr;
  }
}

std::optional<OpDispatchBuilder::SHA256State> OpDispatchBuilder::MatchSHA256State(Ref Node, IROps ZipOp) {
  const Ref Zip = GetArgIfOp(Node, OP_VREV64, 0);
  const auto Is128Bit = [this](Ref Value, IR::OpSize ElementSize) {
    const auto* Header = GetOpHeader(WrapNode(Value));
    return Header->Size == OpSize::i128Bit && Header->ElementSize == ElementSize;
  };
  const Ref EFGH = GetArgIfOp(Zip, ZipOp, 0);
  if (!EFGH || !Is128Bit(Node, OpSize::i32Bit) || !Is128Bit(Zip, OpSize::i64Bit)) {
    return std::nullopt;
  }
  return SHA256State {.ABCD = GetArgIfOp(Zip, ZipOp, 1), .EFGH = EFGH};
}

// Looks for this pattern, where the current instruction is the second SHA256RNDS2:
//   sha256rnds2 xmm1, xmm2
//   pshufd xmm0, xmm0, 0xe (or another instruction that GetHighHalfSource knows)
//   sha256rnds2 xmm2, xmm1
// Code normally has it, as x86 needs two of them for the four words of a message vector. Compilers move the shuffle
// around, also to before the first SHA256RNDS2, and copy registers in between. So this compares values, and not registers.
//
// Returns the state after the four rounds that the first one computed, or nothing if it isn't the pattern.
std::optional<OpDispatchBuilder::SHA256State> OpDispatchBuilder::FindSHA256FourRounds(const XMMValue& Dest, const XMMValue& Src) {
  const auto After = MatchSHA256State(Src.Node, OP_VZIP2);
  if (!After) {
    return std::nullopt;
  }
  const SHA256State Before {.ABCD = GetArgIfOp(After->ABCD, OP_VSHA256H, 0), .EFGH = GetArgIfOp(After->ABCD, OP_VSHA256H, 1)};
  const Ref Key = GetArgIfOp(After->ABCD, OP_VSHA256H, 2);
  if (!Key || GetArgIfOp(After->EFGH, OP_VSHA256H2, 0) != Before.EFGH || GetArgIfOp(After->EFGH, OP_VSHA256H2, 1) != Before.ABCD ||
      GetArgIfOp(After->EFGH, OP_VSHA256H2, 2) != Key) {
    return std::nullopt;
  }

  // The key of this instruction has to be the other half of the first one's.
  const Ref KeySource = GetHighHalfSource(GetXMMValue(0).Node);
  if (!KeySource || !TraceXMMValue(KeySource).IsKnownToEqual(TraceXMMValue(Key))) {
    return std::nullopt;
  }

  // And its destination the source of the first one: the register itself, or if that was the result of four rounds, their state. The state
  // before has the first one's operands only if both halves come from the same ones. If not, SHA256RNDS2Op got them from the guest's code.
  const auto Operands = MatchSHA256State(Before.ABCD, OP_VZIP2);
  const Ref FirstSrc = Operands && Operands == MatchSHA256State(Before.EFGH, OP_VZIP) ? Operands->EFGH : nullptr;
  if ((FirstSrc && TraceXMMValue(FirstSrc).IsKnownToEqual(Dest)) || MatchSHA256State(Dest.Node, OP_VZIP) == Before) {
    return After;
  }
  return std::nullopt;
}

// FindSHA256FourRounds bypasses the key shift `pshufd xmm0, xmm0, 0x0e` (or equivalent). If a non-faulting op (e.g. `movdqa xmm0, msg`)
// then overwrites xmm0 before any read or faulting memory load, this removes the store of the key shift. Dead code elimination does the
// rest.
void OpDispatchBuilder::RemoveDeadSHA256KeyShift() {
  if (GetGuestVectorLength() != OpSize::i128Bit) {
    return;
  }
  const uint8_t KeyPhysRaw = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
  Ref Back = GetWriteCursor();
  // Whether xmm0 is overwritten after Back, and nothing in between can read or see its old value.
  bool IsDead = false;
  for (uint32_t Steps = 0; Steps < 160; ++Steps) {
    const auto* Hdr = GetOpHeader(WrapNode(Back));
    if (Hdr->Op == OP_BEGINBLOCK) {
      return;
    }
    if (Hdr->Op == OP_STOREREGISTER && Back->Reg == KeyPhysRaw) {
      if (IsDead && GetHighHalfSource(UnwrapNode(Hdr->C<IR::IROp_StoreRegister>()->Value))) {
        Remove(Back);
        return;
      }
      IsDead = true;
    } else if (!IsNonFaultingOp(Hdr->Op) || IsValueLoadRegister(WrapNode(Back), RegClass::FPR, 0)) {
      IsDead = false;
    }
    if (Back->Header.Previous.IsInvalid()) {
      return;
    }
    Back = UnwrapNode(Back->Header.Previous);
  }
}

void OpDispatchBuilder::SHA256RNDS2Op(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }
  auto shuffle_abcd = [this](Ref Src1, Ref Src2) -> Ref {
    // Generates a suitable SHA256 `abcd` configuration from x86 format.
    auto Tmp = _VZip2(OpSize::i128Bit, OpSize::i64Bit, Src2, Src1);
    return _VRev64(OpSize::i128Bit, OpSize::i32Bit, Tmp);
  };

  auto shuffle_efgh = [this](Ref Src1, Ref Src2) -> Ref {
    // Generates a suitable SHA256 `efgh` configuration from x86 format.
    auto Tmp = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src2, Src1);
    return _VRev64(OpSize::i128Bit, OpSize::i32Bit, Tmp);
  };

  const int32_t DestXMM = VectorOperandIndex(Op->Dest) - FPR0Index;
  const int32_t SrcXMM = VectorOperandIndex(Op->Src[0]) - FPR0Index; // Negative for memory
  const XMMValue DestValue = GetXMMValue(DestXMM);
  const XMMValue SrcValue = SrcXMM >= 0 ? GetXMMValue(SrcXMM) : XMMValue {};

  // Removes the store of the value that this instruction overwrites, if nothing read it.
  const auto RemoveDeadDest = [&] {
    const Ref Def = RegCache.LastDef[FPR0Index + DestXMM];
    // SHA256RNDS2 also reads XMM0, as the key.
    if (Def && DestXMM != 0 && GetGuestVectorLength() == OpSize::i128Bit) {
      RemoveOverwrittenStore(Def, DestXMM);
    }
  };

  // The ARM64 instructions compute four rounds, so the second SHA256RNDS2 of a pair only has to pick up what the first one has computed.
  if (const auto Rounds = FindSHA256FourRounds(DestValue, SrcValue)) {
    RemoveDeadDest();
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, shuffle_efgh(Rounds->ABCD, Rounds->EFGH));
    return;
  }

  RemoveDeadSHA256KeyShift();

  auto State = MatchSHA256State(DestValue.Node, OP_VZIP2);
  if (State && State == MatchSHA256State(SrcValue.Node, OP_VZIP)) {
    // (shuffle_abcd, shuffle_efgh) is an involution: reuse the state that both operands come from.
    RemoveDeadDest();
  } else {
    Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    State = SHA256State {.ABCD = shuffle_abcd(Dest, Src), .EFGH = shuffle_efgh(Dest, Src)};
  }
  // Hardcoded to XMM0
  auto XMM0 = LoadXMMRegister(0);

  // x86 uses only the lower 64 bits of the key for two rounds.
  // ARM64 does four rounds, so in order to support the peephole optimization,
  // we use the full key always.
  auto A = _VSha256H(State->ABCD, State->EFGH, XMM0);
  auto B = _VSha256H2(State->EFGH, State->ABCD, XMM0);
  auto Result = shuffle_abcd(A, B);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::AESImcOp(OpcodeArgs, bool IsAVX) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  // InvMixColumns is linear over GF(2^8)^4, so AESIMC(0) == 0.
  Ref Result = IsVectorKnownZero(Src) ? LoadZeroVector(OpSize::i128Bit) : _VAESImc(Src);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

Ref OpDispatchBuilder::EmitFusedAESRound(IROps Kind, Ref State, Ref Key, int DestXMM, bool IsVEX, int SrcXMM) {
  static_assert(IROp_VAESEnc::Key_Index == 1);
  static_assert(IROp_VAESEncLast::Key_Index == 1);
  static_assert(IROp_VAESDec::Key_Index == 1);
  static_assert(IROp_VAESDecLast::Key_Index == 1);

  if (SrcXMM < 0) {
    SrcXMM = DestXMM;
  }
  const Ref EffectiveKey = IsVectorKnownZero(Key) ? Invalid() : Key;

  if (DestXMM >= 0 && DestXMM < 16 && DestXMM == SrcXMM && State != Key) {
    // Only fuse when `State` is the fresh SRA LoadRegister for DestXMM from this instruction.
    const Ref Prev = IsValueLoadRegister(WrapNode(State), RegClass::FPR, DestXMM) ? RegCache.LastDef[FPR0Index + DestXMM] : nullptr;
    if (Prev && HasSingleUse(Prev) && !Prev->Header.Next.IsInvalid()) {
      const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
      // Locate the sole StoreRegister of Prev (in AVX128 mode, high-half ops or zero-vector
      // materialization may sit between Prev and FlushRegisterCachePerInst's StoreRegister).
      Ref StoreNode = nullptr;
      Ref Scan = Prev;
      for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
        Scan = UnwrapNode(Scan->Header.Next);
        const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
        if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == DestPhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Prev)) {
          StoreNode = Scan;
          break;
        }
        if (!IsNonFaultingOp(ScanHdr->Op)) {
          break;
        }
      }

      if (StoreNode) {
        const auto* PrevHdr = GetOpHeader(WrapNode(Prev));
        if (PrevHdr->Size == OpSize::i128Bit) {
          if (PrevHdr->Op == OP_VXOR && (GetGuestVectorLength() == OpSize::i128Bit || IsVEX)) {
            // Fuse whitening XOR directly into ARM64 AESE/AESD's XOR operand:
            // Round(A ^ B) ^ Key == RoundOp(A, PreXor=B) ^ Key.
            // On SVE256 hosts, only allow fusing OP_VXOR into VEX VAES* (not legacy SSE AES*):
            // a 128-bit VEX vpxor/vxorps/vxorpd stores directly via StoreResultFPR to zero
            // ymm[255:128], so deleting its StoreNode before a legacy SSE AES*Op (which
            // inserts into DestVector via StoreResult_WithAVXInsert) would lose the upper-128
            // zeroing.
            const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
            Ref OldA = UnwrapNode(XorOp->Vector1);
            Ref OldB = UnwrapNode(XorOp->Vector2);
            const bool AIsDest = IsValueLoadRegister(XorOp->Vector1, RegClass::FPR, DestXMM);
            const bool BIsDest = IsValueLoadRegister(XorOp->Vector2, RegClass::FPR, DestXMM);
            // The store of the XOR goes away, so DestXMM has its value from before that again.
            if (CanReload(OldA, AIsDest ? Prev : nullptr) && CanReload(OldB, BIsDest ? Prev : nullptr) &&
                IsXMMUntouchedSince(Prev, DestXMM, StoreNode, State)) {
              const bool SwapToDest = BIsDest && !AIsDest;
              Ref FreshA = Reload(OldA);
              Ref FreshB = Reload(OldB);
              Ref Result = SwapToDest ? EmitAESRoundIR(*this, Kind, FreshB, EffectiveKey, FreshA) :
                                        EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
              RemoveLoadIfUnused(State);
              // No TakeBackXMMWrite: the upper half could then merge an older load of DestXMM too, but it usually has the same operands as
              // the lower one there, and both halves together are shorter without that.
              Remove(StoreNode);
              RemoveIfUnused(Prev);
              RemoveLoadsIfUnused(OldA, OldB);
              return Result;
            }
          } else if (PrevHdr->Op == OP_VAESENC || PrevHdr->Op == OP_VAESENCLAST || PrevHdr->Op == OP_VAESDEC ||
                     PrevHdr->Op == OP_VAESDECLAST) {
            // Fuse prior AES round's trailing key XOR into this round's AESE/AESD XOR operand:
            // Round2(Round1_no_xor ^ PrevKey) ^ Key == Round2Op(Round1_no_xor, PreXor=PrevKey) ^ Key.
            const OrderedNodeWrapper PrevKeyWrap = PrevHdr->Args[1];
            if (!PrevKeyWrap.IsInvalid()) {
              Ref OldPrevKey = UnwrapNode(PrevKeyWrap);
              // StoreNode stays, so this is false for a key that was loaded from DestXMM, as in `aesenc xmm6, xmm6; aesenc xmm6, xmm7`.
              if (CanReload(OldPrevKey) && IsXMMUntouchedSince(Prev, DestXMM, StoreNode, State)) {
                Ref FreshPrevKey = Reload(OldPrevKey);
                ReplaceNodeArgument(Prev, 1, Invalid());
                Ref Result = EmitAESRoundIR(*this, Kind, State, EffectiveKey, FreshPrevKey);
                RemoveLoadIfUnused(OldPrevKey);
                return Result;
              }
            }
          }
        }
      }
    }
  } else if (DestXMM >= 0 && DestXMM < 16 && SrcXMM >= 0 && SrcXMM < 16 && DestXMM != SrcXMM) {
    const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
    const bool KeyIsDest = EffectiveKey != Invalid() && IsValueLoadRegister(WrapNode(EffectiveKey), RegClass::FPR, DestXMM);

    auto FindSoleStore = [this](Ref Producer, uint8_t PhysRaw) -> Ref {
      Ref Scan = Producer;
      for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
        Scan = UnwrapNode(Scan->Header.Next);
        const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
        if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == PhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Producer)) {
          return Scan;
        }
        if (!IsNonFaultingOp(ScanHdr->Op)) {
          break;
        }
      }
      return nullptr;
    };

    // Since this instruction overwrites DestXMM without reading it (when Key doesn't read DestXMM),
    // clean up dead prior ping-pong work on DestXMM:
    // 1. Elide a dead prior `vpxor DestXMM, ...` that the previous round bypassed, or
    // 2. Retroactively fold a prior `vaes* DestXMM`'s trailing key XOR into `PrevSrc`'s zero PreXor
    //    when `PrevSrc` was the sole reader of DestXMM.
    if ((GetGuestVectorLength() == OpSize::i128Bit || IsVEX) && !KeyIsDest) {
      const Ref PrevDest = RegCache.LastDef[FPR0Index + DestXMM];
      if (PrevDest && PrevDest != State && PrevDest != Key && HasSingleUse(PrevDest)) {
        const auto* PrevDestHdr = GetOpHeader(WrapNode(PrevDest));
        if (PrevDestHdr->Size == OpSize::i128Bit && PrevDestHdr->Op == OP_VXOR) {
          if (RemoveOverwrittenStore(PrevDest, DestXMM)) {
            const auto* XorOp = PrevDestHdr->C<IR::IROp_VXor>();
            Ref Arg0 = UnwrapNode(XorOp->Vector1);
            Ref Arg1 = UnwrapNode(XorOp->Vector2);
            TakeBackXMMWrite(DestXMM);
            RemoveIfUnused(PrevDest);
            RemoveLoadsIfUnused(Arg0, Arg1);
          }
        } else if (PrevDestHdr->Size == OpSize::i128Bit &&
                   (PrevDestHdr->Op == OP_VAESENC || PrevDestHdr->Op == OP_VAESENCLAST || PrevDestHdr->Op == OP_VAESDEC ||
                    PrevDestHdr->Op == OP_VAESDECLAST) &&
                   !PrevDestHdr->Args[1].IsInvalid()) {
          const Ref PrevSrc = RegCache.LastDef[FPR0Index + SrcXMM];
          const auto* PrevSrcHdr = PrevSrc ? GetOpHeader(WrapNode(PrevSrc)) : nullptr;
          if (PrevSrc && PrevSrc != PrevDest && PrevSrcHdr->Size == OpSize::i128Bit &&
              (PrevSrcHdr->Op == OP_VAESENC || PrevSrcHdr->Op == OP_VAESENCLAST || PrevSrcHdr->Op == OP_VAESDEC || PrevSrcHdr->Op == OP_VAESDECLAST) &&
              IsValueLoadRegister(PrevSrcHdr->Args[0], RegClass::FPR, DestXMM) && !PrevSrcHdr->Args[2].IsInvalid() &&
              IsVectorKnownZero(UnwrapNode(PrevSrcHdr->Args[2]))) {
            Ref PrevSrcStateLoad = UnwrapNode(PrevSrcHdr->Args[0]);
            Ref OldPrevKey = UnwrapNode(PrevDestHdr->Args[1]);
            if (PrevSrcStateLoad != Key && HasSingleUse(PrevSrcStateLoad) && GetLoadedDef(PrevSrcStateLoad) == PrevDest &&
                IsLoadedXMMUnchanged(OldPrevKey, PrevDest, PrevSrc)) {
              if (Ref PrevDestStore = FindSoleStore(PrevDest, DestPhysRaw)) {
                if (IsXMMUntouchedSince(PrevDestStore, DestXMM, nullptr, PrevSrcStateLoad)) {
                  ReplaceNodeArgument(PrevDest, 1, Invalid());
                  ReplaceNodeArgument(PrevSrc, 2, OldPrevKey);
                }
              }
            }
          }
        }
      }
    }

    // Non-destructive 3-operand VEX ping-pong whitening fusion:
    // `vpxor tmp, dst, k0; vaesenc dst, tmp, k1` reads (dst, k0) directly into AESE/AESD
    // without deleting tmp's store, eliminating `movi #0` and breaking the EOR->AESE latency chain.
    const Ref Prev = IsValueLoadRegister(WrapNode(State), RegClass::FPR, SrcXMM) ? RegCache.LastDef[FPR0Index + SrcXMM] : nullptr;
    if (Prev) {
      const auto* PrevHdr = GetOpHeader(WrapNode(Prev));
      if (PrevHdr->Op == OP_VXOR && PrevHdr->Size == OpSize::i128Bit) {
        const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
        Ref OldA = UnwrapNode(XorOp->Vector1);
        Ref OldB = UnwrapNode(XorOp->Vector2);
        const bool AIsDest = IsValueLoadRegister(XorOp->Vector1, RegClass::FPR, DestXMM);
        const bool BIsDest = IsValueLoadRegister(XorOp->Vector2, RegClass::FPR, DestXMM);
        // The XOR and its store stay, so only its operands must still be there.
        if (!KeyIsDest && (AIsDest || BIsDest) && CanReload(OldA) && CanReload(OldB)) {
          const bool SwapToDest = BIsDest && !AIsDest;
          Ref FreshA = Reload(OldA);
          Ref FreshB = Reload(OldB);
          Ref Result = SwapToDest ? EmitAESRoundIR(*this, Kind, FreshB, EffectiveKey, FreshA) :
                                    EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
          RemoveLoadIfUnused(State);
          return Result;
        }
      }
    }
  }

  if (IsVectorKnownZero(State) && (EffectiveKey == Invalid() || State != EffectiveKey)) {
    return EmitAESRoundIR(*this, Kind, State, EffectiveKey, State);
  }
  return EmitAESRoundIR(*this, Kind, State, EffectiveKey, LoadZeroVector(OpSize::i128Bit));
}

Ref OpDispatchBuilder::EmitFusedAESRoundHigh(IROps Kind, Ref State, Ref Key, int DestXMM) {
  const Ref EffectiveKey = IsVectorKnownZero(Key) ? Invalid() : Key;

  const bool HasValidDest = DestXMM >= 0 && DestXMM < 16;
  const bool InPlace = HasValidDest && (RegCache.Cached & (1ull << (AVXHigh0Index + DestXMM))) && RegCache.Value[AVXHigh0Index + DestXMM] == State;

  if (InPlace && State != Key && State->GetUses() == 0 && CountDeferredUses(State) == 1) {
    const auto* PrevHdr = GetOpHeader(WrapNode(State));
    if (PrevHdr->Size == OpSize::i128Bit) {
      if (PrevHdr->Op == OP_VXOR) {
        const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
        Ref OldA = UnwrapNode(XorOp->Vector1);
        Ref OldB = UnwrapNode(XorOp->Vector2);
        if (OnlyNonFaultingOpsSince(State) && CanReload(OldA) && CanReload(OldB)) {
          Ref FreshA = Reload(OldA);
          Ref FreshB = Reload(OldB);
          Ref Result = EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
          DropCachedValue(AVXHigh0Index + DestXMM);
          RemoveIfUnused(State);
          RemoveLoadsIfUnused(OldA, OldB);
          return Result;
        }
      } else if (PrevHdr->Op == OP_VAESENC || PrevHdr->Op == OP_VAESENCLAST || PrevHdr->Op == OP_VAESDEC || PrevHdr->Op == OP_VAESDECLAST) {
        const OrderedNodeWrapper PrevKeyWrap = PrevHdr->Args[1];
        if (!PrevKeyWrap.IsInvalid()) {
          Ref OldPrevKey = UnwrapNode(PrevKeyWrap);
          if (OnlyNonFaultingOpsSince(State) && CanReload(OldPrevKey)) {
            Ref FreshPrevKey = Reload(OldPrevKey);
            ReplaceNodeArgument(State, 1, Invalid());
            Ref Result = EmitAESRoundIR(*this, Kind, State, EffectiveKey, FreshPrevKey);
            RemoveLoadIfUnused(OldPrevKey);
            return Result;
          }
        }
      }
    }
  } else {
    // 256-bit ping-pong high-half cleanup: since this instruction overwrites DestXMM's upper half
    // without reading it as State (and when Key doesn't reference it), clean up dead prior work:
    // 1. Elide a dead prior `vpxor ymm_dest, ...` high half bypassed by the previous round, or
    // 2. Retroactively fold a prior `vaes* ymm_dest` high half's trailing key XOR into `State`'s
    //    zero PreXor when `State` is the sole user of `PrevDest`.
    if (HasValidDest && (RegCache.Cached & (1ull << (AVXHigh0Index + DestXMM)))) {
      Ref PrevDest = RegCache.Value[AVXHigh0Index + DestXMM];
      if (PrevDest && PrevDest != State && PrevDest != Key && CountDeferredUses(PrevDest) == 1) {
        const auto* PrevDestHdr = GetOpHeader(WrapNode(PrevDest));
        if (PrevDestHdr->Size == OpSize::i128Bit && PrevDestHdr->Op == OP_VXOR && PrevDest->GetUses() == 0) {
          if (OnlyNonFaultingOpsSince(PrevDest)) {
            const auto* XorOp = PrevDestHdr->C<IR::IROp_VXor>();
            Ref Arg0 = UnwrapNode(XorOp->Vector1);
            Ref Arg1 = UnwrapNode(XorOp->Vector2);
            DropCachedValue(AVXHigh0Index + DestXMM);
            RemoveIfUnused(PrevDest);
            RemoveLoadsIfUnused(Arg0, Arg1);
          }
        } else if (PrevDestHdr->Size == OpSize::i128Bit &&
                   (PrevDestHdr->Op == OP_VAESENC || PrevDestHdr->Op == OP_VAESENCLAST || PrevDestHdr->Op == OP_VAESDEC ||
                    PrevDestHdr->Op == OP_VAESDECLAST) &&
                   !PrevDestHdr->Args[1].IsInvalid() && PrevDest->GetUses() == 1) {
          const auto* StateHdr = GetOpHeader(WrapNode(State));
          if (StateHdr->Size == OpSize::i128Bit &&
              (StateHdr->Op == OP_VAESENC || StateHdr->Op == OP_VAESENCLAST || StateHdr->Op == OP_VAESDEC || StateHdr->Op == OP_VAESDECLAST) &&
              StateHdr->Args[0] == WrapNode(PrevDest) && !StateHdr->Args[2].IsInvalid() && IsVectorKnownZero(UnwrapNode(StateHdr->Args[2]))) {
            Ref OldPrevKey = UnwrapNode(PrevDestHdr->Args[1]);
            if (OnlyNonFaultingOpsSince(PrevDest) && IsLoadedXMMUnchanged(OldPrevKey, PrevDest, State)) {
              ReplaceNodeArgument(PrevDest, 1, Invalid());
              ReplaceNodeArgument(State, 2, OldPrevKey);
            }
          }
        }
      }
    }

    // Non-destructive high-half whitening bypass for 256-bit ping-pong VEX chains:
    // if State is a single-slot OP_VXOR whose operands are safely pullable, read (OldA, OldB)
    // directly into AESE/AESD without removing State so it remains valid if live, and becomes
    // dead for subsequent overwrite cleanup or DCE.
    if (State != Key && State->GetUses() == 0) {
      const auto* PrevHdr = GetOpHeader(WrapNode(State));
      if (CountDeferredUses(State) <= 1 && PrevHdr->Op == OP_VXOR && PrevHdr->Size == OpSize::i128Bit) {
        const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
        Ref OldA = UnwrapNode(XorOp->Vector1);
        Ref OldB = UnwrapNode(XorOp->Vector2);
        if (CanReload(OldA) && CanReload(OldB)) {
          Ref FreshA = Reload(OldA);
          Ref FreshB = Reload(OldB);
          return EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
        }
      }
    }
  }

  if (IsVectorKnownZero(State) && (EffectiveKey == Invalid() || State != EffectiveKey)) {
    return EmitAESRoundIR(*this, Kind, State, EffectiveKey, State);
  }
  return EmitAESRoundIR(*this, Kind, State, EffectiveKey, LoadZeroVector(OpSize::i128Bit));
}

void OpDispatchBuilder::AESEncOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                        ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                        : -1;
  Ref Result = EmitFusedAESRound(OP_VAESENC, Dest, Src, DestXMM, false);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VAESEncOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref State = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Key = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (Is256Bit) {
    const bool ZeroKey = IsVectorKnownZero(Key);
    if (IsVectorKnownZero(State)) {
      Ref Substituted = _VectorImm(DstSize, OpSize::i8Bit, 0x63);
      Result = ZeroKey ? Substituted : _VXor(DstSize, Substituted, Key);
    } else {
      Ref ZeroVec = LoadZeroVector(DstSize);
      // TODO: Handle as one operation once vixl supports it.
      auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
      auto UpperKey = ZeroKey ? Invalid() : _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

      // Emit Upper before Lower so ZeroVec is dead at Lower and RA can coalesce Lower into ZeroVec.
      auto Upper = _VAESEnc(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);
      auto Lower = _VAESEnc(OpSize::i128Bit, State, ZeroKey ? Invalid() : Key, ZeroVec);

      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
    }
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                          static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                          -1;
    const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                         static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                         -1;
    Result = EmitFusedAESRound(OP_VAESENC, State, Key, DestXMM, true, SrcXMM);
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::AESEncLastOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                        ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                        : -1;
  Ref Result = EmitFusedAESRound(OP_VAESENCLAST, Dest, Src, DestXMM, false);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VAESEncLastOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref State = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Key = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (Is256Bit) {
    const bool ZeroKey = IsVectorKnownZero(Key);
    if (IsVectorKnownZero(State)) {
      Ref Substituted = _VectorImm(DstSize, OpSize::i8Bit, 0x63);
      Result = ZeroKey ? Substituted : _VXor(DstSize, Substituted, Key);
    } else {
      Ref ZeroVec = LoadZeroVector(DstSize);
      // TODO: Handle as one operation once vixl supports it.
      auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
      auto UpperKey = ZeroKey ? Invalid() : _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

      auto Upper = _VAESEncLast(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);
      auto Lower = _VAESEncLast(OpSize::i128Bit, State, ZeroKey ? Invalid() : Key, ZeroVec);

      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
    }
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                          static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                          -1;
    const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                         static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                         -1;
    Result = EmitFusedAESRound(OP_VAESENCLAST, State, Key, DestXMM, true, SrcXMM);
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::AESDecOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                        ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                        : -1;
  Ref Result = EmitFusedAESRound(OP_VAESDEC, Dest, Src, DestXMM, false);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VAESDecOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref State = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Key = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (Is256Bit) {
    const bool ZeroKey = IsVectorKnownZero(Key);
    if (IsVectorKnownZero(State)) {
      Ref Substituted = _VectorImm(DstSize, OpSize::i8Bit, 0x52);
      Result = ZeroKey ? Substituted : _VXor(DstSize, Substituted, Key);
    } else {
      Ref ZeroVec = LoadZeroVector(DstSize);
      // TODO: Handle as one operation once vixl supports it.
      auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
      auto UpperKey = ZeroKey ? Invalid() : _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

      auto Upper = _VAESDec(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);
      auto Lower = _VAESDec(OpSize::i128Bit, State, ZeroKey ? Invalid() : Key, ZeroVec);

      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
    }
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                          static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                          -1;
    const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                         static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                         -1;
    Result = EmitFusedAESRound(OP_VAESDEC, State, Key, DestXMM, true, SrcXMM);
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::AESDecLastOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                        ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                        : -1;
  Ref Result = EmitFusedAESRound(OP_VAESDECLAST, Dest, Src, DestXMM, false);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VAESDecLastOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref State = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Key = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (Is256Bit) {
    const bool ZeroKey = IsVectorKnownZero(Key);
    if (IsVectorKnownZero(State)) {
      Ref Substituted = _VectorImm(DstSize, OpSize::i8Bit, 0x52);
      Result = ZeroKey ? Substituted : _VXor(DstSize, Substituted, Key);
    } else {
      Ref ZeroVec = LoadZeroVector(DstSize);
      // TODO: Handle as one operation once vixl supports it.
      auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
      auto UpperKey = ZeroKey ? Invalid() : _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

      auto Upper = _VAESDecLast(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);
      auto Lower = _VAESDecLast(OpSize::i128Bit, State, ZeroKey ? Invalid() : Key, ZeroVec);

      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
    }
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                          static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                          -1;
    const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                         static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                         -1;
    Result = EmitFusedAESRound(OP_VAESDECLAST, State, Key, DestXMM, true, SrcXMM);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::AESKeyGenAssistImpl(OpcodeArgs) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const uint64_t RCON = Op->Src[1].Literal();

  if (IsVectorKnownZero(Src)) {
    // SubWord(0) is uniform, so RotWord and the lane shuffle are identities.
    Ref SubWord = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x63);
    if (!RCON) {
      return SubWord;
    }
    if (RCON == 0xFF) {
      // Single 64-bit AdvSIMD immediate replicates 0x000000FF00000000 across both lanes.
      Ref RoundConstant = _VectorImm(OpSize::i128Bit, OpSize::i64Bit, 0xFF, 32);
      return _VXor(OpSize::i128Bit, SubWord, RoundConstant);
    }
    Ref RoundConstant = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, RCON);
    return _VXor(OpSize::i128Bit, SubWord, _VShlI(OpSize::i128Bit, OpSize::i64Bit, RoundConstant, 32));
  }

  auto KeyGenSwizzle = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_AESKEYGENASSIST_SWIZZLE);
  return _VAESKeyGenAssist(Src, KeyGenSwizzle, LoadZeroVector(OpSize::i128Bit), RCON);
}

void OpDispatchBuilder::AESKeyGenAssist(OpcodeArgs, bool IsAVX) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }

  Ref Result = AESKeyGenAssistImpl(Op);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

Ref OpDispatchBuilder::EmitPCLMUL128(Ref Src1, Ref Src2, uint8_t Selector, int32_t Src1Index, int32_t Src2Index) {
  Selector &= 0b1'0001;
  auto IsZeroArg = [this](OrderedNodeWrapper W) {
    return IsVectorKnownZero(UnwrapNode(W));
  };
  auto IsZeroLane = [this, &IsZeroArg](Ref Src, int32_t Index, bool High) {
    if (IsVectorKnownZero(Src)) {
      return true;
    }
    const Ref Def = (Index >= FPR0Index && Index <= FPR15Index) ? RegCache.LastDef[Index] : Src;
    if (!Def) {
      return false;
    }
    const auto* Hdr = GetOpHeader(WrapNode(Def));
    return High ? ClearsHighQword(Hdr, IsZeroArg) : ClearsLowQword(Hdr, IsZeroArg);
  };
  if (IsZeroLane(Src1, Src1Index, Selector & 1) || IsZeroLane(Src2, Src2Index, Selector & 0x10)) {
    return LoadZeroVector(OpSize::i128Bit);
  }

  if (Selector == 0b00000001 || Selector == 0b00010000) {
    auto Are64BitLanesEqual = [this](Ref Node, int32_t CacheIndex) -> bool {
      Ref Def = (CacheIndex >= FPR0Index && CacheIndex <= FPR15Index) ? RegCache.LastDef[CacheIndex] : Node;
      if (!Def) {
        return false;
      }
      const auto* Hdr = GetOpHeader(WrapNode(Def));
      if (Hdr->Size != OpSize::i128Bit) {
        return false;
      }
      switch (Hdr->Op) {
      case OP_VDUPELEMENT:
      case OP_VDUPFROMGPR: return Hdr->ElementSize >= OpSize::i8Bit && Hdr->ElementSize <= OpSize::i64Bit;
      case OP_VZIP:
      case OP_VZIP2: return Hdr->ElementSize == OpSize::i64Bit && Hdr->Args[0] == Hdr->Args[1];
      case OP_VINSELEMENT: {
        const auto* InsOp = Hdr->C<IR::IROp_VInsElement>();
        return Hdr->ElementSize == OpSize::i64Bit && InsOp->SrcVector == InsOp->DestVector && InsOp->DestIdx != InsOp->SrcIdx;
      }
      case OP_VECTORIMM: return true;
      default: return false;
      }
    };

    if (Selector == 0b00000001) {
      if (Are64BitLanesEqual(Src1, Src1Index)) {
        return _PCLMUL(OpSize::i128Bit, Src1, Src2, 0b00000000);
      }
      if (Are64BitLanesEqual(Src2, Src2Index)) {
        return _PCLMUL(OpSize::i128Bit, Src1, Src2, 0b00010001);
      }
    } else {
      if (Are64BitLanesEqual(Src2, Src2Index)) {
        return _PCLMUL(OpSize::i128Bit, Src1, Src2, 0b00000000);
      }
      if (Are64BitLanesEqual(Src1, Src1Index)) {
        return _PCLMUL(OpSize::i128Bit, Src1, Src2, 0b00010001);
      }
    }

    // Find a source vector whose OPPOSITE 64-bit lane holds the desired lane of `Node`:
    //   WantHighLane == true  -> returns Alt such that Alt[0] == Def[1] (turns 0x01/0x10 into PMULL 0x00)
    //   WantHighLane == false -> returns Alt such that Alt[1] == Def[0] (turns 0x01/0x10 into PMULL2 0x11)
    auto TryGetOppositeLaneSource = [this](Ref Node, int32_t CacheIndex, bool WantHighLane) -> Ref {
      Ref Def = (CacheIndex >= FPR0Index && CacheIndex <= FPR15Index) ? RegCache.LastDef[CacheIndex] : Node;
      if (!Def) {
        return nullptr;
      }
      const auto* Hdr = GetOpHeader(WrapNode(Def));
      if (Hdr->Size != OpSize::i128Bit) {
        return nullptr;
      }

      OrderedNodeWrapper Candidate {};
      if (Hdr->Op == OP_VEXTR) {
        const auto* ExtrOp = Hdr->C<IR::IROp_VExtr>();
        const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(Hdr->ElementSize);
        if (WantHighLane) {
          if (ShiftBytes == 8) {
            Candidate = ExtrOp->VectorLower;
          }
        } else {
          if (ShiftBytes == 8) {
            Candidate = ExtrOp->VectorUpper;
          } else if (ShiftBytes == 24) {
            Candidate = ExtrOp->VectorLower;
          }
        }
      } else if (WantHighLane && (Hdr->Op == OP_VZIP || Hdr->Op == OP_VTRN || Hdr->Op == OP_VUNZIP) && Hdr->ElementSize == OpSize::i64Bit) {
        Candidate = Hdr->Args[1];
      } else if (!WantHighLane && (Hdr->Op == OP_VZIP2 || Hdr->Op == OP_VTRN2 || Hdr->Op == OP_VUNZIP2) && Hdr->ElementSize == OpSize::i64Bit) {
        Candidate = Hdr->Args[0];
      } else if (Hdr->Op == OP_VINSELEMENT && Hdr->ElementSize == OpSize::i64Bit) {
        const auto* InsOp = Hdr->C<IR::IROp_VInsElement>();
        if ((WantHighLane && InsOp->DestIdx == 1 && InsOp->SrcIdx == 0) || (!WantHighLane && InsOp->DestIdx == 0 && InsOp->SrcIdx == 1)) {
          Candidate = InsOp->SrcVector;
        }
      } else if (Hdr->Op == OP_VTBL1) {
        const auto* TblOp = Hdr->C<IR::IROp_VTBL1>();
        const auto* IdxHdr = GetOpHeader(TblOp->VectorIndices);
        if (IdxHdr->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
          const auto* ConstOp = IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>();
          if (ConstOp->Constant == FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD && (ConstOp->Index % 16U) == 0) {
            const uint32_t PshufdImm = ConstOp->Index / 16U;
            if ((!WantHighLane && (PshufdImm & 0x0FU) == 0x0EU) || (WantHighLane && (PshufdImm & 0xF0U) == 0x40U)) {
              Candidate = TblOp->VectorTable;
            }
          }
        }
      }

      if (Candidate.IsInvalid()) {
        return nullptr;
      }
      return ResolveOperand(UnwrapNode(Candidate));
    };

    const bool Src1High = Selector == 0b00000001;
    if (Ref Alt2 = TryGetOppositeLaneSource(Src2, Src2Index, !Src1High)) {
      return _PCLMUL(OpSize::i128Bit, Src1, Alt2, Src1High ? 0b00010001 : 0b00000000);
    }
    if (Ref Alt1 = TryGetOppositeLaneSource(Src1, Src1Index, Src1High)) {
      return _PCLMUL(OpSize::i128Bit, Alt1, Src2, Src1High ? 0b00000000 : 0b00010001);
    }

    // Lower 0x01/0x10 via a cached, LICM-hoistable 64-bit half swap (EXT #8) plus PMULL/PMULL2.
    // Swapping H once serves both 0x01 (PMULL2(X, H_swap)) and 0x10 (PMULL(X, H_swap)).
    if (Ref Cached2 = FindVectorPart(Src2Index, VectorPart::Swap64)) {
      return _PCLMUL(OpSize::i128Bit, Src1, Cached2, Selector == 0b00000001 ? 0b00010001 : 0b00000000);
    }
    if (Ref Cached1 = FindVectorPart(Src1Index, VectorPart::Swap64)) {
      return _PCLMUL(OpSize::i128Bit, Cached1, Src2, Selector == 0b00000001 ? 0b00000000 : 0b00010001);
    }
    if (Src2Index >= 0) {
      Ref Swapped2 =
        GetVectorPart(Src2Index, VectorPart::Swap64, [this, Src2]() { return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src2, Src2, 8); });
      return _PCLMUL(OpSize::i128Bit, Src1, Swapped2, Selector == 0b00000001 ? 0b00010001 : 0b00000000);
    }
    if (Src1Index >= 0) {
      Ref Swapped1 =
        GetVectorPart(Src1Index, VectorPart::Swap64, [this, Src1]() { return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src1, 8); });
      return _PCLMUL(OpSize::i128Bit, Swapped1, Src2, Selector == 0b00000001 ? 0b00000000 : 0b00010001);
    }
  }

  return _PCLMUL(OpSize::i128Bit, Src1, Src2, Selector);
}

void OpDispatchBuilder::PCLMULQDQOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsPMULL_128Bit) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const auto Selector = static_cast<uint8_t>(Op->Src[1].Literal());

  auto Result = EmitPCLMUL128(Dest, Src, Selector, VectorOperandIndex(Op->Dest), VectorOperandIndex(Op->Src[0]));
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPCLMULQDQOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsPMULL_128Bit) {
    UnimplementedOp(Op);
    return;
  }
  const auto DstSize = OpSizeFromDst(Op);

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  const auto Selector = static_cast<uint8_t>(Op->Src[2].Literal());

  Ref Res {};
  if (DstSize == OpSize::i128Bit) {
    Res = EmitPCLMUL128(Src1, Src2, Selector, VectorOperandIndex(Op->Src[0]), VectorOperandIndex(Op->Src[1]));
  } else if (IsVectorKnownZero(Src1) || IsVectorKnownZero(Src2)) {
    Res = LoadZeroVector(DstSize);
  } else {
    uint8_t MaskedSel = Selector & 0b1'0001;
    if (MaskedSel == 0b00000001 || MaskedSel == 0b00010000) {
      auto Are64BitLanesEqual256 = [this](Ref Node, int32_t CacheIndex) -> bool {
        Ref Def = (CacheIndex >= FPR0Index && CacheIndex <= FPR15Index) ? RegCache.LastDef[CacheIndex] : Node;
        if (!Def) {
          return false;
        }
        const auto* Hdr = GetOpHeader(WrapNode(Def));
        if (Hdr->Size != OpSize::i256Bit) {
          return false;
        }
        switch (Hdr->Op) {
        case OP_VDUPELEMENT:
        case OP_VDUPFROMGPR: return Hdr->ElementSize >= OpSize::i8Bit && Hdr->ElementSize <= OpSize::i64Bit;
        case OP_VECTORIMM: return true;
        default: return false;
        }
      };
      const int32_t Src1Idx = VectorOperandIndex(Op->Src[0]);
      const int32_t Src2Idx = VectorOperandIndex(Op->Src[1]);
      if (MaskedSel == 0b00000001) {
        if (Are64BitLanesEqual256(Src1, Src1Idx)) {
          MaskedSel = 0b00000000;
        } else if (Are64BitLanesEqual256(Src2, Src2Idx)) {
          MaskedSel = 0b00010001;
        }
      } else {
        if (Are64BitLanesEqual256(Src2, Src2Idx)) {
          MaskedSel = 0b00000000;
        } else if (Are64BitLanesEqual256(Src1, Src1Idx)) {
          MaskedSel = 0b00010001;
        }
      }
    }
    Res = _PCLMUL(DstSize, Src1, Src2, MaskedSel);
  }
  StoreResultFPR(Op, Res);
}

} // namespace FEXCore::IR
