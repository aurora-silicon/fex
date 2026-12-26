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
  bool IsNonFaultingCryptoOp(IROps CheckOp) {
    switch (CheckOp) {
    case OP_GUESTOPCODE:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_LOADCONTEXT:
    case OP_STORECONTEXT:
    case OP_CONSTANT:
    case OP_INLINECONSTANT:
    case OP_LOADNAMEDVECTORCONSTANT:
    case OP_LOADNAMEDVECTORINDEXEDCONSTANT:
    case OP_ALLOCATEGPR:
    case OP_ALLOCATEFPR:
    case OP_ALLOCATEGPRAFTER:
    case OP_VAESENC:
    case OP_VAESENCLAST:
    case OP_VAESDEC:
    case OP_VAESDECLAST:
    case OP_VAESIMC:
    case OP_VAESKEYGENASSIST:
    case OP_PCLMUL:
    case OP_VSHA1H:
    case OP_VSHA1C:
    case OP_VSHA1M:
    case OP_VSHA1P:
    case OP_VSHA1SU1:
    case OP_VSHA256H:
    case OP_VSHA256H2:
    case OP_VSHA256U0:
    case OP_VSHA256U1:
    case OP_VMOV:
    case OP_VXOR:
    case OP_VAND:
    case OP_VANDN:
    case OP_VOR:
    case OP_VORN:
    case OP_VADD:
    case OP_VSUB:
    case OP_VSHLI:
    case OP_VUSHRI:
    case OP_VSSHRI:
    case OP_VINSELEMENT:
    case OP_VINSGPR:
    case OP_VEXTR:
    case OP_VREV64:
    case OP_VZIP:
    case OP_VZIP2:
    case OP_VTBL1:
    case OP_VTBL2:
    case OP_VDUPELEMENT:
    case OP_VDUPFROMGPR:
    case OP_VEXTRACTTOGPR:
    case OP_ADD:
    case OP_SUB:
    case OP_AND:
    case OP_ANDN:
    case OP_OR:
    case OP_XOR:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_BFE:
    case OP_BFI: return true;
    default: return false;
    }
  }
} // namespace

void OpDispatchBuilder::SHA1NEXTEOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsSHA) {
    UnimplementedOp(Op);
    return;
  }

  // If Dest (or the register it was copied from via movdqa) was produced by SHADataShuffle(Inner),
  // Dest.s[3] == Inner.s[0], so ARMv8 SHA1H can read lane 0 of Inner directly without a DUP.
  Ref Sha1HInput = nullptr;
  if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) {
    const int DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const int DestIndex = FPR0Index + DestXMM;
    Ref DestDef = RegCache.LastDef[DestIndex];
    if (DestDef) {
      const auto* DefHdr = GetOpHeader(WrapNode(DestDef));
      if (DefHdr->Op == OP_LOADREGISTER && DefHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
        const uint32_t OrigXMM = DefHdr->C<IR::IROp_LoadRegister>()->Reg;
        if (OrigXMM < 16) {
          const int OrigIndex = FPR0Index + OrigXMM;
          const uint32_t CopyIdx = RegCache.LastDefIndex[DestIndex];
          if (RegCache.LastDef[OrigIndex] && RegCache.LastDefIndex[OrigIndex] < CopyIdx) {
            DestDef = RegCache.LastDef[OrigIndex];
          } else if (RegCache.PrevDef[OrigIndex] && RegCache.PrevDefIndex[OrigIndex] < CopyIdx) {
            DestDef = RegCache.PrevDef[OrigIndex];
          } else {
            DestDef = nullptr;
          }
        }
      }
      Sha1HInput = UnwrapSHADataShuffle(DestDef);
    }
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  if (!Sha1HInput) {
    Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
    Sha1HInput = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Dest, 3);
  }

  // ARMv8 SHA1H rotates lane 0 left by 30 and architecturally zeros bits [127:32].
  // Rotating the 128-bit vector right by 1 32-bit lane (EXT #4) places that result
  // in lane 3 with lanes 0..2 zeroed, so a single vector add updates lane 3 only.
  auto Sha1HRotated = _VSha1H(Sha1HInput);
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

  // ARM SHA1 mostly matches x86 semantics, except the input and outputs are both flipped from elements 0,1,2,3 to 3,2,1,0.
  // Bypass SHADataShuffle when an input register already holds a SHADataShuffle(Inner) SSA value.
  Ref Src1 = DestXMM >= 0 ? UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + DestXMM]) : nullptr;
  Ref Src2 = SrcXMM >= 0 ? UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + SrcXMM]) : nullptr;

  if (!Src2) {
    Src2 = SHADataShuffle(LoadSourceFPR(Op, Op->Src[0], Op->Flags));
  }
  if (!Src1) {
    Src1 = SHADataShuffle(LoadSourceFPR(Op, Op->Dest, Op->Flags));
  } else if (SrcXMM >= 0 && DestXMM != SrcXMM) {
    // If DestXMM's previous SHADataShuffle store is dead and non-faulting to erase, elide it.
    Ref Prev = RegCache.LastDef[FPR0Index + DestXMM];
    if (Prev && Prev->GetUses() == 1 && !Prev->Header.Next.IsInvalid()) {
      Ref StoreNode = UnwrapNode(Prev->Header.Next);
      const auto* StoreHdr = GetOpHeader(WrapNode(StoreNode));
      const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
      if (StoreHdr->Op == OP_STOREREGISTER && StoreNode->Reg == DestPhysRaw && StoreHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Prev)) {
        Ref Cursor = StoreNode;
        Ref End = GetWriteCursor();
        bool Safe = false;
        for (uint32_t Steps = 0; Steps < 64; ++Steps) {
          if (Cursor == End) {
            Safe = true;
            break;
          }
          if (Cursor->Header.Next.IsInvalid()) {
            break;
          }
          Cursor = UnwrapNode(Cursor->Header.Next);
          const auto* Hdr = GetOpHeader(WrapNode(Cursor));
          if (!IsNonFaultingCryptoOp(Hdr->Op)) {
            break;
          }
          if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
              Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM)) {
            break;
          }
          if (Hdr->Op == OP_STOREREGISTER && Cursor->Reg == DestPhysRaw) {
            break;
          }
        }
        if (Safe) {
          auto SafeRemove = [this](Ref N) {
            if (GetWriteCursor() == N) {
              SetWriteCursor(UnwrapNode(N->Header.Previous));
            }
            Remove(N);
          };
          SafeRemove(StoreNode);
          ClearRegCacheDefReferences(Prev);
          SafeRemove(Prev);
        }
      }
    }
  }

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

  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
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
    const int SrcIndex = FPR0Index + SrcXMM;
    const Ref SrcLast = RegCache.LastDef[SrcIndex];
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
        OrderedNodeWrapper MsgArg {};
        if (Ref H = MatchSha1HRot(AddOp->Vector2)) {
          MatchedSha1H = H;
          MsgArg = AddOp->Vector1;
        } else if (Ref H = MatchSha1HRot(AddOp->Vector1)) {
          MatchedSha1H = H;
          MsgArg = AddOp->Vector2;
        }
        if (MatchedSha1H) {
          const auto* MsgHdr = GetOpHeader(MsgArg);
          if (MsgHdr->Op == OP_LOADREGISTER && MsgHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
            const uint32_t MsgXMM = MsgHdr->C<IR::IROp_LoadRegister>()->Reg;
            if (MsgXMM < 16) {
              const int MsgIndex = FPR0Index + MsgXMM;
              const uint32_t NextEIdx = RegCache.LastDefIndex[SrcIndex];
              if (!RegCache.LastDef[MsgIndex] || RegCache.LastDefIndex[MsgIndex] < NextEIdx) {
                EReg = MatchedSha1H;
                if (Ref InnerMsg = UnwrapSHADataShuffle(RegCache.LastDef[MsgIndex])) {
                  ShuffledMsg = InnerMsg;
                } else {
                  ShuffledMsg = SHADataShuffle(LoadXMMRegister(MsgXMM));
                }
              }
            }
          } else if (MsgHdr->Op != OP_LOADREGISTER) {
            EReg = MatchedSha1H;
            ShuffledMsg = SHADataShuffle(UnwrapNode(MsgArg));
          }
        }
      }
      if (!ShuffledMsg) {
        ShuffledMsg = UnwrapSHADataShuffle(SrcLast);
      }
    }
  }

  if (!ShuffledMsg) {
    ShuffledMsg = SHADataShuffle(LoadSourceFPR(Op, Op->Src[0], Op->Flags));
  }
  if (!EReg) {
    EReg = LoadZeroVector(OpSize::i128Bit);
  }

  Ref Src1 = DestXMM >= 0 ? UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + DestXMM]) : nullptr;
  if (!Src1) {
    Src1 = SHADataShuffle(LoadSourceFPR(Op, Op->Dest, Op->Flags));
  } else if (SrcXMM >= 0 && DestXMM != SrcXMM) {
    Ref Prev = RegCache.LastDef[FPR0Index + DestXMM];
    if (Prev && Prev->GetUses() == 1 && !Prev->Header.Next.IsInvalid()) {
      Ref StoreNode = UnwrapNode(Prev->Header.Next);
      const auto* StoreHdr = GetOpHeader(WrapNode(StoreNode));
      const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
      if (StoreHdr->Op == OP_STOREREGISTER && StoreNode->Reg == DestPhysRaw && StoreHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Prev)) {
        Ref Cursor = StoreNode;
        Ref End = GetWriteCursor();
        bool Safe = false;
        for (uint32_t Steps = 0; Steps < 64; ++Steps) {
          if (Cursor == End) {
            Safe = true;
            break;
          }
          if (Cursor->Header.Next.IsInvalid()) {
            break;
          }
          Cursor = UnwrapNode(Cursor->Header.Next);
          const auto* Hdr = GetOpHeader(WrapNode(Cursor));
          if (!IsNonFaultingCryptoOp(Hdr->Op)) {
            break;
          }
          if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
              Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM)) {
            break;
          }
          if (Hdr->Op == OP_STOREREGISTER && Cursor->Reg == DestPhysRaw) {
            break;
          }
        }
        if (Safe) {
          auto SafeRemove = [this](Ref N) {
            if (GetWriteCursor() == N) {
              SetWriteCursor(UnwrapNode(N->Header.Previous));
            }
            Remove(N);
          };
          SafeRemove(StoreNode);
          ClearRegCacheDefReferences(Prev);
          SafeRemove(Prev);
        }
      }
    }
  }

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
    const int DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const int SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const int DestIndex = FPR0Index + DestXMM;
    const int SrcIndex = FPR0Index + SrcXMM;

    if (DestXMM != SrcXMM) {
      Ref AddNode = RegCache.LastDef[DestIndex];
      if (AddNode && AddNode->GetUses() == 1 && !AddNode->Header.Next.IsInvalid()) {
        Ref AddStore = UnwrapNode(AddNode->Header.Next);
        const auto* AddHdr = GetOpHeader(WrapNode(AddNode));
        const auto* StoreHdr = GetOpHeader(WrapNode(AddStore));
        const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
        if (AddHdr->Op == OP_VADD && AddHdr->Size == OpSize::i128Bit && AddHdr->ElementSize == OpSize::i32Bit && StoreHdr->Op == OP_STOREREGISTER &&
            AddStore->Reg == DestPhysRaw && StoreHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(AddNode)) {
          const auto* AddOp = AddHdr->C<IR::IROp_VAdd>();
          OrderedNodeWrapper DestArg {};
          OrderedNodeWrapper TmpArg {};
          if (IsValueLoadRegister(AddOp->Vector1, RegClass::FPR, DestXMM)) {
            DestArg = AddOp->Vector1;
            TmpArg = AddOp->Vector2;
          } else if (IsValueLoadRegister(AddOp->Vector2, RegClass::FPR, DestXMM)) {
            DestArg = AddOp->Vector2;
            TmpArg = AddOp->Vector1;
          }

          if (!TmpArg.IsInvalid()) {
            const auto* TmpHdr = GetOpHeader(TmpArg);
            if (TmpHdr->Op == OP_LOADREGISTER && TmpHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
              const int TmpXMM = static_cast<int>(TmpHdr->C<IR::IROp_LoadRegister>()->Reg);
              const int TmpIndex = FPR0Index + TmpXMM;
              if (TmpXMM < 16 && TmpXMM != DestXMM && TmpXMM != SrcXMM && RegCache.LastDef[TmpIndex] &&
                  RegCache.LastDefIndex[TmpIndex] < RegCache.LastDefIndex[DestIndex]) {
                const auto* ExtrHdr = GetOpHeader(WrapNode(RegCache.LastDef[TmpIndex]));
                if (ExtrHdr->Op == OP_VEXTR && ExtrHdr->Size == OpSize::i128Bit) {
                  const auto* ExtrOp = ExtrHdr->C<IR::IROp_VExtr>();
                  const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(ExtrHdr->ElementSize);
                  const uint32_t ExtrIdx = RegCache.LastDefIndex[TmpIndex];

                  bool UpperMatchesSrc = false;
                  if (ShiftBytes == 4) {
                    if (IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, SrcXMM) &&
                        (!RegCache.LastDef[SrcIndex] || RegCache.LastDefIndex[SrcIndex] < ExtrIdx)) {
                      UpperMatchesSrc = true;
                    } else if (IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, TmpXMM) && RegCache.PrevDef[TmpIndex] &&
                               IsValueLoadRegister(WrapNode(RegCache.PrevDef[TmpIndex]), RegClass::FPR, SrcXMM) &&
                               (!RegCache.LastDef[SrcIndex] || RegCache.LastDefIndex[SrcIndex] < RegCache.PrevDefIndex[TmpIndex])) {
                      UpperMatchesSrc = true;
                    }
                  }

                  const auto* LowerHdr = GetOpHeader(ExtrOp->VectorUpper);
                  if (UpperMatchesSrc && LowerHdr->Op == OP_LOADREGISTER && LowerHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
                    const int Msg2XMM = static_cast<int>(LowerHdr->C<IR::IROp_LoadRegister>()->Reg);
                    const int Msg2Index = FPR0Index + Msg2XMM;
                    if (Msg2XMM < 16 && (!RegCache.LastDef[Msg2Index] || RegCache.LastDefIndex[Msg2Index] < ExtrIdx)) {
                      const uint8_t SrcPhysRaw = PhysicalRegister(RegClass::FPRFixed, SrcXMM).Raw;
                      const uint8_t Msg2PhysRaw = PhysicalRegister(RegClass::FPRFixed, Msg2XMM).Raw;
                      Ref Cursor = AddStore;
                      Ref End = GetWriteCursor();
                      bool Safe = false;
                      for (uint32_t Steps = 0; Steps < 64; ++Steps) {
                        if (Cursor == End) {
                          Safe = true;
                          break;
                        }
                        if (Cursor->Header.Next.IsInvalid()) {
                          break;
                        }
                        Cursor = UnwrapNode(Cursor->Header.Next);
                        const auto* Hdr = GetOpHeader(WrapNode(Cursor));
                        if (!IsNonFaultingCryptoOp(Hdr->Op)) {
                          break;
                        }
                        if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                            Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM)) {
                          break;
                        }
                        if (Hdr->Op == OP_STOREREGISTER && (Cursor->Reg == DestPhysRaw || Cursor->Reg == SrcPhysRaw || Cursor->Reg == Msg2PhysRaw)) {
                          break;
                        }
                      }

                      if (Safe) {
                        auto SafeRemove = [this](Ref N) {
                          if (GetWriteCursor() == N) {
                            SetWriteCursor(UnwrapNode(N->Header.Previous));
                          }
                          Remove(N);
                        };
                        Ref OldDestArg = UnwrapNode(DestArg);
                        Ref OldTmpArg = UnwrapNode(TmpArg);
                        SafeRemove(AddStore);
                        ClearRegCacheDefReferences(AddNode);
                        SafeRemove(AddNode);
                        if (OldDestArg->GetUses() == 0) {
                          SafeRemove(OldDestArg);
                        }
                        if (OldTmpArg != OldDestArg && OldTmpArg->GetUses() == 0) {
                          SafeRemove(OldTmpArg);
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
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto Result = _VSha256U1(Dest, Src, Invalid());

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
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

  // Match rev64.4s(ZipOp.2d(B, A)) produced by shuffle_abcd (OP_VZIP2) or shuffle_efgh (OP_VZIP).
  auto MatchShuffledPair = [this](Ref Node, IROps ZipOp, Ref& OutA, Ref& OutB) -> bool {
    if (!Node) {
      return false;
    }
    const auto* RevHdr = GetOpHeader(WrapNode(Node));
    if (RevHdr->Op != OP_VREV64 || RevHdr->Size != OpSize::i128Bit || RevHdr->ElementSize != OpSize::i32Bit) {
      return false;
    }
    const Ref ZipNode = UnwrapNode(RevHdr->Args[0]);
    const auto* ZipHdr = GetOpHeader(WrapNode(ZipNode));
    if (ZipHdr->Op != ZipOp || ZipHdr->Size != OpSize::i128Bit || ZipHdr->ElementSize != OpSize::i64Bit) {
      return false;
    }
    OutB = UnwrapNode(ZipHdr->Args[0]);
    OutA = UnwrapNode(ZipHdr->Args[1]);
    return OutA != nullptr && OutB != nullptr;
  };

  // Peephole: Attempt to identify this pattern:
  //   sha256rnds2 xmm1, xmm2
  //   pshufd xmm0, xmm0, 0xe (or psrldq xmm0, 8)
  //   sha256rnds2 xmm2, xmm1
  // This is an idiom used by various crypto libraries (OpenSSL etc).
  // Since the ARM64 SHA256 instructions compute all four rounds,
  // we can elide the second SHA256RNDS2 and the key shuffle.
  // Since this matching is done on IR nodes, this is somewhat fragile,
  // since changes to the translation of the constitiuent instructions
  // would break the pattern.
  //
  // NB: xmm1 and xmm2 are used here as examples, but note that
  // xmm0 is hardcoded as the key register in SHA256RNDS2.

  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR()) {
    // xmm1 in our example above.
    const auto X = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    // xmm2 in our example above.
    const auto Y = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;

    const int KeyIndex = FPR0Index;
    const int XIndex = FPR0Index + X;
    const int YIndex = FPR0Index + Y;

    // It is helpful to remember that the current Op
    // is the "second" SHA256RNDS2 in the example, so we are looking
    // backwards to find the rest of the pattern.
    const Ref XLastWritten = RegCache.LastDef[XIndex];
    const auto XLastWrittenIndex = RegCache.LastDefIndex[XIndex];
    const Ref KeyLastWritten = RegCache.LastDef[KeyIndex];
    // xmm0 and X must have been written to in in this block.
    if (!XLastWritten || !KeyLastWritten) {
      goto no_peephole;
    }

    // True if no instruction wrote Y after the first SHA256RNDS2.
    const bool YUnchanged = !RegCache.LastDef[YIndex] || RegCache.LastDefIndex[YIndex] < XLastWrittenIndex;
    // True if the key shift is after the first SHA256RNDS2, and no instruction wrote XMM0 afterwards.
    const bool KeyUnchanged = RegCache.LastDefIndex[KeyIndex] > XLastWrittenIndex &&
                              (!RegCache.PrevDef[KeyIndex] || RegCache.PrevDefIndex[KeyIndex] < XLastWrittenIndex);
    if (!YUnchanged || !KeyUnchanged) {
      goto no_peephole;
    }

    // Now make sure that the op that wrote the key moves xmm0[127:64] into xmm0[63:0].
    // Matches `pshufd 0x0e/0x4e/0xee/0x5e/0xae/0xfe`, `psrldq 8`, `punpckhqdq`, and `movhlps`.
    const auto KeyShift = GetOpHeader(WrapNode(KeyLastWritten));
    bool IsKeyShift = false;
    if (KeyShift->Size == OpSize::i128Bit) {
      if (KeyShift->Op == OP_VEXTR) {
        const auto* ExtrOp = KeyShift->C<IR::IROp_VExtr>();
        const auto ShiftInBytes = ExtrOp->Index * IR::OpSizeToSize(KeyShift->ElementSize);
        IsKeyShift = (ShiftInBytes == 8 && IsValueLoadRegister(ExtrOp->VectorUpper, RegClass::FPR, 0)) ||
                     (ShiftInBytes == 24 && IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, 0));
      } else if (KeyShift->Op == OP_VDUPELEMENT && KeyShift->ElementSize == OpSize::i64Bit) {
        const auto* DupOp = KeyShift->C<IR::IROp_VDupElement>();
        IsKeyShift = DupOp->Index == 1 && IsValueLoadRegister(DupOp->Vector, RegClass::FPR, 0);
      } else if (KeyShift->Op == OP_VZIP2 && KeyShift->ElementSize == OpSize::i64Bit) {
        const auto* Zip2Op = KeyShift->C<IR::IROp_VZip2>();
        IsKeyShift = IsValueLoadRegister(Zip2Op->VectorLower, RegClass::FPR, 0);
      } else if (KeyShift->Op == OP_VINSELEMENT && KeyShift->ElementSize == OpSize::i64Bit) {
        const auto* InsOp = KeyShift->C<IR::IROp_VInsElement>();
        IsKeyShift = InsOp->DestIdx == 0 && InsOp->SrcIdx == 1 && IsValueLoadRegister(InsOp->SrcVector, RegClass::FPR, 0);
      }
    }
    if (!IsKeyShift) {
      goto no_peephole;
    }

    // Now check that the rest of the OPs match the pattern.
    Ref A = nullptr;
    Ref B = nullptr;
    if (!MatchShuffledPair(XLastWritten, OP_VZIP2, A, B)) {
      goto no_peephole;
    }
    const Ref PrevA = GetArgIfOp(A, OP_VSHA256H, 0);
    const Ref PrevB = GetArgIfOp(A, OP_VSHA256H, 1);
    const Ref FirstKey = GetArgIfOp(A, OP_VSHA256H, 2);
    if (!PrevA || !PrevB || !FirstKey || GetArgIfOp(B, OP_VSHA256H2, 0) != PrevB || GetArgIfOp(B, OP_VSHA256H2, 1) != PrevA ||
        GetArgIfOp(B, OP_VSHA256H2, 2) != FirstKey) {
      goto no_peephole;
    }
    // Figure out based on A what the source of the first SHA256RNDS2 was.
    const Ref FirstSrc = GetArgIfOp(GetArgIfOp(PrevA, OP_VREV64, 0), OP_VZIP2, 0);
    // True if X holds the result of the first SHA256RNDS2, and its source register was Y.
    bool IsFirstResult = FirstSrc && IsValueLoadRegister(WrapNode(FirstSrc), RegClass::FPR, Y);
    if (!IsFirstResult) {
      // Also recognize the chained involution case where the first SHA256RNDS2 directly
      // reused (PrevA, PrevB) from Y = shuffle_efgh(PrevA, PrevB) and X = shuffle_abcd(PrevA, PrevB).
      Ref YPrevA = nullptr;
      Ref YPrevB = nullptr;
      if (MatchShuffledPair(RegCache.LastDef[YIndex], OP_VZIP, YPrevA, YPrevB) && YPrevA == PrevA && YPrevB == PrevB) {
        IsFirstResult = true;
      }
    }
    if (!IsFirstResult) {
      goto no_peephole;
    }

    // The pattern matched, so we can elide the second SHA256RNDS2,
    // and instead use the result of the first pair of SHA256H and SHA256H2 instructions
    // to populate the final result.
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, shuffle_efgh(A, B));
    return;
  }

no_peephole:
  Ref ABCD {};
  Ref EFGH {};
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR()) {
    const int DestIndex = FPR0Index + (Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0);
    const int SrcIndex = FPR0Index + (Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0);
    Ref DestA = nullptr, DestB = nullptr, SrcA = nullptr, SrcB = nullptr;
    if (DestIndex != SrcIndex && MatchShuffledPair(RegCache.LastDef[DestIndex], OP_VZIP2, DestA, DestB) &&
        MatchShuffledPair(RegCache.LastDef[SrcIndex], OP_VZIP, SrcA, SrcB) && DestA == SrcA && DestB == SrcB) {
      // (shuffle_abcd, shuffle_efgh) is an involution: reuse (A, B) directly.
      ABCD = DestA;
      EFGH = DestB;
    }
  }
  if (!ABCD) {
    Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    ABCD = shuffle_abcd(Dest, Src);
    EFGH = shuffle_efgh(Dest, Src);
  }
  // Hardcoded to XMM0
  auto XMM0 = LoadXMMRegister(0);

  // x86 uses only the lower 64 bits of the key for two rounds.
  // ARM64 does four rounds, so in order to support the peephole optimization,
  // we use the full key always.
  auto A = _VSha256H(ABCD, EFGH, XMM0);
  auto B = _VSha256H2(EFGH, ABCD, XMM0);
  auto Result = shuffle_abcd(A, B);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::AESImcOp(OpcodeArgs, bool IsAVX) {
  if (!CTX->HostFeatures.SupportsAES) {
    UnimplementedOp(Op);
    return;
  }
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = _VAESImc(Src);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

void OpDispatchBuilder::ClearRegCacheDefReferences(Ref Node) {
  uint64_t Mask = RegCache.LastDefValid;
  while (Mask != 0) {
    const uint32_t Idx = std::countr_zero(Mask);
    Mask &= Mask - 1;
    if (RegCache.LastDef[Idx] == Node) {
      RegCache.LastDef[Idx] = nullptr;
    }
    if (RegCache.PrevDef[Idx] == Node) {
      RegCache.PrevDef[Idx] = nullptr;
    }
  }
}

Ref OpDispatchBuilder::EmitFusedAESRound(IROps Kind, Ref State, Ref Key, int DestXMM, bool IsVEX) {
  static_assert(IROp_VAESEnc::Key_Index == 1);
  static_assert(IROp_VAESEncLast::Key_Index == 1);
  static_assert(IROp_VAESDec::Key_Index == 1);
  static_assert(IROp_VAESDecLast::Key_Index == 1);

  auto EmitKind = [this, Kind](Ref InState, Ref InKey, Ref InPreXor) -> Ref {
    switch (Kind) {
    case OP_VAESENC: return _VAESEnc(OpSize::i128Bit, InState, InKey, InPreXor);
    case OP_VAESENCLAST: return _VAESEncLast(OpSize::i128Bit, InState, InKey, InPreXor);
    case OP_VAESDEC: return _VAESDec(OpSize::i128Bit, InState, InKey, InPreXor);
    case OP_VAESDECLAST: return _VAESDecLast(OpSize::i128Bit, InState, InKey, InPreXor);
    default: FEX_UNREACHABLE;
    }
  };

  auto GetFixedFPRRaw = [this](Ref Node) -> uint8_t {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op == OP_LOADREGISTER) {
      const auto* LoadOp = Hdr->C<IR::IROp_LoadRegister>();
      if (LoadOp->Class == RegClass::FPR) {
        return PhysicalRegister(RegClass::FPRFixed, LoadOp->Reg).Raw;
      }
    }
    return PhysicalRegister::Invalid().Raw;
  };

  // Verify that between StartNode (exclusive) and CurrentWriteCursor (inclusive):
  // 1. Only strictly non-faulting register/ALU/metadata ops appear (no memory loads/stores,
  //    atomics, barriers, syscalls, or control flow) so guest register state is exact on any fault.
  // 2. No other op reads DestXMM (other than our own `State` LoadRegister) or writes DestXMM
  //    (other than `OwnStore`).
  // 3. No op writes any fixed physical register read by `PullArg0`/`PullArg1`.
  auto CanFuseAcross = [this, State, DestXMM](Ref StartNode, Ref OwnStore, uint8_t PullPhys0, uint8_t PullPhys1) -> bool {
    const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
    const uint8_t InvalidPhysRaw = PhysicalRegister::Invalid().Raw;

    Ref Cursor = StartNode;
    Ref End = GetWriteCursor();
    constexpr uint32_t MaxWalkNodes = 64;
    for (uint32_t Steps = 0; Steps < MaxWalkNodes; ++Steps) {
      if (Cursor == End) {
        return true;
      }
      if (Cursor->Header.Next.IsInvalid()) {
        return false;
      }
      Cursor = UnwrapNode(Cursor->Header.Next);

      const auto* Hdr = GetOpHeader(WrapNode(Cursor));
      const IROps Op = Hdr->Op;

      if (!IsNonFaultingCryptoOp(Op)) {
        return false;
      }

      if (Op == OP_LOADREGISTER) {
        const auto* LoadOp = Hdr->C<IR::IROp_LoadRegister>();
        if (Cursor != State && LoadOp->Class == RegClass::FPR && LoadOp->Reg == static_cast<uint32_t>(DestXMM)) {
          return false;
        }
      } else if (Op == OP_STOREREGISTER && Cursor != OwnStore) {
        const uint8_t StorePhysRaw = Cursor->Reg;
        if (StorePhysRaw == DestPhysRaw || (PullPhys0 != InvalidPhysRaw && StorePhysRaw == PullPhys0) ||
            (PullPhys1 != InvalidPhysRaw && StorePhysRaw == PullPhys1)) {
          return false;
        }
      }
    }
    return false;
  };

  auto SafeRemove = [this](Ref N) {
    if (GetWriteCursor() == N) {
      SetWriteCursor(UnwrapNode(N->Header.Previous));
    }
    Remove(N);
  };

  auto RefreshFixedFPRLoad = [this](Ref Node) -> Ref {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op == OP_LOADREGISTER) {
      const auto* LoadOp = Hdr->C<IR::IROp_LoadRegister>();
      if (LoadOp->Class == RegClass::FPR) {
        return LoadXMMRegister(LoadOp->Reg);
      }
    }
    return Node;
  };

  if (DestXMM >= 0 && DestXMM < 16 && State != Key) {
    // Only fuse when `State` is the fresh SRA LoadRegister for DestXMM from this instruction.
    const auto* StateLoadHdr = GetOpHeader(WrapNode(State));
    const bool StateIsDestLoad = StateLoadHdr->Op == OP_LOADREGISTER && StateLoadHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                                 StateLoadHdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM);

    const Ref Prev = StateIsDestLoad ? RegCache.LastDef[FPR0Index + DestXMM] : nullptr;
    if (Prev && Prev->GetUses() == 1 && !Prev->Header.Next.IsInvalid()) {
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
        if (!IsNonFaultingCryptoOp(ScanHdr->Op)) {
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
            if (CanFuseAcross(Prev, StoreNode, GetFixedFPRRaw(OldA), GetFixedFPRRaw(OldB))) {
              Ref FreshA = RefreshFixedFPRLoad(OldA);
              Ref FreshB = RefreshFixedFPRLoad(OldB);
              Ref Result = EmitKind(FreshA, Key, FreshB);
              if (State->GetUses() == 0) {
                const uint32_t RegIndex = FPR0Index + DestXMM;
                if (RegCache.Value[RegIndex] == State) {
                  RegCache.Cached &= ~(1ull << RegIndex);
                  RegCache.Value[RegIndex] = nullptr;
                }
                SafeRemove(State);
              }
              SafeRemove(StoreNode);
              ClearRegCacheDefReferences(Prev);
              SafeRemove(Prev);
              if (OldA != FreshA && OldA->GetUses() == 0) {
                SafeRemove(OldA);
              }
              if (OldB != FreshB && OldB != OldA && OldB->GetUses() == 0) {
                SafeRemove(OldB);
              }
              return Result;
            }
          } else if (PrevHdr->Op == OP_VAESENC || PrevHdr->Op == OP_VAESENCLAST || PrevHdr->Op == OP_VAESDEC ||
                     PrevHdr->Op == OP_VAESDECLAST) {
            // Fuse prior AES round's trailing key XOR into this round's AESE/AESD XOR operand:
            // Round2(Round1_no_xor ^ PrevKey) ^ Key == Round2Op(Round1_no_xor, PreXor=PrevKey) ^ Key.
            const OrderedNodeWrapper PrevKeyWrap = PrevHdr->Args[1];
            if (!PrevKeyWrap.IsInvalid()) {
              Ref OldPrevKey = UnwrapNode(PrevKeyWrap);
              const uint8_t PrevKeyPhys = GetFixedFPRRaw(OldPrevKey);
              // StoreNode remains live and overwrites DestPhysRaw, so if OldPrevKey reads
              // DestPhysRaw (e.g. `aesenc xmm6, xmm6` followed by `aesenc xmm6, xmm7`),
              // refreshing it after StoreNode would observe the overwritten state instead of
              // the original key.
              if (PrevKeyPhys != DestPhysRaw && CanFuseAcross(Prev, StoreNode, PrevKeyPhys, PhysicalRegister::Invalid().Raw)) {
                Ref FreshPrevKey = RefreshFixedFPRLoad(OldPrevKey);
                ReplaceNodeArgument(Prev, 1, Invalid());
                Ref Result = EmitKind(State, Key, FreshPrevKey);
                if (OldPrevKey != FreshPrevKey && OldPrevKey->GetUses() == 0) {
                  SafeRemove(OldPrevKey);
                }
                return Result;
              }
            }
          }
        }
      }
    }
  }

  return EmitKind(State, Key, LoadZeroVector(OpSize::i128Bit));
}

Ref OpDispatchBuilder::EmitFusedAESRoundHigh(IROps Kind, Ref State, Ref Key, int DestXMM) {
  auto EmitKind = [this, Kind](Ref InState, Ref InKey, Ref InPreXor) -> Ref {
    switch (Kind) {
    case OP_VAESENC: return _VAESEnc(OpSize::i128Bit, InState, InKey, InPreXor);
    case OP_VAESENCLAST: return _VAESEncLast(OpSize::i128Bit, InState, InKey, InPreXor);
    case OP_VAESDEC: return _VAESDec(OpSize::i128Bit, InState, InKey, InPreXor);
    case OP_VAESDECLAST: return _VAESDecLast(OpSize::i128Bit, InState, InKey, InPreXor);
    default: FEX_UNREACHABLE;
    }
  };

  if (DestXMM >= 0 && DestXMM < 16 && State != Key && State->GetUses() == 0) {
    bool Aliased = false;
    for (int k = 0; k < 16; ++k) {
      if (k != DestXMM && (RegCache.Cached & (1ull << (AVXHigh0Index + k))) && RegCache.Value[AVXHigh0Index + k] == State) {
        Aliased = true;
        break;
      }
    }

    if (!Aliased) {
      Ref Cursor = State;
      Ref End = GetWriteCursor();
      bool NonFaulting = false;
      for (uint32_t Steps = 0; Steps < 64; ++Steps) {
        if (Cursor == End) {
          NonFaulting = true;
          break;
        }
        if (Cursor->Header.Next.IsInvalid()) {
          break;
        }
        Cursor = UnwrapNode(Cursor->Header.Next);
        if (!IsNonFaultingCryptoOp(GetOpHeader(WrapNode(Cursor))->Op)) {
          break;
        }
      }

      if (NonFaulting) {
        const auto* PrevHdr = GetOpHeader(WrapNode(State));
        if (PrevHdr->Size == OpSize::i128Bit) {
          if (PrevHdr->Op == OP_VXOR) {
            const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
            Ref OldA = UnwrapNode(XorOp->Vector1);
            Ref OldB = UnwrapNode(XorOp->Vector2);
            if (GetOpHeader(WrapNode(OldA))->Op != OP_LOADREGISTER && GetOpHeader(WrapNode(OldB))->Op != OP_LOADREGISTER) {
              Ref Result = EmitKind(OldA, Key, OldB);
              ClearRegCacheDefReferences(State);
              Remove(State);
              return Result;
            }
          } else if (PrevHdr->Op == OP_VAESENC || PrevHdr->Op == OP_VAESENCLAST || PrevHdr->Op == OP_VAESDEC || PrevHdr->Op == OP_VAESDECLAST) {
            const OrderedNodeWrapper PrevKeyWrap = PrevHdr->Args[1];
            if (!PrevKeyWrap.IsInvalid()) {
              Ref OldPrevKey = UnwrapNode(PrevKeyWrap);
              if (GetOpHeader(WrapNode(OldPrevKey))->Op != OP_LOADREGISTER) {
                ReplaceNodeArgument(State, 1, Invalid());
                return EmitKind(State, Key, OldPrevKey);
              }
            }
          }
        }
      }
    }
  }

  return EmitKind(State, Key, LoadZeroVector(OpSize::i128Bit));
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
    Ref ZeroVec = LoadZeroVector(DstSize);
    // TODO: Handle as one operation once vixl supports it.
    auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
    auto UpperKey = _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

    auto Lower = _VAESEnc(OpSize::i128Bit, State, Key, ZeroVec);
    auto Upper = _VAESEnc(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);

    Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR &&
                         Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                          ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                          : -1;
    Result = EmitFusedAESRound(OP_VAESENC, State, Key, DestXMM, true);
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
    Ref ZeroVec = LoadZeroVector(DstSize);
    // TODO: Handle as one operation once vixl supports it.
    auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
    auto UpperKey = _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

    auto Lower = _VAESEncLast(OpSize::i128Bit, State, Key, ZeroVec);
    auto Upper = _VAESEncLast(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);

    Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR &&
                         Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                          ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                          : -1;
    Result = EmitFusedAESRound(OP_VAESENCLAST, State, Key, DestXMM, true);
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
    Ref ZeroVec = LoadZeroVector(DstSize);
    // TODO: Handle as one operation once vixl supports it.
    auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
    auto UpperKey = _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

    auto Lower = _VAESDec(OpSize::i128Bit, State, Key, ZeroVec);
    auto Upper = _VAESDec(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);

    Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR &&
                         Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                          ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                          : -1;
    Result = EmitFusedAESRound(OP_VAESDEC, State, Key, DestXMM, true);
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
    Ref ZeroVec = LoadZeroVector(DstSize);
    // TODO: Handle as one operation once vixl supports it.
    auto UpperState = _VDupElement(DstSize, OpSize::i128Bit, State, 1);
    auto UpperKey = _VDupElement(DstSize, OpSize::i128Bit, Key, 1);

    auto Lower = _VAESDecLast(OpSize::i128Bit, State, Key, ZeroVec);
    auto Upper = _VAESDecLast(OpSize::i128Bit, UpperState, UpperKey, ZeroVec);

    Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Lower, Upper);
  } else {
    const int DestXMM = (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR &&
                         Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15)
                          ? static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0)
                          : -1;
    Result = EmitFusedAESRound(OP_VAESDECLAST, State, Key, DestXMM, true);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::AESKeyGenAssistImpl(OpcodeArgs) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const uint64_t RCON = Op->Src[1].Literal();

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

void OpDispatchBuilder::PCLMULQDQOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsPMULL_128Bit) {
    UnimplementedOp(Op);
    return;
  }
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const auto Selector = static_cast<uint8_t>(Op->Src[1].Literal());

  auto Result = _PCLMUL(OpSize::i128Bit, Dest, Src, Selector & 0b1'0001);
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

  Ref Res = _PCLMUL(DstSize, Src1, Src2, Selector & 0b1'0001);
  StoreResultFPR(Op, Res);
}

} // namespace FEXCore::IR
