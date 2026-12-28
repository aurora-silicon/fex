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

  bool IsNonFaultingCryptoOp(IROps CheckOp) {
    switch (CheckOp) {
    case OP_GUESTOPCODE:
    case OP_COPY:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_LOADCONTEXT:
    case OP_STORECONTEXT:
    case OP_CONSTANT:
    case OP_INLINECONSTANT:
    case OP_VECTORIMM:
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
    case OP_CRC32:
    case OP_VSHA1H:
    case OP_VSHA1C:
    case OP_VSHA1M:
    case OP_VSHA1P:
    case OP_VSHA1SU0:
    case OP_VSHA1SU1:
    case OP_VSHA256H:
    case OP_VSHA256H2:
    case OP_VSHA256U0:
    case OP_VSHA256U1:
    case OP_VMOV:
    case OP_VNOT:
    case OP_VNEG:
    case OP_VABS:
    case OP_VXOR:
    case OP_VEOR3:
    case OP_VBCAX:
    case OP_VXAR:
    case OP_VAND:
    case OP_VANDIMM:
    case OP_VANDN:
    case OP_VOR:
    case OP_VORN:
    case OP_VBSL:
    case OP_VBLENDMASK:
    case OP_VBLENDIMM:
    case OP_VADD:
    case OP_VSUB:
    case OP_VSHLI:
    case OP_VUSHRI:
    case OP_VSSHRI:
    case OP_VUSHL:
    case OP_VSSHL:
    case OP_VUSHR:
    case OP_VSSHR:
    case OP_VCMPEQ:
    case OP_VCMPGT:
    case OP_VUCMPGT:
    case OP_VCMPEQZ:
    case OP_VCMPTST:
    case OP_VINSELEMENT:
    case OP_VINSGPR:
    case OP_VEXTR:
    case OP_VREV32:
    case OP_VREV64:
    case OP_VZIP:
    case OP_VZIP2:
    case OP_VUNZIP:
    case OP_VUNZIP2:
    case OP_VTRN:
    case OP_VTRN2:
    case OP_VTBL1:
    case OP_VTBL2:
    case OP_VTBX1:
    case OP_VDUPELEMENT:
    case OP_VDUPFROMGPR:
    case OP_VCASTFROMGPR:
    case OP_VLOADTWOGPRS:
    case OP_VEXTRACTTOGPR:
    case OP_ADD:
    case OP_ADDSHIFT:
    case OP_SUB:
    case OP_SUBSHIFT:
    case OP_ADC:
    case OP_SBB:
    case OP_ADCZERO:
    case OP_AND:
    case OP_ANDSHIFT:
    case OP_ANDN:
    case OP_OR:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR:
    case OP_XOR:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_ROR:
    case OP_NEG:
    case OP_NOT:
    case OP_REV:
    case OP_RBIT:
    case OP_POPCOUNT:
    case OP_BFE:
    case OP_SBFE:
    case OP_BFI:
    case OP_BFXIL:
    case OP_EXTR:
    case OP_MUL:
    case OP_UMUL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_SELECT:
    case OP_NZCVSELECT:
    case OP_NZCVSELECTV:
    case OP_NZCVSELECTINCREMENT:
    case OP_INVALIDATEFLAGS:
    case OP_LOADNZCV:
    case OP_LOADNZCVONLY:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_LOADPF:
    case OP_STOREPF:
    case OP_LOADAF:
    case OP_STOREAF:
    case OP_LOADDF:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_PARITY:
    case OP_RMIFNZCV:
    case OP_SETSMALLNZV:
    case OP_CMPPAIRZ:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV: return true;
    default: return false;
    }
  }
} // namespace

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
  int OrigXMM = -1;
  if (DestXMM >= 0) {
    const int DestIndex = FPR0Index + DestXMM;
    Ref DestDef = RegCache.LastDef[DestIndex];
    PrevNextE = RegCache.PrevDef[DestIndex];
    if (DestDef) {
      const auto* DefHdr = GetOpHeader(WrapNode(DestDef));
      if (DefHdr->Op == OP_LOADREGISTER && DefHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
        const uint32_t LoadedXMM = DefHdr->C<IR::IROp_LoadRegister>()->Reg;
        if (LoadedXMM < 16) {
          const int OrigIndex = FPR0Index + LoadedXMM;
          const uint32_t CopyIdx = RegCache.LastDefIndex[DestIndex];
          if (RegCache.LastDef[OrigIndex] && RegCache.LastDefIndex[OrigIndex] < CopyIdx) {
            CopyLoad = DestDef;
            OrigXMM = static_cast<int>(LoadedXMM);
            DestDef = RegCache.LastDef[OrigIndex];
          } else if (RegCache.PrevDef[OrigIndex] && RegCache.PrevDefIndex[OrigIndex] < CopyIdx) {
            CopyLoad = DestDef;
            OrigXMM = static_cast<int>(LoadedXMM);
            DestDef = RegCache.PrevDef[OrigIndex];
          } else {
            DestDef = nullptr;
          }
        }
      }
      OrigDef = DestDef;
      Sha1HInput = UnwrapSHADataShuffle(DestDef, OrigXMM >= 0 ? OrigXMM : DestXMM);
    }
  }

  // In standard SHA-1 loops (`movdqa e1, abcd; sha1rnds4 abcd, e0, k; sha1nexte e1, w`),
  // once SHA1NEXTE reads Inner(abcd) directly and overwrites e1, we can elide:
  // 1. The dead `movdqa e1, abcd` copy,
  // 2. The now-unreferenced prior `SHADataShuffle` on abcd (if already overwritten by sha1rnds4),
  // 3. The dead prior `sha1nexte` VAdd+VExtr on e1 (which sha1rnds4 bypassed via direct Sn forwarding).
  if (GetGuestVectorLength() == OpSize::i128Bit && Sha1HInput && CopyLoad && CopyLoad->GetUses() == 1 && DestXMM >= 0 && SrcXMM >= 0 &&
      SrcXMM != DestXMM && OrigXMM >= 0 && OrigXMM != DestXMM) {
    auto FindSoleStore = [this](Ref Producer, uint8_t PhysRaw) -> Ref {
      Ref Scan = Producer;
      for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
        Scan = UnwrapNode(Scan->Header.Next);
        const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
        if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == PhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Producer)) {
          return Scan;
        }
        if (!IsNonFaultingCryptoOp(ScanHdr->Op)) {
          break;
        }
      }
      return nullptr;
    };

    auto SafeRemove = [this](Ref N) {
      if (GetWriteCursor() == N) {
        SetWriteCursor(UnwrapNode(N->Header.Previous));
      }
      Remove(N);
    };

    const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
    bool RemovedCopy = false;
    if (Ref CopyStore = FindSoleStore(CopyLoad, DestPhysRaw)) {
      Ref Cursor = CopyStore;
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
        SafeRemove(CopyStore);
        ClearRegCacheDefReferences(CopyLoad);
        SafeRemove(CopyLoad);
        RemovedCopy = true;
      }
    }

    if (RemovedCopy && OrigDef && OrigDef->GetUses() == 1) {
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
          if (!IsNonFaultingCryptoOp(Hdr->Op)) {
            break;
          }
          if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
              Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(OrigXMM)) {
            break;
          }
          if (Hdr->Op == OP_STOREREGISTER && Cursor->Reg == OrigPhysRaw) {
            Overwritten = true;
            break;
          }
        }
        if (Overwritten) {
          SafeRemove(OrigStore);
          ClearRegCacheDefReferences(OrigDef);
          SafeRemove(OrigDef);
        }
      }
    }

    if (RemovedCopy && PrevNextE && PrevNextE->GetUses() == 1) {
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
        if (ExtrNode) {
          if (Ref PrevStore = FindSoleStore(PrevNextE, DestPhysRaw)) {
            Ref Cursor = PrevStore;
            Ref End = GetWriteCursor();
            bool Safe = false;
            for (uint32_t Steps = 0; Steps < 96; ++Steps) {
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
              SafeRemove(PrevStore);
              ClearRegCacheDefReferences(PrevNextE);
              SafeRemove(PrevNextE);
              if (ExtrNode->GetUses() == 0) {
                SafeRemove(ExtrNode);
              }
              if (OtherArg != ExtrNode && OtherArg->GetUses() == 0 && GetOpHeader(WrapNode(OtherArg))->Op == OP_LOADREGISTER) {
                ClearRegCacheDefReferences(OtherArg);
                SafeRemove(OtherArg);
              }
            }
          }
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
    const int DestIndex = FPR0Index + DestXMM;
    Ref XorNode = RegCache.LastDef[DestIndex];
    Ref Msg1Node = RegCache.PrevDef[DestIndex];
    if (XorNode && Msg1Node && XorNode->GetUses() == 1 && Msg1Node->GetUses() == 1) {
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

        int Msg2XMM = -1;
        if (XorMsg2Load) {
          const auto* Msg2Hdr = GetOpHeader(WrapNode(XorMsg2Load));
          if (Msg2Hdr->Op == OP_LOADREGISTER && Msg2Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
            const uint32_t Reg = Msg2Hdr->C<IR::IROp_LoadRegister>()->Reg;
            if (Reg < 16 && static_cast<int>(Reg) != DestXMM) {
              Msg2XMM = static_cast<int>(Reg);
            }
          }
        }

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

        Ref Msg1SrcLoad = nullptr;
        int Msg1XMM = -1;
        if (Msg2XMM >= 0 && ExtrNode && ExtrNode->GetUses() == 1) {
          const auto* ExtrHdr = GetOpHeader(WrapNode(ExtrNode));
          if (ExtrHdr->Op == OP_VEXTR && ExtrHdr->Size == OpSize::i128Bit) {
            const auto* ExtrOp = ExtrHdr->C<IR::IROp_VExtr>();
            if (ExtrOp->Index * IR::OpSizeToSize(ExtrHdr->ElementSize) == 8 && IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, DestXMM)) {
              const auto* Src1Hdr = GetOpHeader(ExtrOp->VectorUpper);
              if (Src1Hdr->Op == OP_LOADREGISTER && Src1Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                  Src1Hdr->C<IR::IROp_LoadRegister>()->Reg < 16) {
                Msg1SrcLoad = UnwrapNode(ExtrOp->VectorUpper);
                Msg1XMM = static_cast<int>(Src1Hdr->C<IR::IROp_LoadRegister>()->Reg);
              }
            }
          }
        }

        if (Msg1XMM >= 0) {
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
              if (!IsNonFaultingCryptoOp(ScanHdr->Op)) {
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
            bool SeenXorMsg2Load = false;
            bool SeenXor = false;
            bool SeenXorStore = false;
            Ref FirstMsg1Overwrite = nullptr;
            Ref FirstMsg2Overwrite = nullptr;
            for (uint32_t Steps = 0; Steps < 256; ++Steps) {
              if (Cursor == End) {
                Safe = SeenXorMsg2Load && SeenXor && SeenXorStore;
                break;
              }
              if (Cursor->Header.Next.IsInvalid()) {
                break;
              }
              Cursor = UnwrapNode(Cursor->Header.Next);
              if (Cursor == XorMsg2Load) {
                SeenXorMsg2Load = true;
              }
              if (Cursor == XorNode) {
                SeenXor = true;
              }
              if (Cursor == XorStore) {
                SeenXorStore = true;
              }
              const auto* Hdr = GetOpHeader(WrapNode(Cursor));
              if (!IsNonFaultingCryptoOp(Hdr->Op)) {
                break;
              }
              if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                  Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM) && Cursor != XorDestLoad) {
                break;
              }
              if (Hdr->Op == OP_STOREREGISTER && Cursor != Msg1Store && Cursor != XorStore) {
                if (Cursor->Reg == DestPhysRaw) {
                  break;
                }
                if (Msg1XMM != DestXMM && Cursor->Reg == Msg1PhysRaw && !FirstMsg1Overwrite) {
                  FirstMsg1Overwrite = Cursor;
                }
                if (SeenXorMsg2Load && Cursor->Reg == Msg2PhysRaw && !FirstMsg2Overwrite) {
                  FirstMsg2Overwrite = Cursor;
                }
              }
            }

            // If an interleaved schedule (such as OpenSSL/Linux/BoringSSL SHA-1) overwrote
            // Msg1 or Msg2 before sha1msg2 ran, recover the pre-overwrite shuffled pure-SSA
            // value (either unwrapped from a prior sha1msg2/shuffle store or an already-emitted
            // SHADataShuffle VTBL1). Abort fusion if no pre-overwrite pure-SSA value exists.
            auto FindShuffledRegBefore = [this](Ref StopNode, int TargetXMM, uint8_t TargetPhysRaw) -> Ref {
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
            if (Safe && Msg1XMM != DestXMM) {
              if (FirstMsg1Overwrite) {
                ShuffledMsg1 = FindShuffledRegBefore(FirstMsg1Overwrite, Msg1XMM, Msg1PhysRaw);
                if (!ShuffledMsg1) {
                  Safe = false;
                }
              } else {
                ShuffledMsg1 = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + Msg1XMM], Msg1XMM);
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
                ShuffledMsg2 = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + Msg2XMM], Msg2XMM);
              }
            }

            if (Safe) {
              // Walk backward from Msg1Node to find the pre-sha1msg1 definition of DestXMM
              // (which rolled out of the 2-deep RegCache.PrevDef once pxor wrote DestXMM).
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
                      CanRemoveOldMsg0 = OldMsg0->GetUses() == 1 && NonFaultingBack && !OtherReadBack;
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
                  if (!IsNonFaultingCryptoOp(Hdr->Op)) {
                    NonFaultingBack = false;
                    if (Hdr->Op != OP_LOADMEM && Hdr->Op != OP_LOADMEMTSO && Hdr->Op != OP_STOREMEM && Hdr->Op != OP_STOREMEMTSO &&
                        Hdr->Op != OP_LOADMEMPAIR && Hdr->Op != OP_STOREMEMPAIR) {
                      break;
                    }
                  }
                  if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                      Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM) && Back != Msg1DestLoad && Back != Msg1SrcLoad) {
                    OtherReadBack = true;
                  }
                }
              }

              Ref ShuffledSrc = UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + SrcXMM], SrcXMM);

              auto SafeRemove = [this](Ref N) {
                if (GetWriteCursor() == N) {
                  SetWriteCursor(UnwrapNode(N->Header.Previous));
                }
                Remove(N);
              };
              auto SafeRemoveDeadLoad = [this, &SafeRemove](Ref N) {
                if (!N || N->GetUses() != 0) {
                  return;
                }
                const auto* NHdr = GetOpHeader(WrapNode(N));
                if (NHdr->Op == OP_LOADREGISTER && NHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
                  const uint32_t Reg = NHdr->C<IR::IROp_LoadRegister>()->Reg;
                  if (Reg < 16 && RegCache.Value[FPR0Index + Reg] == N) {
                    RegCache.Cached &= ~(1ull << (FPR0Index + Reg));
                    RegCache.Value[FPR0Index + Reg] = nullptr;
                  }
                }
                SafeRemove(N);
              };

              SafeRemove(XorStore);
              ClearRegCacheDefReferences(XorNode);
              SafeRemove(XorNode);
              SafeRemoveDeadLoad(XorDestLoad);
              if (XorMsg2Load != XorDestLoad) {
                SafeRemoveDeadLoad(XorMsg2Load);
              }
              SafeRemove(Msg1Store);
              ClearRegCacheDefReferences(Msg1Node);
              SafeRemove(Msg1Node);
              SafeRemove(ExtrNode);
              SafeRemoveDeadLoad(Msg1DestLoad);
              if (Msg1SrcLoad != Msg1DestLoad) {
                SafeRemoveDeadLoad(Msg1SrcLoad);
              }
              if (CanRemoveOldMsg0) {
                SafeRemove(OldMsg0Store);
                ClearRegCacheDefReferences(OldMsg0);
                SafeRemove(OldMsg0);
              }

              if (!ShuffledMsg0) {
                ShuffledMsg0 = SHADataShuffle(LoadXMMRegister(DestXMM));
              }
              if (Msg1XMM == DestXMM) {
                ShuffledMsg1 = ShuffledMsg0;
              } else if (!ShuffledMsg1) {
                ShuffledMsg1 = GetVectorPart(FPR0Index + Msg1XMM, VectorPart::SHADataShuffle,
                                             [this, Msg1XMM]() { return SHADataShuffle(LoadXMMRegister(Msg1XMM)); });
              }
              if (!ShuffledMsg2) {
                ShuffledMsg2 = GetVectorPart(FPR0Index + Msg2XMM, VectorPart::SHADataShuffle,
                                             [this, Msg2XMM]() { return SHADataShuffle(LoadXMMRegister(Msg2XMM)); });
              }
              if (!ShuffledSrc) {
                ShuffledSrc = GetVectorPart(FPR0Index + SrcXMM, VectorPart::SHADataShuffle,
                                            [this, SrcXMM]() { return SHADataShuffle(LoadXMMRegister(SrcXMM)); });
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
  Ref Src1 = DestXMM >= 0 ? UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + DestXMM], DestXMM) : nullptr;
  Ref Src2 = SrcXMM >= 0 ? UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + SrcXMM], SrcXMM) : nullptr;

  if (!Src2) {
    if (SrcXMM >= 0) {
      Src2 =
        GetVectorPart(FPR0Index + SrcXMM, VectorPart::SHADataShuffle, [this, SrcXMM]() { return SHADataShuffle(LoadXMMRegister(SrcXMM)); });
    } else {
      Src2 = SHADataShuffle(LoadSourceFPR(Op, Op->Src[0], Op->Flags));
    }
  }
  if (!Src1) {
    if (DestXMM >= 0) {
      Src1 = FindVectorPart(FPR0Index + DestXMM, VectorPart::SHADataShuffle);
    }
    if (!Src1) {
      Src1 = SHADataShuffle(LoadSourceFPR(Op, Op->Dest, Op->Flags));
    }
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
                if (Ref InnerMsg = UnwrapSHADataShuffle(RegCache.LastDef[MsgIndex], static_cast<int>(MsgXMM))) {
                  ShuffledMsg = InnerMsg;
                } else {
                  ShuffledMsg =
                    GetVectorPart(MsgIndex, VectorPart::SHADataShuffle, [this, MsgXMM]() { return SHADataShuffle(LoadXMMRegister(MsgXMM)); });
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
        ShuffledMsg = UnwrapSHADataShuffle(SrcLast, SrcXMM);
      }
    }
  }

  if (!ShuffledMsg) {
    if (SrcXMM >= 0) {
      ShuffledMsg =
        GetVectorPart(FPR0Index + SrcXMM, VectorPart::SHADataShuffle, [this, SrcXMM]() { return SHADataShuffle(LoadXMMRegister(SrcXMM)); });
    } else {
      ShuffledMsg = SHADataShuffle(LoadSourceFPR(Op, Op->Src[0], Op->Flags));
    }
  }
  if (!EReg) {
    EReg = LoadZeroVector(OpSize::i128Bit);
  }

  Ref Src1 = DestXMM >= 0 ? UnwrapSHADataShuffle(RegCache.LastDef[FPR0Index + DestXMM], DestXMM) : nullptr;
  if (!Src1) {
    if (DestXMM >= 0) {
      Src1 = FindVectorPart(FPR0Index + DestXMM, VectorPart::SHADataShuffle);
    }
    if (!Src1) {
      Src1 = SHADataShuffle(LoadSourceFPR(Op, Op->Dest, Op->Flags));
    }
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
            if (!IsNonFaultingCryptoOp(ScanHdr->Op)) {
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
              Ref ExtrNode = nullptr;
              uint32_t ExtrIdx = 0;
              bool TmpOverwrittenAfterAdd = false;
              if (TmpXMM < 16 && TmpXMM != DestXMM && TmpXMM != SrcXMM) {
                if (RegCache.LastDef[TmpIndex] && RegCache.LastDefIndex[TmpIndex] < RegCache.LastDefIndex[DestIndex]) {
                  ExtrNode = RegCache.LastDef[TmpIndex];
                  ExtrIdx = RegCache.LastDefIndex[TmpIndex];
                } else if (RegCache.LastDef[TmpIndex] && RegCache.LastDefIndex[TmpIndex] > RegCache.LastDefIndex[DestIndex] &&
                           RegCache.PrevDef[TmpIndex] && RegCache.PrevDefIndex[TmpIndex] < RegCache.LastDefIndex[DestIndex]) {
                  ExtrNode = RegCache.PrevDef[TmpIndex];
                  ExtrIdx = RegCache.PrevDefIndex[TmpIndex];
                  TmpOverwrittenAfterAdd = true;
                }
              }

              if (ExtrNode) {
                const auto* ExtrHdr = GetOpHeader(WrapNode(ExtrNode));
                if (ExtrHdr->Op == OP_VEXTR && ExtrHdr->Size == OpSize::i128Bit) {
                  const auto* ExtrOp = ExtrHdr->C<IR::IROp_VExtr>();
                  const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(ExtrHdr->ElementSize);
                  const uint8_t SrcPhysRaw = PhysicalRegister(RegClass::FPRFixed, SrcXMM).Raw;
                  const uint8_t TmpPhysRaw = PhysicalRegister(RegClass::FPRFixed, TmpXMM).Raw;

                  bool UpperMatchesSrc = false;
                  Ref CopyStore = nullptr;
                  Ref CopyLoad = nullptr;
                  if (ShiftBytes == 4) {
                    if (IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, SrcXMM) &&
                        (!RegCache.LastDef[SrcIndex] || RegCache.LastDefIndex[SrcIndex] < ExtrIdx)) {
                      UpperMatchesSrc = true;
                    } else if (IsValueLoadRegister(ExtrOp->VectorLower, RegClass::FPR, TmpXMM)) {
                      if (!TmpOverwrittenAfterAdd && RegCache.PrevDef[TmpIndex] &&
                          IsValueLoadRegister(WrapNode(RegCache.PrevDef[TmpIndex]), RegClass::FPR, SrcXMM) &&
                          (!RegCache.LastDef[SrcIndex] || RegCache.LastDefIndex[SrcIndex] < RegCache.PrevDefIndex[TmpIndex])) {
                        UpperMatchesSrc = true;
                      } else if (!RegCache.LastDef[SrcIndex] || RegCache.LastDefIndex[SrcIndex] < ExtrIdx) {
                        Ref Back = ExtrNode;
                        for (uint32_t Steps = 0; Steps < 32 && !Back->Header.Previous.IsInvalid(); ++Steps) {
                          Back = UnwrapNode(Back->Header.Previous);
                          const auto* BHdr = GetOpHeader(WrapNode(Back));
                          if (BHdr->Op == OP_BEGINBLOCK) {
                            break;
                          }
                          if (BHdr->Op == OP_STOREREGISTER) {
                            if (Back->Reg == SrcPhysRaw) {
                              break;
                            }
                            if (Back->Reg == TmpPhysRaw) {
                              const OrderedNodeWrapper Val = BHdr->C<IR::IROp_StoreRegister>()->Value;
                              if (IsValueLoadRegister(Val, RegClass::FPR, SrcXMM)) {
                                UpperMatchesSrc = true;
                                CopyStore = Back;
                                CopyLoad = UnwrapNode(Val);
                              }
                              break;
                            }
                          }
                          if (!IsNonFaultingCryptoOp(BHdr->Op) && BHdr->Op != OP_LOADMEM && BHdr->Op != OP_LOADMEMTSO && BHdr->Op != OP_STOREMEM &&
                              BHdr->Op != OP_STOREMEMTSO && BHdr->Op != OP_LOADMEMPAIR && BHdr->Op != OP_STOREMEMPAIR) {
                            break;
                          }
                        }
                      }
                    }
                  }

                  const auto* LowerHdr = GetOpHeader(ExtrOp->VectorUpper);
                  if (UpperMatchesSrc && LowerHdr->Op == OP_LOADREGISTER && LowerHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
                    const int Msg2XMM = static_cast<int>(LowerHdr->C<IR::IROp_LoadRegister>()->Reg);
                    const int Msg2Index = FPR0Index + Msg2XMM;
                    if (Msg2XMM < 16 && (!RegCache.LastDef[Msg2Index] || RegCache.LastDefIndex[Msg2Index] < ExtrIdx)) {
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

                        // If TmpXMM was overwritten by a non-faulting op after paddd and is now
                        // unread after removing AddNode, elide the dead palignr (and its movdqa).
                        if (TmpOverwrittenAfterAdd && GetGuestVectorLength() == OpSize::i128Bit && ExtrNode->GetUses() == 1) {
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
                              if (!IsNonFaultingCryptoOp(WHdr->Op)) {
                                break;
                              }
                              if (WHdr->Op == OP_LOADREGISTER && WHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                                  WHdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(TmpXMM)) {
                                break;
                              }
                              if (WHdr->Op == OP_STOREREGISTER && Walk->Reg == TmpPhysRaw) {
                                ExtrOverwritten = true;
                                break;
                              }
                            }
                            if (ExtrOverwritten) {
                              Ref ExtrLower = UnwrapNode(ExtrOp->VectorLower);
                              Ref ExtrUpper = UnwrapNode(ExtrOp->VectorUpper);
                              SafeRemove(ExtrStore);
                              ClearRegCacheDefReferences(ExtrNode);
                              SafeRemove(ExtrNode);
                              if (ExtrLower->GetUses() == 0) {
                                SafeRemove(ExtrLower);
                              }
                              if (ExtrUpper != ExtrLower && ExtrUpper->GetUses() == 0) {
                                SafeRemove(ExtrUpper);
                              }
                              if (CopyStore && CopyLoad && CopyLoad->GetUses() == 1) {
                                Ref CWalk = CopyStore;
                                Ref CEnd = GetWriteCursor();
                                bool CopyOverwritten = false;
                                for (uint32_t Steps = 0; Steps < 64; ++Steps) {
                                  if (CWalk == CEnd || CWalk->Header.Next.IsInvalid()) {
                                    break;
                                  }
                                  CWalk = UnwrapNode(CWalk->Header.Next);
                                  const auto* CHdr = GetOpHeader(WrapNode(CWalk));
                                  if (!IsNonFaultingCryptoOp(CHdr->Op)) {
                                    break;
                                  }
                                  if (CHdr->Op == OP_LOADREGISTER && CHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                                      CHdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(TmpXMM)) {
                                    break;
                                  }
                                  if (CHdr->Op == OP_STOREREGISTER && CWalk->Reg == TmpPhysRaw) {
                                    CopyOverwritten = true;
                                    break;
                                  }
                                }
                                if (CopyOverwritten) {
                                  SafeRemove(CopyStore);
                                  ClearRegCacheDefReferences(CopyLoad);
                                  SafeRemove(CopyLoad);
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

  auto TryElideDeadShufflePair = [this](int TargetXMM, IROps ZipOp) {
    if (GetGuestVectorLength() != OpSize::i128Bit || TargetXMM <= 0 || TargetXMM >= 16) {
      return;
    }
    Ref Def = RegCache.LastDef[FPR0Index + TargetXMM];
    if (!Def || Def->GetUses() != 1) {
      return;
    }
    const auto* RevHdr = GetOpHeader(WrapNode(Def));
    if (RevHdr->Op != OP_VREV64 || RevHdr->Size != OpSize::i128Bit || RevHdr->ElementSize != OpSize::i32Bit) {
      return;
    }
    Ref ZipNode = UnwrapNode(RevHdr->Args[0]);
    const auto* ZipHdr = GetOpHeader(WrapNode(ZipNode));
    if (ZipHdr->Op != ZipOp || ZipHdr->Size != OpSize::i128Bit || ZipHdr->ElementSize != OpSize::i64Bit || ZipNode->GetUses() != 1) {
      return;
    }
    const uint8_t TargetPhysRaw = PhysicalRegister(RegClass::FPRFixed, TargetXMM).Raw;
    Ref StoreNode = nullptr;
    Ref Scan = Def;
    for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
      Scan = UnwrapNode(Scan->Header.Next);
      const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
      if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == TargetPhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Def)) {
        StoreNode = Scan;
        break;
      }
      if (!IsNonFaultingCryptoOp(ScanHdr->Op)) {
        break;
      }
    }
    if (!StoreNode) {
      return;
    }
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
          Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(TargetXMM)) {
        break;
      }
      if (Hdr->Op == OP_STOREREGISTER && Cursor->Reg == TargetPhysRaw) {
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
      ClearRegCacheDefReferences(Def);
      SafeRemove(Def);
      SafeRemove(ZipNode);
    }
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

    // If xmm0 was populated by copying another XMM register (e.g. `movdqa xmm0, xmm7;
    // sha256rnds2; pshufd xmm0, xmm7, 0xe; sha256rnds2`) and that source register was not
    // modified since the copy, shifting from that source register shifts the same key.
    int KeySrcReg = -1;
    if (RegCache.PrevDef[KeyIndex]) {
      const auto* PrevKeyHdr = GetOpHeader(WrapNode(RegCache.PrevDef[KeyIndex]));
      if (PrevKeyHdr->Op == OP_LOADREGISTER && PrevKeyHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
        const uint32_t Reg = PrevKeyHdr->C<IR::IROp_LoadRegister>()->Reg;
        if (Reg < 16 && (!RegCache.LastDef[FPR0Index + Reg] || RegCache.LastDefIndex[FPR0Index + Reg] < RegCache.PrevDefIndex[KeyIndex])) {
          KeySrcReg = static_cast<int>(Reg);
        }
      }
    }
    auto IsKeyReg = [this, KeySrcReg](OrderedNodeWrapper Val) -> bool {
      return IsValueLoadRegister(Val, RegClass::FPR, 0) || (KeySrcReg >= 0 && IsValueLoadRegister(Val, RegClass::FPR, KeySrcReg));
    };

    // Now make sure that the op that wrote the key moves xmm0[127:64] into xmm0[63:0].
    // Matches `pshufd 0x0e/0x4e/0xee/0x5e/0xae/0xfe`, `psrldq 8`, `punpckhqdq`, and `movhlps`.
    const auto KeyShift = GetOpHeader(WrapNode(KeyLastWritten));
    bool IsKeyShift = false;
    if (KeyShift->Size == OpSize::i128Bit) {
      if (KeyShift->Op == OP_VEXTR) {
        const auto* ExtrOp = KeyShift->C<IR::IROp_VExtr>();
        const auto ShiftInBytes = ExtrOp->Index * IR::OpSizeToSize(KeyShift->ElementSize);
        IsKeyShift = (ShiftInBytes == 8 && IsKeyReg(ExtrOp->VectorUpper)) || (ShiftInBytes == 24 && IsKeyReg(ExtrOp->VectorLower));
      } else if (KeyShift->Op == OP_VDUPELEMENT && KeyShift->ElementSize == OpSize::i64Bit) {
        const auto* DupOp = KeyShift->C<IR::IROp_VDupElement>();
        IsKeyShift = DupOp->Index == 1 && IsKeyReg(DupOp->Vector);
      } else if (KeyShift->Op == OP_VZIP2 && KeyShift->ElementSize == OpSize::i64Bit) {
        const auto* Zip2Op = KeyShift->C<IR::IROp_VZip2>();
        IsKeyShift = IsKeyReg(Zip2Op->VectorLower);
      } else if (KeyShift->Op == OP_VINSELEMENT && KeyShift->ElementSize == OpSize::i64Bit) {
        const auto* InsOp = KeyShift->C<IR::IROp_VInsElement>();
        IsKeyShift = InsOp->DestIdx == 0 && InsOp->SrcIdx == 1 && IsKeyReg(InsOp->SrcVector);
      } else if (KeyShift->Op == OP_VTBL1) {
        const auto* TblOp = KeyShift->C<IR::IROp_VTBL1>();
        const auto* IdxHdr = GetOpHeader(TblOp->VectorIndices);
        if (IdxHdr->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
          const auto* ConstOp = IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>();
          IsKeyShift = ConstOp->Constant == FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD &&
                       (ConstOp->Index % 16U) == 0 && ((ConstOp->Index / 16U) & 0x0FU) == 0x0EU && IsKeyReg(TblOp->VectorTable);
        }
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
    bool YMatchedPrevShuffle = false;
    if (!IsFirstResult && FirstSrc) {
      // Also match copy-aliased state: `movdqa Y, S; ...; sha256rnds2 X, S; pshufd; sha256rnds2 Y, X`
      // or `movdqa S, Y; ...; sha256rnds2 X, S; pshufd; sha256rnds2 Y, X`.
      const auto* FirstSrcHdr = GetOpHeader(WrapNode(FirstSrc));
      if (FirstSrcHdr->Op == OP_LOADREGISTER && FirstSrcHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
        const uint32_t FirstSrcReg = FirstSrcHdr->C<IR::IROp_LoadRegister>()->Reg;
        if (FirstSrcReg < 16) {
          const int FirstSrcIdx = FPR0Index + FirstSrcReg;
          if (RegCache.LastDef[YIndex] && IsValueLoadRegister(WrapNode(RegCache.LastDef[YIndex]), RegClass::FPR, FirstSrcReg)) {
            const uint32_t CopyIdx = RegCache.LastDefIndex[YIndex];
            if (!RegCache.LastDef[FirstSrcIdx] || RegCache.LastDefIndex[FirstSrcIdx] < CopyIdx ||
                (RegCache.LastDefIndex[FirstSrcIdx] > XLastWrittenIndex &&
                 (!RegCache.PrevDef[FirstSrcIdx] || RegCache.PrevDefIndex[FirstSrcIdx] < CopyIdx))) {
              IsFirstResult = true;
            }
          } else if (RegCache.LastDef[FirstSrcIdx] && RegCache.LastDefIndex[FirstSrcIdx] < XLastWrittenIndex &&
                     IsValueLoadRegister(WrapNode(RegCache.LastDef[FirstSrcIdx]), RegClass::FPR, Y) &&
                     (!RegCache.LastDef[YIndex] || RegCache.LastDefIndex[YIndex] < RegCache.LastDefIndex[FirstSrcIdx])) {
            IsFirstResult = true;
          }
        }
      }
    }
    if (!IsFirstResult) {
      // Also recognize the chained involution case where the first SHA256RNDS2 directly
      // reused (PrevA, PrevB) from Y = shuffle_efgh(PrevA, PrevB) and X = shuffle_abcd(PrevA, PrevB).
      Ref YPrevA = nullptr;
      Ref YPrevB = nullptr;
      if (MatchShuffledPair(RegCache.LastDef[YIndex], OP_VZIP, YPrevA, YPrevB) && YPrevA == PrevA && YPrevB == PrevB) {
        IsFirstResult = true;
        YMatchedPrevShuffle = true;
      } else if (RegCache.LastDef[YIndex]) {
        const auto* YDefHdr = GetOpHeader(WrapNode(RegCache.LastDef[YIndex]));
        if (YDefHdr->Op == OP_LOADREGISTER && YDefHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
          const uint32_t OrigY = YDefHdr->C<IR::IROp_LoadRegister>()->Reg;
          if (OrigY < 16 && RegCache.LastDef[FPR0Index + OrigY] && RegCache.LastDefIndex[FPR0Index + OrigY] < RegCache.LastDefIndex[YIndex] &&
              MatchShuffledPair(RegCache.LastDef[FPR0Index + OrigY], OP_VZIP, YPrevA, YPrevB) && YPrevA == PrevA && YPrevB == PrevB) {
            IsFirstResult = true;
          }
        }
      }
    }
    if (!IsFirstResult) {
      goto no_peephole;
    }

    if (YMatchedPrevShuffle) {
      TryElideDeadShufflePair(Y, OP_VZIP);
    }

    // The pattern matched, so we can elide the second SHA256RNDS2,
    // and instead use the result of the first pair of SHA256H and SHA256H2 instructions
    // to populate the final result.
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, shuffle_efgh(A, B));
    return;
  }

no_peephole:
  // When a prior 4-round peephole bypassed the key-shift `pshufd xmm0, xmm0, 0x0e` (or equivalent)
  // and a non-faulting op (e.g. `movdqa xmm0, msg`) subsequently overwrote xmm0 before any read or
  // faulting memory load, elide the now-dead key shift store and its dead helper ops.
  if (GetGuestVectorLength() == OpSize::i128Bit) {
    const uint8_t KeyPhysRaw = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    Ref Back = GetWriteCursor();
    bool SeenOverwrite = false;
    bool SafeSinceOverwrite = false;
    for (uint32_t Steps = 0; Steps < 160 && Back; ++Steps) {
      const auto* Hdr = GetOpHeader(WrapNode(Back));
      if (Hdr->Op == OP_BEGINBLOCK) {
        break;
      }
      if (Hdr->Op == OP_STOREREGISTER && Back->Reg == KeyPhysRaw) {
        if (SeenOverwrite && SafeSinceOverwrite) {
          Ref KeyDef = UnwrapNode(Hdr->C<IR::IROp_StoreRegister>()->Value);
          if (KeyDef && KeyDef->GetUses() == 1 && RegCache.Value[FPR0Index] != KeyDef) {
            const auto* DefHdr = GetOpHeader(WrapNode(KeyDef));
            bool IsKeyShiftDef = false;
            if (DefHdr->Size == OpSize::i128Bit) {
              if (DefHdr->Op == OP_VEXTR) {
                const auto* ExtrOp = DefHdr->C<IR::IROp_VExtr>();
                const uint32_t ShiftBytes = ExtrOp->Index * IR::OpSizeToSize(DefHdr->ElementSize);
                IsKeyShiftDef = ShiftBytes == 8 || ShiftBytes == 24;
              } else if (DefHdr->Op == OP_VDUPELEMENT && DefHdr->ElementSize == OpSize::i64Bit) {
                IsKeyShiftDef = DefHdr->C<IR::IROp_VDupElement>()->Index == 1;
              } else if (DefHdr->Op == OP_VZIP2 && DefHdr->ElementSize == OpSize::i64Bit) {
                IsKeyShiftDef = true;
              } else if (DefHdr->Op == OP_VINSELEMENT && DefHdr->ElementSize == OpSize::i64Bit) {
                const auto* InsOp = DefHdr->C<IR::IROp_VInsElement>();
                IsKeyShiftDef = InsOp->DestIdx == 0 && InsOp->SrcIdx == 1;
              } else if (DefHdr->Op == OP_VTBL1) {
                const auto* TblOp = DefHdr->C<IR::IROp_VTBL1>();
                const auto* IdxHdr = GetOpHeader(TblOp->VectorIndices);
                if (IdxHdr->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
                  const auto* ConstOp = IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>();
                  IsKeyShiftDef = ConstOp->Constant == FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD &&
                                  (ConstOp->Index % 16U) == 0 && ((ConstOp->Index / 16U) & 0x0FU) == 0x0EU;
                }
              }
            }
            if (IsKeyShiftDef) {
              auto SafeRemove = [this](Ref N) {
                if (GetWriteCursor() == N) {
                  SetWriteCursor(UnwrapNode(N->Header.Previous));
                }
                Remove(N);
              };
              auto SafeRemoveDeadLoad = [this, &SafeRemove](Ref N) {
                if (!N || N->GetUses() != 0) {
                  return;
                }
                const auto* NHdr = GetOpHeader(WrapNode(N));
                if (NHdr->Op == OP_LOADREGISTER && NHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
                  const uint32_t Reg = NHdr->C<IR::IROp_LoadRegister>()->Reg;
                  if (Reg < 16 && RegCache.Value[FPR0Index + Reg] == N) {
                    RegCache.Cached &= ~(1ull << (FPR0Index + Reg));
                    RegCache.Value[FPR0Index + Reg] = nullptr;
                  }
                  SafeRemove(N);
                }
              };

              Ref Arg0 = nullptr;
              Ref Arg1 = nullptr;
              if (DefHdr->Op == OP_VEXTR) {
                Arg0 = UnwrapNode(DefHdr->C<IR::IROp_VExtr>()->VectorLower);
                Arg1 = UnwrapNode(DefHdr->C<IR::IROp_VExtr>()->VectorUpper);
              } else if (DefHdr->Op == OP_VDUPELEMENT) {
                Arg0 = UnwrapNode(DefHdr->C<IR::IROp_VDupElement>()->Vector);
              } else if (DefHdr->Op == OP_VZIP2) {
                Arg0 = UnwrapNode(DefHdr->C<IR::IROp_VZip2>()->VectorLower);
                Arg1 = UnwrapNode(DefHdr->C<IR::IROp_VZip2>()->VectorUpper);
              } else if (DefHdr->Op == OP_VINSELEMENT) {
                Arg0 = UnwrapNode(DefHdr->C<IR::IROp_VInsElement>()->DestVector);
                Arg1 = UnwrapNode(DefHdr->C<IR::IROp_VInsElement>()->SrcVector);
              } else if (DefHdr->Op == OP_VTBL1) {
                Arg0 = UnwrapNode(DefHdr->C<IR::IROp_VTBL1>()->VectorTable);
              }

              SafeRemove(Back);
              ClearRegCacheDefReferences(KeyDef);
              SafeRemove(KeyDef);

              auto CleanupArg = [this, &SafeRemove, &SafeRemoveDeadLoad](Ref Arg) {
                if (!Arg || Arg->GetUses() != 0) {
                  return;
                }
                const auto* AHdr = GetOpHeader(WrapNode(Arg));
                if (AHdr->Op == OP_VDUPELEMENT) {
                  Ref Inner = UnwrapNode(AHdr->C<IR::IROp_VDupElement>()->Vector);
                  ClearRegCacheDefReferences(Arg);
                  SafeRemove(Arg);
                  SafeRemoveDeadLoad(Inner);
                } else {
                  SafeRemoveDeadLoad(Arg);
                }
              };
              CleanupArg(Arg0);
              if (Arg1 && Arg1 != Arg0) {
                CleanupArg(Arg1);
              }
              break;
            }
          }
        }
        SeenOverwrite = true;
        SafeSinceOverwrite = true;
      } else if (SeenOverwrite && SafeSinceOverwrite) {
        if (!IsNonFaultingCryptoOp(Hdr->Op)) {
          SafeSinceOverwrite = false;
        } else if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                   Hdr->C<IR::IROp_LoadRegister>()->Reg == 0) {
          SafeSinceOverwrite = false;
        }
      }
      if (Back->Header.Previous.IsInvalid()) {
        break;
      }
      Back = UnwrapNode(Back->Header.Previous);
    }
  }

  Ref ABCD {};
  Ref EFGH {};
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR()) {
    const int DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const int DestIndex = FPR0Index + DestXMM;
    const int SrcIndex = FPR0Index + (Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0);
    Ref DestA = nullptr, DestB = nullptr, SrcA = nullptr, SrcB = nullptr;
    if (DestIndex != SrcIndex && MatchShuffledPair(RegCache.LastDef[DestIndex], OP_VZIP2, DestA, DestB) &&
        MatchShuffledPair(RegCache.LastDef[SrcIndex], OP_VZIP, SrcA, SrcB) && DestA == SrcA && DestB == SrcB) {
      // (shuffle_abcd, shuffle_efgh) is an involution: reuse (A, B) directly.
      ABCD = DestA;
      EFGH = DestB;
      TryElideDeadShufflePair(DestXMM, OP_VZIP2);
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
  // InvMixColumns is linear over GF(2^8)^4, so AESIMC(0) == 0.
  Ref Result = IsVectorKnownZero(Src) ? LoadZeroVector(OpSize::i128Bit) : _VAESImc(Src);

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

Ref OpDispatchBuilder::EmitFusedAESRound(IROps Kind, Ref State, Ref Key, int DestXMM, bool IsVEX, int SrcXMM) {
  static_assert(IROp_VAESEnc::Key_Index == 1);
  static_assert(IROp_VAESEncLast::Key_Index == 1);
  static_assert(IROp_VAESDec::Key_Index == 1);
  static_assert(IROp_VAESDecLast::Key_Index == 1);

  if (SrcXMM < 0) {
    SrcXMM = DestXMM;
  }
  const Ref EffectiveKey = IsVectorKnownZero(Key) ? Invalid() : Key;

  auto GetFixedFPRRaw = [this](Ref Node) -> uint8_t {
    if (Node == Invalid()) {
      return PhysicalRegister::Invalid().Raw;
    }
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
    constexpr uint32_t MaxWalkNodes = 256;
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

  auto IsCachedInAVXHigh = [this](Ref N) -> bool {
    if (!N) {
      return false;
    }
    uint64_t HighCached = RegCache.Cached >> AVXHigh0Index;
    while (HighCached) {
      const uint32_t k = static_cast<uint32_t>(std::countr_zero(HighCached));
      HighCached &= HighCached - 1;
      if (k < 16 && RegCache.Value[AVXHigh0Index + k] == N) {
        return true;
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

  if (DestXMM >= 0 && DestXMM < 16 && DestXMM == SrcXMM && State != Key) {
    // Only fuse when `State` is the fresh SRA LoadRegister for DestXMM from this instruction.
    const auto* StateLoadHdr = GetOpHeader(WrapNode(State));
    const bool StateIsDestLoad = StateLoadHdr->Op == OP_LOADREGISTER && StateLoadHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                                 StateLoadHdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM);

    const Ref Prev = StateIsDestLoad ? RegCache.LastDef[FPR0Index + DestXMM] : nullptr;
    if (Prev && Prev->GetUses() == 1 && !Prev->Header.Next.IsInvalid() && !IsCachedInAVXHigh(Prev)) {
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
              const bool SwapToDest = GetFixedFPRRaw(OldB) == DestPhysRaw && GetFixedFPRRaw(OldA) != DestPhysRaw;
              Ref FreshA = RefreshFixedFPRLoad(OldA);
              Ref FreshB = RefreshFixedFPRLoad(OldB);
              Ref Result = SwapToDest ? EmitAESRoundIR(*this, Kind, FreshB, EffectiveKey, FreshA) :
                                        EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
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
              if (OldA != FreshA && OldA->GetUses() == 0 && !IsCachedInAVXHigh(OldA)) {
                SafeRemove(OldA);
              }
              if (OldB != FreshB && OldB != OldA && OldB->GetUses() == 0 && !IsCachedInAVXHigh(OldB)) {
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
                Ref Result = EmitAESRoundIR(*this, Kind, State, EffectiveKey, FreshPrevKey);
                if (OldPrevKey != FreshPrevKey && OldPrevKey->GetUses() == 0 && !IsCachedInAVXHigh(OldPrevKey)) {
                  SafeRemove(OldPrevKey);
                }
                return Result;
              }
            }
          }
        }
      }
    }
  } else if (DestXMM >= 0 && DestXMM < 16 && SrcXMM >= 0 && SrcXMM < 16 && DestXMM != SrcXMM) {
    const uint8_t DestPhysRaw = PhysicalRegister(RegClass::FPRFixed, DestXMM).Raw;
    const uint8_t KeyPhysRaw = GetFixedFPRRaw(EffectiveKey);
    const uint8_t InvalidPhysRaw = PhysicalRegister::Invalid().Raw;

    auto FindSoleStore = [this](Ref Producer, uint8_t PhysRaw) -> Ref {
      Ref Scan = Producer;
      for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
        Scan = UnwrapNode(Scan->Header.Next);
        const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
        if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == PhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(Producer)) {
          return Scan;
        }
        if (!IsNonFaultingCryptoOp(ScanHdr->Op)) {
          break;
        }
      }
      return nullptr;
    };

    auto SafeRemoveDeadLoad = [this, &SafeRemove, &IsCachedInAVXHigh](Ref N) {
      if (!N || N->GetUses() != 0 || IsCachedInAVXHigh(N)) {
        return;
      }
      const auto* NHdr = GetOpHeader(WrapNode(N));
      if (NHdr->Op == OP_LOADREGISTER && NHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
        const uint32_t Reg = NHdr->C<IR::IROp_LoadRegister>()->Reg;
        if (Reg < 16 && RegCache.Value[FPR0Index + Reg] == N) {
          RegCache.Cached &= ~(1ull << (FPR0Index + Reg));
          RegCache.Value[FPR0Index + Reg] = nullptr;
        }
        SafeRemove(N);
      }
    };

    // Since this instruction overwrites DestXMM without reading it (when Key doesn't read DestXMM),
    // clean up dead prior ping-pong work on DestXMM:
    // 1. Elide a dead prior `vpxor DestXMM, ...` that the previous round bypassed, or
    // 2. Retroactively fold a prior `vaes* DestXMM`'s trailing key XOR into `PrevSrc`'s zero PreXor
    //    when `PrevSrc` was the sole reader of DestXMM.
    if ((GetGuestVectorLength() == OpSize::i128Bit || IsVEX) && KeyPhysRaw != DestPhysRaw) {
      const Ref PrevDest = RegCache.LastDef[FPR0Index + DestXMM];
      if (PrevDest && PrevDest != State && PrevDest != Key && !IsCachedInAVXHigh(PrevDest)) {
        const auto* PrevDestHdr = GetOpHeader(WrapNode(PrevDest));
        if (PrevDestHdr->Size == OpSize::i128Bit && PrevDestHdr->Op == OP_VXOR && PrevDest->GetUses() == 1) {
          if (Ref PrevDestStore = FindSoleStore(PrevDest, DestPhysRaw)) {
            Ref Cursor = PrevDestStore;
            Ref End = GetWriteCursor();
            bool Dead = false;
            constexpr uint32_t MaxWalkNodes = 256;
            for (uint32_t Steps = 0; Steps < MaxWalkNodes; ++Steps) {
              if (Cursor == End) {
                Dead = true;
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
            if (Dead) {
              const auto* XorOp = PrevDestHdr->C<IR::IROp_VXor>();
              Ref Arg0 = UnwrapNode(XorOp->Vector1);
              Ref Arg1 = UnwrapNode(XorOp->Vector2);
              SafeRemove(PrevDestStore);
              ClearRegCacheDefReferences(PrevDest);
              SafeRemove(PrevDest);
              SafeRemoveDeadLoad(Arg0);
              if (Arg1 != Arg0) {
                SafeRemoveDeadLoad(Arg1);
              }
            }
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
            const uint8_t PrevKeyPhys = GetFixedFPRRaw(OldPrevKey);
            if (PrevKeyPhys != DestPhysRaw && PrevSrcStateLoad != Key && PrevSrcStateLoad->GetUses() == 1) {
              if (Ref PrevDestStore = FindSoleStore(PrevDest, DestPhysRaw)) {
                Ref Cursor = PrevDest;
                Ref End = GetWriteCursor();
                bool Safe = false;
                bool SeenStore = false;
                bool SeenStateLoad = false;
                bool SeenPrevSrc = false;
                constexpr uint32_t MaxWalkNodes = 256;
                for (uint32_t Steps = 0; Steps < MaxWalkNodes; ++Steps) {
                  if (Cursor == End) {
                    Safe = SeenStore && SeenStateLoad && SeenPrevSrc;
                    break;
                  }
                  if (Cursor->Header.Next.IsInvalid()) {
                    break;
                  }
                  Cursor = UnwrapNode(Cursor->Header.Next);
                  if (Cursor == PrevDestStore) {
                    SeenStore = true;
                  } else if (Cursor == PrevSrcStateLoad) {
                    if (!SeenStore) {
                      break;
                    }
                    SeenStateLoad = true;
                  } else if (Cursor == PrevSrc) {
                    if (!SeenStateLoad) {
                      break;
                    }
                    SeenPrevSrc = true;
                  }
                  const auto* Hdr = GetOpHeader(WrapNode(Cursor));
                  if (!IsNonFaultingCryptoOp(Hdr->Op)) {
                    break;
                  }
                  if (Hdr->Op == OP_LOADREGISTER && Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                      Hdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(DestXMM) && Cursor != PrevSrcStateLoad) {
                    break;
                  }
                  if (Hdr->Op == OP_STOREREGISTER && Cursor != PrevDestStore) {
                    if (Cursor->Reg == DestPhysRaw) {
                      break;
                    }
                    if (!SeenPrevSrc && PrevKeyPhys != InvalidPhysRaw && Cursor->Reg == PrevKeyPhys) {
                      break;
                    }
                  }
                }
                if (Safe) {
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
    const auto* StateLoadHdr = GetOpHeader(WrapNode(State));
    const bool StateIsSrcLoad = StateLoadHdr->Op == OP_LOADREGISTER && StateLoadHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR &&
                                StateLoadHdr->C<IR::IROp_LoadRegister>()->Reg == static_cast<uint32_t>(SrcXMM);
    const Ref Prev = StateIsSrcLoad ? RegCache.LastDef[FPR0Index + SrcXMM] : nullptr;
    if (Prev) {
      const auto* PrevHdr = GetOpHeader(WrapNode(Prev));
      if (PrevHdr->Op == OP_VXOR && PrevHdr->Size == OpSize::i128Bit) {
        const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
        Ref OldA = UnwrapNode(XorOp->Vector1);
        Ref OldB = UnwrapNode(XorOp->Vector2);
        const uint8_t PullPhys0 = GetFixedFPRRaw(OldA);
        const uint8_t PullPhys1 = GetFixedFPRRaw(OldB);
        if (DestPhysRaw != KeyPhysRaw && (DestPhysRaw == PullPhys0 || DestPhysRaw == PullPhys1)) {
          Ref Cursor = Prev;
          Ref End = GetWriteCursor();
          bool Safe = false;
          constexpr uint32_t MaxWalkNodes = 256;
          for (uint32_t Steps = 0; Steps < MaxWalkNodes; ++Steps) {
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
            if (Hdr->Op == OP_STOREREGISTER) {
              if ((PullPhys0 != InvalidPhysRaw && Cursor->Reg == PullPhys0) || (PullPhys1 != InvalidPhysRaw && Cursor->Reg == PullPhys1)) {
                break;
              }
            }
          }
          if (Safe) {
            const bool SwapToDest = (DestPhysRaw == PullPhys1 && DestPhysRaw != PullPhys0);
            Ref FreshA = RefreshFixedFPRLoad(OldA);
            Ref FreshB = RefreshFixedFPRLoad(OldB);
            Ref Result = SwapToDest ? EmitAESRoundIR(*this, Kind, FreshB, EffectiveKey, FreshA) :
                                      EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
            SafeRemoveDeadLoad(State);
            return Result;
          }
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
  const uint8_t InvalidPhysRaw = PhysicalRegister::Invalid().Raw;

  auto GetFixedFPRRaw = [this, InvalidPhysRaw](Ref Node) -> uint8_t {
    if (Node == Invalid()) {
      return InvalidPhysRaw;
    }
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op == OP_LOADREGISTER) {
      const auto* LoadOp = Hdr->C<IR::IROp_LoadRegister>();
      if (LoadOp->Class == RegClass::FPR) {
        return PhysicalRegister(RegClass::FPRFixed, LoadOp->Reg).Raw;
      }
    }
    return InvalidPhysRaw;
  };

  auto IsPullableHighArg = [this](Ref Node) -> bool {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op != OP_LOADREGISTER) {
      return true;
    }
    return Hdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR;
  };

  auto IsCachedInAVXHigh = [this](Ref N) -> bool {
    if (!N) {
      return false;
    }
    uint64_t HighCached = RegCache.Cached >> AVXHigh0Index;
    while (HighCached) {
      const uint32_t k = static_cast<uint32_t>(std::countr_zero(HighCached));
      HighCached &= HighCached - 1;
      if (k < 16 && RegCache.Value[AVXHigh0Index + k] == N) {
        return true;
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

  auto SafeRemoveDeadFPRLoad = [this, &SafeRemove, &IsCachedInAVXHigh](Ref N) {
    if (!N || N->GetUses() != 0 || IsCachedInAVXHigh(N)) {
      return;
    }
    const auto* NHdr = GetOpHeader(WrapNode(N));
    if (NHdr->Op == OP_LOADREGISTER && NHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
      const uint32_t Reg = NHdr->C<IR::IROp_LoadRegister>()->Reg;
      if (Reg < 16 && RegCache.Value[FPR0Index + Reg] == N) {
        RegCache.Cached &= ~(1ull << (FPR0Index + Reg));
        RegCache.Value[FPR0Index + Reg] = nullptr;
      }
      SafeRemove(N);
    }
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

  auto CanPullAcrossHigh = [this, InvalidPhysRaw](Ref StartNode, uint8_t PullPhys0, uint8_t PullPhys1) -> bool {
    Ref Cursor = StartNode;
    Ref End = GetWriteCursor();
    for (uint32_t Steps = 0; Steps < 256; ++Steps) {
      if (Cursor == End) {
        return true;
      }
      if (Cursor->Header.Next.IsInvalid()) {
        return false;
      }
      Cursor = UnwrapNode(Cursor->Header.Next);
      const auto* Hdr = GetOpHeader(WrapNode(Cursor));
      if (!IsNonFaultingCryptoOp(Hdr->Op)) {
        return false;
      }
      if (Hdr->Op == OP_STOREREGISTER) {
        if ((PullPhys0 != InvalidPhysRaw && Cursor->Reg == PullPhys0) || (PullPhys1 != InvalidPhysRaw && Cursor->Reg == PullPhys1)) {
          return false;
        }
      }
    }
    return false;
  };

  // For OP_LOADREGISTER(FPR, R) arguments (e.g. vinserti128 broadcast keys), walk from the load node
  // itself to verify R was not overwritten anywhere between the load and the current write cursor.
  auto CanRefreshPullableArg = [&](Ref Arg) -> bool {
    const uint8_t PhysRaw = GetFixedFPRRaw(Arg);
    if (PhysRaw == InvalidPhysRaw) {
      return true;
    }
    return CanPullAcrossHigh(Arg, PhysRaw, InvalidPhysRaw);
  };

  const bool HasValidDest = DestXMM >= 0 && DestXMM < 16;
  const bool InPlace = HasValidDest && (RegCache.Cached & (1ull << (AVXHigh0Index + DestXMM))) && RegCache.Value[AVXHigh0Index + DestXMM] == State;

  if (InPlace && State != Key && State->GetUses() == 0) {
    bool Aliased = false;
    for (int k = 0; k < 16; ++k) {
      if (k != DestXMM && (RegCache.Cached & (1ull << (AVXHigh0Index + k))) && RegCache.Value[AVXHigh0Index + k] == State) {
        Aliased = true;
        break;
      }
    }

    if (!Aliased) {
      const auto* PrevHdr = GetOpHeader(WrapNode(State));
      if (PrevHdr->Size == OpSize::i128Bit) {
        if (PrevHdr->Op == OP_VXOR) {
          const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
          Ref OldA = UnwrapNode(XorOp->Vector1);
          Ref OldB = UnwrapNode(XorOp->Vector2);
          if (IsPullableHighArg(OldA) && IsPullableHighArg(OldB) && CanPullAcrossHigh(State, InvalidPhysRaw, InvalidPhysRaw) &&
              CanRefreshPullableArg(OldA) && CanRefreshPullableArg(OldB)) {
            Ref FreshA = RefreshFixedFPRLoad(OldA);
            Ref FreshB = RefreshFixedFPRLoad(OldB);
            Ref Result = EmitAESRoundIR(*this, Kind, FreshA, EffectiveKey, FreshB);
            RegCache.Cached &= ~(1ull << (AVXHigh0Index + DestXMM));
            RegCache.Value[AVXHigh0Index + DestXMM] = nullptr;
            ClearRegCacheDefReferences(State);
            SafeRemove(State);
            if (OldA != FreshA) {
              SafeRemoveDeadFPRLoad(OldA);
            }
            if (OldB != FreshB && OldB != OldA) {
              SafeRemoveDeadFPRLoad(OldB);
            }
            return Result;
          }
        } else if (PrevHdr->Op == OP_VAESENC || PrevHdr->Op == OP_VAESENCLAST || PrevHdr->Op == OP_VAESDEC || PrevHdr->Op == OP_VAESDECLAST) {
          const OrderedNodeWrapper PrevKeyWrap = PrevHdr->Args[1];
          if (!PrevKeyWrap.IsInvalid()) {
            Ref OldPrevKey = UnwrapNode(PrevKeyWrap);
            if (IsPullableHighArg(OldPrevKey) && CanPullAcrossHigh(State, InvalidPhysRaw, InvalidPhysRaw) && CanRefreshPullableArg(OldPrevKey)) {
              Ref FreshPrevKey = RefreshFixedFPRLoad(OldPrevKey);
              ReplaceNodeArgument(State, 1, Invalid());
              Ref Result = EmitAESRoundIR(*this, Kind, State, EffectiveKey, FreshPrevKey);
              if (OldPrevKey != FreshPrevKey) {
                SafeRemoveDeadFPRLoad(OldPrevKey);
              }
              return Result;
            }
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
      if (PrevDest && PrevDest != State && PrevDest != Key) {
        bool PrevAliased = false;
        for (int k = 0; k < 16; ++k) {
          if (k != DestXMM && (RegCache.Cached & (1ull << (AVXHigh0Index + k))) && RegCache.Value[AVXHigh0Index + k] == PrevDest) {
            PrevAliased = true;
            break;
          }
        }
        if (!PrevAliased) {
          const auto* PrevDestHdr = GetOpHeader(WrapNode(PrevDest));
          if (PrevDestHdr->Size == OpSize::i128Bit && PrevDestHdr->Op == OP_VXOR && PrevDest->GetUses() == 0) {
            if (CanPullAcrossHigh(PrevDest, InvalidPhysRaw, InvalidPhysRaw)) {
              const auto* XorOp = PrevDestHdr->C<IR::IROp_VXor>();
              Ref Arg0 = UnwrapNode(XorOp->Vector1);
              Ref Arg1 = UnwrapNode(XorOp->Vector2);
              RegCache.Cached &= ~(1ull << (AVXHigh0Index + DestXMM));
              RegCache.Value[AVXHigh0Index + DestXMM] = nullptr;
              ClearRegCacheDefReferences(PrevDest);
              SafeRemove(PrevDest);
              SafeRemoveDeadFPRLoad(Arg0);
              if (Arg1 != Arg0) {
                SafeRemoveDeadFPRLoad(Arg1);
              }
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
              if (IsPullableHighArg(OldPrevKey)) {
                const uint8_t PrevKeyPhys = GetFixedFPRRaw(OldPrevKey);
                Ref Cursor = PrevDest;
                Ref End = GetWriteCursor();
                bool Safe = false;
                bool SeenState = false;
                for (uint32_t Steps = 0; Steps < 256; ++Steps) {
                  if (Cursor == End) {
                    Safe = SeenState;
                    break;
                  }
                  if (Cursor->Header.Next.IsInvalid()) {
                    break;
                  }
                  Cursor = UnwrapNode(Cursor->Header.Next);
                  if (Cursor == State) {
                    SeenState = true;
                  }
                  const auto* Hdr = GetOpHeader(WrapNode(Cursor));
                  if (!IsNonFaultingCryptoOp(Hdr->Op)) {
                    break;
                  }
                  if (!SeenState && PrevKeyPhys != InvalidPhysRaw && Hdr->Op == OP_STOREREGISTER && Cursor->Reg == PrevKeyPhys) {
                    break;
                  }
                }
                if (Safe) {
                  ReplaceNodeArgument(PrevDest, 1, Invalid());
                  ReplaceNodeArgument(State, 2, OldPrevKey);
                }
              }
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
      uint32_t AliasCount = 0;
      for (int k = 0; k < 16; ++k) {
        if ((RegCache.Cached & (1ull << (AVXHigh0Index + k))) && RegCache.Value[AVXHigh0Index + k] == State) {
          ++AliasCount;
        }
      }
      const auto* PrevHdr = GetOpHeader(WrapNode(State));
      if (AliasCount <= 1 && PrevHdr->Op == OP_VXOR && PrevHdr->Size == OpSize::i128Bit) {
        const auto* XorOp = PrevHdr->C<IR::IROp_VXor>();
        Ref OldA = UnwrapNode(XorOp->Vector1);
        Ref OldB = UnwrapNode(XorOp->Vector2);
        if (IsPullableHighArg(OldA) && IsPullableHighArg(OldB) && CanRefreshPullableArg(OldA) && CanRefreshPullableArg(OldB)) {
          Ref FreshA = RefreshFixedFPRLoad(OldA);
          Ref FreshB = RefreshFixedFPRLoad(OldB);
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
      Ref Inner = UnwrapNode(Candidate);
      const auto* InnerHdr = GetOpHeader(WrapNode(Inner));
      if (InnerHdr->Op != OP_LOADREGISTER) {
        return Inner;
      }
      if (CacheIndex >= FPR0Index && CacheIndex <= FPR15Index && InnerHdr->C<IR::IROp_LoadRegister>()->Class == RegClass::FPR) {
        const uint32_t OrigXMM = InnerHdr->C<IR::IROp_LoadRegister>()->Reg;
        if (OrigXMM < 16 &&
            (!RegCache.LastDef[FPR0Index + OrigXMM] || RegCache.LastDefIndex[FPR0Index + OrigXMM] < RegCache.LastDefIndex[CacheIndex])) {
          return LoadXMMRegister(OrigXMM);
        }
      }
      return nullptr;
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
