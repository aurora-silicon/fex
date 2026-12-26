// SPDX-License-Identifier: MIT
/*
$info$
meta: ir|opts ~ IR to IR Optimization
tags: ir|opts
desc: Defines which passes are run, and runs them
$end_info$
*/

#include "Interface/Context/Context.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>

namespace FEXCore::IR {
namespace {
  bool HasAnyCFGEdge(const IRListView& View) {
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
      if (BlockOp->Last == BlockOp->Begin) {
        continue;
      }
      auto Last = View.at(BlockOp->Last);
      --Last;
      auto [TermNode, TermHeader] = Last();
      const auto TermOp = TermHeader->Op;
      if (TermOp == OP_JUMP || TermOp == OP_CONDJUMP || TermOp == OP_SWITCHJUMP) {
        return true;
      }
    }
    return false;
  }

  uint8_t ComputeHeaderFlags(const IROp_IRHeader* Header) {
    uint8_t Present = Pass::ReqNone;
    if (Header->BlockCount != 0) {
      Present |= Pass::ReqNonEmpty;
      if (Header->BlockCount >= 2) {
        Present |= Pass::ReqMultiBlock;
      }
    }
    if (Header->HasX87) {
      Present |= Pass::ReqHasX87;
    }
    if (Header->HasPartialRegCandidate) {
      Present |= Pass::ReqHasPartialRegCandidate;
    }
    if (Header->HasAtomicFetch) {
      Present |= Pass::ReqHasAtomicFetch;
    }
    if (Header->HasAVXHigh) {
      Present |= Pass::ReqHasAVXHigh;
    }
    return Present;
  }
} // namespace

void PassManager::RebuildSchedules() {
  FullSchedule.clear();
  QuickSchedule.clear();
  FullSchedule.reserve(Passes.size());
  QuickSchedule.reserve(Passes.size());
  for (const auto& P : Passes) {
    const ScheduledPass Entry {P.get(), P->Requirements};
    FullSchedule.push_back(Entry);
    if (!P->SkipIfQuick) {
      QuickSchedule.push_back(Entry);
    }
  }
  ScheduleBuilt = true;
}

void PassManager::Finalize() {
  if (!PassManagerDumpIR()) {
    // Not configured to dump any IR, just build the flat execution schedules.
    RebuildSchedules();
    return;
  }

  auto it = Passes.begin();
  // Walk the passes and add them where asked.
  if (PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::BEFOREOPT) {
    // Insert at the start.
    it = InsertAt(it, Debug::CreateIRDumper());
    ++it; // Skip what we inserted.
  }

  if ((PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::BEFOREPASS) ||
      (PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::AFTERPASS)) {

    bool SkipFirstBefore = PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::BEFOREOPT;
    for (; it != Passes.end();) {
      if (PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::BEFOREPASS) {
        if (SkipFirstBefore) {
          // If we need to skip the first one, then continue.
          SkipFirstBefore = false;
          ++it;
          continue;
        }

        // Insert before
        it = InsertAt(it, Debug::CreateIRDumper());
        ++it; // Skip what we inserted.
      }

      ++it; // Skip current pass.
      if (PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::AFTERPASS) {
        // Insert after
        it = InsertAt(it, Debug::CreateIRDumper());
        ++it; // Skip what we inserted.
      }
    }
  }
  if (PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::AFTEROPT) {
    if (!(PassManagerDumpIR() & FEXCore::Config::PassManagerDumpIR::AFTERPASS)) {
      // Insert final IRDumper.
      InsertAt(Passes.end(), Debug::CreateIRDumper());
    }
  }

  RebuildSchedules();
}

void PassManager::AddDefaultPasses(Context::ContextImpl* ctx) {
  FEX_CONFIG_OPT(DisablePasses, O0);

  // We only specifically disable optimization passes if desired, as IR output should
  // still be well-formed regardless of the modifications made to it.
  if (!DisablePasses()) {
    InsertPass(CreateX87StackOptimizationPass(ctx->HostFeatures, ctx->Config.Is64BitMode ? IR::OpSize::i64Bit : IR::OpSize::i32Bit))->Requirements =
      Pass::ReqHasX87;
    if (ctx->Config.x87ReducedPrecision) {
      // After the x87 stack pass, which creates the rounding for FRNDINT. Before the elimination of dead code, because a rounding mode
      // that nothing needs stays behind unused.
      InsertPass(CreateX87RoundingModeEliminationPass())->Requirements = Pass::ReqHasX87;
    }
    auto* LoopUnroll = InsertPass(CreateLoopUnrollPass(ctx->HostFeatures.SupportsAPFLG));
    LoopUnroll->SkipIfQuick = true;
    LoopUnroll->Requirements = Pass::ReqMultiBlock;

    InsertPass(CreateDeadFlagCalculationEliminination(ctx->HostFeatures.SupportsAPFLG, ctx->HostFeatures.SupportsCSSC, ctx->HostFeatures.SupportsSHA3,
                                                      ctx->HostFeatures.SupportsAFP, ctx->HostFeatures.SupportsSVE256()))
      ->Requirements = Pass::ReqNonEmpty;

    auto* LocalMemFwd = InsertPass(CreateLocalMemoryForwardingPass(ctx->HostFeatures.SupportsSVE256(), ctx->HostFeatures.SupportsAFP));
    LocalMemFwd->SkipIfQuick = true;
    LocalMemFwd->Requirements = Pass::ReqNonEmpty;

    auto* PartialRegBfi = InsertPass(CreatePartialRegisterBfiEliminationPass());
    PartialRegBfi->SkipIfQuick = true;
    PartialRegBfi->Requirements = Pass::ReqNonEmpty
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
                                  | Pass::ReqHasPartialRegCandidate
#endif
      ;

    if (ctx->HostFeatures.SupportsAtomics) {
      auto* AtomicConstFold = InsertPass(CreateAtomicConstantFoldPass());
      AtomicConstFold->SkipIfQuick = true;
      AtomicConstFold->Requirements = Pass::ReqHasAtomicFetch;
    }
    if (ctx->HostFeatures.SupportsAVX() && !ctx->HostFeatures.SupportsSVE256()) {
      InsertPass(CreateAVXHighPromotionPass(ctx->Config.Is64BitMode))->Requirements = Pass::ReqNonEmpty | Pass::ReqHasAVXHigh | Pass::ReqHasCFGEdge;
      InsertPass(CreateAvxHighDirtyMaskPass())->Requirements = Pass::ReqNonEmpty | Pass::ReqHasAVXHigh;
    }
    InsertPass(CreateConstPropAndDeadStorePass(ctx->HostFeatures.SupportsAPFLG))->SkipIfQuick = true;
    InsertPass(CreateFPRStoreForwardingPass());
  }

  RAPass = static_cast<RegisterAllocationPass*>(InsertPass(
    IR::CreateRegisterAllocationPass(&ctx->CPUID, ctx->HostFeatures.HasSlowVectorPairLoads, !DisablePasses(), ctx->HostFeatures.SupportsSVE256()),
    "RA"));

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  InsertValidationPass(Validation::CreateIRValidation(), "IRValidation");
#endif
}

Pass* PassManager::InsertPass(fextl::unique_ptr<Pass> Pass, const fextl::string& Name) {
  auto* PassPtr = InsertAt(Passes.end(), std::move(Pass))->get();
  AttemptNameMapping(Name, PassPtr);
  return PassPtr;
}

PassManager::PassArrayType::iterator PassManager::InsertAt(PassArrayType::iterator pos, fextl::unique_ptr<Pass> Pass) {
  ScheduleBuilt = false;
  Pass->RegisterPassManager(this);
  return Passes.insert(pos, std::move(Pass));
}

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
void PassManager::InsertValidationPass(fextl::unique_ptr<Pass> Pass, const fextl::string& Name) {
  Pass->RegisterPassManager(this);
  auto* PassPtr = ValidationPasses.emplace_back(std::move(Pass)).get();
  AttemptNameMapping(Name, PassPtr);
}
#endif

void PassManager::Run(IREmitter* IREmit, bool Quick, const LoopInvariantReadOnlyQuery* ReadOnlyQuery) {
  FEXCORE_PROFILE_SCOPED("PassManager::Run");
  this->Quick = Quick;

  if (RAPass && ReadOnlyQuery) {
    RAPass->SetReadOnlyMemoryQuery(ReadOnlyQuery);
  }

  auto View = IREmit->ViewIR();
  uint8_t Present = ComputeHeaderFlags(View.GetHeader());
  bool HeaderStale = false;

  auto RunEntry = [&](Pass* P, uint8_t Req) {
    if (Req != Pass::ReqNone) {
      if (HeaderStale) {
        View = IREmit->ViewIR();
        Present = ComputeHeaderFlags(View.GetHeader());
        HeaderStale = false;
      }
      const uint8_t HeaderReq = Req & static_cast<uint8_t>(~Pass::ReqHasCFGEdge);
      if ((Present & HeaderReq) != HeaderReq) {
        return;
      }
      if ((Req & Pass::ReqHasCFGEdge) && !HasAnyCFGEdge(View)) {
        return;
      }
    }
    P->Run(IREmit);
    HeaderStale = true;
  };

  if (ScheduleBuilt) [[likely]] {
    const auto& Schedule = Quick ? QuickSchedule : FullSchedule;
    for (const auto& Entry : Schedule) {
      RunEntry(Entry.Ptr, Entry.Requirements);
    }
  } else {
    for (const auto& Pass : Passes) {
      if (!Quick || !Pass->SkipIfQuick) {
        RunEntry(Pass.get(), Pass->Requirements);
      }
    }
  }

  if (RAPass && ReadOnlyQuery) {
    RAPass->SetReadOnlyMemoryQuery(nullptr);
  }

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  for (const auto& Pass : ValidationPasses) {
    Pass->Run(IREmit);
  }
#endif
}

void PassManager::AttemptNameMapping(const fextl::string& Name, Pass* NewPass) {
  if (Name.empty()) {
    // Empty name is a 'don't care' case. e.g. Passes that just need to run,
    // but don't need to be actively looked up.
    return;
  }

  const auto Result = NameToPassMaping.emplace(Name, NewPass);
  LOGMAN_THROW_A_FMT(Result.second, "Tried to insert pass with name '{}'. But name is already used", Name);
}
} // namespace FEXCore::IR
