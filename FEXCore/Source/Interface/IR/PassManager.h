// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
$end_info$
*/

#pragma once

#include <FEXCore/Config/Config.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/unordered_map.h>
#include <FEXCore/fextl/vector.h>

#include <concepts>
#include <cstdint>
#include <utility>

namespace FEXCore::Context {
class ContextImpl;
}

namespace FEXCore::IR {
class PassManager;
class IREmitter;
class RegisterAllocationPass;
struct LoopInvariantReadOnlyQuery;

class Pass {
public:
  virtual ~Pass() = default;
  virtual void Run(IREmitter* IREmit) = 0;

  void RegisterPassManager(PassManager* _Manager) {
    Manager = _Manager;
  }

  enum Requirement : uint8_t {
    ReqNone = 0,
    ReqNonEmpty = 1U << 0,
    ReqHasX87 = 1U << 1,
    ReqMultiBlock = 1U << 2,
    ReqHasPartialRegCandidate = 1U << 3,
    ReqHasAtomicFetch = 1U << 4,
    ReqHasAVXHigh = 1U << 5,
    ReqHasCFGEdge = 1U << 6,
  };

  bool SkipIfQuick {};
  uint8_t Requirements {ReqNone};

protected:
  // A pass can also run without a manager.
  bool IsQuick() const;

  PassManager* Manager {};
};

class PassManager final {
public:
  explicit PassManager(Context::ContextImpl* CTX) {
    AddDefaultPasses(CTX);
  }

  // Executes all of the passes added to the manager.
  // If assertions are enabled, this will also run all validation passes.
  // Quick leaves out the passes, and the parts of passes, that take longer than they save in code that runs only a few times.
  void Run(IREmitter* IREmit, bool Quick = false, const LoopInvariantReadOnlyQuery* ReadOnlyQuery = nullptr);
  bool IsQuick() const {
    return Quick;
  }

  // Inserts a new pass into the manager, optionally also assigning a name to it
  // for use in the lookup functions,
  Pass* InsertPass(fextl::unique_ptr<Pass> Pass, const fextl::string& Name = "");

  // Whether or not a pass with the given name is within the manager.
  bool HasPass(const fextl::string& Name) const {
    return NameToPassMaping.contains(Name);
  }

  // Retrieves a pass from the manager that has the given name assigned to it.
  // Will return nullptr if the pass doesn't exist.
  template<std::derived_from<Pass> T>
  T* GetPass(const fextl::string& Name) {
    return dynamic_cast<T*>(GetPass(Name));
  }
  Pass* GetPass(const fextl::string& Name) {
    const auto Iter = NameToPassMaping.find(Name);
    if (Iter == NameToPassMaping.end()) {
      return nullptr;
    }
    return Iter->second;
  }

  // Finalizes the pass manager state and assumes no other passes will be added after called.
  // This will reorganize the execution order of the passes if necessary.
  void Finalize();

private:
  void AddDefaultPasses(Context::ContextImpl* ctx);
  void RebuildSchedules();

  struct ScheduledPass {
    Pass* Ptr;
    uint8_t Requirements;
  };

  using PassArrayType = fextl::vector<fextl::unique_ptr<Pass>>;
  PassArrayType::iterator InsertAt(PassArrayType::iterator pos, fextl::unique_ptr<Pass> Pass);

  bool Quick {};
  bool ScheduleBuilt {};
  RegisterAllocationPass* RAPass {};
  PassArrayType Passes;
  fextl::vector<ScheduledPass> FullSchedule;
  fextl::vector<ScheduledPass> QuickSchedule;
  fextl::unordered_map<fextl::string, Pass*> NameToPassMaping;

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  fextl::vector<fextl::unique_ptr<Pass>> ValidationPasses;
  void InsertValidationPass(fextl::unique_ptr<Pass> Pass, const fextl::string& Name = "");
#endif

  void AttemptNameMapping(const fextl::string& Name, Pass* NewPass);

  FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);
  FEX_CONFIG_OPT(PassManagerDumpIR, PASSMANAGERDUMPIR);
};

inline bool Pass::IsQuick() const {
  return Manager && Manager->IsQuick();
}
} // namespace FEXCore::IR
