set(TESTS
  AddrCacheAnchor
  AdvSIMDBlendSelectShuf
  AdvSIMDHorizontalF16CDot
  AdvSIMDMaskedGather
  AdvSIMDVPermVTest
  AdvSIMDVecMemBroadcastExtend
  AdvSIMDVectorOps
  Allocator
  AluConversionArm64Opt
  ALUConversionRound2Opt
  Arm64ECExceptionDispatch
  Arm64ECFastLeaves
  Arm64ECFusedEntry
  Arm64ECIndirectTrampoline
  AVX128AdvSIMDOpt
  AVX128VectorOpsOpt
  AVX128VectorRound2Opt
  BitOpsBTScanPopcntBMI
  BlockLayout
  BlockStartBitmap
  BranchAtomicMiscArm64Opt
  BranchRepLayoutOpt
  CallReturnNopPadding
  CallRetStackUse
  CmpxchgAndLocalMemFwd32
  CodeBufferAlignment
  ColdBranchStubs
  CodeBufferCarry
  CodeBufferMove
  CodeBufferTurnover
  CodeCacheValidation
  CompactedEFLAGS
  CompatTool
  ConstPropAndDeadStoreOpt
  ContextWinRuntimeOpt
  ConversionRoundingOpt
  CoreCodeCacheOpt
  CryptoEncryptionArm64Opt
  DispatcherEmitterOpt
  DispatcherF80InvalidationOpt
  DivColdStub
  ELFLoadLayout
  ExtendedVolatileMetadata
  FaultSafeGuestRead
  FEXServerStart
  fextl_function
  FileMappingBaseAddress
  Filesystem
  FlagsAddressingOpt
  FpcrRoundingFlagsOpt
  FrontendIREmitterOpt
  GPRVectorLaneOpt
  GatherMaskMovBMI2
  HardwareTSO
  HostFeatures
  HotBlockBranchMove
  HotSMCPageTracker
  IndirectBranchPIC
  InlineCalleeExpansion
  InlineSMCChecks
  IntMulAddFusion
  InterruptableConditionVariable
  JitLayoutAfpSuspendOpt
  Lane131X87PartialBfiOpt
  LazyAFP
  LicmPartialBfiOpt
  LocalMemoryForwarding
  LocalMemoryForwardingCrossClass
  LocalMemoryForwardingDse
  LocalMemoryForwardingOpt
  LookupCacheL1
  LoopInvariantHoistBroadcastFP
  LoopLicmUnrollOpt
  LoopUnroll
  LoopUnrollAvxHighOpt
  LoopUnrollMediumAvx2
  MemoryNotifyLock
  MemoryOpsArm64Opt
  MissingBlocks
  MulImulOpt
  NarrowAdcSbbRcl
  PageSizeExec
  PartialRegisterCrossBlockOpt
  PatchableDataMasks
  PCMPSTR
  PinnedVectorState
  RATiedCoalescing
  RaJitArm64Opt
  RaWindowedMemCtxPair
  ReadOnlyIATDevirt
  ReadOnlyLICM
  RegAllocLocalMemR3Opt
  RegisterAllocOpt
  RegisterAllocationSpillSlots
  RepScanOps
  RepStringOps
  RetpolineLowering
  RfceAxflagSelectBranch
  RIPAnchorAndCfinv
  ScalarFPUpperElim
  ScalarOpcodeDispatcherOpt
  SecureExecution
  Shebang
  ShldShrdNzcv
  StringCryptoArm64
  StringUtils
  SuspendAllThreads
  SwitchJumpTable
  TinyLeafInline
  TPauseAndHBC
  TwoSteps
  Vector128FrontendOpt
  VectorFlagsDispatcherOpt
  VectorFoldsAndVZeroUpper
  VectorMaskAddressing
  VectorMemPair
  VectorOpsArm64Opt
  VectorOpsConstCmpExtr
  WildcardMatcher
  WinAllocThreadsMemLockOpt
  WinSyncPrimitives
  Wow64ExceptionDispatch
  WritePriorityMutex
  X87CompareOpt
  X87F80FastHandlers
  X87FpuStackOpt
  X87Math
  X87StackOptCrossBlock)

list(APPEND LIBS Common FEXCore FEXCore_Base JemallocLibs)

# Tests include FEXCore's internal headers, so they need its CPU flags (crc32.h) and its VIXL_DISASSEMBLER setting, which changes
# the layout of Arm64Emitter. The tests also use it to skip their disassembly checks.
add_compile_options(${FEX_TUNE_COMPILE_FLAGS})
if (ENABLE_VIXL_DISASSEMBLER)
  add_compile_definitions(VIXL_DISASSEMBLER=1)
endif()

foreach(API_TEST ${TESTS})
  add_executable(${API_TEST} ${API_TEST}.cpp)
  target_link_libraries(${API_TEST} PRIVATE ${LIBS} Catch2::Catch2WithMain)

  catch_discover_tests(${API_TEST}
    TEST_SUFFIX ".${API_TEST}.APITest")
endforeach()

add_executable(CodeCacheLoad CodeCacheLoad.cpp)
target_link_libraries(CodeCacheLoad PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
target_include_directories(CodeCacheLoad PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
catch_discover_tests(CodeCacheLoad
  TEST_SUFFIX ".CodeCacheLoad.APITest"
  PROPERTIES TIMEOUT 60)

add_executable(DirectSyscallPassthrough DirectSyscallPassthrough.cpp)
target_link_libraries(DirectSyscallPassthrough PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(DirectSyscallPassthrough
  TEST_SUFFIX ".DirectSyscallPassthrough.APITest")

add_executable(DiskCache DiskCache.cpp)
target_link_libraries(DiskCache PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(DiskCache
  TEST_SUFFIX ".DiskCache.APITest")

add_executable(WorkQueueThread WorkQueueThread.cpp)
target_link_libraries(WorkQueueThread PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(WorkQueueThread
  TEST_SUFFIX ".WorkQueueThread.APITest")

add_executable(ThunkDBPrefixes ThunkDBPrefixes.cpp)
target_link_libraries(ThunkDBPrefixes PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(ThunkDBPrefixes
  TEST_SUFFIX ".ThunkDBPrefixes.APITest")

add_executable(VMATracking VMATracking.cpp)
target_link_libraries(VMATracking PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(VMATracking
  TEST_SUFFIX ".VMATracking.APITest")

add_executable(ProcMaps ProcMaps.cpp)
target_link_libraries(ProcMaps PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(ProcMaps
  TEST_SUFFIX ".ProcMaps.APITest")

add_executable(XkbCompat XkbCompat.cpp)
target_link_libraries(XkbCompat PRIVATE ${LIBS} CommonTools Catch2::Catch2WithMain)
catch_discover_tests(XkbCompat
  TEST_SUFFIX ".XkbCompat.APITest")

add_executable(Socket32SyscallFaults Socket32SyscallFaults.cpp)
target_link_libraries(Socket32SyscallFaults PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(Socket32SyscallFaults
  TEST_SUFFIX ".Socket32SyscallFaults.APITest")

add_executable(FDSelectSyscallFaults FDSelectSyscallFaults.cpp)
target_link_libraries(FDSelectSyscallFaults PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(FDSelectSyscallFaults
  TEST_SUFFIX ".FDSelectSyscallFaults.APITest")

add_executable(ParkedThreadFork ParkedThreadFork.cpp)
target_link_libraries(ParkedThreadFork PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(ParkedThreadFork
  TEST_SUFFIX ".ParkedThreadFork.APITest")

add_executable(CallRetStackSignal CallRetStackSignal.cpp)
target_link_libraries(CallRetStackSignal PRIVATE ${LIBS} CommonTools LinuxEmulation Catch2::Catch2WithMain)
catch_discover_tests(CallRetStackSignal
  TEST_SUFFIX ".CallRetStackSignal.APITest")

# Starts the FEXServer in the same directory.
add_dependencies(FEXServerStart FEXServer)

target_include_directories(AddrCacheAnchor PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AdvSIMDBlendSelectShuf PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AdvSIMDHorizontalF16CDot PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AdvSIMDVPermVTest PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AdvSIMDVecMemBroadcastExtend PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AdvSIMDVectorOps PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AluConversionArm64Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ALUConversionRound2Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RegAllocLocalMemR3Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RegisterAllocOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RegisterAllocationSpillSlots PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(Arm64ECFastLeaves PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(Arm64ECFusedEntry PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(Arm64ECIndirectTrampoline PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AVX128AdvSIMDOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AVX128VectorOpsOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AVX128VectorRound2Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(BitOpsBTScanPopcntBMI PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ELFLoadLayout PRIVATE "${CMAKE_SOURCE_DIR}/Source/Tools/FEXInterpreter")
target_include_directories(BlockLayout PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(BlockStartBitmap PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(BranchAtomicMiscArm64Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(BranchRepLayoutOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CallReturnNopPadding PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CallRetStackUse PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CmpxchgAndLocalMemFwd32 PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CodeBufferAlignment PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CodeBufferCarry PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CodeBufferMove PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CodeBufferTurnover PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CodeCacheValidation PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ColdBranchStubs PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CompactedEFLAGS PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CompatTool PRIVATE "${CMAKE_SOURCE_DIR}/Source/Steam/")
target_include_directories(ConstPropAndDeadStoreOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ContextWinRuntimeOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/" "${CMAKE_SOURCE_DIR}/Source/")
target_include_directories(ConversionRoundingOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CoreCodeCacheOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(CryptoEncryptionArm64Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(DiskCache PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(DispatcherEmitterOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(DispatcherF80InvalidationOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(DivColdStub PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(FlagsAddressingOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(FpcrRoundingFlagsOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(FrontendIREmitterOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(GPRVectorLaneOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(GatherMaskMovBMI2 PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(AdvSIMDMaskedGather PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(HardwareTSO PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(HotBlockBranchMove PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(IndirectBranchPIC PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(InlineCalleeExpansion PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(InlineSMCChecks PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(IntMulAddFusion PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(JitLayoutAfpSuspendOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(Lane131X87PartialBfiOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LazyAFP PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LicmPartialBfiOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LocalMemoryForwarding PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LocalMemoryForwardingCrossClass PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LocalMemoryForwardingDse PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LocalMemoryForwardingOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LookupCacheL1 PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LoopInvariantHoistBroadcastFP PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LoopLicmUnrollOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LoopUnroll PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LoopUnrollAvxHighOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(LoopUnrollMediumAvx2 PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(MemoryOpsArm64Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(MissingBlocks PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(MulImulOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(NarrowAdcSbbRcl PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(PartialRegisterCrossBlockOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(PatchableDataMasks PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(PCMPSTR PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(PinnedVectorState PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RATiedCoalescing PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RaJitArm64Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RaWindowedMemCtxPair PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ReadOnlyIATDevirt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RepScanOps PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ReadOnlyLICM PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RepStringOps PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RetpolineLowering PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RfceAxflagSelectBranch PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(RIPAnchorAndCfinv PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ScalarFPUpperElim PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ScalarOpcodeDispatcherOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(ShldShrdNzcv PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(StringCryptoArm64 PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(SwitchJumpTable PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(TinyLeafInline PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(TPauseAndHBC PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(TwoSteps PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(Vector128FrontendOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(VectorFlagsDispatcherOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(VectorFoldsAndVZeroUpper PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(VectorMaskAddressing PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(VectorMemPair PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(VectorOpsArm64Opt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(VectorOpsConstCmpExtr PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(WinAllocThreadsMemLockOpt PRIVATE "${CMAKE_SOURCE_DIR}/Source/")
target_include_directories(WinSyncPrimitives PRIVATE "${CMAKE_SOURCE_DIR}/Source/")
target_include_directories(Wow64ExceptionDispatch PRIVATE "${CMAKE_SOURCE_DIR}/Source/")
target_include_directories(WritePriorityMutex PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(X87CompareOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(X87F80FastHandlers PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(X87FpuStackOpt PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(X87Math PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
target_include_directories(X87StackOptCrossBlock PRIVATE "${CMAKE_SOURCE_DIR}/FEXCore/Source/")
if (ENABLE_VIXL_DISASSEMBLER OR ENABLE_VIXL_SIMULATOR)
  target_link_libraries(AdvSIMDBlendSelectShuf PRIVATE vixl::vixl)
  target_link_libraries(AdvSIMDMaskedGather PRIVATE vixl::vixl)
  target_link_libraries(AdvSIMDHorizontalF16CDot PRIVATE vixl::vixl)
  target_link_libraries(AdvSIMDVPermVTest PRIVATE vixl::vixl)
  target_link_libraries(AdvSIMDVecMemBroadcastExtend PRIVATE vixl::vixl)
  target_link_libraries(AdvSIMDVectorOps PRIVATE vixl::vixl)
  target_link_libraries(AluConversionArm64Opt PRIVATE vixl::vixl)
  target_link_libraries(ALUConversionRound2Opt PRIVATE vixl::vixl)
  target_link_libraries(Arm64ECFastLeaves PRIVATE vixl::vixl)
  target_link_libraries(Arm64ECFusedEntry PRIVATE vixl::vixl)
  target_link_libraries(Arm64ECIndirectTrampoline PRIVATE vixl::vixl)
  target_link_libraries(AVX128AdvSIMDOpt PRIVATE vixl::vixl)
  target_link_libraries(AVX128VectorOpsOpt PRIVATE vixl::vixl)
  target_link_libraries(AVX128VectorRound2Opt PRIVATE vixl::vixl)
  target_link_libraries(BitOpsBTScanPopcntBMI PRIVATE vixl::vixl)
  target_link_libraries(BlockLayout PRIVATE vixl::vixl)
  target_link_libraries(BranchAtomicMiscArm64Opt PRIVATE vixl::vixl)
  target_link_libraries(BranchRepLayoutOpt PRIVATE vixl::vixl)
  target_link_libraries(CallRetStackUse PRIVATE vixl::vixl)
  target_link_libraries(CmpxchgAndLocalMemFwd32 PRIVATE vixl::vixl)
  target_link_libraries(ColdBranchStubs PRIVATE vixl::vixl)
  target_link_libraries(CompactedEFLAGS PRIVATE vixl::vixl)
  target_link_libraries(ConstPropAndDeadStoreOpt PRIVATE vixl::vixl)
  target_link_libraries(ConversionRoundingOpt PRIVATE vixl::vixl)
  target_link_libraries(CryptoEncryptionArm64Opt PRIVATE vixl::vixl)
  target_link_libraries(DispatcherEmitterOpt PRIVATE vixl::vixl)
  target_link_libraries(DispatcherF80InvalidationOpt PRIVATE vixl::vixl)
  target_link_libraries(DivColdStub PRIVATE vixl::vixl)
  target_link_libraries(FlagsAddressingOpt PRIVATE vixl::vixl)
  target_link_libraries(FpcrRoundingFlagsOpt PRIVATE vixl::vixl)
  target_link_libraries(FrontendIREmitterOpt PRIVATE vixl::vixl)
  target_link_libraries(GPRVectorLaneOpt PRIVATE vixl::vixl)
  target_link_libraries(GatherMaskMovBMI2 PRIVATE vixl::vixl)
  target_link_libraries(HotBlockBranchMove PRIVATE vixl::vixl)
  target_link_libraries(IndirectBranchPIC PRIVATE vixl::vixl)
  target_link_libraries(InlineCalleeExpansion PRIVATE vixl::vixl)
  target_link_libraries(JitLayoutAfpSuspendOpt PRIVATE vixl::vixl)
  target_link_libraries(Lane131X87PartialBfiOpt PRIVATE vixl::vixl)
  target_link_libraries(LicmPartialBfiOpt PRIVATE vixl::vixl)
  target_link_libraries(LocalMemoryForwarding PRIVATE vixl::vixl)
  target_link_libraries(LocalMemoryForwardingCrossClass PRIVATE vixl::vixl)
  target_link_libraries(LocalMemoryForwardingDse PRIVATE vixl::vixl)
  target_link_libraries(LocalMemoryForwardingOpt PRIVATE vixl::vixl)
  target_link_libraries(LoopInvariantHoistBroadcastFP PRIVATE vixl::vixl)
  target_link_libraries(LoopLicmUnrollOpt PRIVATE vixl::vixl)
  target_link_libraries(LoopUnroll PRIVATE vixl::vixl)
  target_link_libraries(LoopUnrollAvxHighOpt PRIVATE vixl::vixl)
  target_link_libraries(LoopUnrollMediumAvx2 PRIVATE vixl::vixl)
  target_link_libraries(MemoryOpsArm64Opt PRIVATE vixl::vixl)
  target_link_libraries(MulImulOpt PRIVATE vixl::vixl)
  target_link_libraries(NarrowAdcSbbRcl PRIVATE vixl::vixl)
  target_link_libraries(PartialRegisterCrossBlockOpt PRIVATE vixl::vixl)
  target_link_libraries(PatchableDataMasks PRIVATE vixl::vixl)
  target_link_libraries(PCMPSTR PRIVATE vixl::vixl)
  target_link_libraries(RATiedCoalescing PRIVATE vixl::vixl)
  target_link_libraries(RaJitArm64Opt PRIVATE vixl::vixl)
  target_link_libraries(RaWindowedMemCtxPair PRIVATE vixl::vixl)
  target_link_libraries(ReadOnlyIATDevirt PRIVATE vixl::vixl)
  target_link_libraries(RepScanOps PRIVATE vixl::vixl)
  target_link_libraries(ReadOnlyLICM PRIVATE vixl::vixl)
  target_link_libraries(RegAllocLocalMemR3Opt PRIVATE vixl::vixl)
  target_link_libraries(RegisterAllocOpt PRIVATE vixl::vixl)
  target_link_libraries(RepStringOps PRIVATE vixl::vixl)
  target_link_libraries(RfceAxflagSelectBranch PRIVATE vixl::vixl)
  target_link_libraries(ScalarFPUpperElim PRIVATE vixl::vixl)
  target_link_libraries(ScalarOpcodeDispatcherOpt PRIVATE vixl::vixl)
  target_link_libraries(ShldShrdNzcv PRIVATE vixl::vixl)
  target_link_libraries(StringCryptoArm64 PRIVATE vixl::vixl)
  target_link_libraries(SwitchJumpTable PRIVATE vixl::vixl)
  target_link_libraries(TinyLeafInline PRIVATE vixl::vixl)
  target_link_libraries(Vector128FrontendOpt PRIVATE vixl::vixl)
  target_link_libraries(VectorFlagsDispatcherOpt PRIVATE vixl::vixl)
  target_link_libraries(VectorMaskAddressing PRIVATE vixl::vixl)
  target_link_libraries(VectorMemPair PRIVATE vixl::vixl)
  target_link_libraries(VectorOpsArm64Opt PRIVATE vixl::vixl)
  target_link_libraries(VectorOpsConstCmpExtr PRIVATE vixl::vixl)
  target_link_libraries(X87CompareOpt PRIVATE vixl::vixl)
  target_link_libraries(X87F80FastHandlers PRIVATE vixl::vixl)
  target_link_libraries(X87FpuStackOpt PRIVATE vixl::vixl)
  target_link_libraries(X87StackOptCrossBlock PRIVATE vixl::vixl)
endif()
if (ENABLE_VIXL_SIMULATOR)
  target_compile_definitions(AdvSIMDBlendSelectShuf PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AdvSIMDMaskedGather PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AdvSIMDHorizontalF16CDot PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AdvSIMDVPermVTest PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AdvSIMDVecMemBroadcastExtend PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AdvSIMDVectorOps PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AluConversionArm64Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ALUConversionRound2Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(Arm64ECFastLeaves PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(Arm64ECFusedEntry PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(Arm64ECIndirectTrampoline PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AVX128AdvSIMDOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AVX128VectorOpsOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(AVX128VectorRound2Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(BitOpsBTScanPopcntBMI PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(BlockLayout PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(BranchAtomicMiscArm64Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(BranchRepLayoutOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(CmpxchgAndLocalMemFwd32 PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ColdBranchStubs PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(CompactedEFLAGS PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ConstPropAndDeadStoreOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ConversionRoundingOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(CryptoEncryptionArm64Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(DispatcherEmitterOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(DispatcherF80InvalidationOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(DivColdStub PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(FlagsAddressingOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(FpcrRoundingFlagsOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(FrontendIREmitterOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(GPRVectorLaneOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(GatherMaskMovBMI2 PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(HotBlockBranchMove PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(IndirectBranchPIC PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(InlineCalleeExpansion PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(IntMulAddFusion PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(JitLayoutAfpSuspendOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(Lane131X87PartialBfiOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LicmPartialBfiOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LocalMemoryForwarding PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LocalMemoryForwardingCrossClass PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LocalMemoryForwardingDse PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LocalMemoryForwardingOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LoopInvariantHoistBroadcastFP PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LoopLicmUnrollOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LoopUnroll PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LoopUnrollAvxHighOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(LoopUnrollMediumAvx2 PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(MemoryOpsArm64Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(MulImulOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(NarrowAdcSbbRcl PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(PartialRegisterCrossBlockOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(PCMPSTR PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RATiedCoalescing PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RaJitArm64Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RaWindowedMemCtxPair PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ReadOnlyIATDevirt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RepScanOps PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ReadOnlyLICM PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RegAllocLocalMemR3Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RegisterAllocOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RepStringOps PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(RfceAxflagSelectBranch PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ScalarFPUpperElim PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ScalarOpcodeDispatcherOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(ShldShrdNzcv PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(StringCryptoArm64 PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(SwitchJumpTable PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(TinyLeafInline PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(Vector128FrontendOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(VectorFlagsDispatcherOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(VectorMaskAddressing PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(VectorOpsArm64Opt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(VectorOpsConstCmpExtr PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(X87CompareOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(X87F80FastHandlers PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(X87FpuStackOpt PRIVATE VIXL_SIMULATOR=1)
  target_compile_definitions(X87StackOptCrossBlock PRIVATE VIXL_SIMULATOR=1)
endif()

add_custom_target(api_tests
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  USES_TERMINAL
  COMMAND "ctest" "--output-on-failure" "--timeout" "302" ${TEST_JOB_FLAG} "-R" "\.*.APITest")

foreach(API_TEST ${TESTS})
  add_dependencies(api_tests ${API_TEST})
endforeach()
add_dependencies(api_tests CodeCacheLoad DirectSyscallPassthrough DiskCache WorkQueueThread ThunkDBPrefixes VMATracking ProcMaps XkbCompat Socket32SyscallFaults FDSelectSyscallFaults ParkedThreadFork CallRetStackSignal)
