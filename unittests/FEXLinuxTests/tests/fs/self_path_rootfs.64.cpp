#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// `/proc/self/exe` has to say where the program is, without links, also if the program and the links to it only exist inside
// the RootFS. Programs find their files next to that path: Java's `/usr/bin/java` is a link and needs `../lib/libjli.so`.

// A program without libraries, so that it runs in a RootFS that has nothing else:
//   if (argc > 1) { execve(argv[1], argv + 1, envp); exit(errno); }
//   write(1, buf, readlink("/proc/self/exe", buf, 4096)); exit(0);
constexpr static uint8_t Code[] = {
  0x48, 0x8b, 0x04, 0x24, 0x48, 0x83, 0xf8, 0x01, 0x76, 0x1f, 0x48, 0x8d, 0x74, 0x24, 0x10, 0x48, 0x8d, 0x54, 0xc4, 0x10, 0x48, 0x8b,
  0x3e, 0xb8, 0x3b, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x89, 0xc7, 0xf7, 0xdf, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x81, 0xec,
  0x00, 0x10, 0x00, 0x00, 0xb8, 0x59, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x3d, 0x21, 0x00, 0x00, 0x00, 0x48, 0x89, 0xe6, 0xba, 0x00, 0x10,
  0x00, 0x00, 0x0f, 0x05, 0x89, 0xc2, 0xbf, 0x01, 0x00, 0x00, 0x00, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x31, 0xff, 0xb8, 0xe7,
  0x00, 0x00, 0x00, 0x0f, 0x05, 0x2f, 0x70, 0x72, 0x6f, 0x63, 0x2f, 0x73, 0x65, 0x6c, 0x66, 0x2f, 0x65, 0x78, 0x65, 0x00};

static std::string MakeProgram() {
  constexpr uint64_t Base = 0x40'0000;
  constexpr uint64_t Offset = sizeof(Elf64_Ehdr) + sizeof(Elf64_Phdr);
  Elf64_Ehdr Header {};
  memcpy(Header.e_ident, ELFMAG, SELFMAG);
  Header.e_ident[EI_CLASS] = ELFCLASS64;
  Header.e_ident[EI_DATA] = ELFDATA2LSB;
  Header.e_ident[EI_VERSION] = EV_CURRENT;
  Header.e_type = ET_EXEC;
  Header.e_machine = EM_X86_64;
  Header.e_version = EV_CURRENT;
  Header.e_entry = Base + Offset;
  Header.e_phoff = sizeof(Elf64_Ehdr);
  Header.e_ehsize = sizeof(Elf64_Ehdr);
  Header.e_phentsize = sizeof(Elf64_Phdr);
  Header.e_phnum = 1;

  Elf64_Phdr Segment {};
  Segment.p_type = PT_LOAD;
  Segment.p_flags = PF_R | PF_X;
  Segment.p_vaddr = Segment.p_paddr = Base;
  Segment.p_filesz = Segment.p_memsz = Offset + sizeof(Code);
  Segment.p_align = 0x1000;

  std::string Result;
  Result.append(reinterpret_cast<const char*>(&Header), sizeof(Header));
  Result.append(reinterpret_cast<const char*>(&Segment), sizeof(Segment));
  Result.append(reinterpret_cast<const char*>(Code), sizeof(Code));
  return Result;
}

// Starts a program and returns what it wrote, or "exit <status>" if it failed.
static std::string Run(std::vector<std::string> Args) {
  int Pipe[2];
  REQUIRE(pipe(Pipe) == 0);
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    std::vector<char*> Argv;
    for (auto& Arg : Args) {
      Argv.push_back(Arg.data());
    }
    Argv.push_back(nullptr);
    dup2(Pipe[1], STDOUT_FILENO);
    close(Pipe[0]);
    close(Pipe[1]);
    execv(Argv[0], Argv.data());
    _exit(100);
  }
  close(Pipe[1]);
  std::string Output;
  char Data[4096];
  ssize_t Size;
  while ((Size = read(Pipe[0], Data, sizeof(Data))) > 0 || (Size == -1 && errno == EINTR)) {
    Output.append(Data, Size > 0 ? Size : 0);
  }
  close(Pipe[0]);
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  return Status == 0 ? Output : "exit " + std::to_string(WIFEXITED(Status) ? WEXITSTATUS(Status) : -WTERMSIG(Status));
}

TEST_CASE("self path of a program inside the RootFS") {
  namespace fs = std::filesystem;
  std::string Template = (fs::temp_directory_path() / "fex_self_path.XXXXXX").string();
  REQUIRE(mkdtemp(Template.data()) != nullptr);
  const fs::path Root = fs::canonical(Template);
  const std::string Program = "/fex_self_path/jvm/bin/prog";
  const std::string Real = Root.string() + Program;

  fs::create_directories(Root / "fex_self_path/jvm/bin");
  fs::create_directories(Root / "fex_self_path/bin");
  fs::create_directories(Root / "fex_self_path/etc");
  fs::create_symlink("../jvm/bin/prog", Root / "fex_self_path/bin/relative");
  fs::create_symlink("jvm", Root / "fex_self_path/dir");
  fs::create_symlink("/fex_self_path/etc/absolute", Root / "fex_self_path/bin/absolute");
  fs::create_symlink(Program, Root / "fex_self_path/etc/absolute");
  {
    const auto Data = MakeProgram();
    const int FD = open(Real.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0755);
    REQUIRE(FD != -1);
    REQUIRE(write(FD, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
    REQUIRE(close(FD) == 0);
  }

  // FEX takes this as the root of the programs that start from here, Linux ignores it.
  REQUIRE(setenv("FEX_ROOTFS", Root.c_str(), 1) == 0);

  const std::string Self = Run({Real});
  const bool InRootFS = Self == Program;
  CHECK((InRootFS || Self == Real));

  // From outside, through links
  CHECK(Run({Root.string() + "/fex_self_path/bin/relative"}) == Self);
  CHECK(Run({Root.string() + "/fex_self_path/dir/bin/prog"}) == Self);

  // From a program that is itself in there
  const std::string Prefix = InRootFS ? "" : Root.string();
  CHECK(Run({Real, Prefix + Program}) == Self);
  CHECK(Run({Real, Prefix + "/fex_self_path/bin/relative"}) == Self);
  CHECK(Run({Real, Prefix + "/fex_self_path/dir/bin/prog"}) == Self);
  CHECK(Run({Real, "/proc/self/exe"}) == Self);
  if (InRootFS) {
    CHECK(Run({Real, "/fex_self_path/bin/absolute"}) == Self);
  }

  fs::remove_all(Root);
}
