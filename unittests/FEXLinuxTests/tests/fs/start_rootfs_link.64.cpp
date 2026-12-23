#include <catch2/catch_test_macros.hpp>

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

// `FEX PROGRAM` has to find a program inside the RootFS through links that name their target from the guest's root. Debian has
// many of them: `/usr/bin/java` leads to `/etc/alternatives/java`, and that to `/usr/lib/jvm/java-21-openjdk-amd64/bin/java`.

// A program without libraries, so that it runs in a RootFS that has nothing else:
//   write(1, "rootfs", 6); exit_group(0);
constexpr static uint8_t Code[] = {0xbf, 0x01, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x35, 0x15, 0x00, 0x00, 0x00, 0xba,
                                   0x06, 0x00, 0x00, 0x00, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x31, 0xff,
                                   0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x72, 0x6f, 0x6f, 0x74, 0x66, 0x73};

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

static void MakeFile(const std::filesystem::path& Path, const std::string& Data) {
  std::filesystem::create_directories(Path.parent_path());
  const int FD = open(Path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0755);
  REQUIRE(FD != -1);
  REQUIRE(write(FD, Data.data(), Data.size()) == static_cast<ssize_t>(Data.size()));
  REQUIRE(close(FD) == 0);
}

static void MakeLink(const std::filesystem::path& Path, const std::string& Target) {
  std::filesystem::create_directories(Path.parent_path());
  std::filesystem::create_symlink(Target, Path);
}

static std::string ReadLink(const char* Path) {
  char Data[PATH_MAX];
  const ssize_t Size = readlink(Path, Data, sizeof(Data));
  REQUIRE(Size > 0);
  return std::string(Data, Size);
}

// Starts `Interpreter Program` and returns what it wrote, with "exit <status>" behind it if it failed.
static std::string Run(std::string Interpreter, std::string Program) {
  int Pipe[2];
  REQUIRE(pipe(Pipe) == 0);
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    char* Argv[] = {Interpreter.data(), Program.data(), nullptr};
    dup2(Pipe[1], STDOUT_FILENO);
    close(Pipe[0]);
    close(Pipe[1]);
    execv(Argv[0], Argv);
    _exit(100);
  }
  close(Pipe[1]);
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);

  // The few bytes are in the pipe by now. Don't wait for its end: a FEXServer that FEX started has it open for longer.
  REQUIRE(fcntl(Pipe[0], F_SETFL, O_NONBLOCK) == 0);
  char Data[4096];
  const ssize_t Size = read(Pipe[0], Data, sizeof(Data));
  close(Pipe[0]);
  const std::string Output(Data, Size > 0 ? Size : 0);
  return Status == 0 ? Output : Output + "exit " + std::to_string(WIFEXITED(Status) ? WEXITSTATUS(Status) : -WTERMSIG(Status));
}

TEST_CASE("start a program inside the RootFS through absolute links") {
  // FEX answers for `/proc/self/exe`, but not for other names of the same link. Those lead to FEX itself.
  const std::string Interpreter = ReadLink("/proc/self/./exe");
  if (Interpreter == ReadLink("/proc/self/exe")) {
    SUCCEED("Not running under FEX, so there is no RootFS");
    return;
  }

  namespace fs = std::filesystem;
  std::string Template = (fs::temp_directory_path() / "fex_start_link.XXXXXX").string();
  REQUIRE(mkdtemp(Template.data()) != nullptr);
  const fs::path Dir = fs::canonical(Template);
  const std::string Root = Dir.string() + "/root";
  const std::string Program = MakeProgram();

  // The same layout as in Debian, in a folder that no host has.
  const std::string Guest = "/fex_start_link";
  MakeFile(Root + Guest + "/usr/lib/jvm/java-21/bin/java", Program);
  MakeLink(Root + Guest + "/etc/alternatives/java", Guest + "/usr/lib/jvm/java-21/bin/java");
  MakeLink(Root + Guest + "/usr/bin/java", Guest + "/etc/alternatives/java");
  MakeLink(Root + Guest + "/bin", "usr/bin");

  // A script at the end of such a chain
  MakeFile(Root + Guest + "/usr/share/script", "#!" + Guest + "/usr/bin/java\n");
  MakeLink(Root + Guest + "/etc/alternatives/script", Guest + "/usr/share/script");
  MakeLink(Root + Guest + "/usr/bin/script", Guest + "/etc/alternatives/script");

  // The host has another file where the link leads to: a script for an interpreter that doesn't exist
  const std::string Both = Dir.string() + "/both";
  MakeFile(Root + Both, Program);
  MakeLink(Root + Dir.string() + "/link", Both);
  MakeFile(Both, "#!/fex_start_link/missing\n");

  // FEX takes the RootFS from its FEXServer. A running one has another, so use a separate one with its own lock file.
  REQUIRE(setenv("FEX_ROOTFS", Root.c_str(), 1) == 0);
  REQUIRE(setenv("HOME", Dir.c_str(), 1) == 0);
  REQUIRE(setenv("FEX_SERVERSOCKETPATH", (Dir / "socket").c_str(), 1) == 0);
  REQUIRE(setenv("FEX_APP_DATA_LOCATION", (Dir / "data/").c_str(), 1) == 0);

  CHECK(Run(Interpreter, Guest + "/usr/lib/jvm/java-21/bin/java") == "rootfs");
  CHECK(Run(Interpreter, Guest + "/etc/alternatives/java") == "rootfs");
  CHECK(Run(Interpreter, Guest + "/usr/bin/java") == "rootfs");
  CHECK(Run(Interpreter, Guest + "/bin/java") == "rootfs");
  CHECK(Run(Interpreter, Root + Guest + "/usr/bin/java") == "rootfs");
  CHECK(Run(Interpreter, Guest + "/usr/bin/script") == "rootfs");
  CHECK(Run(Interpreter, Dir.string() + "/link") == "rootfs");

  // Still an error
  CHECK(Run(Interpreter, Guest + "/usr/bin/missing") != "rootfs");

  std::error_code Error;
  fs::remove_all(Dir, Error);
}
