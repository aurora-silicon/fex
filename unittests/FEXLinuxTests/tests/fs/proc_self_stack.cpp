// The kernel has to know where the program's stack, arguments and environment are: /proc/self/stat and /proc/self/environ show them, and a
// title that is longer than the arguments is only complete in /proc/self/cmdline if the environment comes right after them.

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static std::string ReadFile(const char* Path) {
  std::ifstream File(Path, std::ios::binary);
  return {std::istreambuf_iterator<char>(File), {}};
}

// The fields of proc_pid_stat(5) count from 1. The name of the program is the second and can have spaces.
static uint64_t StatField(int Number) {
  const std::string Stat = ReadFile("/proc/self/stat");
  size_t Position = Stat.rfind(')') + 2;
  for (int i = 3; i < Number; ++i) {
    Position = Stat.find(' ', Position) + 1;
  }
  return strtoull(Stat.c_str() + Position, nullptr, 10);
}

TEST_CASE("/proc/self/stat: start of the stack") {
  constexpr uint64_t MaxDistance = 1024 * 1024;
  char Local;
  const uint64_t Here = reinterpret_cast<uintptr_t>(&Local);
  const uint64_t Start = StatField(28);
  CHECK(Start > Here);
  CHECK(Start - Here < MaxDistance);

  // It points to argc, and the pointers to the environment come after it.
  CHECK(Start < reinterpret_cast<uintptr_t>(environ));
  CHECK(StatField(50) == reinterpret_cast<uintptr_t>(environ[0]));
}

constexpr char Title[] = "worker: a title that is longer than the arguments that this program was started with";

// The program that the test starts, with two more variables before the others
TEST_CASE("/proc/self: title and environment", "[.child]") {
  const std::string Environment = ReadFile("/proc/self/environ");
  CHECK(Environment.find(std::string("FIRST=1\0", 8)) != std::string::npos);
  CHECK(Environment.find(std::string("LAST=", 5)) != std::string::npos);

  const std::string Arguments = ReadFile("/proc/self/cmdline");
  CHECK(Arguments == std::string("title\0[.child]\0", 15));

  // Like nginx: the title goes over the arguments and on into the environment.
  char* const Begin = environ[0] - Arguments.size();
  REQUIRE(strcmp(Begin, "title") == 0);
  REQUIRE(Arguments.size() < sizeof(Title));
  REQUIRE(strlen(environ[0]) + strlen(environ[1]) > sizeof(Title));
  environ = nullptr;
  memcpy(Begin, Title, sizeof(Title));
  CHECK(std::string(ReadFile("/proc/self/cmdline").c_str()) == Title);
}

TEST_CASE("/proc/self: start a program") {
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    std::string Last = "LAST=" + std::string(200, 'x');
    char First[] = "FIRST=1";
    std::vector<char*> Environment {First, Last.data()};
    for (char** Variable = environ; *Variable; ++Variable) {
      Environment.push_back(*Variable);
    }
    Environment.push_back(nullptr);
    execle("/proc/self/exe", "title", "[.child]", nullptr, Environment.data());
    _exit(127);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
}
