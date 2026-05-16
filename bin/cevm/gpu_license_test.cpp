// Copyright (C) 2026, Lux Partners Limited. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// gpu_license_test — exercises the commercial license gate on cevm's GPU
// state backends. CPU paths stay unrestricted; Metal and CUDA paths
// require a valid Lux license with the "gpu" scope at runtime.
//
// Driven via child-process self-invocation so each scenario sees a clean
// environment. Run modes (selected by argv[1]):
//
//   --child-cpu              — exit(0) after constructing CPU backend
//   --child-metal            — construct Metal backend (fail-closed)
//   --child-metal-fallback   — auto-probe path on Apple Silicon
//
// argv[0] is re-used as the child binary. Parent (no --child-*) runs four
// scenarios and prints PASS/FAIL.
//
// The four scenarios cover:
//   1. CEVM_BACKEND=cpu  + no LUX_LICENSE                      → exit 0
//   2. CEVM_BACKEND=metal + no LUX_LICENSE                     → exit 1
//   3. CEVM_BACKEND=metal + valid LUX_LICENSE w/ gpu scope     → exit 0
//   4. CEVM_BACKEND=metal + valid LUX_LICENSE *without* gpu    → exit 1
//
// Scenarios 3 + 4 require a dev-key-signed token. We generate them in-
// process by shelling out to lux-license (sibling cmd at
// ~/work/lux/license/cmd/lux-license) with --dev. lux-license must be
// built and on PATH (the test build wires this via CMake).

#include "state_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

// File-scope so child mode dispatch in main() and run_child() share it.
static const char* g_self_path = nullptr;

namespace
{

int run_child(const std::string& mode)
{
    pid_t pid = fork();
    if (pid < 0)
    {
        perror("fork");
        return -1;
    }
    if (pid == 0)
    {
        execl(g_self_path, g_self_path, mode.c_str(), nullptr);
        perror("execl");
        std::_Exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0)
    {
        perror("waitpid");
        return -1;
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

// Issue a dev-key-signed token via the lux-license CLI. Returns the
// base64-encoded token or empty string on failure. The CLI lives at
// LUX_LICENSE_CLI (set by CMake) or in PATH.
std::string issue_dev_token(const std::vector<std::string>& scopes)
{
    const char* cli = std::getenv("LUX_LICENSE_CLI");
    if (cli == nullptr || *cli == '\0') cli = "lux-license";

    std::string scope_csv;
    for (size_t i = 0; i < scopes.size(); ++i)
    {
        if (i > 0) scope_csv += ",";
        scope_csv += scopes[i];
    }

    int fds[2];
    if (pipe(fds) != 0) return "";
    pid_t pid = fork();
    if (pid < 0)
    {
        close(fds[0]);
        close(fds[1]);
        return "";
    }
    if (pid == 0)
    {
        close(fds[0]);
        dup2(fds[1], STDOUT_FILENO);
        close(fds[1]);
        execlp(cli, cli, "issue", "--dev", "--customer", "test",
            "--scope", scope_csv.c_str(), "--out", "-", nullptr);
        perror("execlp lux-license");
        std::_Exit(127);
    }
    close(fds[1]);
    std::string out;
    char buf[1024];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0)
        out.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return "";
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r'))
        out.pop_back();
    return out;
}

}  // namespace

int main(int argc, char** argv)
{
    g_self_path = argv[0];

    // Child modes — execute the BackendFactory call and exit. The factory
    // either constructs a backend (return 0) or calls std::exit(1) inside
    // the license gate. No assertions needed; the exit code is the result.
    if (argc >= 2 && std::strcmp(argv[1], "--child-cpu") == 0)
    {
        auto b = cevm::state::BackendFactory::create();
        return (b && b->kind() == cevm::state::Backend::Cpu) ? 0 : 2;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--child-metal") == 0)
    {
        auto b = cevm::state::BackendFactory::create();
        return (b && b->kind() == cevm::state::Backend::Metal) ? 0 : 2;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--child-metal-fallback") == 0)
    {
        // Auto-probe path: preferred=Cpu, no env. Should pick GPU iff
        // license entitles, otherwise CPU.
        auto b = cevm::state::BackendFactory::create();
        if (b == nullptr) return 2;
        return (b->kind() == cevm::state::Backend::Cpu) ? 10
             : (b->kind() == cevm::state::Backend::Metal) ? 11
             : (b->kind() == cevm::state::Backend::Cuda) ? 12
             : 13;
    }

    // Parent — run the four scenarios.
    int failures = 0;
    auto check = [&](const char* name, int got, int want)
    {
        const bool ok = (got == want);
        std::fprintf(stderr, "[%s] %s (exit=%d want=%d)\n",
            ok ? "PASS" : "FAIL", name, got, want);
        if (!ok) ++failures;
    };

    // 1. CEVM_BACKEND=cpu, no LUX_LICENSE → exit 0
    unsetenv("LUX_LICENSE");
    unsetenv("LUX_LICENSE_FILE");
    setenv("CEVM_BACKEND", "cpu", 1);
    check("scenario-1: CEVM_BACKEND=cpu + no license",
        run_child("--child-cpu"), 0);

    // 2. CEVM_BACKEND=metal, no LUX_LICENSE → exit 1
    unsetenv("LUX_LICENSE");
    unsetenv("LUX_LICENSE_FILE");
    setenv("CEVM_BACKEND", "metal", 1);
    check("scenario-2: CEVM_BACKEND=metal + no license",
        run_child("--child-metal"), 1);

    // 3. CEVM_BACKEND=metal + dev token w/ gpu scope → exit 0
    {
        const std::string token = issue_dev_token({"gpu"});
        if (token.empty())
        {
            std::fprintf(stderr, "[SKIP] scenario-3: could not issue dev token (lux-license CLI missing?)\n");
        }
        else
        {
            setenv("LUX_LICENSE", token.c_str(), 1);
            setenv("CEVM_BACKEND", "metal", 1);
            // On hosts without a working Metal device the backend creation
            // path will std::abort() with a clear message — that's
            // orthogonal to the license check. Treat 0 as PASS and signal
            // anything else as a separate failure mode.
            check("scenario-3: CEVM_BACKEND=metal + dev token (scope=gpu)",
                run_child("--child-metal"), 0);
        }
    }

    // 4. CEVM_BACKEND=metal + dev token *without* gpu scope → exit 1
    {
        const std::string token = issue_dev_token({"dex"});
        if (token.empty())
        {
            std::fprintf(stderr, "[SKIP] scenario-4: could not issue dev token (lux-license CLI missing?)\n");
        }
        else
        {
            setenv("LUX_LICENSE", token.c_str(), 1);
            setenv("CEVM_BACKEND", "metal", 1);
            check("scenario-4: CEVM_BACKEND=metal + dev token (scope=dex)",
                run_child("--child-metal"), 1);
        }
    }

    if (failures == 0)
    {
        std::fprintf(stderr, "\nAll license-gate scenarios PASS.\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d license-gate scenario(s) FAILED.\n", failures);
    return 1;
}
