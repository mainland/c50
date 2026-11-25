/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
// Replaces operator new in the command-line program so that a test can fail
// the Nth allocation that `main` makes. C50_FAIL_NEW names N. C50_COUNT_FILE
// names a file that receives the number of allocations that `main` made, which
// bounds N. The link wraps `main`, so that allocations before it, which no
// handler can catch, are neither counted nor failed.
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {

unsigned long calls = 0;
unsigned long fail_at = 0;
bool armed = false;

struct count_report {
    ~count_report()
    {
        const char *path = std::getenv("C50_COUNT_FILE");
        if (!path) return;
        if (std::FILE *file = std::fopen(path, "w")) {
            std::fprintf(file, "%lu\n", calls);
            std::fclose(file);
        }
    }
} report;

}  // namespace

extern "C" int __real_main(int, char **);

extern "C" int __wrap_main(int argc, char **argv)
{
    const char *text = std::getenv("C50_FAIL_NEW");
    fail_at = text ? std::strtoul(text, nullptr, 10) : 0;
    armed = true;
    const int status = __real_main(argc, argv);
    armed = false;
    return status;
}

void *operator new(std::size_t size)
{
    if (armed && ++calls == fail_at) throw std::bad_alloc();
    if (void *pointer = std::malloc(size ? size : 1)) return pointer;
    throw std::bad_alloc();
}

void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void *pointer, std::size_t) noexcept { std::free(pointer); }
