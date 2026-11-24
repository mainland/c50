/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_FILE_H
#define C50_FILE_H

#include <stdio.h>

#include <utility>

namespace c50::core {

/* The sole owner of an open stdio file, or of none. The destructor closes the
   file on every exit, including an exception that unwinds the scope that holds
   the owner. A file cannot be copied. Passing an owner by value moves the file
   into the callee, which then closes it. The owner does not report a close
   error. Use it for files that were only read, and for a file whose write and
   close errors the program ignores, such as the progress file. */
class c50_file
{
public:
    c50_file() = default;

    /* Take ownership of file, which may be null. */
    explicit c50_file(FILE *file) : file_(file) {}

    c50_file(const c50_file &) = delete;
    c50_file &operator=(const c50_file &) = delete;

    c50_file(c50_file &&other) noexcept
        : file_(std::exchange(other.file_, nullptr)) {}

    c50_file &operator=(c50_file &&other) noexcept
    {
        if ( this != &other ) reset(std::exchange(other.file_, nullptr));
        return *this;
    }

    ~c50_file() { reset(); }

    /* The open file, or null. The owner keeps ownership. */
    FILE *get() const { return file_; }

    explicit operator bool() const { return file_ != nullptr; }

    /* Close the current file and take ownership of file, which may be null. */
    void reset(FILE *file = nullptr) noexcept
    {
        if ( file_ ) fclose(file_);
        file_ = file;
    }

private:
    FILE *file_ = nullptr;
};

}  // namespace c50::core

#endif
