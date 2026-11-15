/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c50_output.h"

using namespace c50::core;

static int CheckAutomaticCleanup(void)
{
    c50_output output;

    c50_output_init_memory(&output);
    return c50_output_printf(&output, "%s", "owned") == 5 ? 0 : 1;
}

static int CheckEmptyMemory(c50_output *output)
{
    size_t size = 1;
    unsigned char *data = c50_output_take_memory(output, &size);
    const bool terminated = data && size == 0 && data[0] == '\0';
    free(data);
    if ( ! terminated )
    {
        fputs("empty memory output is not NUL-terminated\n", stderr);
        return 1;
    }
    return 0;
}

int main(void)
{
    static const char expected[] = "value=42\nxxxxxxxxxxxxxxxx";
    c50_output output;
    unsigned char *data;
    size_t size;
    FILE *file;
    char buffer[16];

    if ( c50_output_putc('x', &output) != 'x' ) return 1;
    // Model reserved storage whose terminator has not been set.
    output.size = 0;
    if ( CheckEmptyMemory(&output) ) return 1;

    c50_output_init_memory(&output);
    if ( CheckEmptyMemory(&output) ) return 1;
    if ( c50_output_printf(&output, "value=%d\n", 42) != 9 ) return 1;
    if ( c50_output_printf(&output, "%s", "xxxxxxxxxxxxxxxx") != 16 ) return 1;
    data = c50_output_take_memory(&output, &size);
    if ( ! data || size != sizeof(expected) - 1 ) return 1;
    if ( memcmp(data, expected, sizeof(expected)) ) return 1;
    free(data);
    if ( CheckEmptyMemory(&output) ) return 1;
    if ( c50_output_close(&output) ) return 1;

    file = tmpfile();
    if ( ! file ) return 1;
    c50_output_init_file(&output, file, 0);
    if ( c50_output_printf(&output, "%s", "file") != 4 ) return 1;
    if ( c50_output_putc('\n', &output) != '\n' ) return 1;
    if ( c50_output_close(&output) ) return 1;
    rewind(file);
    if ( ! fgets(buffer, sizeof(buffer), file) ) return 1;
    if ( strcmp(buffer, "file\n") ) return 1;
    fclose(file);

    return CheckAutomaticCleanup();
}
