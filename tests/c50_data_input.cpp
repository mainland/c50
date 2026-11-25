/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <climits>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#endif

#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"

using namespace c50::core;

/* The exit status of a test that did not run. CTest reports it as skipped. */
static const int skipped = 77;

#ifdef __linux__
/* The number of open descriptors, or -1 where the process cannot list them. */
static int open_descriptors()
{
    DIR *directory = opendir("/proc/self/fd");
    int count = 0;

    if ( ! directory ) return -1;
    while ( readdir(directory) ) ++count;
    closedir(directory);
    return count;
}

/* A file handed to the data reader is closed when the reader fails. Reading a
   directory fails with EISDIR on Linux. Return skipped where that does not
   fail or the open descriptors cannot be counted, 1 if a descriptor leaks, and
   0 otherwise. */
static int check_failed_read_closes_file(c50_context *context)
{
    char byte;
    FILE *file = fopen(".", "rb");
    int before = open_descriptors();
    int after = -1;
    bool failed = false;

    if ( before < 0 || ! file )
    {
        if ( file ) fclose(file);
        return skipped;
    }
    if ( fread(&byte, 1, 1, file) || ! ferror(file) )
    {
        fclose(file);
        return skipped;
    }
    clearerr(file);
    fclose(file);

    before = open_descriptors();
    file = fopen(".", "rb");
    if ( ! file ) return 1;
    try
    {
        GetData(context, c50_file(file), false, false);
    }
    catch ( const c50::exception &error )
    {
        failed = error.code() == c50::error_code::io_error;
    }
    after = open_descriptors();
    if ( ! failed ) return 1;
    return after != before ? 1 : 0;
}
#endif

/* Read data from text into context, as the file reader does. */
static void read_cases(c50_context *context, const std::string &text,
                       Boolean train)
{
    c50_input input;

    c50_input_init_memory(&input, text.data(), text.size());
    GetDataInput(context, &input, train, false);
}

static int check_sample_records(c50_context *context)
{
    std::string plain, blank_lines, crlf, escaped;
    for ( int row = 0; row < 24; ++row )
    {
        const std::string fields =
            "row" + std::to_string(row) + ", " + std::to_string(row) + ", 1, ";
        const std::string label = row % 2 ? "high" : "low";
        plain += fields + label + "\n";
        blank_lines += fields + label + " | record\n \t\n| comment\n";
        crlf += fields + label + " | record\r\n \t\r\n| comment\r\n";
        escaped += fields + (row % 2 ? "\\h\\i\\g\\h" : "\\l\\o\\w");
        if ( row != 23 ) escaped += "\n";
    }

    context->options.sample_fraction = 0.5;
    context->io.random_initial_seed = 17;
    std::vector<std::string> selected;
    for ( const std::string *text : {&plain, &blank_lines, &crlf, &escaped} )
    {
        FreeData(context);
        read_cases(context, *text, true);
        if ( context->sample_from != 24 || context->cases.max_case != 11 )
            return 1;

        std::vector<std::string> labels;
        for ( CaseNo row = 0; row <= context->cases.max_case; ++row )
            labels.emplace_back(CaseLabel(context, row));

        if ( text == &plain ) selected = std::move(labels);
        else if ( labels != selected ) return 1;
    }

    context->options.sample_fraction = 0;
    return 0;
}

/* Cases keep their layout: the weight sits just before the record, new
   storage is zero, and a discarded case gives its slot to the next one.
   Cases read later are appended, and more cases than one block holds fill
   a second block without moving the first. Freeing the data empties the
   context and the next read starts afresh. Names have the attributes
   label, signal, and weight, so that records are four values wide. */
static int check_case_storage(c50_context *context)
{
    FreeData(context);
    if ( context->cases.max_case != -1 || ! context->cases.records.empty() ||
         ! context->cases.memory_blocks.empty() ||
         ! context->ignored_values.empty() ) return 1;

    /*  Storage is zero before a case is filled in  */

    DataRec fresh = NewCase(context);
    const int width = context->schema.max_attribute + 2;
    for ( int i = -1; i < width - 1; i++ )
    {
        if ( fresh[i]._discr_val != 0 || fresh[i]._cont_val != 0 ) return 1;
    }
    DataRec second = NewCase(context);
    if ( second != fresh + width ) return 1;
    FreeLastCase(context, second);
    if ( NewCase(context) != second ) return 1;
    FreeLastCase(context, second);
    FreeLastCase(context, fresh);
    if ( NewCase(context) != fresh ) return 1;
    FreeLastCase(context, fresh);

    /*  A case of unknown class is discarded, and the weight slot before a
	record is its own  */

    read_cases(context,
               "a, 1, 3, low\nb, 2, 5, ?\nc, 3, 7, high\n", true);
    if ( context->cases.max_case != 1 ) return 1;
    if ( Weight(context->cases.records[0]) != 0 ||
         Weight(context->cases.records[1]) != 0 ) return 1;
    Weight(context->cases.records[1]) = 7;
    if ( CVal(context->cases.records[0], 3) != 3 ||
         Class(context->cases.records[0]) != 1 ) return 1;
    if ( CVal(context->cases.records[1], 2) != 3 ||
         Class(context->cases.records[1]) != 2 ) return 1;
    if ( context->cases.records[1] !=
         context->cases.records[0] + width ) return 1;
    if ( strcmp(CaseLabel(context, 1), "c") ) return 1;
    DataRec first = context->cases.records[0];

    /*  Later cases are appended  */

    read_cases(context, "d, 4, 9, low\n", false);
    if ( context->cases.max_case != 2 || context->cases.records[0] != first ||
         Weight(context->cases.records[1]) != 7 ||
         strcmp(CaseLabel(context, 2), "d") ) return 1;

    /*  Training data replace the cases, in more than one block  */

    std::string many;
    for ( int i = 0; i < 8300; i++ )
    {
        many += "x, " + std::to_string(i) + ", 1, low\n";
    }
    read_cases(context, many, true);
    if ( context->cases.max_case != 8299 ||
         context->cases.memory_blocks.size() != 2 ) return 1;
    for ( int i = 0; i < 8300; i++ )
    {
        if ( CVal(context->cases.records[i], 2) != i ||
             Weight(context->cases.records[i]) != 0 ) return 1;
    }
    if ( context->cases.memory_blocks[0].allocated !=
         context->cases.block_size ) return 1;

    FreeData(context);
    return context->cases.max_case != -1 ||
           ! context->cases.records.empty() ||
           ! context->cases.memory_blocks.empty();
}

int main(int argc, char *argv[])
{
    /* The descriptor check is its own test, so that CTest can report it as
       skipped without hiding the checks that run everywhere. */
    if ( argc == 2 && ! strcmp(argv[1], "descriptors") )
    {
#ifdef __linux__
        auto descriptor_owner = c50_make_context();
        return check_failed_read_closes_file(descriptor_owner.get());
#else
        return skipped;
#endif
    }

    static const char names[] =
        "low, high.\n\n"
        "identifier: label.\n"
        "signal: continuous.\n"
        "case weight: continuous.\n";
    static const char data[] =
        "first, 0.25, 2, low\n"
        "second, 1.5, 4, high\n";
    static const char trailing_comment[] =
        "0.25, low\n"
        "| trailing comment";
    c50_input names_input, data_input, comment_input;
    auto owner = c50_make_context();
    c50_context *context = owner.get();

    c50_input_init_memory(&names_input, names, sizeof(names) - 1);
    GetNames(context, &names_input);
    if ( context->schema.class_attribute != 0 ||
         context->schema.case_weight_attribute != 3 ) return 1;

    c50_input_init_memory(&data_input, data, sizeof(data) - 1);
    if ( CountDataInput(context, &data_input) != 2 ) return 1;
    if ( data_input.next != data_input.data ) return 1;

    c50_input_init_memory(&comment_input, trailing_comment,
                          sizeof(trailing_comment) - 1);
    if ( CountDataInput(context, &comment_input) != 1 ) return 1;
    if ( comment_input.next != comment_input.data ) return 1;

    GetDataInput(context, &data_input, false, false);
    if ( context->cases.max_case != 1 ) return 1;
    if ( CVal(context->cases.records[0], 2) != 0.25 || Class(context->cases.records[0]) != 1 ) return 1;
    if ( CVal(context->cases.records[1], 2) != 1.5 || Class(context->cases.records[1]) != 2 ) return 1;
    if ( strcmp(CaseLabel(context, 0), "first") ) return 1;
    if ( strcmp(CaseLabel(context, 1), "second") ) return 1;
    SetAvCWt(context);
    if ( context->average_case_weight != 3 ) return 1;

    // The line counter holds more than INT_MAX lines, and a diagnostic prints
    // the line number that the counter holds.
    static const char two_lines[] = "first\nsecond\n";
    c50_input line_input;
    c50_input_init_memory(&line_input, two_lines, sizeof(two_lines) - 1);
    context->io.line_number = INT_MAX;
    if ( InChar(context, &line_input) != 'f' ) return 1;
    if ( context->io.line_number != 2147483648LL ) return 1;
    context->error.reset();
    Error(context, UNKNOWNATT, "missing", Nil);
    if ( context->error_message.find("line 2147483648 of ") != 0 ) return 1;

    /*  The line check above leaves a partly read line, which the data reader
	would take as the start of its input. Discard it, as the names reader
	does before it reads.  */

    context->line_buffer.clear();
    context->line_buffer_position = 0;
    context->error.reset();
    if ( check_case_storage(context) || check_sample_records(context) ) return 1;

    Cleanup(context);

    return 0;
}
