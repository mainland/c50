/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#include <string>

#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"

using namespace c50::core;

static void Usage(void)
{
    fprintf(stderr, "Usage: prediction-probe <filestem> <tree|rules>\n");
}

/* Read the whole file with extension Extension into text. Return false if it
   cannot be opened. */
static bool read_file(c50_context *Context, const char *Extension,
                      std::string &text)
{
    FILE *F = GetFile(Context, Extension, "rb");
    char block[4096];
    size_t count;

    if ( ! F ) return false;
    while ( (count = fread(block, 1, sizeof(block), F)) > 0 )
    {
        text.append(block, count);
    }
    fclose(F);
    return true;
}

static void predict(c50_context *Context, void *arguments)
{
    char **argv = static_cast<char **>(arguments);
    FILE *F;
    c50_input NamesInput, ModelInput, CostsInput;
    std::string ModelText, CostsText;
    ClassNo Actual, Predicted, c;
    CaseNo i;
    const char *Extension;
    Context->io.output = stderr;
    Context->io.file_stem = argv[1];
    Context->options.rules = ! strcmp(argv[2], "rules");
    Extension = ( Context->options.rules ? ".rules" : ".tree" );

    c50_file NamesFile(GetFile(Context, ".names", "r"));
    if ( ! NamesFile ) Error(Context, NOFILE, "", "");
    c50_input_init_file(&NamesInput, NamesFile.get(), Context);
    GetNames(Context, &NamesInput);
    NamesFile.reset();

    Context->cases.some_missing = c50_make_vector<unsigned char>(Context, Context->schema.max_attribute+1);
    Context->cases.some_not_applicable = c50_make_vector<unsigned char>(Context, Context->schema.max_attribute+1);

    /*  The model reads from memory, as the library does.  The costs file
	is optional because a model that does not declare costs ignores it.  */

    if ( ! read_file(Context, Extension, ModelText) )
    {
	Error(Context, NOFILE, Context->io.file_name.c_str(), "");
    }
    c50_input_init_memory(&ModelInput, ModelText.data(), ModelText.size());
    const bool HaveCosts = read_file(Context, ".costs", CostsText);
    c50_input_init_memory(&CostsInput, CostsText.data(), CostsText.size());
    ReadHeaderMemory(Context, &ModelInput, HaveCosts ? &CostsInput : NULL);
    Context->trees.max_tree = Context->options.trials-1;

    if ( Context->options.rules )
    {
        Context->rules.sets = c50_make_vector<c50_ruleset_owner>(
            Context, Context->options.trials+1);
        ForEach(Context->trees.trial, 0, Context->options.trials-1)
        {
            c50_ruleset_slot Read;
            InRulesAt(Context, &ModelInput, Read.get());
            Context->rules.sets[Context->trees.trial] = Read.take();
        }
        Context->most_specific_rules = c50_make_vector<CRule>(
            Context, static_cast<size_t>(Context->schema.max_class) + 1);
    }
    else
    {
        Context->trees.pruned = c50_make_vector<c50_tree_owner>(
            Context, Context->options.trials+1);
        ForEach(Context->trees.trial, 0, Context->options.trials-1)
        {
            c50_tree_slot Read;
            InTreeAt(Context, &ModelInput, Read.get());
            Context->trees.pruned[Context->trees.trial] = Read.take();
        }
    }

    Context->default_class =
        ( Context->options.rules ? Context->rules.sets[0]->SDefault : Context->trees.pruned[0]->Leaf );
    Context->class_sum = c50_make_vector<float>(
        Context, static_cast<size_t>(Context->schema.max_class) + 1);
    Context->votes = c50_make_vector<float>(
        Context, static_cast<size_t>(Context->schema.max_class) + 1);
    Context->trial_predictions = c50_make_vector<ClassNo>(
        Context, static_cast<size_t>(Context->options.trials));

    if ( ! (F = GetFile(Context, ".test", "r")) ) Error(Context, NOFILE, "", "");
    GetData(Context, c50_file(F), false, false);

    printf("case,actual,predicted,confidence");
    ForEach(c, 1, Context->schema.max_class)
    {
        printf(",score(%s)", Context->schema.class_name(c));
    }
    putchar('\n');

    ForEach(i, 0, Context->cases.max_case)
    {
        Actual = Class(Context->cases.records[i]);
        Predicted = Classify(Context, Context->cases.records[i]);
        printf("%d,%s,%s,%.7g", i+1, Context->schema.class_name(Actual),
               Context->schema.class_name(Predicted), Context->confidence);
        ForEach(c, 1, Context->schema.max_class)
        {
            printf(",%.7g", Context->class_sum[c]);
        }
        putchar('\n');
    }


}

int main(int argc, char **argv)
{
    if (argc != 3 || (strcmp(argv[2], "tree") && strcmp(argv[2], "rules"))) {
        Usage();
        return 1;
    }
    auto context = c50_make_context();
    try {
        c50_run_operation(context.get(), predict,
                          [](c50_context *state, void *) { Cleanup(state); }, argv);
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}
