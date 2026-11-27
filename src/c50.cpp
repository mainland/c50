/*************************************************************************/
/*									 */
/*  Copyright 2010 Rulequest Research Pty Ltd.				 */
/*									 */
/*  This file is part of C5.0 GPL Edition, a single-threaded version	 */
/*  of C5.0 release 2.07.						 */
/*									 */
/*  C5.0 GPL Edition is free software: you can redistribute it and/or	 */
/*  modify it under the terms of the GNU General Public License as	 */
/*  published by the Free Software Foundation, either version 3 of the	 */
/*  License, or (at your option) any later version.			 */
/*									 */
/*  C5.0 GPL Edition is distributed in the hope that it will be useful,	 */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of	 */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU	 */
/*  General Public License for more details.				 */
/*									 */
/*  You should have received a copy of the GNU General Public License	 */
/*  (gpl.txt) along with C5.0 GPL Edition.  If not, see 		 */
/*									 */
/*      <http://www.gnu.org/licenses/>.					 */
/*									 */
/*************************************************************************/
/* Modifications Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Modified 2026 by Geoffrey Mainland: native C++ library integration. */



/*************************************************************************/
/*									 */
/*	Main routine, C5.0						 */
/*	------------------						 */
/*									 */
/*************************************************************************/


#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"
#include "c50_limits.h"
#include <signal.h>

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <string>
#include <system_error>
#include <type_traits>

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

using namespace c50::core;

// The command line reduces a seed to the sampling seeds by masking, which is
// exact only when their number is a power of two.
static_assert((seed_count & (seed_count - 1)) == 0,
              "the seed mask needs a power of two");
static const int SeedMask = static_cast<int>(max_seed);

// A value that is not a number at all, or that has trailing text, ends the
// option list as an unrecognized option, as in Release 2.07. Empty text is the
// number 0, because Release 2.07 only tests the end pointer that strtod and
// strtol leave on the terminating null. A number that overflows its type or is
// not finite reports the same "illegal value" diagnostic as a number outside
// the option's range. A number that underflows is its rounded value.
enum class OptionValue { Valid, Malformed, OutOfRange };


namespace
{

// Release 2.07 prints with %g, which keeps six digits. An integer option's
// bounds and value need up to ten digits to differ, as -I 2147483648 does.

void IllegalValue(c50_context *Context, double Value, double Low, double High,
                  bool Integer)
{
    if ( Integer )
    {
        c50_diagnostic_printf(Context->io.output,
                              "\t** illegal value %.10g -- "
                              "should be between %.10g and %.10g\n",
                              Value, Low, High);
    }
    else
    {
        c50_diagnostic_printf(Context->io.output,
                              TX_IllegalValue(Value, Low, High));
    }
    C50Exit(Context, 1);
}

OptionValue ParseOption(const char *Text, float &Value, double &Shown)
{
    char *End;
    errno = 0;
    const double Parsed = strtod(Text, &End);
    if ( *End ) return OptionValue::Malformed;
    Shown = Parsed;

    // ERANGE with a result no larger than the smallest normal double is
    // underflow, which leaves a zero or subnormal value that is not an error.

    if ( ( errno == ERANGE &&
           std::fabs(Parsed) > std::numeric_limits<double>::min() ) ||
         ! isfinite(Parsed) ||
         Parsed < -std::numeric_limits<float>::max() ||
         Parsed > std::numeric_limits<float>::max() )
    {
        return OptionValue::OutOfRange;
    }
    Value = static_cast<float>(Parsed);
    return OptionValue::Valid;
}

OptionValue ParseOption(const char *Text, int &Value, double &Shown)
{
    char *End;
    errno = 0;
    const long Parsed = strtol(Text, &End, 10);
    if ( *End ) return OptionValue::Malformed;
    Shown = static_cast<double>(Parsed);
    if ( errno == ERANGE ||
         Parsed < std::numeric_limits<int>::min() ||
         Parsed > std::numeric_limits<int>::max() )
    {
        // An overflowing value reports its own magnitude.
        if ( errno == ERANGE ) Shown = strtod(Text, nullptr);
        return OptionValue::OutOfRange;
    }
    Value = static_cast<int>(Parsed);
    return OptionValue::Valid;
}

// Reads the value of the current option into V. Returns false for a value that
// is malformed, which ends the option list as an unrecognized option, and does
// not return for a value outside the range printed in the diagnostic.

template <typename T>
bool SetOption(c50_context *Context, T &V, double Low, double High)
{
    double Shown;
    const OptionValue Status = ParseOption(Context->io.option_argument, V, Shown);

    if ( Status == OptionValue::Malformed ) return false;
    if ( Status == OptionValue::OutOfRange )
    {
        IllegalValue(Context, Shown, Low, High, std::is_integral<T>::value);
    }
    return true;
}

struct cli_arguments
{
    int argc;
    char **argv;
};

enum class InputPresence { Optional, Required };

// Only a missing optional file is absent. A failed open of a supplied test or
// costs file must not silently change the cases or the trained classifier.
c50_file OpenInput(c50_context *Context, const char *Extension,
                   InputPresence Presence)
{
    errno = 0;
    c50_file File(GetFile(Context, Extension, "r"));
    const int OpenError = errno;
    bool Absent = false;
    if ( ! File && OpenError == ENOENT &&
         Presence == InputPresence::Optional )
    {
        std::error_code StatusError;
        const auto Status = std::filesystem::symlink_status(
            Context->io.file_name, StatusError);
        Absent = Status.type() == std::filesystem::file_type::not_found &&
                 (! StatusError ||
                  StatusError == std::errc::no_such_file_or_directory);
    }
    if ( ! File && ! Absent )
    {
        const std::string Reason = ": " + std::string(
            OpenError ? std::strerror(OpenError) : "open error");
        Error(Context, NOFILE, "", Reason.c_str());
    }
    return File;
}

void Run(c50_context *Context, void *UserData)
/*   ---  */
{
    cli_arguments	*Arguments = static_cast<cli_arguments *>(UserData);
    int			Argc = Arguments->argc;
    char			**Argv = Arguments->argv;
    int			o;
    Boolean		FirstTime=true, ArgOK;
    double		StartTime;
    c50_file		F;
    c50_input		NamesInput;
    CaseNo		SaveMaxCase;
    Attribute		Att;

#if !defined(_WIN32)
    struct rlimit RL;

    /*  Make sure there is a largish runtime stack  */

    getrlimit(RLIMIT_STACK, &RL);

    RL.rlim_cur = Max(RL.rlim_cur, 20 * 1024 * 1024);

    if ( RL.rlim_max > 0 )	/* -1 if unlimited */
    {
	RL.rlim_cur = Min(RL.rlim_max, RL.rlim_cur);
    }

    setrlimit(RLIMIT_STACK, &RL);
#endif


    Context->io.random_initial_seed = time(0) & SeedMask;

    PrintHeader(Context, "");

    /*  Process options  */

    while ( (o = ProcessOption(Context, Argc, Argv, "f+bpv+t+sm+c+S+I+ru+egX+wh")) )
    {
	if ( FirstTime )
	{
	    c50_diagnostic_printf(Context->io.output, T_OptHeader);
	    FirstTime = false;
	}

	ArgOK = false;

	switch (o)
	{
	case 'f':   Context->io.file_stem = Context->io.option_argument;
		    c50_diagnostic_printf(Context->io.output, T_OptApplication, Context->io.file_stem);
		    ArgOK = true;
		    break;
	case 'b':   Context->options.boosting = true;
		    c50_diagnostic_printf(Context->io.output, T_OptBoost);
		    if ( Context->options.trials == 1 ) Context->options.trials = 10;
		    ArgOK = true;
		    break;
	case 'p':   Context->options.probabilistic_thresholds = true;
		    c50_diagnostic_printf(Context->io.output, T_OptProbThresh);
		    ArgOK = true;
		    break;
#ifdef VerbOpt
	case 'v':   if ( ! SetOption(Context, Context->options.verbosity, INT_MIN, INT_MAX) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, "\tVerbosity level %d\n", Context->options.verbosity);
		    break;
#endif
	case 't':   if ( ! SetOption(Context, Context->options.trials, 3, max_trials) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptTrials, Context->options.trials);
		    Check(Context, Context->options.trials, 3, max_trials);
		    Context->options.boosting = true;
		    break;
	case 's':   Context->options.subset_splits = true;
		    c50_diagnostic_printf(Context->io.output, T_OptSubsets);
		    ArgOK = true;
		    break;
	case 'm':   if ( ! SetOption(Context, Context->options.minimum_cases, min_minimum_cases, max_minimum_cases) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptMinCases, Context->options.minimum_cases);
		    Check(Context, Context->options.minimum_cases, min_minimum_cases, max_minimum_cases);
		    break;
	case 'c':   if ( ! SetOption(Context, Context->options.confidence_factor, 0, max_confidence_factor * 100) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptCF, Context->options.confidence_factor);
		    Check(Context, Context->options.confidence_factor, 0, max_confidence_factor * 100);
		    Context->options.confidence_factor /= 100;
		    break;
	case 'r':   Context->options.rules = true;
		    c50_diagnostic_printf(Context->io.output, T_OptRules);
		    ArgOK = true;
		    break;
	case 'S':   if ( ! SetOption(Context, Context->options.sample_fraction, 0.1, max_sample_fraction * 100) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptSampling, Context->options.sample_fraction);
		    Check(Context, Context->options.sample_fraction, 0.1, max_sample_fraction * 100);
		    Context->options.sample_fraction /= 100;
		    break;
	case 'I':   if ( ! SetOption(Context, Context->io.random_initial_seed, INT_MIN, INT_MAX) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptSeed, Context->io.random_initial_seed);
		    Context->io.random_initial_seed = Context->io.random_initial_seed & SeedMask;
		    break;
	case 'u':   if ( ! SetOption(Context, Context->options.utility_bands, 2, 10000) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptUtility, Context->options.utility_bands);
		    Check(Context, Context->options.utility_bands, 2, 10000);
		    Context->options.rules = true;
		    break;
	case 'e':   Context->options.ignore_costs = true;
		    c50_diagnostic_printf(Context->io.output, T_OptNoCosts);
		    ArgOK = true;
		    break;
	case 'w':   Context->options.winnow = true;
		    c50_diagnostic_printf(Context->io.output, T_OptWinnow);
		    ArgOK = true;
		    break;
	case 'g':   Context->options.global_pruning = false;
		    c50_diagnostic_printf(Context->io.output, T_OptNoGlobal);
		    ArgOK = true;
		    break;
	case 'X':   if ( ! SetOption(Context, Context->options.folds, 2, 1000) ) break;
		    ArgOK = true;
		    c50_diagnostic_printf(Context->io.output, T_OptXval, Context->options.folds);
		    Check(Context, Context->options.folds, 2, 1000);
		    Context->options.cross_validation = true;
		    break;
	}

	if ( ! ArgOK )
	{
	    if ( o != 'h' )
	    {
		c50_diagnostic_printf(Context->io.output, T_UnregnizedOpt,
			    Context->io.option,
			    ( ! Context->io.option_argument || Context->io.option_argument == Context->io.option+2 ? "" : Context->io.option_argument ));
		c50_diagnostic_printf(Context->io.output, T_SummaryOpts);
	    }
	    c50_diagnostic_printf(Context->io.output, T_ListOpts);
	    Goodbye(1);
	}
    }

    if ( Context->options.utility_bands && Context->options.boosting )
    {
	c50_diagnostic_printf(Context->io.output, T_UBWarn);
    }

    StartTime = ExecTime();

    /*  Get information on training data  */

    F.reset(GetFile(Context, ".names", "r"));
    if ( ! F ) Error(Context, NOFILE, "", "");
    c50_input_init_file(&NamesInput, F.get(), Context);
    GetNames(Context, &NamesInput);
    F.reset();

    if ( Context->schema.class_attribute )
    {
	c50_diagnostic_printf(Context->io.output, T_ClassVar, Context->schema.attribute_names[Context->schema.class_attribute].c_str());
    }

    NotifyStage(Context, READDATA);
    Progress(Context, -1.0);

    /*  Allocate space for Context->cases.some_missing[] and Context->cases.some_not_applicable[] */

    Context->cases.some_missing = c50_make_vector<unsigned char>(Context, Context->schema.max_attribute+1);
    Context->cases.some_not_applicable = c50_make_vector<unsigned char>(Context, Context->schema.max_attribute+1);

    /*  Read data file  */

    F.reset(GetFile(Context, ".data", "r"));
    if ( ! F ) Error(Context, NOFILE, "", "");
    GetData(Context, std::move(F), true, false);
    c50_diagnostic_printf(Context->io.output, TX_ReadData(Context->cases.max_case+1, Context->schema.max_attribute, Context->io.file_stem));

    if ( Context->options.cross_validation &&
         (F = OpenInput(Context, ".test", InputPresence::Optional)) )
    {
	SaveMaxCase = Context->cases.max_case;
	GetData(Context, std::move(F), false, false);
	c50_diagnostic_printf(Context->io.output, TX_ReadTest(Context->cases.max_case-SaveMaxCase, Context->io.file_stem));
    }

    /*  Check whether case weight attribute appears  */

    if ( Context->schema.case_weight_attribute )
    {
	c50_diagnostic_printf(Context->io.output, T_CWtAtt);
    }

    if ( ! Context->options.ignore_costs &&
         (F = OpenInput(Context, ".costs", InputPresence::Optional)) )
    {
	GetMCosts(Context, std::move(F));
	if ( Context->costs.has_costs() )
	{
	    c50_diagnostic_printf(Context->io.output, T_ReadCosts, Context->io.file_stem);
	}
    }

    /*  Note any attribute exclusions/inclusions  */

    if ( Context->io.attribute_exclusions )
    {
	c50_diagnostic_printf(Context->io.output, "%s", ( Context->io.attribute_exclusions == -1 ? T_AttributesOut : T_AttributesIn ));

	ForEach(Att, 1, Context->schema.max_attribute)
	{
	    if ( Att != Context->schema.class_attribute &&
		 Att != Context->schema.case_weight_attribute &&
		 ( StatBit(Att, SKIP) > 0 ) == ( Context->io.attribute_exclusions == -1 ) )
	    {
		c50_diagnostic_printf(Context->io.output, "    %s\n", Context->schema.attribute_names[Att].c_str());
	    }
	}
    }

    /*  Build decision trees  */

    if ( ! Context->options.boosting )
    {
	Context->options.trials = 1;
    }

    InitialiseTreeData(Context);
    if ( Context->options.rules )
    {
	Context->rules.sets = c50_make_vector<c50_ruleset_owner>(Context, Context->options.trials+1);
    }

    if ( Context->options.winnow )
    {
	NotifyStage(Context, WINNOWATTS);
	Progress(Context, -Context->schema.max_attribute);
	WinnowAtts(Context);
    }

    if ( Context->options.cross_validation )
    {
	CrossVal(Context);
    }
    else
    {
	ConstructClassifiers(Context);

	/*  Evaluation  */

	c50_diagnostic_printf(Context->io.output, T_EvalTrain, Context->cases.max_case+1);

	NotifyStage(Context, EVALTRAIN);
	Progress(Context, -Context->options.trials * (Context->cases.max_case+1.0));

	Evaluate(Context, CMINFO | USAGEINFO);

	if ( (F = Context->options.sample_fraction ?
	      OpenInput(Context, ".data", InputPresence::Required) :
	      OpenInput(Context, ".test", InputPresence::Optional)) )
	{
	    NotifyStage(Context, READTEST);
	    c50_diagnostic_printf(Context->io.output, "\n");

	    FreeData(Context);
	    GetData(Context, std::move(F), false, false);

	    c50_diagnostic_printf(Context->io.output, T_EvalTest, Context->cases.max_case+1);

	    NotifyStage(Context, EVALTEST);
	    Progress(Context, -Context->options.trials * (Context->cases.max_case+1.0));

	    Evaluate(Context, CMINFO);
	}
    }

    c50_diagnostic_printf(Context->io.output, T_Time, ExecTime() - StartTime);
}

void CleanupCli(c50_context *Context, void *UserData)
/*   ----------  */
{
    (void) UserData;
    Cleanup(Context);
}

// Owns the stream that `-o PATH` names. Release 2.07 never checked it, so a
// failed open sent the report to standard output, and a full disk lost the
// report without a trace. The destructor releases the stream on every exit. It
// ignores a failure, because Close has reported it on the normal path.

class ReportFile
{
public:
    ReportFile() = default;
    ReportFile(const ReportFile &) = delete;
    ReportFile &operator=(const ReportFile &) = delete;
    ReportFile(ReportFile &&) = delete;
    ReportFile &operator=(ReportFile &&) = delete;
    ~ReportFile()
    {
        if ( File_ ) std::fclose(File_);
    }

    // Returns false with errno set if the file cannot be opened.

    bool Open(const char *Path)
    {
        File_ = std::fopen(Path, "w");
        return File_ != nullptr;
    }

    FILE *Get() const { return File_; }

    // Flushes and closes the stream, which the object then no longer owns.
    // Returns false after a failure, with errno set as Flush sets it, or to
    // the error of the close if the flush succeeded.

    bool Close()
    {
        FILE *File = File_;
        File_ = nullptr;

        const bool Flushed = Flush(File);
        const int FlushError = errno;

        errno = 0;
        const bool Closed = std::fclose(File) == 0;

        if ( ! Flushed ) errno = FlushError;
        return Flushed && Closed;
    }

    // Flushes Stream and checks its error state, and leaves it open. Returns
    // false after a failure, with errno set to the system's error or to zero
    // if the stream recorded a failure that the flush did not repeat.

    static bool Flush(FILE *Stream)
    {
        errno = 0;
        return std::fflush(Stream) == 0 && ! std::ferror(Stream);
    }

private:
    FILE *File_ = nullptr;
};

// Reports a failure of Action on Name, with the system's description if errno
// holds one, on standard error. The report stream has no place to say it.

void ReportFailure(const char *Action, const char *Name)
/*   -------------  */
{
    const char *Reason = errno ? std::strerror(errno) : "write error";

    std::fprintf(stderr, "*** could not %s %s: %s\n", Action, Name, Reason);
}

} // namespace

int main(int Argc, char *Argv[])
/*  ----  */
{
    cli_arguments Arguments = {Argc, Argv};
    std::unique_ptr<c50_context> context;
    ReportFile Report;
    int Status = 0;

    try
    {
        context = c50_make_context();

        /*  Check for output to be saved to a file  */

        context->io.output = stdout;
        if ( Argc > 2 && ! strcmp(Argv[Argc-2], "-o") )
        {
            if ( ! Report.Open(Argv[Argc-1]) )
            {
                ReportFailure("open", Argv[Argc-1]);
                return 1;
            }
            context->io.output = Report.Get();
            Arguments.argc -= 2;
        }

        c50_run_operation(context.get(), Run, CleanupCli, &Arguments);
    }
    catch (const std::bad_alloc &)
    {
        // Report every allocation failure that Error has not reported with the
        // message of Release 2.07, including those in storage that Release
        // 2.07 did not allocate. The fixed text needs no allocation.
        if ( ! context || ! context->failure_reported )
        {
            std::fputs("\n*** " E_NOMEM,
                       context && context->io.output ? context->io.output :
                       stderr);
        }
        Status = 1;
    }
    catch (const std::exception &error)
    {
        // Error and the option checks print their own diagnostics. Report
        // every other failure, which Release 2.07 had no way to raise, on the
        // stream that Error uses.
        if ( ! context || ! context->failure_reported )
        {
            std::fprintf(context && context->io.output ? context->io.output :
                         stderr, "\n*** %s\n", error.what());
        }
        Status = 1;
    }

    // The report is complete only when its last buffered bytes reach the file
    // or standard output. Standard output stays open for the runtime.
    if ( context ) context->io.output = nullptr;
    const bool Written = Report.Get() ? Report.Close() :
                         ReportFile::Flush(stdout);
    if ( ! Written )
    {
        ReportFailure("write", Arguments.argc == Argc ? "standard output" :
                      Argv[Argc-1]);
        Status = 1;
    }
    return Status;
}
