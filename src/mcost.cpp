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
/* Modified 2026 by Geoffrey Mainland: validate costs and normalized
   weights, and accept nonzero subnormal costs. */



/*************************************************************************/
/*									 */
/*	Read variable misclassification costs				 */
/*	-------------------------------------				 */
/*									 */
/*************************************************************************/


#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"
#include <cerrno>
#include <cmath>
#include <string>

namespace c50::core {

/*  The class that a costs entry names. A name that two legacy threshold
    classes share is ambiguous, as it is in a model file, and is reported
    with the model loader's message.  */

static ClassNo CostClass(c50_context *Context, const char *Name)
/*             ---------  */
{
    const ClassNo Class = Context->schema.find_serialized_class(Name);

    if ( Class < 0 )
    {
	Error(Context, BADCOSTCLASS, "",
	      (std::string("ambiguous legacy class name `") + Name + "'").c_str());
    }
    else
    if ( ! Class )
    {
	Error(Context, BADCOSTCLASS, Name, "");
    }
    return Class;
}


void GetMCostsInput(c50_context *Context, c50_input *Cf)
/*   --------------  */
{
    ClassNo	Pred=0, Real=0, p, r;
    char	Name[c50_threshold_class_name_capacity];
    CaseNo	i;
    float	Val, Sum=0;

    Context->io.line_number = 0;
    Context->line_buffer.clear();
    Context->line_buffer_position = 0;
    const int NameCapacity = Context->schema.legacy_threshold_class_names.empty() ?
        1000 : c50_threshold_class_name_capacity;

    /*  Read entries from cost file  */

    while ( ReadNameInput(Context, Cf, Name, NameCapacity, ':') )
    {
	Pred = CostClass(Context, Name);
	const std::string PredName = Name;

	if ( ! ReadNameInput(Context, Cf, Name, NameCapacity, ':') )
	{
	    Error(Context, BADCOSTCLASS, "",
		  ("no actual class follows the predicted class `" + PredName +
		   "'").c_str());
	}
	Real = CostClass(Context, Name);
	const std::string RealName = Name;

        const bool have_value = ReadNameInput(Context, Cf, Name, 1000, ':');
        char *end = Name;
        errno = 0;
        Val = have_value ? strtof(Name, &end) : 0;
        // A libc may signal underflow even when rounding to FLT_MIN.
        const bool positive_underflow = Val > 0 && Val <= FLT_MIN;
	const bool out_of_range = errno == ERANGE && !positive_underflow;
	if ( !have_value || end == Name || *end || out_of_range ||
             !isfinite(Val) || Val < 0 )
	{
	    /*  Name the value and the reason, so that a rejected entry can be
		found in the text.  */

	    if ( ! have_value )
	    {
		Error(Context, BADCOST, "",
		      ("no cost follows the classes `" + PredName + "' and `" +
		       RealName + "'").c_str());
	    }
	    else
	    {
		Error(Context, BADCOST, Name,
		      end == Name || *end ? "not a number" :
		      ! out_of_range && ! isfinite(Val) ? "not finite" :
		      std::signbit(Val) ? "negative" :
		      std::isinf(Val) ? "above the single-precision range" :
		      "below the single-precision range");
	    }
	    Val = 1;
	}

	if ( Pred > 0 && Real > 0 && Pred != Real && Val != 1 )
	{
	    /*  Have a non-trivial cost entry  */

	    if ( ! Context->costs.has_costs() )
	    {
		/*  Set up cost matrices  */

		Context->costs.matrix = c50_make_table<float>(Context,
		    Context->schema.max_class+1, Context->schema.max_class+1);
		ForEach(p, 1, Context->schema.max_class)
		{
		    ForEach(r, 1, Context->schema.max_class)
		    {
			Context->costs.matrix[p][r] = ( p == r ? 0.0 : 1.0 );
		    }
		}
	    }

	    Context->costs.matrix[Pred][Real] = Val;
	}
    }
    // Each possible actual class must have a positive, representable total
    // error cost. Otherwise binary reweighting or prediction confidence can
    // divide by zero. Individual multiclass zero entries remain valid.
    if (Context->costs.has_costs())
    {
        ForEach(r, 1, Context->schema.max_class)
        {
            double total = 0;
            ForEach(p, 1, Context->schema.max_class)
                total += Context->costs.matrix[p][r];
            if (!isfinite(total) || total <= 0 || total > FLT_MAX)
                Error(Context, BADCOST, "each class requires a finite positive total error cost", "");
        }
    }

    /*  Don't need weights etc. for predict or interpret, or
	if not using cost weighting  */

    if ( ! (Context->costs.weighted = Context->schema.max_class == 2 && Context->cases.max_case >= 0 && Context->costs.has_costs()) )
    {
	return;
    }

    /*  Determine class frequency distribution  */

    Context->training.class_frequencies = c50_make_vector<double>(Context, static_cast<size_t>(Context->schema.max_class) + 1);

    if ( Context->schema.case_weight_attribute )
    {
	Context->average_case_weight = 1;			/* relative weights not yet set */
	ForEach(i, 0, Context->cases.max_case)
	{
	    Context->training.class_frequencies[Class(Context->cases.records[i])] += RelCWt(Context, Context->cases.records[i]);
	}
    }
    else
    {
	ForEach(i, 0, Context->cases.max_case)
	{
	    Context->training.class_frequencies[Class(Context->cases.records[i])]++;
	}
    }

    /*  Find normalised weight multipliers  */

    Context->costs.weight_multipliers = c50_make_vector<float>(Context, 3);

    Sum = (Context->training.class_frequencies[1] * Context->costs.matrix[2][1] + Context->training.class_frequencies[2] * Context->costs.matrix[1][2]) /
	  (Context->training.class_frequencies[1] + Context->training.class_frequencies[2]);

    if (!isfinite(Sum) || Sum <= 0)
        Error(Context, BADCOST, "costs give no finite positive weight to observed classes", "");

    Context->costs.weight_multipliers[1] = Context->costs.matrix[2][1] / Sum;
    Context->costs.weight_multipliers[2] = Context->costs.matrix[1][2] / Sum;
    if (!isfinite(Context->costs.weight_multipliers[1]) ||
        !isfinite(Context->costs.weight_multipliers[2]) ||
        Context->costs.weight_multipliers[1] <= 0 ||
        Context->costs.weight_multipliers[2] <= 0)
        Error(Context, BADCOST, "cost normalization requires finite positive weights", "");

    /*  Adjust Context->options.minimum_cases to take account of case reweighting  */

    Context->options.minimum_cases *= Min(Context->costs.weight_multipliers[1], Context->costs.weight_multipliers[2]);

    c50_release_vector(Context->training.class_frequencies);
}



void GetMCosts(c50_context *Context, c50_file Cf)
/*   ---------  */
{
    c50_input Input;

    c50_input_init_file(&Input, Cf.get(), Context);
    GetMCostsInput(Context, &Input);
}

}  // namespace c50::core
