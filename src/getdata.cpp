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
/* Modified 2026 by Geoffrey Mainland: check allocations and use portable finiteness tests. */



/*************************************************************************/
/*									 */
/*	Get cases from data file					 */
/*	------------------------					 */
/*									 */
/*************************************************************************/


#include <cmath>

#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"
#include "c50_index.h"
#include <stdint.h>

namespace c50::core {


#define Inc 2048

#define XError(a,b,c)	if (! Context->suppress_error_messages) Error(Context, a,b,c)


/*************************************************************************/
/*									 */
/*	Read raw cases from file with given extension.			 */
/*									 */
/*	On completion, cases are stored in array Case in the form	 */
/*	of vectors of attribute values, and Context->cases.max_case is set to the	 */
/*	number of data cases.						 */
/*									 */
/*************************************************************************/


void GetData(c50_context *Context, c50_file Df, Boolean Train,
	     Boolean AllowUnknownClass)
/*   -------  */
{
    c50_input Input;

    c50_input_init_file(&Input, Df.get(), Context);
    GetDataInput(Context, &Input, Train, AllowUnknownClass);
}



void GetDataInput(c50_context *Context, c50_input *Input, Boolean Train,
		  Boolean AllowUnknownClass)
/*   ------------  */
{
    DataRec	DVec;
    CaseNo	CaseSpace, WantTrain=0, LeftTrain=0, WantTest=0, LeftTest=0;
    Boolean	FirstIgnore=true, SelectTrain;

    Context->io.line_number = 0;
    Context->suppress_error_messages = Context->options.sample_fraction && ! Train;

    /*  Don't reset case count if appending data for xval  */

    if ( Train || ! Context->cases.records )
    {
	Context->cases.max_case = CaseSpace = 0;
	Context->max_label = 0;
	Context->cases.records = Alloc(1, DataRec);	/* for error reporting */
    }
    else
    {
	CaseSpace = Context->cases.max_case + 1;
	Context->cases.max_case++;
    }

    if ( Context->options.sample_fraction )
    {
	if ( Train )
	{
	    Context->sample_from = CountDataInput(Context, Input);
	    ResetKR(&Context->random, Context->io.random_initial_seed);	/* initialise KRandom() */
	}
	else
	{
	    ResetKR(&Context->random, Context->io.random_initial_seed);	/* restore  KRandom() */
	    ResetDrand48(&Context->held_out_random);
	}

	WantTrain = Context->sample_from * Context->options.sample_fraction + 0.5;
	LeftTrain = Context->sample_from;

	WantTest  = ( Context->options.sample_fraction < 0.5 ? WantTrain :
		      Context->sample_from - WantTrain );
	LeftTest  = Context->sample_from - WantTrain;
    }

    while ( (DVec = GetDataRecInput(Context, Input, Train)) )
    {
	/*  Check whether to include if we are sampling */

	if ( Context->options.sample_fraction )
	{
	    SelectTrain =
		KRandom(&Context->random) < WantTrain / (float) LeftTrain--;

	    /*  Include if
		 * Select and this is the training set
		 * ! Select and this is the test set and sub-select
	 	NB: Must use different random number generator for
		sub-selection since cannot disturb random number sequence  */

	    if ( SelectTrain )
	    {
		WantTrain--;
	    }

	    if ( SelectTrain != Train ||
		 ( ! Train && Drand48(&Context->held_out_random) >= WantTest / (float) LeftTest-- ) )
	    {
		FreeLastCase(Context, DVec);
		continue;
	    }

	    if ( ! Train )
	    {
		WantTest--;
	    }
	}

	/*  Make sure there is room for another case  */

	if ( Context->cases.max_case >= CaseSpace )
	{
	    /*  The array holds CaseSpace + 1 pointers, so that sum must fit  */

	    if ( ! GrowsWithinInt(CaseSpace, Inc + 1) )
	    {
		Error(Context, NOMEM, "", "");
	    }

	    CaseSpace += Inc;
	    Realloc(Context->cases.records, CaseSpace+1, DataRec);
	}

	/*  Ignore cases with unknown class  */

	if ( AllowUnknownClass || (Class(DVec) & 077777777) > 0 )
	{
	    Context->cases.records[Context->cases.max_case] = DVec;
	    Context->cases.max_case++;
	}
	else
	{
	    if ( FirstIgnore && Context->io.output )
	    {
		c50_diagnostic_printf(Context->io.output, T_IgnoreBadClass);
		FirstIgnore = false;
	    }

	    FreeLastCase(Context, DVec);
	}
    }

    Context->cases.max_case--;

}



/*************************************************************************/
/*									 */
/*	Read a raw case from file Df.					 */
/*									 */
/*	For each attribute, read the attribute value from the file.	 */
/*	If it is a discrete valued attribute, find the associated no.	 */
/*	of this attribute value (if the value is unknown this is 0).	 */
/*									 */
/*	Returns the DataRec of the case (i.e. the array of attribute	 */
/*	values).							 */
/*									 */
/*************************************************************************/


DataRec GetDataRecInput(c50_context *Context, c50_input *Input, Boolean Train)
/*      ---------------  */
{
    Attribute	Att;
    char	Name[1000], *EndName;
    int		Dv, Chars;
    DataRec	DVec;
    ContValue	Cv;
    Boolean	FirstValue=true;


    if ( ReadNameInput(Context, Input, Name, 1000, '\00') )
    {
	Context->cases.records[Context->cases.max_case] = DVec = NewCase(Context);
	ForEach(Att, 1, Context->schema.max_attribute)
	{
	    if ( Context->schema.attribute_definitions[Att].defined() )
	    {
		DVec[Att] = EvaluateDef(Context, Context->schema.attribute_definitions[Att], DVec);

		if ( Continuous(Att) )
		{
		    CheckValue(Context, DVec, Att);
		}

		if ( Context->cases.some_missing )
		{
		    Context->cases.some_missing[Att] |= Unknown(DVec, Att);
		    Context->cases.some_not_applicable[Att]   |= NotApplic(Context, DVec, Att);
		}

		continue;
	    }

	    /*  Get the attribute value if don't already have it  */

	    if ( ! FirstValue && ! ReadNameInput(Context, Input, Name, 1000, '\00') )
	    {
		XError(HITEOF, Context->schema.attribute_names[Att].c_str(), "");
		FreeLastCase(Context, DVec);
		return Nil;
	    }
	    FirstValue = false;

	    if ( Exclude(Att) )
	    {
		if ( Att == Context->schema.label_attribute )
		{
		    /*  Record the value as a string  */

		    SVal(DVec,Att) = StoreIVal(Context, Name);
		}
	    }
	    else
	    if ( ! strcmp(Name, "?") )
	    {
		/*  Set marker to indicate missing value  */

		DVal(DVec, Att) = UNKNOWN;
		if ( Context->cases.some_missing ) Context->cases.some_missing[Att] = true;
	    }
	    else
	    if ( Att != Context->schema.class_attribute && ! strcmp(Name, "N/A") )
	    {
		/*  Set marker to indicate not applicable  */

		DVal(DVec, Att) = NA;
		if ( Context->cases.some_not_applicable ) Context->cases.some_not_applicable[Att] = true;
	    }
	    else
	    if ( Discrete(Att) )
	    {
		/*  Discrete attribute  */

		Dv = Which(Name, Context->schema.attribute_value_names[Att], 1, Context->schema.max_attribute_value[Att]);
		if ( ! Dv )
		{
		    if ( StatBit(Att, DISCRETE) )
		    {
			if ( Train || Context->options.cross_validation )
			{
			    /*  Add value to list  */

			    if ( Context->schema.max_attribute_value[Att] >=
				 Context->schema.dynamic_value_bound[Att] )
			    {
				const std::string MaxValues =
				    std::to_string(Context->schema.dynamic_value_bound[Att] - 1);

				XError(TOOMANYVALS, Context->schema.attribute_names[Att].c_str(),
					 MaxValues.c_str());
				Dv = Context->schema.max_attribute_value[Att];
			    }
			    else
			    {
				Dv = Context->schema.max_attribute_value[Att] + 1;
				EnsureDynamicValueSpace(Context, Att, Dv);
				Context->schema.attribute_value_names[Att][Dv]   = c50_make_string(Context, Name);
				Context->schema.attribute_value_names[Att][Dv+1] =
				    c50_make_string(Context, Context->schema.other_attribute_value_name);
				Context->schema.max_attribute_value[Att] = Dv;
			    }
			    if ( Dv > Context->schema.max_discrete_value )
			    {
				Context->schema.max_discrete_value = Dv;
			    }
			}
			else
			{
			    /*  Set value to "<other>"  */

			    Dv = Context->schema.max_attribute_value[Att] + 1;
			}
		    }
		    else
		    {
			XError(BADATTVAL, Context->schema.attribute_names[Att].c_str(), Name);
			Dv = UNKNOWN;
		    }
		}
		DVal(DVec, Att) = Dv;
	    }
	    else
	    {
		/*  Continuous value  */

		if ( TStampVal(Att) )
		{
		    CVal(DVec, Att) = Cv = TStampToMins(Context, Name);
		    if ( Cv >= 1E9 )	/* long time in future */
		    {
			XError(BADTSTMP, Context->schema.attribute_names[Att].c_str(), Name);
			DVal(DVec, Att) = UNKNOWN;
		    }
		}
		else
		if ( DateVal(Att) )
		{
		    CVal(DVec, Att) = Cv = DateToDay(Name);
		    if ( Cv < 1 )
		    {
			XError(BADDATE, Context->schema.attribute_names[Att].c_str(), Name);
			DVal(DVec, Att) = UNKNOWN;
		    }
		}
		else
		if ( TimeVal(Att) )
		{
		    CVal(DVec, Att) = Cv = TimeToSecs(Name);
		    if ( Cv < 0 )
		    {
			XError(BADTIME, Context->schema.attribute_names[Att].c_str(), Name);
			DVal(DVec, Att) = UNKNOWN;
		    }
		}
		else
		{
		    CVal(DVec, Att) = strtod(Name, &EndName);
		    if ( EndName == Name || *EndName != '\0' )
		    {
			XError(BADATTVAL, Context->schema.attribute_names[Att].c_str(), Name);
			DVal(DVec, Att) = UNKNOWN;
		    }
		}

		CheckValue(Context, DVec, Att);
	    }
	}

	if ( Context->schema.class_attribute )
	{
	    if ( Discrete(Context->schema.class_attribute) )
	    {
		Class(DVec) = XDVal(DVec, Context->schema.class_attribute);
	    }
	    else
	    if ( Unknown(DVec, Context->schema.class_attribute) || NotApplic(Context, DVec, Context->schema.class_attribute) )
	    {
		Class(DVec) = 0;
	    }
	    else
	    {
		/*  Find appropriate segment using class thresholds  */

		Cv = CVal(DVec, Context->schema.class_attribute);

		for ( Dv = 1 ; Dv < Context->schema.max_class && Cv > Context->schema.class_thresholds[Dv] ; Dv++ )
		    ;

		Class(DVec) = Dv;
	    }
	}
	else
	{
	    if ( ! ReadNameInput(Context, Input, Name, 1000, '\00') )
	    {
		XError(HITEOF, Context->io.file_name.c_str(), "");
		FreeLastCase(Context, DVec);
		return Nil;
	    }

	    if ( (Class(DVec) = Dv = Context->schema.find_class(Name)) == 0 )
	    {
		if ( strcmp(Name, "?") ) XError(BADCLASS, "", Name);
	    }
	}

    if ( Context->schema.label_attribute &&
	     (Chars = strlen(Context->ignored_values +
			     SVal(DVec, Context->schema.label_attribute))) >
		 Context->max_label )
    {
	Context->max_label = Chars;
	}
	return DVec;
    }
    else
    {
	return Nil;
    }
}



/*  Add one case to the count of cases.  A count that cannot be held in
    an int is out of memory, as for the case records themselves.  */

static int NextCount(c50_context *Context, int Count)
/*         ---------  */
{
    if ( ! GrowsWithinInt(Count, 1) )
    {
	Error(Context, NOMEM, "", "");
    }

    return Count + 1;
}



/*************************************************************************/
/*                                                                       */
/*      Count cases in data file					 */
/*                                                                       */
/*************************************************************************/


CaseNo CountDataInput(c50_context *Context, c50_input *Input)
/*     --------------  */
{
    char        Last=',';
    int         Count=0, Next;

    while ( true )
    {
	if ( (Next = c50_input_getc(Input)) == EOF )
	{
	    if ( Last != ',' ) Count = NextCount(Context, Count);
	    c50_input_rewind(Input);
	    return Count;
	}

	if ( Next == '|' )
	{
	    while ( (Next = c50_input_getc(Input)) != '\n' && Next != EOF )
		;
	    if ( Next == EOF )
	    {
		if ( Last != ',' ) Count = NextCount(Context, Count);
		c50_input_rewind(Input);
		return Count;
	    }
	}

	if ( Next == '\n' )
	{
	    if ( Last != ',' ) Count = NextCount(Context, Count);
	    Last = ',';
	}
	else
	if ( Next == '\\' )
	{
	    /*  Skip escaped character  */

	    c50_input_getc(Input);
	}
	else
	if ( Next != '\t' && Next != ' ' )
	{
	    Last = Next;
	}
    }
}



/*************************************************************************/
/*									 */
/*	Store a label or ignored value in IValStore			 */
/*									 */
/*************************************************************************/


int StoreIVal(c50_context *Context, String S)
/*  ---------  */
{
    int		StartIx, Length;

    /*  A label has at most 1000 bytes, so the offset and its sum with
	the length fit in an int while the size does  */

    if ( (Length=strlen(S) + 1) >
	 Context->ignored_values_size - Context->ignored_values_offset )
    {
	if ( Context->ignored_values )
	{
	    if ( ! GrowsWithinInt(Context->ignored_values_size, 32768) )
	    {
		Error(Context, NOMEM, "", "");
	    }

	    Context->ignored_values_size += 32768;
	    Realloc(Context->ignored_values, Context->ignored_values_size,
		    char);
	}
	else
	{
	    Context->ignored_values_size   = 32768;
	    Context->ignored_values_offset = 0;
	    Context->ignored_values = Alloc(Context->ignored_values_size,
					    char);
	}
    }

    StartIx = Context->ignored_values_offset;
    strcpy(Context->ignored_values + StartIx, S);
    Context->ignored_values_offset += Length;

    return StartIx;
}



/*************************************************************************/
/*									 */
/*	Free case space							 */
/*									 */
/*************************************************************************/


void FreeData(c50_context *Context)
/*   --------  */
{
    FreeCases(Context);

    FreeUnlessNil(Context->ignored_values);
    Context->ignored_values = Nil;
    Context->ignored_values_size = Context->ignored_values_offset = 0;

    Free(Context->cases.records);		Context->cases.records = Nil;

    Context->cases.max_case = -1;
}



/*************************************************************************/
/*									 */
/*	Check for bad continuous value					 */
/*									 */
/*************************************************************************/


void CheckValue(c50_context *Context, DataRec DVec, Attribute Att)
/*   ----------  */
{
    ContValue	Cv;

    Cv = CVal(DVec, Att);
    if ( ! std::isfinite(Cv) )
    {
	Error(Context, BADNUMBER, Context->schema.attribute_names[Att].c_str(), "");

	CVal(DVec, Att) = UNKNOWN;
    }
}

}  // namespace c50::core
