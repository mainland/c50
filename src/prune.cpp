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
/* Modified 2026 by Geoffrey Mainland: own pruning scratch during unwinding,
   and never replace a tree with a missing branch. */



/*************************************************************************/
/*									 */
/*	Prune a decision tree and predict its error rate		 */
/*	------------------------------------------------		 */
/*									 */
/*************************************************************************/


#include "defns.i"
#include "extern.i"
#include <memory>
#include "c50_api_internal.h"

namespace c50::core {


#define	  LocalVerbosity(x,s)	if (Sh >= 0) {Verbosity(x,s)}
#define	  Intab(x)		Indent(Context, x, 0)

#define	  UPDATE		1	/* flag: change tree */
#define	  REGROW		2	/*       regrow branches */
#define	  REPORTPROGRESS	4	/*	 original tree */
#define	  UNITWEIGHTS		8	/*	 Context->costs.unit_weights is true*/

/*************************************************************************/
/*									 */
/*	Prune tree T							 */
/*									 */
/*************************************************************************/


void Prune(c50_context *Context, Tree T)
/*   -----  */
{
    Attribute	Att;
    int		i, Options;
    Boolean	Regrow;

    Verbosity(2, c50_diagnostic_printf(Context->io.output, "\n"))

    Regrow = ( Context->trees.trial == 0 || Context->progress.stage == WINNOWATTS );

    /*  Local pruning phase  */


    Options = ( Context->progress.stage == WINNOWATTS ? (UPDATE|REGROW) :
		Regrow ? (UPDATE|REGROW|REPORTPROGRESS) :
			 (UPDATE|REPORTPROGRESS) );
    if ( Context->costs.unit_weights ) Options |= UNITWEIGHTS;

    EstimateErrs(Context, T, 0, Context->cases.max_case, 0, Options);

    if ( Context->costs.has_costs() )
    {
	/*  Remove any effects of Context->costs.weight_multipliers and reset leaf classes  */

	RestoreDistribs(Context, T);
    }
    else
    {
	/*  Insert information on parents and recalculate errors, noting
	    whether fractional cases might have appeared (for GlobalPrune)  */

	Context->pruning.recalculate_errors = false;
	InsertParents(Context, T, Nil);

	/*  Possible global pruning phase  */

	if ( Context->options.global_pruning && Context->progress.stage != WINNOWATTS )
	{
	    GlobalPrune(Context, T);
	}
    }

    /*  Remove impossible values from subsets and ordered splits.
	First record possible values for discrete attributes  */

    Context->pruning.possible_values.clear();
    c50_resize_vector(Context, Context->pruning.possible_values,
		      Context->schema.max_attribute+1);
    ForEach(Att, 1, Context->schema.max_attribute)
    {
	if ( Ordered(Att) || ( Discrete(Att) && Context->options.subset_splits ) )
	{
	    Context->pruning.possible_values[Att] =
		c50_make_vector<Byte>(Context, (Context->schema.max_attribute_value[Att]>>3)+1);
	    ForEach(i, 1, Context->schema.max_attribute_value[Att])
	    {
		SetBit(i, Context->pruning.possible_values[Att].data());
	    }
	}
    }

    CheckSubsets(Context, T, true);

    c50_release_vector(Context->pruning.possible_values);

    /*  For multibranch splits, merge non-occurring values.  For trees
	(first boosting trial only), also merge leaves of same class  */

    if ( ! Context->options.subset_splits )
    {
	CompressBranches(Context, T);
    }
}



/*************************************************************************/
/*									 */
/*	Estimate the errors in a given subtree				 */
/*									 */
/*************************************************************************/


static CaseCount CountLocalCases(c50_context *Context, int UnitWeightFlag,
				 CaseNo Fp, CaseNo Lp)
/*             ---------------  */
{
    return ( UnitWeightFlag ? Lp - Fp + 1.0 : SumWeights(Context, Fp, Lp) );
}


void EstimateErrs(c50_context *Context, Tree T, CaseNo Fp, CaseNo Lp,
		  int Sh, int Flags)
/*   ------------  */
{
    CaseNo	i, Bp, Ep, Missing;
    CaseCount	Cases=0, KnownCases, *BranchCases, MissingCases,
		*SmallBranches, SmallBranchCases=0,
		Errs, SaveErrs, TreeErrs, LeafErrs, ExtraLeafErrs=0, BestBrErrs=0;
    double	Factor, *LocalClassDist;
    DiscrValue	v, BestBr=0;
    ClassNo	c, BestClass=1;
    int		UnitWeightFlag;			/* local value */
    Tree	Br;
    Attribute	Att;


    if ( Fp > Lp ) return;

    UnitWeightFlag = (Flags & UNITWEIGHTS);

    LocalClassDist = Alloc(Context->schema.max_class+1, double);

    FindClassFreq(Context, LocalClassDist, Fp, Lp);

    /*  Record new class distribution if updating the tree  */

    if ( (Flags & UPDATE) )
    {
	ForEach(c, 1, Context->schema.max_class)
	{
	    T->ClassDist[c] = LocalClassDist[c];
	    Cases += LocalClassDist[c];

	    if ( LocalClassDist[c] > LocalClassDist[BestClass] ) BestClass = c;
	}
    }
    else
    {
	ForEach(c, 1, Context->schema.max_class)
	{
	    Cases += LocalClassDist[c];

	    if ( LocalClassDist[c] > LocalClassDist[BestClass] ) BestClass = c;
	}
    }

    LeafErrs = Cases - LocalClassDist[BestClass];
    ExtraLeafErrs = ExtraErrs(Context, Cases, LeafErrs, BestClass);

    Free(LocalClassDist);

    if ( (Flags & UPDATE) )
    {
	T->Cases = Cases;
	T->Leaf  = BestClass;
    }

    if ( ! T->NodeType )	/*  leaf  */
    {
	if ( (Flags & UPDATE) && (Flags & REPORTPROGRESS) &&
	     Context->progress.stage == SIMPLIFYTREE &&
	     T->Cases > 0 )
	{
	    Progress(Context, T->Cases);
	}

	T->Errors = LeafErrs + ExtraLeafErrs;

	if ( (Flags & UPDATE) )
	{
	    if ( Sh >= 0 )
	    {
		LocalVerbosity(3,
		    Intab(Sh);
		    c50_diagnostic_printf(Context->io.output, "%s (%.2f:%.2f/%.2f)\n", Context->schema.class_name(T->Leaf),
			    T->Cases, LeafErrs, T->Errors))
	    }
	}

	return;
    }

    /*  Estimate errors for each branch  */

    Att = T->Tested;
    Missing = (Ep = Group(Context, 0, Fp, Lp, T)) - Fp + 1;

    if ( Context->costs.weighted )
    {
	MissingCases = SumNocostWeights(Context, Fp, Ep);
	KnownCases   = SumNocostWeights(Context, Ep+1, Lp);
    }
    else
    {
	MissingCases = CountLocalCases(Context, UnitWeightFlag, Fp, Ep);
	KnownCases   = Cases - MissingCases;
    }

    SmallBranches = AllocZero(Context->schema.max_class+1, CaseCount);
    std::unique_ptr<CaseCount, decltype(&free)> small_owner(SmallBranches, &free);
    BranchCases   = Alloc(T->Forks+1, CaseCount);
    std::unique_ptr<CaseCount, decltype(&free)> branch_owner(BranchCases, &free);

    if ( Missing ) UnitWeightFlag = 0;

    TreeErrs = 0;
    Bp = Fp;

    ForEach(v, 1, T->Forks)
    {
	Ep = Group(Context, v, Bp + Missing, Lp, T);

	/*  Bp -> first value in missing + remaining values
	    Ep -> last value in missing + current group  */

	BranchCases[v] = CountLocalCases(Context, UnitWeightFlag,
					 Bp + Missing, Ep);

	Factor = ( ! Missing ? 0 :
		   ! Context->costs.weighted ? BranchCases[v] / KnownCases :
		   SumNocostWeights(Context, Bp + Missing, Ep) / KnownCases );

	if ( (BranchCases[v] += Factor * MissingCases) >= MinLeaf )
	{
	    if ( Missing )
	    {
		ForEach(i, Bp, Bp + Missing - 1)
		{
		    Weight(Context->cases.records[i]) *= Factor;
		}
	    }

	    EstimateErrs(Context, T->Branch[v], Bp, Ep, Sh+1,
			 ((Flags&7) | UnitWeightFlag));

	    /*  Group small branches together for error estimation  */

	    if ( BranchCases[v] < Context->options.minimum_cases )
	    {
		ForEach(i, Bp, Ep)
		{
		    SmallBranches[ Class(Context->cases.records[i]) ] += Weight(Context->cases.records[i]);
		}

		SmallBranchCases += BranchCases[v];
	    }
	    else
	    {
		TreeErrs += T->Branch[v]->Errors;
	    }

	    /*  Restore weights if changed  */

	    if ( Missing )
	    {
		for ( i = Ep ; i >= Bp ; i-- )
		{
		    if ( Unknown(Context->cases.records[i], Att) )
		    {
			Weight(Context->cases.records[i]) /= Factor;
			Swap(i, Ep);
			Ep--;
		    }
		}
	    }

	    Bp = Ep+1;
	}
    }

    /*  Add error estimate from small branches, if any  */

    if ( SmallBranchCases )
    {
	BestClass = 1;
	ForEach(c, 2, Context->schema.max_class)
	{
	    if ( SmallBranches[c] > SmallBranches[BestClass] ) BestClass = c;
	}

	Errs = SmallBranchCases - SmallBranches[BestClass];
	TreeErrs += Errs +
	    ExtraErrs(Context, SmallBranchCases, Errs, BestClass);
    }
    small_owner.reset();
    branch_owner.reset();

    if ( ! (Flags & UPDATE) )
    {
	T->Errors = TreeErrs;
	return;
    }

    /*  See how the largest candidate branch would perform.  A branch
	is a candidate if it is not a leaf, contains at least 10% of
	the cases, and does not test the same continuous attribute.
	This test is skipped for boosted trees  */

    ForEach(v, 1, T->Forks)
    {
	if ( ! T->Branch[v]->NodeType ||
	     T->Branch[v]->Cases < 0.1 * T->Cases ||
	     ( T->Branch[v]->Tested == Att && Continuous(Att) ) )
	{
	    continue;
	}

	if ( ! BestBr || T->Branch[v]->Cases > T->Branch[BestBr]->Cases )
	{
	    BestBr = v;
	}
    }

    if ( BestBr )
    {
	SaveErrs = T->Branch[BestBr]->Errors;
	EstimateErrs(Context, T->Branch[BestBr], Fp, Lp, -1, 0);
	BestBrErrs = T->Branch[BestBr]->Errors;
	T->Branch[BestBr]->Errors = SaveErrs;
    }

    LocalVerbosity(2,
	Intab(Sh);
	c50_diagnostic_printf(Context->io.output, "%s:  [%d%%  N=%.2f  tree=%.2f  leaf=%.2f+%.2f",
		Context->schema.attribute_names[T->Tested].c_str(),
		(int) ((TreeErrs * 100) / (T->Cases + 0.001)),
		T->Cases, TreeErrs, LeafErrs, ExtraLeafErrs);
	if ( BestBr )
	{
	    c50_diagnostic_printf(Context->io.output, "  br[%d]=%.2f", BestBr, BestBrErrs);
	}
	c50_diagnostic_printf(Context->io.output, "]\n"))

    /*  See whether tree should be replaced with leaf or best branch.

	Release 2.07 gave a missing best branch Context->cases.max_case+1
	errors, as a bound that no error estimate reaches.  With two
	classes and costs, ExtraErrs scales the extra errors by the other
	class's weight multiplier, so the tree's and the leaf's estimates
	can exceed the bound.  Release 2.07 then replaced the tree with
	branch 0, which is null, and crashed.  This project's fix compares
	the best branch only when there is one.  Every node that Release
	2.07 prunes without crashing is pruned as before.  */

    if ( ( ! BestBr || LeafErrs + ExtraLeafErrs <= BestBrErrs + 0.1 ) &&
	 LeafErrs + ExtraLeafErrs <= TreeErrs + 0.1 )
    {
	LocalVerbosity(2,
	    Intab(Sh);
	    c50_diagnostic_printf(Context->io.output, "Replaced with leaf %s\n", Context->schema.class_name(T->Leaf)))

	UnSprout(T);
	T->Errors = LeafErrs + ExtraLeafErrs;
    }
    else
    if ( BestBr && BestBrErrs <= TreeErrs + 0.1 )
    {
	LocalVerbosity(2,
	    Intab(Sh);
	    c50_diagnostic_printf(Context->io.output, "Replaced with branch %d\n", BestBr))

	/*  Free unused bits of tree  */

	ForEach(v, 1, T->Forks)
	{
	    if ( v != BestBr ) FreeTree(T->Branch[v]);
	}
	Br = T->Branch[BestBr];
	Free(T->Branch);
	Free(T->ClassDist);
	if ( T->NodeType == BrSubset )
	{
	    FreeVector((void **) T->Subset, 1, T->Forks);
	}

	/*  Copy the branch up  */

	memcpy((char *) T, (char *) Br, sizeof(TreeRec));
	Free(Br);

	Factor = T->Cases / Cases;
	T->Cases = Cases;

	/*  If not within a rebuilt tree, not a cascaded test, and
	    sufficient new cases to justify the effort, rebuild the branch  */

	if ( T->NodeType && (Flags & REGROW) && Factor < 0.95 )
	{
	    ForEach(v, 1, T->Forks)
	    {
		FreeTree(T->Branch[v]);			T->Branch[v] = Nil;
	    }

	    SetGlobalUnitWeights(Context, Flags & UNITWEIGHTS);

	    Divide(Context, T, Fp, Lp, 0);
	}

	EstimateErrs(Context, T, Fp, Lp, Sh, UPDATE);
    }
    else
    {
	T->Errors = TreeErrs;
    }
}



/*************************************************************************/
/*									 */
/*	Phase 2 (global) pruning.					 */
/*	Prune minimum cost complexity subtrees until "error"		 */
/*	(measured by sum of branch errors) increases by 1SE		 */
/*									 */
/*************************************************************************/


void GlobalPrune(c50_context *Context, Tree T)
/*   -----------  */
{
    int		DeltaLeaves, x;
    double	BaseErrs, DeltaErrs;
    CaseNo	i;
    Tree	ST;

    /*  If fractional cases may have been used, calculate errors
	directly by checking training data  */

    if ( Context->pruning.recalculate_errors )
    {
	BaseErrs = 0;
	ForEach(i, 0, Context->cases.max_case)
	{
	    if ( TreeClassify(Context, Context->cases.records[i], T) != Class(Context->cases.records[i]) )
	    {
		BaseErrs += Weight(Context->cases.records[i]);
	    }
	}
    }
    else
    {
	BaseErrs = T->Errors;
    }

    Context->pruning.minimum_cost_subtrees = c50_make_vector<Tree>(Context, T->Leaves);

    /*  Additional error limit set at 1SE  */

    Context->pruning.maximum_extra_errors = sqrt(BaseErrs * (1 - BaseErrs / (Context->cases.max_case + 1)));

    while ( Context->pruning.maximum_extra_errors > 0 )
    {
	Context->pruning.total_extra_errors = 0;

	Context->pruning.minimum_cost_complexity = 1E38;
	Context->pruning.minimum_cost_subtree_count   = 0;

	/*  Find all subtrees with lowest cost complexity  */

	FindMinCC(Context, T);

	Verbosity(2,
	    if ( Context->pruning.minimum_cost_subtree_count > 0 && Context->pruning.total_extra_errors > Context->pruning.maximum_extra_errors )
		c50_diagnostic_printf(Context->io.output, "%d tied with MinCC=%.3f; total extra errs %.1f\n",
			Context->pruning.minimum_cost_subtree_count, Context->pruning.minimum_cost_complexity, Context->pruning.total_extra_errors))

	if ( ! Context->pruning.minimum_cost_subtree_count || Context->pruning.total_extra_errors > Context->pruning.maximum_extra_errors ) break;

	/*  Make subtree into a leaf  */

	ForEach(x, 0, Context->pruning.minimum_cost_subtree_count-1)
	{
	    ST = Context->pruning.minimum_cost_subtrees[x];

	    UnSprout(ST);

	    /*  Update errors and leaves for ST and ancestors  */

	    DeltaErrs   = (ST->Cases - ST->ClassDist[ST->Leaf]) - ST->Errors;
	    DeltaLeaves = 1 - ST->Leaves;
	    while ( ST )
	    {
		ST->Errors += DeltaErrs;
		ST->Leaves += DeltaLeaves;
		ST = ST->Parent;
	    }

	    Context->pruning.maximum_extra_errors -= DeltaErrs;

	    Verbosity(2,
		c50_diagnostic_printf(Context->io.output, "global: %d leaves, %.1f errs\n",
			DeltaLeaves, DeltaErrs))
	}
	Verbosity(2, c50_diagnostic_printf(Context->io.output, "\tremaining=%.1f\n", Context->pruning.maximum_extra_errors))
    }

    c50_release_vector(Context->pruning.minimum_cost_subtrees);
}



/*************************************************************************/
/*									 */
/*	Scan tree computing cost complexity of each subtree and		 */
/*	record lowest in Context->pruning.minimum_cost_subtrees					 */
/*									 */
/*************************************************************************/


void FindMinCC(c50_context *Context, Tree T)
/*   ---------  */
{
    DiscrValue	v;
    double	ExtraErrs, CC, SaveMinCC, SaveTotalExtraErrs;
    int		SaveNXT;

    if ( T->NodeType )
    {
	/*  Save current situation  */

	SaveTotalExtraErrs = Context->pruning.total_extra_errors;
	SaveMinCC          = Context->pruning.minimum_cost_complexity;
	SaveNXT		   = Context->pruning.minimum_cost_subtree_count;

	/*  Scan subtrees  */

	ForEach(v, 1, T->Forks)
	{
	    if ( T->Branch[v]->Cases > 0.1 )
	    {
		FindMinCC(Context, T->Branch[v]);
	    }
	}
	
	/*  Compute CC for this subtree and check whether minimum  */

	ExtraErrs = (T->Cases - T->ClassDist[T->Leaf]) - T->Errors;

	CC = ExtraErrs / (T->Leaves - 1);

	if ( ExtraErrs <= Context->pruning.maximum_extra_errors )
	{
	    /*  Have to be careful of ties in descendants, because
		they would inflate Context->pruning.total_extra_errors.  Any such ties
		should be discarded  */

	    if ( CC < Context->pruning.minimum_cost_complexity ||
		 ( CC <= Context->pruning.minimum_cost_complexity &&
		   CC < SaveMinCC /* changed by descendants */ ) )
	    {
		/*  This is the first of a possible group of ties  */

		Context->pruning.minimum_cost_complexity = CC;
		Context->pruning.minimum_cost_subtree_count   = 1;
		Context->pruning.minimum_cost_subtrees[0] = T;
		Context->pruning.total_extra_errors = ExtraErrs;
	    }
	    else
	    if ( CC <= Context->pruning.minimum_cost_complexity )
	    {
		/*  This is a tie.  Discard any ties among descendants  */

		if ( Context->pruning.minimum_cost_subtree_count > SaveNXT )
		{
		    Context->pruning.total_extra_errors = SaveTotalExtraErrs;
		    Context->pruning.minimum_cost_subtree_count		   = SaveNXT;
		}

		Context->pruning.minimum_cost_subtrees[Context->pruning.minimum_cost_subtree_count++] = T;
		Context->pruning.total_extra_errors += ExtraErrs;
	    }
	}
    }
}



/*************************************************************************/
/*									 */
/*	Annotate tree with information on parent and leaves		 */
/*									 */
/*************************************************************************/


void InsertParents(c50_context *Context, Tree T, Tree P)
/*   -------------  */
{
    DiscrValue	v;

    T->Parent = P;
    T->Errors = T->Leaves = 0;

    if ( T->NodeType )
    {
	ForEach(v, 1, T->Forks)
	{
	    InsertParents(Context, T->Branch[v], T);
	    T->Errors += T->Branch[v]->Errors;
	    T->Leaves += T->Branch[v]->Leaves;
	}

	if ( Context->cases.some_missing[T->Tested] ) Context->pruning.recalculate_errors = true;
    }
    else
    if ( T->Cases > 1E-3 )
    {
	T->Errors = T->Cases - T->ClassDist[T->Leaf];
	T->Leaves = 1;
    }
}



/*************************************************************************/
/*									 */
/*	Remove unnecessary subset tests on missing values		 */
/*									 */
/*************************************************************************/


void CheckSubsets(c50_context *Context, Tree T, Boolean PruneDefaults)
/*   ------------  */
{
    int		v, vv, x, Bytes, b, First, Any=0;
    Attribute	A;
    Tree	LeafBr;
    ClassNo	c;

    if ( T->NodeType == BrSubset )
    {
	A = T->Tested;

	Bytes = (Context->schema.max_attribute_value[A]>>3) + 1;
	std::vector<Byte> HoldValues = c50_make_vector<Byte>(Context, Bytes);

	/*  For non-ordered attributes the last (default) branch contains
	    all values that do not appear in the data.  See whether this
	    branch can be simplified or omitted  */

	if ( ! Ordered(A) && PruneDefaults )
	{
	    ForEach(b, 0, Bytes-1)
	    {
		T->Subset[T->Forks][b] &= Context->pruning.possible_values[A][b];
		Any |= T->Subset[T->Forks][b];
	    }

	    if ( ! Any )
	    {
		FreeTree(T->Branch[T->Forks]);
		Free(T->Subset[T->Forks]);
		T->Forks--;
	    }
	}

	/*  Process each subtree, leaving only values in branch subset  */

	CopyBits(Bytes, Context->pruning.possible_values[A].data(), HoldValues.data());

	ForEach(v, 1, T->Forks)
	{
	    /*  Remove any impossible values from ordered subsets  */

	    if ( Ordered(A) )
	    {
		ForEach(vv, 1, Context->schema.max_attribute_value[A])
		{
		    if ( In(vv, T->Subset[v]) && ! In(vv, HoldValues.data()) )
		    {
			ResetBit(vv, T->Subset[v]);
		    }
		}
	    }

	    CopyBits(Bytes, T->Subset[v], Context->pruning.possible_values[A].data());

	    CheckSubsets(Context, T->Branch[v], PruneDefaults);
	}

	CopyBits(Bytes, HoldValues.data(), Context->pruning.possible_values[A].data());

	/*  See whether branches other than N/A can be merged.
	    This cannot be done for ordered attributes since the
	    values in the subset represent an interval  */

	if ( ! Ordered(A) )
	{
	    First = ( In(1, T->Subset[1]) ? 2 : 1 );
	    for ( v = First ; v < T->Forks ; v++ )
	    {
		if ( T->Branch[v]->NodeType ) continue;
		LeafBr = T->Branch[v];

		/*  Consider branches vv that could be merged with branch v  */

		for ( vv = v+1 ; vv <= T->Forks ;  )
		{
		    if ( ! T->Branch[vv]->NodeType &&
			 T->Branch[vv]->Leaf == LeafBr->Leaf &&
			 ( PruneDefaults || T->Branch[vv]->Cases > 0 ) )
		    {
			/*  Branch vv can be merged with branch v  */

			if ( T->Branch[vv]->Cases )
			{
			    /*  Add class distribution from branch vv,
				or replace if branch v has no cases  */

			    ForEach(c, 1, Context->schema.max_class)
			    {
				if ( ! LeafBr->Cases )
				{
				    LeafBr->ClassDist[c] =
					T->Branch[vv]->ClassDist[c];
				}
				else
				{
				    LeafBr->ClassDist[c] +=
					T->Branch[vv]->ClassDist[c];
				}
			    }
			    LeafBr->Cases  += T->Branch[vv]->Cases;
			    LeafBr->Errors += T->Branch[vv]->Errors;
			}

			/*  Merge values and free branch vv  */

			ForEach(b, 0, Bytes-1)
			{
			    T->Subset[v][b] |= T->Subset[vv][b];
			}
			FreeTree(T->Branch[vv]);
			Free(T->Subset[vv]);

			T->Forks--;
			ForEach(x, vv, T->Forks)
			{
			    T->Branch[x] = T->Branch[x+1];
			    T->Subset[x] = T->Subset[x+1];
			}
		    }
		    else
		    {
			vv++;
		    }
		}
	    }
	}
    }
    else
    if ( T->NodeType )
    {
	ForEach(v, 1, T->Forks)
	{
	    CheckSubsets(Context, T->Branch[v], PruneDefaults);
	}
    }
}



/*************************************************************************/
/*									 */
/*	Compute Context->pruning.confidence_coefficient, used by RawExtraErrs() to adjust resubstitution	 */
/*	error rate to upper limit of the confidence level.  Context->pruning.confidence_coefficient is	 */
/*	the square of the number of standard deviations corresponding	 */
/*	to the selected confidence level.  (Taken from Documenta Geigy	 */
/*	Scientific Tables (Sixth Edition), p185 (with modifications).)	 */
/*									 */
/*************************************************************************/


static const float ConfidenceValues[] =
    {0, 0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.40, 1.00};
static const float ConfidenceDeviations[] =
    {4.0, 3.09, 2.58, 2.33, 1.65, 1.28, 0.84, 0.25, 0.00};


void InitialiseExtraErrs(c50_context *Context)
/*   -------------------  */
{
    int i=1;

    /*  Compute and retain the coefficient value, interpolating from
	the confidence table  */

    while ( Context->options.confidence_factor > ConfidenceValues[i] ) i++;

    Context->pruning.confidence_coefficient = ConfidenceDeviations[i-1] +
	(ConfidenceDeviations[i] - ConfidenceDeviations[i-1]) *
	(Context->options.confidence_factor - ConfidenceValues[i-1]) /
	(ConfidenceValues[i] - ConfidenceValues[i-1]);
    Context->pruning.confidence_coefficient *=
	Context->pruning.confidence_coefficient;
    Context->options.confidence_factor = Max(Context->options.confidence_factor, 1E-6);
}


/*************************************************************************/
/*									 */
/*	Calculate extra errors to correct the resubstitution error	 */
/*	rate at a leaf with N cases, E errors, predicted class C.	 */
/*	If cost weights are used, N and E are normalised by removing	 */
/*	the effects of cost weighting and then reapplying weights to	 */
/*	the result.							 */
/*									 */
/*************************************************************************/


float ExtraErrs(c50_context *Context, CaseCount N, CaseCount E, ClassNo C)
/*    ---------  */
{
    ClassNo	EC;
    CaseCount	NormC, NormEC;

    if ( ! Context->costs.weighted )
    {
	return RawExtraErrs(Context, N, E);
    }

    EC = 3 - C;				/* the other class */
    NormC = (N - E) / Context->costs.weight_multipliers[C];	/* normalised cases of class C */
    NormEC = E / Context->costs.weight_multipliers[EC];		/* ditto the other class */

    return Context->costs.weight_multipliers[EC] *
	RawExtraErrs(Context, NormC + NormEC, NormEC);
}



float RawExtraErrs(c50_context *Context, CaseCount N, CaseCount E)
/*    ------------  */
{
    float	Val0, Pr;

    if ( E < 1E-6 )
    {
	return N * (1 - exp(log((double) Context->options.confidence_factor) / N));
    }
    else
    if ( N > 1 && E < 0.9999 )
    {
	Val0 = N * (1 - exp(log((double) Context->options.confidence_factor) / N));
	return Val0 + E * (RawExtraErrs(Context, N, 1.0) - Val0);
    }
    else
    if ( E + 0.5 >= N )
    {
	return 0.67 * (N - E);
    }
    else
    {
	Pr = (E + 0.5 + Context->pruning.confidence_coefficient/2
		+ sqrt(Context->pruning.confidence_coefficient * ((E + 0.5) * (1 - (E + 0.5)/N) + Context->pruning.confidence_coefficient/4)) )
	     / (N + Context->pruning.confidence_coefficient);
	return (N * Pr - E);
    }
}



/*************************************************************************/
/*									 */
/*	If there are differential misclassification costs, the weights	 */
/*	may have been artificially adjusted.  Fix the distributions so	 */
/*	that they represent the "true" (possibly boosted) weights	 */
/*									 */
/*************************************************************************/


void RestoreDistribs(c50_context *Context, Tree T)
/*   ---------------  */
{
    DiscrValue	v;
    ClassNo	c;

    if ( T->NodeType )
    {
	ForEach(v, 1, T->Forks)
	{
	    RestoreDistribs(Context, T->Branch[v]);
	}
    }

    if ( T->Cases >= MinLeaf )
    {
	if ( Context->costs.weighted )
	{
	    T->Cases = 0;
	    ForEach(c, 1, Context->schema.max_class)
	    {
		Context->class_sum[c] = (T->ClassDist[c] /= Context->costs.weight_multipliers[c]);
		T->Cases += T->ClassDist[c];
	    }
	}
	else
	{
	    ForEach(c, 1, Context->schema.max_class)
	    {
		Context->class_sum[c] = T->ClassDist[c];
	    }
	}

	T->Leaf   = SelectClass(Context, 1, true);
	T->Errors = T->Cases - T->ClassDist[T->Leaf];
    }
}



/*************************************************************************/
/*									 */
/*	See whether empty branches can be formed into subsets.		 */
/*	For the first trial only, and when not generating rulesets,	 */
/*	combine leaves with the same class.				 */
/*									 */
/*************************************************************************/


void CompressBranches(c50_context *Context, Tree T)
/*   ----------------  */
{
    DiscrValue	v, vv, S=0;
    int		Bytes;
    Tree	Br, *OldBranch;
    ClassNo	c;
    Boolean	EmptyOnly;

    EmptyOnly = Context->trees.trial || Context->options.rules;

    if ( T->NodeType )
    {
	/*  LocalSet[v] is the new branch number to which branch v belongs  */

	std::unique_ptr<DiscrValue[], decltype(&free)> LocalSet(
            AllocZero(T->Forks+1, DiscrValue), &free);

	ForEach(v, 1, T->Forks)
	{
	    Br = T->Branch[v];
	    CompressBranches(Context, Br);

	    /*  Don't check if compression impossible  */

	    if ( v == 1 || T->Forks < 4 || Br->NodeType ||
		 ( EmptyOnly && Br->Cases >= MinLeaf ) )
	    {
		vv = v + 1;
	    }
	    else
	    {
		/*  Check whether some previous branch is mergeable.
		    For Context->trees.trial 0, leaves are mergeable if they are
		    both empty or both non-empty and have the same class;
		    for later trials, they must both be empty  */

		for ( vv = 2 ; vv < v ; vv++ )
		{
		    if ( ! T->Branch[vv]->NodeType &&
			 ( EmptyOnly ? T->Branch[vv]->Cases < MinLeaf :
			     ( T->Branch[vv]->Cases < MinLeaf ) ==
				 ( Br->Cases < MinLeaf ) &&
			     T->Branch[vv]->Leaf == Br->Leaf ) )
		    {
			break;
		    }
		}
	    }

	    /*  If no merge was found, this becomes a new branch  */

	    LocalSet[v] = ( vv < v ? LocalSet[vv] : ++S );
	}

	if ( S < T->Forks )
	{
	    /*  Compress!  */

            const DiscrValue Forks = S;
            std::unique_ptr<Set[], c50_set_vector_deleter> Subsets(
                Alloc(Forks+1, Set), c50_set_vector_deleter{Forks});
            std::unique_ptr<Tree[], decltype(&free)> Branches(
                Alloc(Forks+1, Tree), &free);
            OldBranch = T->Branch;

            // Complete fallible allocations while the original tree owns all
            // children. The following merge loop retains its arithmetic order.
            Bytes = (Context->schema.max_attribute_value[T->Tested]>>3) + 1;
            ForEach(v, 1, T->Forks)
            {
                const DiscrValue Group = LocalSet[v];
                if ( Branches[Group] ) continue;
                Br = Branches[Group] = OldBranch[v];
                if ( ! Br->ClassDist )
                    Br->ClassDist = AllocZero(Context->schema.max_class+1, CaseCount);
                Subsets[Group] = AllocZero(Bytes, Byte);
            }
	    S = 0;

	    ForEach(v, 1, T->Forks)
	    {
		if ( LocalSet[v] > S )
		{
		    S++;
		    Br = Branches[S];

		    /*  Must include N/A even when no cases  -- otherwise
			reader gets the branches muddled  */

		    SetBit(v, Subsets[S]);

		    ForEach(vv, v+1, T->Forks)
		    {
			if ( LocalSet[vv] == S )
			{
			    SetBit(vv, Subsets[S]);

			    Br->Cases  += OldBranch[vv]->Cases;
			    Br->Errors += OldBranch[vv]->Errors;
			    ForEach(c, 1, Context->schema.max_class)
			    {
				Br->ClassDist[c] += OldBranch[vv]->ClassDist[c];
			    }
			}
		    }
		}
		else
		{
		    FreeTree(OldBranch[v]);
		}
	    }

	    T->Subset = Subsets.release();
	    T->Branch = Branches.release();
	    T->NodeType = BrSubset;
	    T->Forks = S;
	    Free(OldBranch);
	}
    }
}



void SetGlobalUnitWeights(c50_context *Context, int LocalFlag)
/*   --------------------  */
{
    Context->costs.unit_weights = ( LocalFlag != 0 );
}

}  // namespace c50::core
