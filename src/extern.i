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
/* Modified 2026 by Geoffrey Mainland. */



extern	int		NCPU;

extern	int		LineNo,
			ErrMsgs,
			AttExIn,
			TSBase;

extern	String		FileStem;

extern	float		SampleFrac;

extern double		**DFreq;

extern	float		*Gain,
			*Info,
			*EstMaxGR;

extern	ContValue	*Bar;

extern	double		GlobalBaseInfo,
			**Bell;

extern	Byte		*Tested;

extern	Set		**Subset;
extern	int		*Subsets;

extern	EnvRec		GEnv;

extern	Byte		**Fires,
			*CBuffer;

extern	int		*CovBy,
			*List;

extern	float		AttTestBits,
			*BranchBits;
extern	int		*AttValues,
			*PossibleCuts;

extern	double		*LogCaseNo,
			*LogFact;


extern	int		KRInit,
			Now;

extern	FILE		*TRf;
extern	char		Fn[500];

extern	FILE  		*Of;
