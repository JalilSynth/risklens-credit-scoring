/*---------------------------------------------------------------------------
  RiskLens: SAS replication of the scorecard logistic step.
  Runs on SAS OnDemand for Academics (free).

  1. Upload artifacts/sas/train_woe.csv and test_woe.csv to your ODA home
     folder (Server Files and Folders > Files (Home) > Upload).
  2. Set &path below if you used another folder, then run the whole program.
  3. Save the Results as HTML or PDF into sas/results/ of the repo and paste
     the coefficient table into sas/sas_coefficients.csv.

  The Python scorecard fits an unpenalized logistic regression on the same
  WoE columns, so the coefficients must match to ~4 decimals. Test AUC and KS
  are computed here independently of Python.
---------------------------------------------------------------------------*/
%let path = ~;

proc import datafile="&path/train_woe.csv" out=work.train dbms=csv replace;
  guessingrows=max;
run;
proc import datafile="&path/test_woe.csv" out=work.test dbms=csv replace;
  guessingrows=max;
run;

/* WoE columns are every w_ variable produced by the Python pipeline */
proc contents data=work.train(keep=w_:) out=work.vars(keep=name) noprint; run;
proc sql noprint;
  select name into :woevars separated by ' ' from work.vars;
quit;
%put NOTE: WoE variables = &woevars;

title "RiskLens scorecard: logistic regression on WoE (event = default)";
ods output ParameterEstimates=work.sas_coefs;
proc logistic data=work.train descending outmodel=work.lr_model;
  model target = &woevars / link=logit;
run;

title "Coefficients to compare with artifacts/sas/python_coefficients.json";
proc print data=work.sas_coefs noobs; var variable estimate stderr probchisq; run;

/* Score the hold-out set and measure AUC (Gini = 2*AUC - 1) */
proc logistic inmodel=work.lr_model;
  score data=work.test out=work.test_scored;
run;

title "Hold-out AUC";
ods output ROCAssociation=work.roc;
proc logistic data=work.test_scored descending;
  model target = p_1 / nofit;
  roc 'scorecard' p_1;
run;

/* KS: max distance between the score CDFs of goods and bads */
title "Hold-out KS (two-sample Kolmogorov-Smirnov)";
proc npar1way data=work.test_scored edf;
  class target;
  var p_1;
run;

/* Gains table by score decile */
proc rank data=work.test_scored out=work.ranked groups=10 descending;
  var p_1; ranks decile;
run;
title "Bad rate by risk decile (0 = riskiest)";
proc means data=work.ranked n mean min max maxdec=4;
  class decile; var target p_1;
run;
title;
