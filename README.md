## Fourth revision (R4)

The fourth revision changes the primary specification of the index and adds the analyses requested in the fourth-round report. Everything below is computed from the deposited files.

**Primary specification.** The primary AQI is now the two-component index `AQI = 0.714 S + 0.286 B` (the earlier weights 0.50/0.20 renormalised). The three-component index `0.50 S + 0.30 I + 0.20 B` is retained as the declared alternative. `aqi_core.py` defines both as `PRIMARY_WEIGHTS` and `ALTERNATIVE_WEIGHTS`; `make_figures.py` now draws the primary specification by default (`--spec SIB` for the alternative).

**New script: `scripts/06_revision4_analyses.py`.** It reproduces every number added or changed in R4:

1. the engagement–rating association within negative reviews (Section 3.6);
2. the headline results under the primary specification (Sections 4.3 and 4.7);
3. the sensitivity battery with S+B as baseline (Table 7);
4. the temporal decomposition under S+B (Tables 10–11);
5. Tables 12, 13, 17 and 18 with application and year fixed effects, standard errors clustered by application, t(5) confidence intervals and wild cluster restricted bootstrap p-values (Webb weights, 1,999 replications, `default_rng(42)`);
6. the reliability-cluster share including the 3,078 non-conforming `reliability` labels;
7. the NLP benchmark on all 124,953 reviews (Tables 21–23), and the index recomputed with mBERT sentiment labels.

```
python scripts/06_revision4_analyses.py                # full run, about 30 minutes
python scripts/06_revision4_analyses.py --boot 0       # without the bootstrap, about 2 minutes
python scripts/06_revision4_analyses.py --raw DIR      # adds the exact-text-duplicate row of Table 7
```

**New data file: `data/nlp_baseline_predictions.csv`.** Per-review VADER and mBERT (`nlptown/bert-base-multilingual-uncased-sentiment`) labels for all 124,953 reviews (`review_id, vader, mbert`), produced with the same settings as `02_nlp_benchmark.py`. It contains no review text. On the earlier benchmark subset (Gemini `mixed` excluded, n = 111,823) these predictions reproduce the previously reported figures exactly (VADER 0.542, mBERT 0.818, Gemini 0.832).
