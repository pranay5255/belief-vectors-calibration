# Repository Agent Guidelines (`AGENTS.md`)

## Communication & Analysis Style

When explaining experiments, interpreting results, comparing hypotheses, or writing analysis reports in this repository, **always use clear, plain language** that makes the core insight immediately understandable and communicates *why* a behavior is surprising or important.

### Required Structure for Explaining Findings
For each empirical result, anomaly, or mechanistic finding:

1. **Lead with a plain-English takeaway.** State what happened in everyday terms before introducing formulas or technical labels.
2. **Explain what you would normally expect (and why).** Anchor expectations in intuition, prior papers, or the repository's earlier hypotheses (e.g., `README.md`).
3. **Explain what actually happened.** Use concrete, easy-to-compare numbers (counts, percentages, percentage-point shifts) so the surprise lands immediately without requiring the reader to decode jargon.
4. **Compare directly against prior hypotheses or baselines.** Explicitly note what assumption held, broke, or was confounded.
5. **State evidence strength and caveats honestly.** Always distinguish strong, well-controlled findings (fresh data, exact matched controls) from tentative or confounded leads (reused datasets, small denominators, missing/broken controls), and say clearly whether the evidence warrants further investigation.

### Language & Jargon Rules
- **Avoid unnecessary jargon.** Do not hide simple ideas behind dense notation (`Δ_belief`, `LEACE`, `CKA`, `AUROC`, `Selectivity Gap S`, etc.).
- **Translate when technical terms are needed.** If an exact metric or method name is necessary for precision, introduce it briefly in parentheses alongside a plain-English explanation (e.g., *"how cleanly the model separates true corrections from fake hints (Selectivity Gap)"* or *"blocking the word `UNKNOWN` at output time"*).
- **Be concise and direct.** Use short paragraphs, crisp bullet points, and scannable summary tables. Never pad responses with hype or overstate uncertain results.
- **Stay grounded in audited data.** Never cite retracted claims (see `Experiment2-stage2-report.md` §1) as established findings.
