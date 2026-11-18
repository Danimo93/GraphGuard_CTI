# Thesis edits TODO

Master checklist for all chapter edits under the new GNN-DL parity framing. Chapter 6+7 detail is in `chapter_6_7_todo.md`. Reference list is in `references.md`. Last updated 2026-05-15, morning.

---

## Section completion summary

### A. Old-framing claims that contradict the new numbers

- [x] Abstract fully reframed (paragraphs 2, 3, closing)
- [x] §1.1 Introduction Wu et al. [9] softened
- [x] §5.5 prose all updated
- [x] §5.6 prose all updated
- [x] §5.7 Comparison Across All Models full rebuild
- [x] §5.8 all bullets updated; negative-sampling bullet added (now seven bullets)
- [x] §6.1 Iteration History fully reframed
- [x] §6.2 Summary of Findings reframed under parity
- [x] §6.3.1 (RQ2) rewritten under parity
- [x] §6.3.2 deleted (feature informativeness), §6.3.3 renumbered to §6.3.2
- [x] §6.5 Limitations per-architecture FedProx μ sensitivity
- [x] §6.7 Future Work rewritten as five bold-lead-in items
- [x] §7 Implications moved inside §6 as §6.6
- [x] §7 Conclusion drafted, then rewritten to ~330 words

**Status: 32/32 = 100%**

### B. Self-contradictions between tables and prose

- [x] §5.3, §5.4, §5.5, §5.6 prose updated to match tables
- [x] §5.5 closing replaced
- [x] §5.8 language sweeps (adjacency, substrate)

**Status: 17/17 = 100%**

### C. Configuration mismatches with the winners file

- [x] §4.7.3 GNN encoder configs corrected
- [x] §4.8.4 federated configs corrected
- [x] Architecture-share Table XIII added
- [x] Fig. 4.8.(a) caption: 75 → 100 rounds

**Status: 14/14 = 100%**

### D. Dataset Table VIII errors

- [x] All Table VIII rows updated to debiased pool numbers
- [x] §4.4.4 prose and forward references corrected
- [x] §4.4.3 prose: 24 → 25 features
- [x] §4.5 prose: Wu et al. sentence split

**Status: 12/12 = 100%**

### E. Predictor-head bypass documentation

- [x] §4.6 skip-path features paragraph added
- [x] §4.7.3 decoder input dim documented
- [x] Verified against `ml/models/shared.py`

**Status: 3/3 = 100%**

### F. Acknowledgements and front matter

- [x] Acknowledgements verified
- [x] Page-113 TODO list removed
- [ ] Comment [9] in §3 / §5.1: resolve "4 vs 5 iterations" contradiction (narrative is four)

**Status: 2/3 = 67%**

### G. References audit

- [x] Reference list restructured (May 13-15 sessions)
- [x] [NEW REF] Huang cross-silo resolved to [57]
- [x] [NEW REF] Hsieh non-IID resolved to [58]
- [ ] **Citation drift against new reference list (May 15 priority)** — see `chapter_6_7_todo.md` Priority 1
- [ ] All [NEW REF] placeholders fully resolved
- [ ] Bibliography style verified IEEE bracket-only
- [ ] Optional: per-class oversmoothing references (Li et al. 2018, Chen et al. 2020) — only if analysis lands

**Status: 3/7 = 43%**

### H. Word count reduction

- [x] §4.5 EDA cut from ~8,170 to ~5,736 words
- [x] §6 Discussion + §7 Conclusion cut by ~700 words total
- [ ] §4.7 Model Architecture compression (~1,500 words) — biggest single lever remaining
- [ ] §6.3 additional ~100 words available (optional Liu et al., Sarhan/He compress)
- [ ] §4.4 Pipeline trim (~1,000 words)

**Status: 2/5 = 40%**

### I. Open questions

- [x] §7 Implications inside §6 Discussion as §6.6 — done
- [x] §5.8 value-pattern feature count settled (8 flat / 10 GNN, verified)
- [ ] Word-count target: hard 32K or soft?
- [ ] Per-class F1 breakdown for §5.5: include or defer?
- [ ] Negative-bucketing fix: documented as future work (in §6.7)
- [ ] Test-set comparability footnote location: §4.4 or §5.1?

**Status: 2/6 = 33%**

---

## Progress tracker

| Section | Items total | Items done | % |
|---------|-------------|------------|---|
| A. Old-framing claims | 32 | 32 | 100% |
| B. Self-contradictions | 17 | 17 | 100% |
| C. Configurations | 14 | 14 | 100% |
| D. Dataset Table VIII | 12 | 12 | 100% |
| E. Predictor-head bypass | 3 | 3 | 100% |
| F. Front matter | 3 | 2 | 67% |
| G. References audit | 7 | 3 | 43% |
| H. Word count | 5 | 2 | 40% |
| I. Open questions | 6 | 2 | 33% |
| **Total** | **99** | **87** | **88%** |

---

## Active todos for May 15 push

In priority order:

1. **Citation drift cleanup** against new reference list (see `references.md`) — chapter 6 and 7, then §4.5
2. **§7 conclusion typos** ("7,64,422" → "7,645,422", "artificial" → "artifactual")
3. **§6.2 and §7 verification** that the main-RQ italic blocks landed correctly
4. **Optional word-count cuts** in §6.3, §6.5, §6.6
5. **Discrepancy/redundancy hunt** across chapter 6 and 7
6. **§F front matter**: §3 / §5.1 iteration count contradiction
7. **Abstract reframe** if not yet complete
8. **§4.7 model architecture compression** (~1,500 words, biggest word-count lever remaining)

Final formal deadline: May 20. Target submission: today.
