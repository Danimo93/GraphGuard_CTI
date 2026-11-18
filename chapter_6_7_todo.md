# Chapter 6 + 7 edit todo

Living checklist for the discussion and conclusion chapters. Status of chapters 4 and 5 is in `thesis_edits_todo.md`. Reference list (canonical) is in `references.md`. Last updated 2026-05-15, morning.

---

## Done in previous chats

### §4.8

- [x] Cross-silo framing and reference [57] added
- [x] Fig. 4.8.(a) caption updated to "Simulated cross-silo federated training protocol"

### §6 intro

- [x] Three opening paragraphs merged into two
- [x] Throat-clearing trimmed
- [x] "We believe" / "In our opinion" hedges removed
- [x] DSR reference [29] added
- [x] RQ-to-objective mapping inline (O.1→RQ2, O.2→RQ1, O.3→RQ3)
- [x] Bold "O.1: title" objective labels (no parentheses)
- [x] Per-tier numbers cut from objective paragraphs
- [x] Forward references to §6.2 in each objective paragraph
- [x] Cross-silo mention in Objective 3
- [x] Closing sentence shortened

### §6.1

- [x] Iteration 4 hyperparameters: 7→4 epochs, 15→30 patience, 50→100 rounds
- [x] Negative-sampling alignment fix added to Iteration 4
- [x] Hsieh et al. [58] citation added for running-statistic noise mechanism
- [x] DSR [29], FEDS [30], FedProx [32] reference renumbering applied
- [x] "FedAvg[10]" spacing fix

### §6.2

- [x] FedAvg/FedProx differences (0.4 / 1.8 / 5.9) verified
- [x] "Also," filler cut from RQ2 verdict
- [x] Type-pair caveat sentence restructured with "so"
- [ ] **Main RQ added in italics at §6.2 opening** (in progress at end of last session — verify it landed)

### §6.3.1 (RQ2)

- [x] "Fig. 74.5.1.(b)" typo fixed
- [x] Grammar smoothed on "architectural advantage published GNN literature does transfer"
- [x] Closing "A finer reading qualifies..." paragraph cut

### §6.3.2 (RQ3)

- [x] "5.4 points" Fed GAT FedAvg shortfall verified

### §6.4

- [x] "approval... were obtained" → "was obtained"

### §6.5

- [x] HPC outage paragraph added (moved from §7)
- [x] "FedSage+ addresses, is also" comma fix
- [x] Federated training times updated to 18.6-19.2 minutes

### §6.7

- [x] Rewritten as five bold lead-in items (Scaling, Richer features, Missing-neighbor, Cross-tier ensemble, Formal privacy)
- [x] LightSecAgg reference removed
- [x] Bouharoun [27] peer-to-peer item dropped

### §7 Conclusion

- [x] Full rewrite to three-block structure (Answer, Contribution, Limitations + Next Step)
- [x] Word count ~330 (target 300-320, close)
- [x] HPC paragraph moved to §6.5
- [x] Cross-silo framing in dataset sentence
- [ ] **Main RQ added in italics with §1.3 cross-reference** (in progress — verify it landed)
- [ ] **Typo: "7,64,422" → "7,645,422"**
- [ ] **Typo: "artificial and methodological" → "artifactual and methodological"**

### §6.6 grammar fix

- [x] Sentence fragment fixed (last item of previous session)

---

## Outstanding work for May 15

### Priority 1: Citation drift against new reference list

Reference list was renumbered again on May 14-15. Check `references.md` for canonical numbers. Suspected errors in current thesis:

- [ ] §6.3.1: "Hamilton et al. [22] motivate GraphSAGE" → likely [20]
- [ ] §6.3.1: "the direction reported in [16]" → likely [17] (Y. Zhang EGNN)
- [ ] §6.7: "R-GCN's basis decomposition [21]" → likely [19]
- [ ] §6.7: "Peng et al.'s FKGE [26]" → likely [25]
- [ ] §6.5: "FedSage+ [25] addresses" → likely [24]
- [ ] §4.5 line 1877: "Sarhan et al. [26]" → verify [26]
- [ ] §4.5 line 1885: "He et al. [23]" → verify [23]
- [ ] §6.3.2: every Sarhan, He, K. Zhang citation → verify against new list

Recommended approach: full chapter 6 and 7 readthrough with `references.md` open, one citation at a time.

### Priority 2: §7 typos

- [ ] "7,64,422" → "7,645,422"
- [ ] "artificial and methodological" → "artifactual and methodological"
- [ ] Verify main RQ italic block landed correctly

### Priority 3: §6.2 opening verification

- [ ] Verify main RQ italic block at §6.2 opening landed correctly

### Priority 4: Optional word-count cuts

- [ ] §6.3.1: Liu et al. [16] opening paragraph (~70 words) — weakly relevant to parity finding
- [ ] §6.3.2: Opening Sarhan/He/Zhang paragraph (~110 words) — could compress
- [ ] §6.5: ~50 words from privacy-argument paragraph
- [ ] §6.6: Trim "matched feature, split, and loss conditions" enumeration

### Priority 5: Discrepancy/redundancy hunt

- [ ] Full chapter 6 readthrough for restatement of facts across sections
- [ ] Chapter 7 → chapter 6 redundancy check (now that conclusion is condensed, verify nothing important got cut and nothing redundant remains)
- [ ] Verify intentional drop of "Privacy-utility frontier NIS2 [14] encourages and GDPR [13] constrains" — weakens legal red thread to §6.7

---

## Word count status

| Section | Current | Target |
|---------|---------|--------|
| §6 intro | ~330 | ~280 |
| §6.1 | ~910 | ~860 |
| §6.2 | ~510 | ~490 |
| §6.3.1 | ~520 | ~480 |
| §6.3.2 | ~570 | ~470 |
| §6.4 | ~150 | ~150 |
| §6.5 | ~510 | ~420 |
| §6.6 | ~620 | ~580 |
| §6.7 | ~330 | ~330 |
| §7 | ~330 | ~310 |
| **Total** | **~4,780** | **~4,370** |

Roughly ~400 words above target. Mostly recoverable from §6.3.1, §6.3.2, §6.5, §6.6 optional cuts.
