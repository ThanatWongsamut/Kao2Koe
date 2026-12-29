# M1.6 evaluation protocol

This exploratory study targets six lines chosen from M1.5. Reuse all 540 original clips and synthesize two [alternative inputs](scripts.json) for each of six lines with the same 12 reference files and three noise seeds. Retain all attempts. Always compare transcripts with the **original** script using the unchanged M1.5 spelling rules. Keep every alternative paired with its own original voice, sentence, language and seed.

## Selection rules

Group candidates by voice, language and intended line. Compare fixed seeds 42, 1729 and 2026, the highest ECAPA margin among original seeds, and the following automatic rule.

1. Prefer ECAPA rank 1 in the 12-reference pool.
2. Minimize edit distance after M1.5 spelling normalization using Whisper medium with the target language specified.
3. Maximize ECAPA margin over the strongest rival.
4. Resolve ties by original, then A, then B, and by seed order 42, 1729, 2026.

Apply the rule to three original takes across all languages. For the six studied lines also compare three takes per alternate, all nine together and an adaptive strategy. The adaptive rule starts with the three originals and evaluates the other six only if none passes both ECAPA and the medium wording check. Count candidates required for each policy. Seed 42 is the primary fixed baseline.

## Checks kept out of selection

Report Whisper medium match rates as in-sample diagnostics. Check the chosen clips using Whisper small and WavLM, neither used to choose candidates. Both Whisper checkpoints share a model family, so agreement cannot establish pronunciation. Report paired gains and losses for the secondary transcript check. Review a subset of paired audio in shuffled order with the intended text visible and candidate identities hidden. Keep notes separate from native listener evaluation. No tuning of the selection rule on the secondary scores.
