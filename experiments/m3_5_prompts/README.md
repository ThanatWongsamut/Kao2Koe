# M3.5 · Controlled Qwen-Image prompt experiments

## Protocol fixed before rendering

[Plan](design.py) · [M3.4 baseline](../m3_4_cast/README.md) · [CLI bundle](bundle.py)

The [M3.4 screen](../m3_4_cast/results.json) flagged lower-right marks in 65/72 realistic and 3/72 anime portraits. We test whether changing the prompt prevents these shapes at generation time. We also test eight difficult cues. We preserve original files. All subjects are fictional adults from the original briefs. No third-party photos, audio, generated inputs or training examples go to Colab.

**Controls.** Reuse the exact M3.4 image for each character, style and seed. Use the same Qwen-Image checkpoint and weight checks, BF16, 768 × 960, 30 steps, true CFG 4 and trios of seeds 3301–3303. Render one unchanged 01 realistic trio first as a replication check, excluded from comparisons. Report differences even if the replay fails to reproduce exactly. Score every generated candidate with no favorable seed selection.

| Question | Intervention | New images |
|---|---|---:|
| Are the corner instructions helpful? | On realistic 01, 03, 04, 12, 14 and 24 remove the positive clean-edge wording, the negative overlay terms, or both, completing a 2 × 2 design with the archived control | 54 |
| Does photographic wording matter? | Replace only the realistic style prefix with a short photographic description, keeping both corner instructions | 18 |
| Does dropping both terms help anime? | Test all three previously marked anime briefs, 15, 16 and 23, using all seeds | 9 |
| Can we recover difficult cues? | Rewrite just one cue per experiment, keeping both corner instructions and both style prefixes | 48 |
| Does the setup reproduce M3.4? | Unchanged 01 realistic | 3 |

The six realistic briefs include two with some unmarked seeds and four with all seeds marked. This is a challenge set. The anime sample was selected on earlier marks. Never pool the duplicated controls across arms or compare a subset rate directly to the entire cast. Seeds are repeated observations. Report descriptive counts and paired wins and losses, without significance claims.

### Review rules

1. Mix saved controls and new images. Shuffle lower-right patches under opaque labels before scoring. Inspect the original crop and a fixed contrast aid. Count visible badge-like outlines, glyphs or stamp-like patches even when illegible. Record uncertain marks separately and count them as flagged in the primary analysis. Do not infer origin. Compare new control readings with the old register.
2. For each attribute inspect both styles and use the **original** cue as the target. Mix the original and revised trios without showing the condition or seed. Grade clear, partial or missing. Check the other three cues and apply the M3.4 quality rule, including major age conflict, wrong style, extra subjects, clipped head, obvious distortion or other lettering. For corner experiments also check all four cues and quality. A portrait passes only if all four are clear, quality is acceptable and no mark is flagged.
3. For corner tests count paired changes from marked to clean and from clean to marked. For cue tests count changes into and out of clear status. Track other cues lost, quality flags, corner marks and full passes. Separate changes to the two cues of 04. A change worth replicating must improve the primary count without reducing full passes. Treat a cue change with new losses in other cues as a trade-off. Check whether benefits recur across seeds, characters or styles. Do not combine the best changes and report them as a tested recipe.

The preset [plan](design.py) has SHA-256 `9347ba698480a86cfd7246798e551ed770b88b10b471cccc5b07882f6023cd39`. No human validation or training is part of this experiment.
