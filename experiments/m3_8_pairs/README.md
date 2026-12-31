# M3.8 · Paired portraits for voice auditions

## Plan fixed before rendering

Build 144 candidates for the 24 original adult [character briefs](../m3_4_cast/design.py), with three seeds per style (3301, 3302 and 3303). Use the [M3.7 TV anime direction](../m3_7_anime/README.md) and the standard M3.6 photographic direction. Preserve the four original cues for every character. Exclude targeted edits and corner omissions. Use the [pinned Qwen-Image-2512 release](../m3_6_checkpoint/README.md#release-and-license-check), 768 × 960, BF16, 30 steps and true CFG 4.

The [plan](design.py) maps each candidate to its source. Reuse only exact matches on style, positive and negative prompts and seed from the standard 2512 runs. M3.6 supplies 27 realistic portraits, M3.7 supplies 30 anime portraits and M3.8 generates the remaining 87. Recheck hashes and grade all candidates together. The plan SHA-256 is `3050f54520a9edb56e7153c78d061980fca1172dcdaa76c55916ebe190b7b436`.

### Proposed visual screen for a private casting pilot

1. Apply the [M3.4 review and selection rules](../m3_4_cast/README.md). Check the original four cues, lower-right marks, framing, adult age consistency and visible defects. A portrait passes with four clear cues and no flags. Rank the three candidates per style independently, breaking exact ties by higher seed. Select before looking at embedding results. Always show a best available pair, even if it fails.
2. Inspect each chosen pair side by side. Record whether the designs plausibly depict the same fictional role, including broad age, hair, accessories and expression. A conflicting or uncertain pair stays on hold. Require both portraits to pass individually as well.
3. Use the frozen SigLIP 2 encoder to retrieve each chosen portrait from all 24 portraits in the other style. Shortlist only pairs that pass visual review and rank first in both directions on the full image. Report a stricter subset also matching both ways on center crops. Crop disagreements flag possible reliance on wardrobe or background. They do not prove the cause.
4. Report fixed-seed, all-candidate and seed-excluded results alongside selected pairs. Compare with M3.4 descriptively. This study changes the checkpoint, anime prompt and hardware together. The 24 development briefs have been seen before.

A shortlist suggests candidates for a private voice audition. Human review of the designs, separate permissions and listening tests are still needed before using image–voice pairs for training. No voice generation, pairing labels or training are part of this screen.
