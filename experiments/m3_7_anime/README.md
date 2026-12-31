# M3.7 · TV anime prompts on Qwen-Image-2512

## Question and design

Can we get the lighter lines and flat shadows of a TV anime frame from the same 2512 checkpoint? Inspect the images side by side. Look at outlines, shadows, hair and facial detail, then check whether the rendering still conveys the character's age, expression and distinctive features. Keep the comparison qualitative.

Use **every anime case** from [M3.6](../m3_6_checkpoint/README.md). Its anime subset contains ten fictional adult briefs, with 10 standard prompts, three variants omitting both corner instructions and eight attribute rewrites. Each of the 21 prompts has seeds 3301, 3302 and 3303. This gives 63 pairs with no seed selection. Reuse the archived 2512 output for each case. No realistic images enter the experiment.

### Prompt changes

Replace the style prefix in each positive prompt with this exact text.

> A single frame from a modern Japanese 2D TV anime. Thin, clean contour lines. Flat colors with one crisp cel-shadow tone. Expressive anime eyes, a simple nose and mouth, and a few fine lines to show age. Draw the hair in grouped locks with broad, simple highlights.

Append these terms to each case's own negative prompt.

> heavy black outlines, cross-hatching, dense pen strokes, etched skin texture, sculpted facial shadows, individually rendered hair strands, glossy 3D rendering

Every other word stays unchanged, including the existing attribute edits and corner omissions. This tests the two changes together. It cannot isolate their individual effects. Use the [same release and weights](../m3_6_checkpoint/README.md#release-and-license-check), BF16, 768 × 960, 30 steps and true CFG 4. The [design](design.py) and [tests](../../tests/test_anime_prompts.py) fix the full plan digest to `bf2729e5b5f9adec3a9f01d4581ea20449e196417dae7dea37a5c4738f300c6b`.
