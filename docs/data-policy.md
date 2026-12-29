# Kao2Koe data policy

This policy guides the collection, use, and release of material for [Kao2Koe research](research-plan.md). It applies to artwork, portraits, recordings, scripts, listening panels, generated samples, and derived features. The project is in the planning stage. This repository contains no research dataset or trained weights.

**Keep personal material out of GitHub.** Do not upload participant recordings, identifiable portraits, private contact details, or signed forms to commits, issues, discussions, or pull requests. Before collecting data, the study lead must set up an access-controlled intake channel and give participants a private way to ask questions or withdraw.

## Decide what each item can be used for

Record permission separately for each use. If evidence is missing, unclear, expired, or disputed, hold the item out of that use until the issue is resolved. Public availability alone does not establish permission.

| Intended use | Evidence to record |
|---|---|
| Creator audition or saved voice | Permission to process the input, generate the requested audio, and retain a reusable reference if the creator chooses to save it |
| Listening study | Permission to show the image or play the recording to the specified reviewers and to use their ratings for the stated purpose |
| Training or model selection | Permission for the relevant learning or evaluation task, including feature extraction, comparison, and reuse of derived judgments |
| External processing | Permission to send the material to the named provider under the applicable service and location terms |
| Public release or commercial use | Separate checks for the specific samples, dataset, model weights, demo, or service being offered, including redistribution and attribution terms |

Using the creator workflow does not opt anyone into research. Keep saved voice references and creator uploads separate from research storage. Only independently approved records may enter a study.

## Obtain and document permission

- **Artwork and portraits.** Verify rights to the artwork, character, and photograph as applicable. For identifiable people, obtain permission for the proposed image and voice-design uses. Treat a portrait as inspiration for a fictional voice. Do not claim to recover or verify the person’s actual voice.
- **Performances and scripts.** Check rights to the recording and text. Obtain the performer’s informed agreement before using their voice for synthesis. Describe the intended languages, new dialogue, emotional variation, sharing, and reuse. Track the performer separately from each role.
- **Reviewers.** Explain which ratings and comments will be retained, who will see them, and whether they will inform model development. Use pseudonymous reviewer IDs and remove identifying details from free text.
- **Generated material.** Label it as synthetic. Record the generator, version, source assets, relevant terms, and allowed uses. Check every source in the chain before approving a derived item.

Keep a private rights record for each asset or group covered by the same agreement. Link it to the asset ID, source, checksum, allowed purposes, limits on sharing or location, evidence of consent or license, reviewer, approval date, expiry or review date, and deletion schedule. Keep names, contact details, and signed documents separate from experiment manifests.

## Check generator terms before preparing training images

Use the [M3.2 assessment](../experiments/m3_2_generators/README.md) for the exact release and inference route. Record any additional components, account agreements, attribution and limits on output use. The assessment covers fictional portraits for a separate speech adapter. A license label alone cannot authorize a specific training pair. Check source concepts, likenesses, individual images and recordings separately before admission. Keep the evidence and dated decisions private. Reassess distribution before releasing images or trained weights.

## Separate MiniMax H3-Image from research

Kao2Koe treats H3-Image as an optional creator tool where permitted. Under the standard terms, exclude H3-Image outputs and related results from adapter training, validation, benchmark construction, model selection, and preference optimization. This project rule also excludes crops, embeddings, captions, auditions, and ratings derived from those outputs. Converting a file or removing metadata does not change its origin.

For example, a commissioned portrait with training permission may qualify independently. An H3-Image sheet made from it and listener ratings based on that sheet stay outside the research dataset. Use the original portrait in a fresh panel with independently approved material.

Review the [third-party notices](../THIRD_PARTY_NOTICES.md) before using an external service. Any exception needs documented rights covering the proposed use and a recorded review before import.

## Protect the data throughout a study

1. **Before collection**, specify the purpose, minimum data needed, access roles, retention periods, backup expiry, and private contact route. Communicate these and the limits of withdrawal before enrollment.
2. **During storage**, restrict originals, voice references, embeddings, and identity mappings to authorized staff. Encrypt transfers and storage. Give reviewers only the material required for their assigned task. Treat reusable voice features as sensitive even after names are removed.
3. **Before each run**, check permissions and expiry for the exact purpose. Validate source IDs for every derived record. Keep related characters, performers, and synthetic voice families in one split. Save the dataset revision and the IDs used in each run so affected artifacts can be traced.
4. **At expiry or withdrawal**, pause affected uses, flag dependent samples and features, and remove ineligible rows from future runs. Review affected checkpoints and releases. Delete or restrict material according to the agreement and applicable obligations, including scheduled backup removal. Record the action and communicate the outcome privately.

Participants should use the private contact in their study materials and provide their participant or asset ID. For a public repository concern without that contact, open an issue requesting a private contact route with no identifying material. Maintainers should arrange private follow-up before asking for evidence. Copies already downloaded by others may remain available, and removal from a trained model may require retraining. Explain these limits before any public release.

## Review each release separately

The [Apache 2.0 license](../LICENSE) covers original project code and documentation. It does not grant permission to use a person’s voice or likeness, or license a separate dataset or model checkpoint. Before publishing research materials, verify redistribution rights, attribution, consent scope, and withdrawal status. Review samples and metrics for identification or voice-reproduction risks. Prefer aggregate results where individual samples are unnecessary.

For any approved dataset or model release, publish its own license and data or model card describing provenance, languages, permitted uses, limitations, and a contact route. Exclude assets with unresolved rights and keep the private rights register out of the release.
