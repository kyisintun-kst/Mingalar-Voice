# Mingalar-Voice

Myanmar text-to-speech adaptation of WaveGen V-Spec.

**Team 2 — KYI SIN TUN · AYE CHAN PHYO**

## Model release

The final adaptation epoch 3 checkpoint is distributed through this repository's GitHub Releases, rather than the Git history. See `metadata/release_manifest.json` for its SHA-256, file size and provenance.

- File: `epoch003_weights91.pt` (422,196,407 bytes)
- Epoch: 3; updates: 73,563
- Snapshot: 515 trained parameter tensors, including LoRA parameters, expanded text embeddings, text modules and selected shared blocks.
- Base: [WaveGen](https://github.com/sh-lee-prml/WaveGen), [pretrained weights](https://huggingface.co/LeeSangHoon/WaveGen)

```bash
python scripts/download_model.py --repo kyisintun-kst/Mingalar-Voice
```

For a private repository, set `GITHUB_TOKEN` in your local environment. Never commit the token.

## Contents and scope

`training_source/` preserves the original source files from the epoch 3 Drive folder. `metadata/` includes the original training configuration, parameter inventory, exact vocabulary mapping, training report and checkpoint verification record.

**This is a checkpoint/source archive, not yet a standalone inference package.** The original training reconstruction code still references earlier local/Drive assets. Merely downloading this checkpoint does not make those paths portable. A portable inference entry point and an end-to-end generation test remain pending; do not treat the archived scripts as a one-command inference demo.

No training audio, dataset manifests, optimizer resume states or authentication credentials are included. The Drive source files are only read; they are not deleted or modified.

## Training scope

WaveGen V-Spec adaptation with expanded Myanmar character coverage, text ConvNeXt updates, rank-8 / alpha-16 linear LoRA, and direct updates to the last four shared blocks (`B_shared4`). The checkpoint contains the selected trained parameters, not all pretrained parameters.

## Attribution

Original WaveGen code and model remain subject to their upstream terms. This archive does not assign a new license to upstream materials or grant additional rights to datasets or voices. Consult the upstream repository and model card before reuse.
