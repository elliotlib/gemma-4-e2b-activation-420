<p align="center">
  <img src="hero.png" alt="Activation 420 — Gemma 4 E2B, with actual intervention coordinates" width="100%">
</p>

<h1 align="center">Activation 420 — Gemma 4 E2B</h1>
<p align="center">A sparse inference-time intervention for mathematical reasoning.</p>

<p align="center">
  <a href="https://huggingface.co/arcticoneai/gemma-4-e2b-activation-420">Hugging Face</a> &nbsp; | &nbsp;
  <a href="https://github.com/elliotlib/gemma-4-e2b-activation-420">GitHub</a> &nbsp; | &nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp; | &nbsp;
  <a href="#usage">Usage</a> &nbsp; | &nbsp;
  <a href="420_mask.json">Download mask</a>
</p>

---

Activation 420 is an experimental modification of Gemma 4 E2B's intermediate MLP activations during inference. It is distributed as a JSON manifest; the original checkpoint remains unchanged. The manifest contains 420 channel interventions across 29 of 35 transformer layers.

## What is included

- **Sparse edits:** selected activations are replaced or shifted before the MLP down projection.
- **Signed corrections:** an additive shift can be positive or negative. A fixed activation and a shift can coexist.
- **Model-independent packaging:** the base checkpoint and tokenizer are not included. The file is not a standalone pretrained model.

## Evaluation

<p align="center">
  <img src="results.png" alt="AIME 2026 scores and actual distribution of edited MLP channels" width="100%">
</p>

| Variant | Correct | Accuracy |
| :--- | ---: | ---: |
| Gemma 4 E2B | 9 / 30 | 30.0% |
| 184 channels | 10 / 30 | 33.3% |
| 384 channels | 10 / 30 | 33.3% |
| **Activation 420** | **15 / 30** | **50.0%** |

The 420-channel run generated 132,071 tokens across 30 problems, all reaching EOS. Temperature: 0.65. Context: 16,384 tokens. Maximum new tokens: 15,358 per problem.

**Evaluation scope:** channel selection used AIME 2026 itself. The scores are exploratory, not held-out or a controlled matched-budget causal comparison. Generalization has not been established.

---

## Files

| File | Description |
| :--- | :--- |
| [420_mask.json](420_mask.json) | Original mask; 420 unique coordinates, 69,980 bytes |
| [results.png](results.png) | Recorded scores and layer distribution |
| [hero.png](hero.png) | Visualization of the actual intervention coordinates |

The Hugging Face repository also contains [config.json](https://huggingface.co/arcticoneai/gemma-4-e2b-activation-420/blob/main/config.json), which describes the mask format and evaluation configuration.

## Usage

Download the original manifest and its configuration:

```bash
hf download arcticoneai/gemma-4-e2b-activation-420 420_mask.json config.json --local-dir activation420
```

A compatible Gemma 4 E2B checkpoint and an inference implementation with access to the layer MLP activations are required.

For every selected channel, apply the rule to the intermediate activation after the gated MLP product and before the down projection:

```python
# h = GELU(gate_proj(x)) * up_proj(x)
for entry in layer_entries:
    i = entry["channel"]
    h[..., i] = (entry["value"] if "value" in entry else h[..., i]) + entry.get("delta", 0.0)
# output = down_proj(h)
```

Layer and channel coordinates are zero-based. In the native BF16 experiment, cast the fixed values and shifts to BF16 before the operation. Leave every unlisted channel unchanged. When both fields are present, set the value first and add the shift second.

| Intervention type | Entries |
| :--- | ---: |
| Fixed value only | 48 |
| Fixed value + additive shift | 136 |
| Additive shift only | 236 |
| **Total** | **420** |

The original mask also preserves research provenance and control metadata. Operational fields are `layer`, `channel`, `value` and `delta`.

## Integrity

SHA-256 of `420_mask.json`:

```text
63be13ce6cc8544c8b6ec1e6dc9c3811661ab3114bd805a1b6b908affcce165b
```

Research artifact only. No weights or tokenizer are distributed.
