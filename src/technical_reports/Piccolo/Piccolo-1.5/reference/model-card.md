---
language:
- en
- zh
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- custom_code
- decision-model
- bidirectional-attention
- vision-language
- agentscope
- piccolo
---

# Piccolo1.5-27B

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:12px 0">
<a style="display:inline-flex;margin:0" href="https://github.com/agentscope-ai/Piccolo"><img style="display:block;margin:0" src="https://huggingface.co/agentscope-ai/Piccolo-27B/resolve/main/assets/links/project.png" width="87" height="28" alt="Project"></a>
<a style="display:inline-flex;margin:0" href="https://huggingface.co/agentscope-ai/Piccolo1.5-27B"><img style="display:block;margin:0" src="https://huggingface.co/agentscope-ai/Piccolo-27B/resolve/main/assets/links/huggingface.png" width="128" height="28" alt="Hugging Face"></a>
<a style="display:inline-flex;margin:0" href="https://decisionplayground.agentscope.io/"><img style="display:block;margin:0" src="https://huggingface.co/agentscope-ai/Piccolo-27B/resolve/main/assets/links/decision.png" width="169" height="28" alt="Decision Playground"></a>
</div>

**Piccolo1.5-27B** is a vision-language decision model for agents. Given a question and context such as a conversation, document or screenshot, it scores the candidate answers together and returns a probability for each one. Agents can use these probabilities to choose a tool, select relevant context or check what appears on a screen.

For example, if a user asks for a free time slot without making a booking, Piccolo can rank reading the calendar above creating an event. The calling application decides whether to act.

| Checkpoint | Piccolo1.5-27B |
| --- | --- |
| Architecture | `PiccoloLoopModel` based on Qwen3.5 |
| Physical layers | 64 language layers and 27 vision layers |
| Layer calls for one image scoring pass | 88 language and 27 vision |
| Parameters | 27.36B |
| Weights | BF16, 11 Safetensors shards (54.71 GB) |
| Processor limit | 262,144 tokens per encoded question, including the template and any image tokens |

During scoring, full-attention layers can read the entire prompt in both directions. Gated DeltaNet layers remain causal. The processor rejects inputs above its token limit without truncating them.

## Download

The default revision (`main`) uses **PiccoloLoop**. It runs selected blocks twice with shared weights. The [inference settings](#inference-settings) list the blocks and mixing coefficients.

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) to download the version you want.

**Loop (default)**

```bash
hf download agentscope-ai/Piccolo1.5-27B --local-dir Piccolo1.5-27B
```

**Single pass (`no-loop`)**

This revision loads `PiccoloModel` with the same weights and runs each layer once. Use a separate directory if you keep both versions.

```bash
hf download agentscope-ai/Piccolo1.5-27B --revision no-loop --local-dir Piccolo1.5-27B-no-loop
```

The examples below use `main`. For `no-loop`, use `Piccolo1.5-27B-no-loop` as the directory in the install command and the Python `path` variable. When loading from the Hub by repository ID, pass `revision="no-loop"` to both `AutoProcessor.from_pretrained` and `AutoModel.from_pretrained`.

## Reference inference

Use a fresh Python 3.12 environment with PyTorch 2.11 and Transformers 5.19.0. Review the downloaded Python files before enabling `trust_remote_code=True`. The example loads the whole model on a single device. Use a BF16-capable GPU with room for the weights and activations, or a CPU with sufficient memory.

```bash
python -m pip install -r Piccolo1.5-27B/requirements.txt
```

### Choose a tool

Call `model(**inputs)` to score candidates. Piccolo does not support `model.generate()`. Each question produces a separate distribution over its candidates. The keys in `item.option_keys` follow the same order as the probabilities.

```python
import torch
from transformers import AutoModel, AutoProcessor

path = "Piccolo1.5-27B"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
model = AutoModel.from_pretrained(
    path,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
).to(device).eval()
print(type(model).__name__)  # PiccoloLoopModel on main, PiccoloModel on no-loop

request = {
    "state": "Find a free 30-minute slot on my calendar tomorrow. Do not book it yet.",
    "questions": {
        "next_action": {
            "type": "choice",
            "instructions": "Which tool should the assistant call next?",
            "criteria": {
                "create_event": "Reserve a 30-minute slot.",
                "list_events": "Read tomorrow's calendar to find gaps.",
                "send_invite": "Email a meeting invitation.",
            },
        }
    },
}


@torch.inference_mode()
def decide(request):
    for item in processor.encode_request(request):
        result = model(**item.inputs.to(device))
        scores = dict(zip(item.option_keys, result.probabilities[0].tolist(), strict=True))
        print(item.question_id, max(scores, key=scores.get), scores)


decide(request)
```

For this request, the highest-scoring option is `list_events`. The scores are relative to the supplied options. Include a fallback such as `ask_user` when none of the proposed actions may be suitable.

### Ask about an image

Save an invoice as `invoice.png` in the working directory and reuse `decide` from the first example. The key `page` connects the image in `assets` to the question's context.

```python
import base64
from pathlib import Path

png = base64.b64encode(Path("invoice.png").read_bytes()).decode("ascii")
decide({
    "state": {"image": "page"},
    "assets": {"page": {"type": "image", "format": "png", "data_base64": png}},
    "questions": {
        "has_total": {
            "type": "noul",
            "instructions": "Does the invoice show a total amount due?",
        }
    },
})
```

A `noul` question returns scores for `false` and `true`. For an ordered rating, use `score` with a list of up to ten descriptions in `criteria`. The returned keys start at `"0"`.

### Explain a decision

In Transformers, set `rationale` on the question to request an explanation after scoring. The following example reuses the calendar request and limits the explanation to 128 new tokens.

```python
request["questions"]["next_action"]["rationale"] = True
item = processor.encode_question(request, "next_action")
inputs = item.inputs.to(device)
inputs["rationale_max_new_tokens"] = min(128, inputs["rationale_max_new_tokens"])
with torch.inference_mode():
    result = model(**inputs)
print(processor.decode_rationale(result.rationale_ids[0]))
print(result.rationale_finish_reason[0])
```

The finish reason is `stop` when the model reaches a stop token or `length` when it reaches the token limit. The explanation may be in Chinese even for an English request.

## Evaluation

All scores below were measured with the [Loop schedule](#inference-settings).

Table 3 of *Piccolo-1.5: Multimodal Decision Models through Data-Driven Recursive Self-Improvement* reports the following scores for **Piccolo-1.5-27B** across 79 benchmarks. Scores range from 0 to 100. Appendix I lists all 79 benchmark scores.

| Text (43) | Multimodal (20) | Cybersecurity (16) | Overall mean |
| ---: | ---: | ---: | ---: |
| 79.69 | 72.79 | 67.28 | **73.25** |

Each domain covers six capabilities. The overall mean gives equal weight to all 18 capabilities. For cybersecurity, the paper reports results on the Public split of the [Agent Cyber Decision Index](https://github.com/agentscope-ai/AgentCyberDecisionIndex) across 16 benchmarks and 8,676 scoring units.

<details>
<summary>Results on the 18 standalone benchmarks from Table 6</summary>

These benchmarks are part of the 79 above. Counts use each benchmark's evaluation unit. For example, HarnessJevBench Hard scores workflows and DataJevBench scores individual decisions.

| Benchmark | Metric | Count | Score |
| --- | --- | ---: | ---: |
| JevBench 231 | Accuracy | 231 | 95.24 |
| OpenDecisions | Capability score | 2,352 | 87.37 |
| MMDM | Single-answer accuracy | 4,112 | 81.15 |
| DecisionPivot Core | Accuracy | 7,800 | 87.58 |
| DecideBench v2 | Accuracy | 450 | 91.56 |
| JevAdvBench | Clean accuracy | 862 | 93.85 |
| HarnessJevBench Hard | Workflow accuracy | 295 | 85.93 |
| DataJevBench | Accuracy | 500 | 85.00 |
| AgentDecisionBench L2 Shift | Macro accuracy | 100 | 95.45 |
| VisualDecisionBench | Hard accuracy | 1,402 | 88.82 |
| JevOCRBench | AUROC | 2,267 | 95.88 |
| COCO-12 | Exact set match | 4,952 | 67.06 |
| RefCOCO+ | IoU ≥ 0.5 | 1,500 | 78.93 |
| ScreenSpot v2 | Point or status | 1,272 | 63.36 |
| OSWorld-G | Point or refusal | 564 | 33.33 |
| AndroidControl | Full action, IDD High | 3,853 | 71.53 |
| Mind2Web | Cross-task step success | 1,256 | 43.71 |
| WebLINX | Unconditional, test IID | 2,013 | 18.21 |

VisualDecisionBench covers 1,700 questions across 1,402 images. RefCOCO+ uses 750 images from UNC testA and 750 from testB, with one expression per image.

</details>

### Inference settings

The reported evaluation used SGLang with BF16 and tensor parallel size 1. The default Transformers checkpoint specifies the same block schedule in `config.json`. Each block completes both passes before the next block starts. Layers outside these blocks run once.

The table uses zero-based, inclusive layer numbers. In `loop_config`, the end index is exclusive. For example, `[24, 36]` covers layers 24 through 35. On each pass the model updates the hidden state with `h + α × (block(h) − h)`, using the coefficient for that pass.

| Component | Repeated layers | First pass | Second pass | Total layer calls |
| --- | --- | ---: | ---: | ---: |
| Language | 24–35, then 36–47 | 1.0 | 0.375 | 88 |
| Vision | None | — | — | 27 |

For serving, use the [Piccolo SGLang plugin](https://github.com/agentscope-ai/Piccolo/tree/main/inference/sglang). It reads the loop schedule from the checkpoint. Use Transformers for `rationale` with PiccoloLoop.

## License

[Apache License 2.0](./LICENSE). Third-party components retain their respective licenses.
