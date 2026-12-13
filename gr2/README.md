# GR-2 · English reasoning lab

GR-2 reads a short passage, answers a question, and cites the sentences behind the answer. You supply the facts and rules in English. You can ask about one individual or ask who matches a description. The program finds the required depth itself.

> Ada is a botanist. Every botanist is curious. Ada is patient. Anyone who is curious and patient is observant.
>
> **Is Ada observant?** Yes. Ada is observant.

Remove “Ada is patient” and the answer becomes **Unknown**. Add “Ada is not observant” to the full passage and it becomes **Conflict**.

## Run locally

The branch includes [the trained checkpoint](gr2.pt) at about 96 MiB. Use Python 3.12. From this directory run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reason.py "Pip is a penguin. No penguin can fly. Can Pip fly?"
python server.py
```

Open [the lab](http://127.0.0.1:3000/) in a browser. Use `python server.py --port 3001` if GR-1 is already on port 3000. No external API or network connection is needed after setup. The local server only listens on loopback by default. This is a research demo with no public authentication layer.

From Python, reuse the reader so each question can share the model and sentence cache.

```python
import torch
from reason import Reasoner

torch.set_num_threads(2)
model = Reasoner()
result = model.ask(
    "Mira is a bird. All birds can swim. Dan is quiet. Luca is a bird.",
    "Who can swim?",
)
print(result["matches"])  # ['Luca', 'Mira']
print(result["proof"])
```

## Language and scope

Use single-word names, short properties and one fact or rule per sentence. The limits are 100 statements and 32 tokens per sentence. Examples include “Nia is patient”, “All robins are birds”, “No bird is silent”, and “If something is small and quiet, it is safe”. Some short verb phrases such as “needs care” are normalized to one property. Negation requires explicit negative evidence. There is no assumption that a missing assertion is false. Conflicting evidence stays local to the claim.

The language is controlled English. The model can misunderstand unsupported wording, and its confidence score is uncalibrated. Inspect the displayed interpretation and evidence. It does not generally resolve pronouns, model relationships between two individuals, handle exceptions, infer from common knowledge, or generate arbitrary conversational answers. The proof trace is a derivation under the parsed rules. It cannot certify the English interpretation.

## How it works

The two components were trained from scratch with PyTorch on CPU. GR-2 has 25,031,686 trainable parameters in total. The GR-1 weights are not required.

1. An eight-layer Transformer with 512 hidden units and eight attention heads predicts entity, premise and conclusion roles, including polarity. Training used 9,600 synthetic sentences over 400 updates with seed 19. Identity words are anonymized for tagging, then copied back from the text. A preprocessing layer handles tokenization, common inflections and some verb phrases. No graph, chain length or correct answer is supplied to the reader.
2. A neural network maps four evidence states to 256-dimensional prototypes. It learns evidence union, conjunction, negation and positive support from all 64 entries of the operation tables. It decodes the nearest prototype by cosine similarity. At inference, the program caches these predictions as a table. Only four discrete evidence states pass between steps.
3. A programmed forward-chaining controller applies the learned operations to the parsed rules until no new evidence appears. It records the first derivation of each positive or negative claim. “Who” queries repeat this process for each named individual. Proofs and English replies are rendered by code. Stopping, variable binding and the proof search algorithm are supplied explicitly.

This is a hybrid neural and symbolic experiment. The training task is sentence labeling plus operation learning. It does not demonstrate that a Transformer learned the proof algorithm from end-to-end question answering.

## Measurements

| Check | Result | Interpretation |
|---|---:|---|
| Fresh synthetic sentences | 980/1,000 | All token roles correct in a sentence |
| Previously unseen input patterns within that test | 222/224 | Same grammar, new anonymized token sequence |
| Paired rewiring | 400/400 triples | Original, changed answer and irrelevant edit all correct at 2, 4, 8 and 16 links |
| New wording | 440/440 | 11 unseen rule patterns, each reused in 40 generated examples |
| Handwritten development cases | 29/32 | Three rejected sentences counted as failures |
| Evidence operations | 64/64 | Training-set fit, since all combinations were trained |

[Raw metrics and individual predictions](metrics.json) · [Handwritten cases](english_cases.jsonl) · [Training log](training.jsonl)

The generated questions reuse a small grammar. The 440 examples cover just 11 novel syntactic forms. The handwritten set was used for debugging, including a change to distinguish “Tess plays piano” from a universal rule. It is not a blind benchmark. The remaining rejected cases involve “neither … nor”, “People who study learn”, and a multiword predicate about conducting electricity. Only one seed was evaluated.

## Reproduce

```sh
python -m unittest -v
python evaluate.py
python train.py --seed 19 --steps 400 --batch 24 --out replica.pt
```

Evaluation uses the shipped gr2.pt and rewrites metrics.json. For an independent training run use a separate output file as above. To evaluate that file, run in a separate copy of the directory with the replica named gr2.pt. Exact floating-point results can vary by PyTorch version and hardware. Training never uses the handwritten cases, third-party model weights or external evaluation records.
