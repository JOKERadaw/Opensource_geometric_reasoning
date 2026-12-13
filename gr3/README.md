# GR-3 · Learned reasoning with evidence checks

GR-3 answers questions over short English passages. It learns to decide which premises to request, which conclusions to record, when to stop and which answer to report. It uses the frozen GR-2 English reader. The demo exposes every action and the sentences behind each answer.

## A practical example

Try the fictional grant checklist in the demo.

> Ari is a student. Every student is enrolled. Anyone who is enrolled and local is eligible. Nia is local.
>
> Is Ari eligible?

The result is **Unknown**. The first two sentences support enrollment. Sentence three also requires local status. The only residency evidence concerns Nia. Select **Test “Ari is local.”** to see how adding this assumption changes the answer. Select **Undo** to return to the original passage.

The gap finder looks at unfulfilled requests after the model stops. It can suggest up to six single-fact trials. Before showing a suggestion, it checks that the reader recovers the intended fact and the controller produces a definite answer with the new fact. The suggestion is hypothetical. A failed requirement does not imply a negative answer unless the text supports one. The gap finder is a heuristic and may omit alternative explanations.

This is a research prototype for inspecting simple rules. Use synthetic cases. Have a person check the rule interpretation, source facts and exceptions before applying any policy. Do not rely on this demo to decide real eligibility.

## Architecture

![GR-3 model architecture and the recorded six-step trace](architecture.svg)

[Full-size diagram](architecture.png) · [Recorded example](example.json) · [Evaluation counts](metrics.json)

- The **frozen reader** has 24,766,982 parameters. It tags names, conditions, conclusions and polarity in short sentences. GR-3 uses the GR-2 grammar and adds a definite-subject clarification for ambiguous bare statements such as “Pip can fly”.
- The **learned policy** has 15,961 parameters. Each rule has a subject category, a conclusion and a set of premises. A small network embeds each premise's needed, known and present indicators. Max pooling combines the embeddings. Each row then receives the pooled message, a subject embedding and the two memory bits for its conclusion. The action head chooses ignore, request or write. The halt head pools across rows and chooses continue or stop. On stop, an answer head reads support for the question and its opposite to predict True, False, Unknown or Conflict.
- The **programmed parts** allocate signed memory addresses, match names, initialize the query and its opposite as needed, and route the policy's actions in parallel. Requests mark premises as needed. Writes mark conclusions as known. Memory is monotone. The runtime has no symbolic rule-validity check, closure test or GR-2 solver fallback. If the learned policy fails to stop within twice the number of signed addresses plus three steps, inference fails explicitly. Traces, natural-language summaries and what-if trials are rendered by code.
- **Training** uses imitation learning. A symbolic teacher supplies action, stop and readout labels on small random graphs. Training uses teacher states. Evaluation rolls out the policy's own decisions. Each seed used 800 updates, 48 graphs per update, 18 rows per graph, up to two premises per row and planted paths of one to four links. This is a supervised graph policy, not end-to-end discovery of reasoning from English or unrestricted conversation.

## Run locally

Use Python 3.12. Keep the adjacent gr2 folder with model.py, reason.py and gr2.pt. The downloaded demo archive contains those dependencies. For a fresh Git checkout use

```sh
git clone --branch gr3-learned-reasoning --single-branch https://github.com/JOKERadaw/Opensource_geometric_reasoning.git
cd Opensource_geometric_reasoning/gr3
```

From the gr3 directory run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python engine.py
python -m unittest -v
python serve.py
```

Open [the English lab](http://127.0.0.1:3000). A different local port can be selected with `python serve.py --port 3003`. The local demo needs no external API. It has no authentication and binds to loopback by default.

```python
from engine import GR3
model = GR3()
result = model.ask(
    "Leo is a bird. No bird can swim. Leo can swim.",
    "Can Leo swim?",
)
print(result["answer"], result["proof"])
```

## Results and limitations

| Test | GR-2 | GR-3 |
|---|---:|---:|
| Handwritten English development set | 29/32 | 29/32 |
| Complete triples with a changed path and an unrelated edit | 150/150 | 150/150 |
| Updates for a 30-link single path | 30 | 61 |

Both systems rejected the same three handwritten examples. GR-3 matched GR-2's answer accuracy here and took more update rounds. The main change is how decisions are made. The 150 triples use a narrow template with 30 cases each at 2, 4, 8, 16 and 30 links. On original single-proof cases, removing one randomly chosen cited sentence produced Unknown 150/150 times. Removing an uncited sentence preserved the answer 150/150 times. These results are specific to this generator.

| Policy seed | 56 rows, up to 2 premises | 80 rows, up to 4 premises |
|---|---:|---:|
| 31, default | 1,000/1,000 | 1,000/1,000 |
| 73 | 1,000/1,000 | 999/1,000 |
| 109 | 1,000/1,000 | 1,000/1,000 |

All three checkpoints used the same 2,000 unseen graph inputs. These are counts of correct final answers against an independent forward-closure implementation. The one miss was a failure to halt on a wider graph. Action and stop comparisons with the teacher are also recorded. These graphs bypass English parsing.

Support for English is limited to short unary rules, conjunction, explicit negation and named subjects. The reader can misinterpret pronouns, multiword properties, ambiguity, relationships and exceptions. No external documents or world knowledge are consulted. A proof trace records model actions and does not guarantee their correctness.

## Reproduction

```sh
python benchmark.py
python fit.py --seed 31 --out replica.pt
python fit.py --seed 73 --out replica-73.pt
python fit.py --seed 109 --out replica-109.pt
```

The benchmark uses the shipped policy.pt, policy-73.pt and policy-109.pt. It rewrites metrics.json and example.json. It reads the cases in gr2/english_cases.jsonl. Training uses no GR-2 weights or English examples. The GR-2 reader is needed for English inference and evaluation. Hardware and library versions can affect training.
