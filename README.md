# GR-3 · Learned reasoning with evidence checks

[Run the English demo](gr3/README.md) · [Architecture](gr3/architecture.svg) · [Evaluation](gr3/metrics.json)

This branch adds a learned controller for selecting evidence and stopping. Try the grant checklist to see how a missing fact changes an answer.

![GR-3 architecture](gr3/architecture.svg)

# GR-2 · English reasoning lab

[Run GR-2](gr2/README.md) · [Trained weights](gr2/gr2.pt) · [Evaluation](gr2/metrics.json)

This branch adds an English reader and a four-state evidence system alongside GR-1. From the repository root, enter `gr2/` for the new model. The commands below run the original GR-1 experiment.

# GR-1 · 25M structured reasoner

GR-1 predicts True, False or Unknown for a named node in a graph of copy and inversion rules. It is an original PyTorch experiment trained from random initialization on generated data. The released Sophontic model, its code and its evaluation examples were not used for training.

[Evaluation results](RESULTS.md) · [GR-1 checkpoint](geo/model.pt) · [Answer-only control](plain/model.pt)

## Run the checkpoint

Use Python 3.12. The reference CPU run used Linux, NumPy 2.3.5 and PyTorch 2.8.0+cpu. Clone the repository and run the example. Both inference checkpoints are included, about 95 MiB each.

```sh
git clone https://github.com/JOKERadaw/Opensource_geometric_reasoning.git
cd Opensource_geometric_reasoning
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python predict.py --graph example.txt --query Mira --depth 3
python -m unittest -v
python server.py
```

The example returns **True**. Open http://127.0.0.1:3000 to edit rules, inspect the model state and compare both checkpoints.

Each line defines a single name. Use one of the twelve phrases in gr1.py. The parser normalizes case, validates references and checks the supplied number of links. The query must reach a terminal after exactly that many links. An inversion exchanges True and False. Unknown is unchanged by copying or inversion. An Unknown terminal is an explicit input value, not evidence that the model has learned to recognize every kind of missing information.

## Train or reproduce

```sh
python train.py --out new-geo --steps 300 --seed 41
python train.py --out new-plain --steps 300 --seed 41 --plain
python evaluate.py new-geo/model.pt
python evaluate.py new-plain/model.pt
python train.py --resume new-geo/resume.pt --out new-geo --steps 400
```

Training saves weights and a separate optimizer checkpoint every 100 updates and at completion. The bundled weights support inference. Resume from the larger resume.pt produced by your own run. Preserve the seed, mode, batch and optimizer settings on resume. Run evaluation again after further training. Hardware and library changes may affect results.

Each training arm uses 300 AdamW updates with 24 triples per update. Each triple contains a shuffled graph, an edit changing the answer and an edit preserving it. The two edits each exchange two destinations at the same layer. Each arm sees 7,200 triples, or 21,600 graph presentations. Endpoints are sampled independently and triples with a non-changing relevant edit are rejected. Training starts with one link and expands to four. It uses four parallel paths and node IDs 0–255.

## Architecture and assumptions

- Exactly 25,000,000 trainable scalar parameters. The 8-layer, 8-head, width-512 Transformer encodes the 12 reusable rule phrases into three-by-three row-stochastic operators. Its feed-forward width is 1,992. Three learned state tokens produce the rows. These operators are freshly computed at every training update and can be cached at inference.
- A 512-dimensional pointer attends over all shuffled source IDs using a shared embedding table and learned sharpness. Attention mixes the destination embeddings to obtain the next pointer and mixes the rule operators to update a three-coordinate continuous state. This explicit name-matching prior makes routing much easier. The system starts at the queried node with state [1,0,0] and runs the supplied number of links plus a terminal step.
- A 3 → 584 → 3 nonlinear head reads the final state. The geometry-trained arm adds twice the mean squared Euclidean distance to one-hot state targets at each step, a squared-distance penalty for irrelevant changes, and a margin on the L1 distance for relevant edits. Each pair term has weight 0.25. Intermediate targets encode accumulated inversion parity followed by the terminal answer. The control receives final answer cross-entropy alone. Both arms share the same initialization, architecture, example stream and schedule.
- This is an intentionally narrow architecture. The Transformer processes the phrase vocabulary, **not an unrestricted text prompt**. The graph parser, shared addressing, fixed state space and supplied depth encode substantial task structure. A much smaller lookup table and a symbolic graph traversal could solve this grammar perfectly. These runs test training and composition, not the necessity of 25M parameters.

## Reading the evaluation

The results files contain raw counts for 500 independent triples per setting, using seed 72019 and node IDs 256–383, disjoint from training. Each graph is scored independently. The operator vocabulary and generator are shared with training. The length and width challenges are extrapolation inside that grammar.

- original counts correct unedited graphs.
- strict_flip counts triples with the original and the answer-changing graph both correct.
- strict_hold requires both the original and the unrelated edit correct.
- all_three requires all versions correct.
- state_swap counts originals correct after replacing the running state with another example's state halfway through the traversal while preserving the address pointer. This is a diagnostic, not a second training regime.
- confusion contains true-label rows and predicted-label columns in True, False, Unknown order.

Only one training seed was run. The comparison bundles several kinds of extra supervision and cannot attribute an effect to any single loss. The name IDs are held out but still share the same embedding-based equality mechanism. Performance on unrestricted reasoning, unrecognized wording, cycles, multiple rules per source or open-world entailment is untested. Softmax scores are uncalibrated.
