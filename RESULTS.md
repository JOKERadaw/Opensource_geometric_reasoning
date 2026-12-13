# GR-1 evaluation

Number of successes out of 500 triples per setting. Counts are from training seed 41, test seed 72019.

| Model | Links | Paths | Original | Strict flip | Strict hold | All three | Swapped state |
|---|---:|---:|---:|---:|---:|---:|---:|
| geo | 1 | 4 | 500 | 500 | 500 | 500 | 335 |
| geo | 2 | 4 | 500 | 500 | 500 | 500 | 327 |
| geo | 4 | 4 | 500 | 500 | 500 | 500 | 338 |
| geo | 8 | 4 | 500 | 500 | 500 | 500 | 338 |
| geo | 16 | 4 | 500 | 500 | 500 | 500 | 331 |
| geo | 8 | 10 | 500 | 500 | 500 | 500 | 344 |
| geo | 24 | 5 | 500 | 500 | 500 | 500 | 320 |
| plain | 1 | 4 | 319 | 154 | 319 | 154 | 319 |
| plain | 2 | 4 | 327 | 178 | 327 | 178 | 327 |
| plain | 4 | 4 | 345 | 180 | 345 | 180 | 345 |
| plain | 8 | 4 | 325 | 168 | 325 | 168 | 325 |
| plain | 16 | 4 | 334 | 148 | 334 | 148 | 334 |
| plain | 8 | 10 | 342 | 185 | 342 | 185 | 342 |
| plain | 24 | 5 | 326 | 169 | 326 | 169 | 326 |

GR-1 correctly answered all three versions of every triple on this generator. The answer-only control identified Unknown but predicted True for every False original. This is a training failure for that particular baseline. Neither model was tuned over seeds or learning rates. Swapping the running state between queries reduced GR-1 accuracy, consistent with the model using that state. It does not establish a general reasoning mechanism.

The 12 matrices in each evaluation file are the learned operators. Rows correspond to the incoming state, columns to the outgoing state. The first two rows encode accumulated polarity. Unknown occurs only at the terminal, so the third row is not directly supervised as an input during training.
