# Zbrodoff Alphabet-Arithmetic Models (Nengo / Nengo SPA)
 
This repo contains three [Nengo](https://www.nengo.ai/) / [`nengo_spa`](https://www.nengo.ai/nengo-spa/) spiking neural network models that simulate the **Zbrodoff alphabet-arithmetic task**, in which a participant is given a starting letter and a number of steps to advance through the alphabet (and, in the full task, a proposed answer to verify).
 
The three models form a progression, each one building on the last:
 
1. **Counting model** — solves `letter + number = ?` using pure counting. No learning, no memory retrieval.
2. **Retrieval model** — adds a declarative-memory / PES-learning pathway so the model can learn problem–answer associations and answer directly from memory instead of counting.
3. **Complete model** — adds a comparison unit on top of the retrieval model, so the model verifies a proposed answer and responds `YES`/`NO`, matching the original Zbrodoff task.
## The three models
 
| # | Suggested filename | Adds | Task | Learning | Action selection |
|---|---|---|---|---|---|
| 1 | `zbrodoff_counting_model.py` | — (baseline) | `L + N = ?` | No|  2 actions: *Count*, *Answer* |
| 2 | `zbrodoff_retrieval_model.py` | Declarative memory + PES learning + retrieval unit | `L + N = ?` | Yes | 3 actions: *Counting*, *Answering from counting*, *Answering from retrieval* |
| 3 | `zbrodoff_full_model.py` | Comparison unit | `L + N = A` | Yes | 5 actions: *Counting*, *Answering equation from counting*, *Answering equation from retrieval*, *Answer yes*, *Answer no* |
 
### 1. Counting model
The baseline model. It solves equations of the form `L + N = ?` (`L` a letter A–F, `N` an integer 2–4) purely by counting: the letter and number working memories are incremented together, one step at a time, using associative "next letter" / "next number" memories, until the number reaches the target addend `N`. At that point the current letter is produced as the answer (`eq_answer`).
 
Action selection has two actions — *count* and *answer* — with *answer* given higher utility once the target count is reached, so it overrides further counting once the correct answer is found. There is no learning and no memory retrieval in this model; every trial is solved by counting from scratch.
 
### 2. Retrieval model
Builds on the counting model by adding a declarative-memory pathway (`learn_in` → `learn_out`, PES-learned) that gradually learns problem → answer associations. A `retrieval` state and `retrieval_clean` associative memory attempt to recall the answer directly; if a stored association is retrieved with similarity above `RETRIEVAL_CONFIDENCE` (0.5), the model answers from memory instead of counting.
 
Action selection now has three actions: *counting*, *answering from counting*, and *answering from retrieval*. A learning gate suppresses the PES error signal except during the inter-trial wait period, so weight updates only happen once a trial's answer has been produced, not while it's mid-computation. Regardless of whether the answer came from counting or retrieval, it is used as the learning target for that trial — allowing the model to gradually shift from counting to direct retrieval as training progresses.
 
### 3. Complete model
Adds a **comparison unit** on top of the retrieval model, making it the full implementation of the Zbrodoff task: `L + N = A` (proposed answer `A`), verified with a `YES`/`NO` response, rather than just producing the resulting letter.
 
The equation answer produced by counting or retrieval (`eq_answer`) is compared against the proposed answer encoded in the `goal` (via the `ANSWER` role). Action selection adds two further actions, *yes* and *no*, chosen based on whether `eq_answer` matches the proposed answer above a similarity threshold. Critically, the model still only ever learns **problem → answer** associations (e.g. `A + 2 → C`) rather than **problem → YES/NO** associations — the comparison itself is never learned, only computed at test time. This means the learned equation–answer mappings generalize across different verification queries that share the same letter+addend cue, rather than being tied to one specific YES/NO judgment.
 
Run over 8 repetitions of the 12 base problems (96 trials total, shuffled), this is the model used to produce accuracy and reaction-time results by counting/retrieval mode and number of addends.
 
## Learning mechanism (shared by models 2 and 3)
 
Both the retrieval and complete models learn via **Prescribed Error Sensitivity (PES)** learning:
 
- A `learn_in` → `learn_out` connection (with a PES learning rule) maps a bound Semantic Pointer representation of the current problem to a retrieved answer.
- An `error` ensemble computes the difference between the retrieved output (`learn_out`) and the target output (initially provided by the counting system, later by the model's own retrieved/computed answer).
- The PES rule updates synaptic weights proportionally to this error, scaled by the learning rate (`PES_LEARNING_RATE = 5e-4`).
- A **learning gate** node inhibits the error signal except during the wait period between trials, ensuring learning only happens after an answer has been produced — not during active counting or retrieval.
Over repeated exposures to the same problem, the retrieved output converges on the correct answer and the error (and further weight updates) shrinks toward zero.


## Requirements
 
These models were built using:
 
- Python 3.12.3
- [`nengo`](https://pypi.org/project/nengo/) 4.1.0
- [`nengo-spa`](https://pypi.org/project/nengo-spa/) 2.0.0
- [`numpy`](https://pypi.org/project/numpy/) 2.4.4
- [`matplotlib`](https://pypi.org/project/matplotlib/) 3.10.8
