# Feature crystalization

**An inspectable account of how a learned representation becomes an exact cellular-automaton rule.**

An 11-parameter recurrent logic network learns a one-step Rule 30 update from whole binary sequences. We freeze its weights at every optimizer update, extract its weighted computation graph, certify its Boolean behavior, and intervene on individual weights. In one successful run, exact neighboring-bit memory appears at update **279**, the complete rule becomes correct at **510**, and subsequent training increases its margin and robustness.

This is a study of representation learning and circuit formation. **These runs do not establish delayed grokking:** training and length-generalization accuracy become perfect together. The original grokking task motivated the experiment; the architecture and observed learning dynamics differ.

## Repository guide

- [models/](models/) — weighted logic gates and recurrent logic/MLP architectures.
- [experiments/](experiments/) — training, initialization sweeps, and transition replay.
- [analysis/](analysis/) — exact certificates, extracted circuits, and weight-space analysis.
- [tests/](tests/) — executable model and certificate checks.
- [tools/](tools/) — dataset preparation, interactive DAG generation, and evidence inventory.
- [docs/](docs/) — standalone interactive DAG and supporting documentation.
- [runs/](runs/) — selected frozen checkpoints, results, and figures.
- [archive/](archive/) — earlier exploratory scripts and upstream-NRN diagnostics.

Run commands from the repository root using `python -m package.module`; no editable installation is required. The reproduction commands below use this layout.

![Weight trajectory, margins, and perturbation probes](runs/rule30_weight_space/weight_space.png)

## Explore the extracted DAG

Download or clone the repository and open [docs/weighted-dag.html](docs/weighted-dag.html) in a browser. GitHub's file viewer shows HTML source, so download it to interact. The standalone view compares the **11-parameter logic network and 16-parameter MLP side by side**, with 2,001 frozen updates per model, a shared step slider and neighborhood selector, every weight and bias, hidden activations, outputs, and all-length certificate status. No Python server or network connection is required.

Select neighborhood **100**, then compare updates **509**, **510**, and **1,250**. Before exact memory forms, the visualization evaluates an isolated three-cell probe with zero outer recurrent states; it does not assume that a general sequence already reduces to three bits. Its all-length certificate status is computed separately.

The selected MLP replay first reaches perfect training and a positive all-length certificate at **642**; compare **641 → 642** as well. Both runs use Adam 0.003, the same data, batch size, and shuffle schedule, but different selected successful initializations. This is a mechanistic comparison, not evidence of typical speed superiority. At update 1,250, the MLP replay differs from its original batched-search checkpoint by at most 0.000327 per weight; it is certified independently. Logic certificate margins are in output units, MLP margins in pre-sigmoid logit units, so their signs—but not their raw magnitudes—are directly comparable.

## 1. The task: whole sequences, local teacher

We use **Wolfram's elementary cellular automaton Rule 30**. The cellular-automaton setting builds on Stephen Wolfram's [*Statistical mechanics of cellular automata* (1983)](https://doi.org/10.1103/RevModPhys.55.601); the specific rule and its behavior are described in [*A New Kind of Science* (2002), p. 27](https://www.wolframscience.com/nks/p27--how-do-simple-programs-behave/). The later Žunkovič–Ilievski paper motivates our learning experiment. Our contribution here concerns learning, extracting, and certifying the computation—not introducing Rule 30.

For a binary sequence $x_1,\ldots,x_T$, the target is

$$y_i=x_{i-1}\;\mathrm{XOR}\;(x_i\;\mathrm{OR}\;x_{i+1}),\qquad x_0=x_{T+1}=0.$$

The model predicts **one binary output per position after one CA update**. It does not predict real-valued sums, a sequence-level class, or an entire future spacetime diagram. Its continuous outputs are thresholded at $1/2$.

Training uses **all 256 length-eight strings**, giving 2,048 supervised output bits. Every local binary neighborhood is represented in training; length-generalization tests whether the learned recurrent computation stays correct on longer and different contexts, not whether it extrapolates an unseen local truth-table row. We monitor longer sequences and separately validate selected models on fresh sequences. Monitoring sets used to choose checkpoints are not untouched final tests.

The model receives the **whole sequence**, not a supplied three-bit neighborhood. Discovering that remote context can be discarded is part of the learned solution.

## 2. The model: a shared recurrent encoder and a weighted decoder

The central implementation is [SequenceLogic](models/sequence_rule30.py), built from [RestrictedNRN](models/restricted_nrn.py). It uses signed weighted Lukasiewicz AND/OR operations with fixed dense connectivity. There is **no MIC initialization, pruning, growth, or connectivity search**. The main experiments use the true clamp derivative, not a straight-through estimator. Weights are trainable real numbers; they are not constrained to $[0,1]$.

Let $\mathrm{clip}(z)=\min(1,\max(0,z))$. A signed edge weight selects a literal:

$$\ell(x;w)=\begin{cases}x,&w\geq0,\\1-x,&w<0.\end{cases}$$

For inputs in $[0,1]$, a weighted AND clause and a weighted OR head compute

$$\mathrm{AND}_{w}(x)=\mathrm{clip}\left(1-\sum_j |w_j|[1-\ell(x_j;w_j)]\right),$$

$$\mathrm{OR}_{v}(h)=\mathrm{clip}\left(\sum_k |v_k|\ell(h_k;v_k)\right).$$

A negative edge means **use the complemented input**, not simply subtract an activation. Weight magnitude determines the literal's contribution. Zero-weight edges contribute nothing. There are no separately learned biases in these logic blocks; the constants come from the gate definitions.

### The three encoder parameters

The minimum model has one state coordinate and one encoder clause. With incoming bit $b$ and old state $h$, it computes

$$a=\mathrm{AND}_{(e_b,e_h)}(b,h),\qquad E(b,h)=\mathrm{OR}_{(e_o)}(a).$$

The **same three weights** are shared at every position and in both scan directions. Define states that exclude the current bit:

$$l_1=0,\quad l_{i+1}=E(x_i,l_i);\qquad r_T=0,\quad r_{i-1}=E(x_i,r_i).$$

The decoder receives $(l_i,x_i,r_i)$. Before learning, those states may depend on the entire prefix and suffix. We do not replace them by $x_{i-1}$ and $x_{i+1}$ until that behavior is proved.

### The eight decoder parameters

Two clauses each take three inputs, followed by a two-input OR head:

$$A_i=\mathrm{AND}_{w_A}(l_i,x_i,r_i),\quad B_i=\mathrm{AND}_{w_B}(l_i,x_i,r_i),$$

$$p_i=\mathrm{OR}_{(v_A,v_B)}(A_i,B_i),\qquad \hat y_i=\mathbf{1}[p_i\geq1/2].$$

The count is **3 encoder + 6 clause-input + 2 head = 11 trainable parameters**. Sharing makes that count independent of sequence length. The recurrent definition becomes an acyclic computation graph when unrolled on a finite sequence. Once exact neighboring-bit memory is certified, each output admits the smaller local DAG below.

```mermaid
flowchart LR
    L[Left bit L] --> A[Weighted AND A]
    C[Center bit C] --> A
    R[Right bit R] --> A
    L --> B[Weighted AND B]
    C --> B
    R --> B
    A -->|v_A| O[Weighted OR and clip]
    B -->|v_B| O
    O --> T[Threshold at one half]
```

## 3. What the extracted DAG actually computes

The following values describe the **update-1,250 replay checkpoint** in [after.pt](runs/rule30_weight_space/after.pt). Decimals below are rounded for reading; certificates use the exact stored binary floating-point values as rational numbers.

The encoder has

```text
bit weight       1.027559757
old-state weight 0.080677301
head weight      1.100912333
```

All three weights are positive, so

$$a=\mathrm{clip}(1-1.027559757(1-b)-0.080677301(1-h)),\quad E(b,h)=\mathrm{clip}(1.100912333a).$$

If $b=0$, the clause preactivation is negative for every $h\in[0,1]$, giving $E=0$. If $b=1$, the clause is at least approximately $0.919323$; multiplying by the head weight already exceeds one, giving $E=1$. Thus **$E(b,h)=b$ for every old state**. The encoder has learned to discard history, even though its history edge is not zero. Saturation makes that edge functionally irrelevant on the certified domain.

The decoder weights are

```text
                  Clause A       Clause B
Left state        +1.008282423    -1.013090730
Center bit        -1.004533410    +0.499975890
Right state       -1.004664421    +0.499958217
Output head       +1.000362635    +1.999586821
```

Substituting the signs into the gate definitions gives the extracted computation:

$$A=\mathrm{clip}(1-1.008282423(1-L)-1.004533410C-1.004664421R),$$

$$B=\mathrm{clip}(1-1.013090730L-0.499975890(1-C)-0.499958217(1-R)),$$

$$p=\mathrm{clip}(1.000362635A+1.999586821B).$$

These expressions—not just edge signs—describe the weighted DAG. Its useful idealization is

$$A\approx\mathrm{clip}(L-C-R),\quad B\approx\mathrm{clip}((C+R)/2-L),\quad p\approx\mathrm{clip}(A+2B).$$

The approximation signs matter: the learned real-valued network is not exactly the rounded ideal circuit. Its **thresholded Boolean function** is exactly Rule 30 under the certificate's semantics.

### Worked computations

For **100**, $A=1$ and $B=0$. The head clips approximately $1.000363$ to one.

For **010**, $A=0$ and $B\approx0.500041783$. The head gives $p\approx0.999877$ and predicts one. Clause B is a graded feature here, not a Boolean conjunction.

For **011**, $A=0$ and $B=1$. The head clips approximately $1.999587$ to one.

For **000**, $A=0$ and $B\approx0.000065893$. The output is approximately $0.000132$, so the prediction is zero. The soft output need not equal a Boolean target exactly to be provably on its correct side of the threshold.

For **101**, both clauses are zero, giving output zero. Together, all eight cases yield

```text
L C R       000  001  010  011  100  101  110  111
Rule 30      0    1    1    1    1    0    0    0
```

Clause B takes values near **0, 1/2, and 1**. Its head weight near **2** is essential to how those graded values are composed. Thresholding each hidden clause independently would describe a different computation.

## 4. Before, during, and after crystallization

The minimum-model trajectory uses seed 8, signed-uniform clause initialization with scale 0.25, positive initial head weights, Adam with learning rate 0.003, batch size 128, and mean squared error. The shuffle generator has seed 7191. One optimizer update processes one batch; there are two updates per epoch. No target circuit is installed at initialization.

**Representation, update 279.** The encoder first becomes exact previous-bit memory for every old state in $[0,1]$. At update 278 its zero-bit interval still extends to approximately 0.001496. This event precedes perfect classification by 231 updates.

**Composition, updates 509–510.** The last incorrect local case is 100. At both checkpoints its clause activations are $A=1,B=0$, so its output equals $v_A$. That one weight changes from **0.4997624457** to **0.5008067489**. Train errors drop from 256 to zero; the fixed 6,400-bit screen drops from 798 to zero. An all-length certificate becomes positive at the same update.

Changing **only** $v_A$ in the update-509 model to its update-510 value produces a certified correct model. Reverting **only** that weight in the update-510 model makes it incorrect again. None of the other ten individual weight substitutions fixes update 509. This is a frozen-model causal intervention, not a claim that the other weights were unnecessary during learning.

**Consolidation, updates 510–1,250.** The certified decision margin grows from approximately **0.000807** to **0.499842**. At absolute Euclidean perturbation radius 0.18738, 41 of 128 sampled directions preserve a certificate at update 510, versus all 128 at update 1,250. These are sampled robustness results, not a proof of an entire ball of that radius.

![Common weight-space directions before, during, and after learning](runs/rule30_weight_space/before_during_after.png)

The final accuracy jump is a readout threshold crossing. The representation was learned earlier, and the soft clauses continue refining afterward. We therefore distinguish **feature formation, correct composition, and robustness**, rather than equating feature learning with the last jump in accuracy.

## 5. What is proved, and what is measured

[symbolic_distillation.py](analysis/symbolic_distillation.py) converts stored weights into exact dyadic rationals, bounds the encoder over every old state in $[0,1]$, then propagates those bounds through the decoder. It checks 18 cases: left absent/0/1, center 0/1, and right absent/0/1. The output signs determine a truth table, which is then checked symbolically against Rule 30. Missing neighbors are separately checked against zero-boundary semantics.

This proves the selected model's thresholded function for **every finite nonempty binary sequence** in real arithmetic with the exact stored weights. It is not a proof-assistant formalization or a guarantee about every floating-point execution. Independent numerical checks enumerate all strings of lengths 1–12, and selected runs receive million-bit validations.

The **11-parameter logic / 16-parameter MLP minima** are specific to the tested dense shared-encoder/decoder families with positive integer state and hidden widths. A single decoder hidden unit has a fixed monotonic direction in the center bit; Rule 30 needs both directions depending on the neighbors. Thus at least two decoder units are necessary. The parameter formulas are

$$N_{logic}=e(2s+1)+d(2s+2),\qquad N_{MLP}=e(2s+2)+d(2s+3)+s+1.$$

With $s,e\geq1,d\geq2$, the lower bounds are 11 and 16, attained by learned certified models. This is not a lower bound over arbitrary circuits, sparse architectures, or different gate libraries. The distilled Boolean expression $L\mathrm{XOR}(C\mathrm{OR}R)$ uses two gates if XOR and OR are allowed primitives; that is a different notion of minimality.

The original **99,992-parameter logic model** reaches perfect train and fixed million-bit accuracy at update 500 in the resolved transition bracket. Its final update is about 0.113% of the weight-vector norm, comparable to neighboring updates. The 11-parameter replay reaches perfection at update 510; these are different runs and must not be conflated. The replay agrees with its original batched search checkpoint at update 1,250 to within $1.2\times10^{-7}$ per weight, not bitwise identity.

Initialization matters. For example, the 11-parameter model succeeded in 11/32 positive-head, scale-1 trials at the reported 5,000-update budget; success was not universal. The detailed DAG is a selected successful run, not a claim about typical trajectories.

## 6. Reproduce the core result

Use Python 3.10 or newer from the repository root. A CPU is sufficient. The recorded environment was Python 3.10, PyTorch 2.14.1+cpu, NumPy 1.26.4, SymPy 1.14.0, Matplotlib 3.10.9, and SciPy 1.15.3. The requirements permit compatible versions; numerical training trajectories can differ across versions and devices.

```bash
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -r requirements.txt

# Verify the supplied learned Rule30 checkpoints and interventions.
python -m analysis.symbolic_distillation
python -m tests.test_symbolic_distillation
python -m tests.test_sequence_rule30
python -m tests.test_sequence_mlp
python -m tests.test_rule30_weight_space

# Retrain the selected 11-parameter trajectory; freeze every update.
python -m analysis.explore_rule30_weights
python -m analysis.rule30_weight_mechanism
python -m tests.test_rule30_weight_space
python -m analysis.replay_mlp_weights
python -m tools.build_rule30_dag
python -m tests.test_dag_comparison
```

The analysis scripts regenerate their named output files under `runs/rule30_weight_space/`. The bundled checkpoints and results permit verification without retraining. `build_rule30_dag.py` writes both an inline fragment and the self-contained browser version under `docs/`, with no external resources or server required.

To run a new initialization sweep, first generate the fixed datasets, then choose a new output directory:

```bash
python -m tools.prepare_sequence_data
python -m experiments.search_minimal_sequence --rule 30 --kind logic --state 1 --encoder 1 --decoder 2 --seeds 32 --inits positive0.25,positive0.5,positive1 --steps 5000 --out runs/my_rule30_sweep
```

The search requires three consecutive perfect train/screen evaluations 250 updates apart, then fixed and fresh million-bit validation. Use `--resume` with the same configuration and a larger `--steps` budget to continue. The main CA experiments use the local restricted implementation and do **not** require installing `centaur-nrn`. The optional upstream-equivalence test, `test_restricted_nrn.py`, does require that package.

## 7. Other experiments and repository scope

**Learning carry from sum supervision.** In [bit-serial addition](models/serial_addition.py), a shared cell receives two operand bits plus one learned recurrent state and emits a sum bit plus the next state. Training uses 192 pairs of four-bit operands, least-significant bit first, with no carry supervision. After the reported training budgets, **two logic models and nine MLPs receive inductive certificates for arbitrary operand lengths**. The certificate verifies initialization, the full-adder output, and containment of the next state in its carry interval for all eight input/carry cases. One logic model encodes carry 0 in `[0.145428, 0.203941]` and carry 1 in `[0.995, 1]`; an MLP encodes them near 0 and 1. The numerical encoding is learned, not prescribed. Some training-perfect models fail long carry chains, and two other MLPs pass finite tests without receiving a certificate. See [full protocol and qualifications](runs/serial_addition/findings.txt), [certificates](runs/serial_addition/certificates.json), and [carry-state plots](runs/serial_addition/carry_learning.png). Run `python -m tests.test_serial_certificate` to verify the recorded invariant transitions and checkpoint hashes.

**Attempt to induce a generalization gap.** We screened 64 runs across both architectures, two moderate widths, eight initialization seeds, and 16 or 32 training sequences. Every training subset contained all eight local neighborhoods. No run met the declared sustained-gap criterion: perfect training with at least 1% held-out or long-sequence error for five consecutive checks spanning 1,000 updates. At the 250-update evaluation resolution, 61 runs first showed perfect train and monitoring predictions at update 250; the other three did so at 500. One run had a short observed lag from 250 to 500. All final models passed a new 64-by-1,000 sequence validation set without errors. These results cover one nested dataset split and selected initialization schemes, not all possible settings. Consequently, no run qualified for the conditional 200k-update extension. See [protocol and findings](runs/rule30_gap/findings.txt), [all trial results](runs/rule30_gap/results.json), and [learning curves](runs/rule30_gap/gap_screen.png).

- **MLP baseline:** the same shared recurrence with ReLU/sigmoid blocks. A learned 16-parameter Rule30 model is symbolically certified alongside the logic model.
- **Rule150:** three-bit parity. A learned 15-parameter logic model is certified; a constructed 21-parameter MLP demonstrates capacity, while the reported minimum-width training attempts fail within their budget. A wider 46-parameter MLP learns it. One model passed two million length-1,000 test bits yet failed on the single-bit input `[0]`, illustrating why the certificate checks boundaries. See [Rule150 findings](runs/rule150/findings.txt).
- **Earlier explorations:** addition, parity sweeps, upstream NRN experiments, and hidden-feature tasks remain research scripts. They are not all part of the minimal reproduction path above and may need additional packages or regenerated run data.

The repository retains selected checkpoints, certificates, compact logs, and figures. Large sweep archives, the local virtual environment, external reference checkouts, and bulk original-model checkpoints are excluded. Scripts that dissect those omitted original-model checkpoints require regenerating the source runs. See [the tracked evidence inventory](docs/evidence.json) for hashes and file sizes.

## References and attribution

- Stephen Wolfram, [*Statistical mechanics of cellular automata*](https://doi.org/10.1103/RevModPhys.55.601), *Reviews of Modern Physics* **55**, 601–644 (1983). Foundational analysis of elementary cellular automata.
- Stephen Wolfram, [*A New Kind of Science*](https://www.wolframscience.com/nks/p27--how-do-simple-programs-behave/), Wolfram Media (2002), p. 27. Rule 30 and the emergence of complex behavior from a simple local update rule.

- Bojan Žunkovič and Enej Ilievski, [*Grokking phase transitions in learning local rules with gradient descent*](https://jmlr.org/papers/v25/22-1228.html), JMLR 25(199), 2024. This work motivates the Rule30 sequence task; our restricted recurrent logic network is an architecture adaptation, not a reproduction of their tensor-network model.
- [Centaur Institute NRN](https://github.com/centaurinstitute/nrn): upstream signed weighted Lukasiewicz gate semantics. The restricted implementation removes connectivity search and supervised initialization and uses dense matrix operations. The optional equivalence test compares forward computations and straight-through gradients with upstream blocks; the main runs instead use true clamp gradients.
- [Eric Michaud's grokking-squared discussion](https://ericjmichaud.com/grokking-squared/) motivated the initial exploration.

The substantive claims here are supported by this repository's checkpoints, executable certificates, and recorded interventions. They should be read with the architecture, arithmetic, initialization, and data-split qualifications above.
