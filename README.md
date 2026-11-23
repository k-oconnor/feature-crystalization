# Feature crystalization

**An inspectable account of how a learned representation becomes an exact cellular-automaton rule.**

An 11-parameter recurrent logic network learns a one-step Rule 30 update from whole binary sequences. We freeze its weights at every optimizer update, extract its weighted computation graph, certify its Boolean behavior, and intervene on individual weights. In one successful run, exact neighboring-bit memory appears at update **279**, the complete rule becomes correct at **510**, and subsequent training increases its margin and robustness.

This is a study of representation learning and circuit formation: **Experiment 1** learns a local cellular-automaton rule; **Experiment 2** learns an unspecified memory mechanism for addition. The Rule 30 runs do not establish sustained delayed grokking. Addition produces some training-perfect but long-failing models, but we have not yet established a robust delayed-grokking transition. The central evidence is the learned computation and its executable certificate.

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

## Experiment 1: Learning the local Rule 30 computation

### Explore the extracted DAG

Download or clone the repository and open [docs/weighted-dag.html](docs/weighted-dag.html) in a browser. GitHub's file viewer shows HTML source, so download it to interact. The standalone view compares the **11-parameter logic network and 16-parameter MLP side by side**, with 2,001 frozen updates per model, a shared step slider and neighborhood selector, every weight and bias, hidden activations, outputs, and all-length certificate status. No Python server or network connection is required.

Select neighborhood **100**, then compare updates **509**, **510**, and **1,250**. Before exact memory forms, the visualization evaluates an isolated three-cell probe with zero outer recurrent states; it does not assume that a general sequence already reduces to three bits. Its all-length certificate status is computed separately.

The selected MLP replay first reaches perfect training and a positive all-length certificate at **642**; compare **641 → 642** as well. Both runs use Adam 0.003, the same data, batch size, and shuffle schedule, but different selected successful initializations. This is a mechanistic comparison, not evidence of typical speed superiority. At update 1,250, the MLP replay differs from its original batched-search checkpoint by at most 0.000327 per weight; it is certified independently. Logic certificate margins are in output units, MLP margins in pre-sigmoid logit units, so their signs—but not their raw magnitudes—are directly comparable.

### 1. The task: whole sequences, local teacher

We use **Wolfram's elementary cellular automaton Rule 30**. The cellular-automaton setting builds on Stephen Wolfram's [*Statistical mechanics of cellular automata* (1983)](https://doi.org/10.1103/RevModPhys.55.601); the specific rule and its behavior are described in [*A New Kind of Science* (2002), p. 27](https://www.wolframscience.com/nks/p27--how-do-simple-programs-behave/). The later Žunkovič–Ilievski paper motivates our learning experiment. Our contribution here concerns learning, extracting, and certifying the computation—not introducing Rule 30.

For a binary sequence $x_1,\ldots,x_T$, the target is

$$y_i=x_{i-1}\;\mathrm{XOR}\;(x_i\;\mathrm{OR}\;x_{i+1}),\qquad x_0=x_{T+1}=0.$$

The model predicts **one binary output per position after one CA update**. It does not predict real-valued sums, a sequence-level class, or an entire future spacetime diagram. Its continuous outputs are thresholded at $1/2$.

Training uses **all 256 length-eight strings**, giving 2,048 supervised output bits. Every local binary neighborhood is represented in training; length-generalization tests whether the learned recurrent computation stays correct on longer and different contexts, not whether it extrapolates an unseen local truth-table row. We monitor longer sequences and separately validate selected models on fresh sequences. Monitoring sets used to choose checkpoints are not untouched final tests.

The model receives the **whole sequence**, not a supplied three-bit neighborhood. Discovering that remote context can be discarded is part of the learned solution.

### 2. The model: a shared recurrent encoder and a weighted decoder

The central implementation is [SequenceLogic](models/sequence_rule30.py), built from [RestrictedNRN](models/restricted_nrn.py). It uses signed weighted Lukasiewicz AND/OR operations with fixed dense connectivity. There is **no MIC initialization, pruning, growth, or connectivity search**. The main experiments use the true clamp derivative, not a straight-through estimator. Weights are trainable real numbers; they are not constrained to $[0,1]$.

Let $\mathrm{clip}(z)=\min(1,\max(0,z))$. A signed edge weight selects a literal:

$$\ell(x;w)=\begin{cases}x,&w\geq0,\\1-x,&w<0.\end{cases}$$

For inputs in $[0,1]$, a weighted AND clause and a weighted OR head compute

$$\mathrm{AND}_{w}(x)=\mathrm{clip}\left(1-\sum_j |w_j|[1-\ell(x_j;w_j)]\right),$$

$$\mathrm{OR}_{v}(h)=\mathrm{clip}\left(\sum_k |v_k|\ell(h_k;v_k)\right).$$

A negative edge means **use the complemented input**, not simply subtract an activation. Weight magnitude determines the literal's contribution. Zero-weight edges contribute nothing. There are no separately learned biases in these logic blocks; the constants come from the gate definitions.

#### The three encoder parameters

The minimum model has one state coordinate and one encoder clause. With incoming bit $b$ and old state $h$, it computes

$$a=\mathrm{AND}_{(e_b,e_h)}(b,h),\qquad E(b,h)=\mathrm{OR}_{(e_o)}(a).$$

The **same three weights** are shared at every position and in both scan directions. Define states that exclude the current bit:

$$l_1=0,\quad l_{i+1}=E(x_i,l_i);\qquad r_T=0,\quad r_{i-1}=E(x_i,r_i).$$

The decoder receives $(l_i,x_i,r_i)$. Before learning, those states may depend on the entire prefix and suffix. We do not replace them by $x_{i-1}$ and $x_{i+1}$ until that behavior is proved.

#### The eight decoder parameters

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

### 3. What the extracted DAG actually computes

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

#### Worked computations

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

### 4. Before, during, and after crystallization

The minimum-model trajectory uses seed 8, signed-uniform clause initialization with scale 0.25, positive initial head weights, Adam with learning rate 0.003, batch size 128, and mean squared error. The shuffle generator has seed 7191. One optimizer update processes one batch; there are two updates per epoch. No target circuit is installed at initialization.

**Representation, update 279.** The encoder first becomes exact previous-bit memory for every old state in $[0,1]$. At update 278 its zero-bit interval still extends to approximately 0.001496. This event precedes perfect classification by 231 updates.

**Composition, updates 509–510.** The last incorrect local case is 100. At both checkpoints its clause activations are $A=1,B=0$, so its output equals $v_A$. That one weight changes from **0.4997624457** to **0.5008067489**. Train errors drop from 256 to zero; the fixed 6,400-bit screen drops from 798 to zero. An all-length certificate becomes positive at the same update.

Changing **only** $v_A$ in the update-509 model to its update-510 value produces a certified correct model. Reverting **only** that weight in the update-510 model makes it incorrect again. None of the other ten individual weight substitutions fixes update 509. This is a frozen-model causal intervention, not a claim that the other weights were unnecessary during learning.

**Consolidation, updates 510–1,250.** The certified decision margin grows from approximately **0.000807** to **0.499842**. At absolute Euclidean perturbation radius 0.18738, 41 of 128 sampled directions preserve a certificate at update 510, versus all 128 at update 1,250. These are sampled robustness results, not a proof of an entire ball of that radius.

![Common weight-space directions before, during, and after learning](runs/rule30_weight_space/before_during_after.png)

The final accuracy jump is a readout threshold crossing. The representation was learned earlier, and the soft clauses continue refining afterward. We therefore distinguish **feature formation, correct composition, and robustness**, rather than equating feature learning with the last jump in accuracy.

### 5. What is proved, and what is measured

[symbolic_distillation.py](analysis/symbolic_distillation.py) converts stored weights into exact dyadic rationals, bounds the encoder over every old state in $[0,1]$, then propagates those bounds through the decoder. It checks 18 cases: left absent/0/1, center 0/1, and right absent/0/1. The output signs determine a truth table, which is then checked symbolically against Rule 30. Missing neighbors are separately checked against zero-boundary semantics.

This proves the selected model's thresholded function for **every finite nonempty binary sequence** in real arithmetic with the exact stored weights. It is not a proof-assistant formalization or a guarantee about every floating-point execution. Independent numerical checks enumerate all strings of lengths 1–12, and selected runs receive million-bit validations.

The **11-parameter logic / 16-parameter MLP minima** are specific to the tested dense shared-encoder/decoder families with positive integer state and hidden widths. A single decoder hidden unit has a fixed monotonic direction in the center bit; Rule 30 needs both directions depending on the neighbors. Thus at least two decoder units are necessary. The parameter formulas are

$$N_{logic}=e(2s+1)+d(2s+2),\qquad N_{MLP}=e(2s+2)+d(2s+3)+s+1.$$

With $s,e\geq1,d\geq2$, the lower bounds are 11 and 16, attained by learned certified models. This is not a lower bound over arbitrary circuits, sparse architectures, or different gate libraries. The distilled Boolean expression $L\mathrm{XOR}(C\mathrm{OR}R)$ uses two gates if XOR and OR are allowed primitives; that is a different notion of minimality.

The original **99,992-parameter logic model** reaches perfect train and fixed million-bit accuracy at update 500 in the resolved transition bracket. Its final update is about 0.113% of the weight-vector norm, comparable to neighboring updates. The 11-parameter replay reaches perfection at update 510; these are different runs and must not be conflated. The replay agrees with its original batched search checkpoint at update 1,250 to within $1.2\times10^{-7}$ per weight, not bitwise identity.

Initialization matters. For example, the 11-parameter model succeeded in 11/32 positive-head, scale-1 trials at the reported 5,000-update budget; success was not universal. The detailed DAG is a selected successful run, not a claim about typical trajectories.

### 6. Reproduce the core result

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

## Experiment 2: Learning to carry without being taught carry

**We give the model examples of sums and a place to remember something. It must learn what that memory means.** Unlike Rule 30's neighboring-bit memory, addition requires a state that summarizes a computation over the preceding operand bits.

**[Explore: Inside a learned adder](docs/learned-adder.html).** Download or clone the repository and open this self-contained HTML file in a browser; GitHub's file viewer shows its source. Compare logic and MLP checkpoints, step through an addition, inspect the learned memory and carry regions, and replace memory at a chosen position to see its effect on the remaining sum. The checkpoint selector includes the plateau, error spike, recovery, and final certified models. Input operands can contain up to 64 binary digits.

[![The interactive adder compares cell computations, memory regions, and carry interventions](docs/learned-adder-preview.png)](docs/learned-adder.html)

### The unspecified mechanism

Two binary operands arrive **least-significant bit first**. At each position, a single shared cell receives the current operand bits and a scalar state:

$$ (p_i,h_{i+1})=F_\theta(a_i,b_i,h_i),\qquad h_0=0. $$

The sum prediction is $\mathbf{1}[p_i\geq1/2]$. One final input pair `(0, 0)` exposes overflow. The loss supervises **only the sum bits**. There are no carry labels, prescribed carry encodings, teacher-forced states, or hand-installed arithmetic gates in the learned runs.

```mermaid
flowchart LR
    A[Operand bit a_i] --> F[Shared learned cell]
    B[Operand bit b_i] --> F
    H[Learned memory h_i] --> F
    F --> S[Sum prediction p_i]
    F --> N[Next memory h_i+1]
```

The architectural prior is explicit: we supply binary encoding, processing order, one recurrent state coordinate, and a shared cell. **The meaning and update rule of that state are learned within this structure.** We do not claim the models discover an unrestricted algorithm from unstructured numerical inputs.

### Why the current inputs are insufficient

Consider a current input pair `(0, 0)`. If the previous position added `0 + 0`, the current sum bit should be `0`. If the previous position added `1 + 1`, it should be `1`. Identical current inputs require different outputs because of the earlier computation.

For `0111 + 0001`, the model sees `(1,1)`, `(1,0)`, `(1,0)`, `(0,0)`, then the overflow pair. The supervised output stream is `0,0,0,1,0` in processing order. No intermediate carry stream is provided. To generalize to longer operands, the model must retain the relevant information through arbitrarily many propagation steps.

### What was trained and tested

- **Training:** 192 of the 256 possible four-bit operand pairs. The remaining 64 pairs monitor generalization to unseen short operands; another 64 sixteen-bit pairs monitor length generalization.
- **Models:** logic and MLP cells with 16 or 32 hidden units and one scalar state. Logic models have 80/160 weights; MLPs have 98/194 parameters including biases. Hidden widths match, not parameter counts.
- **Optimization:** full-batch Adam at 0.003, mean squared error, eight seeds per configuration. Logic uses positive or signed initial heads; MLP uses default initialization. All 48 initial runs receive 10,000 updates. The positive-head, width-32 logic group and both MLP groups are extended to 50,000 after short-training fits are observed; the other 24 logic runs remain at 10,000.
- **Final validation:** new random 64- and 256-bit operands, plus explicit carry chains up to 256 bits. The final random seed differs from the screening validation seed. Monitoring and diagnostic sets are not described as untouched tests.

The implementation is in [models/serial_addition.py](models/serial_addition.py); the full sampling and optimization details are in the [experiment findings](runs/serial_addition/findings.txt).

### From a scalar state to a carry mechanism

At the reported final checkpoints, **two logic models and nine MLPs receive inductive certificates for addition at arbitrary finite operand lengths**. The certificates establish more than a correlation between hidden state and carry.

For one learned logic model, the certified post-step state regions are:

```text
carry 0: h in [0.145428, 0.203941]
carry 1: h in [0.995000, 1.000000]
```

For one learned MLP, they are:

```text
carry 0: h in [0.000000, 0.003068]
carry 1: h in [0.998890, 1.000000]
```

The logic model does not need to encode “no carry” as the number zero. The initial state `h = 0` is verified separately and need not lie in its post-step carry-0 interval. These are two different numerical representations of the same algorithmic state.

The checker verifies **every state in each interval**, not only the observed samples. For all eight combinations of the two input bits and incoming carry, it checks that the sum lies on the correct side of the threshold and that the next state lies inside the correct next-carry interval. The four initial cases are also checked. The extracted transition implements

$$s_i=a_i\oplus b_i\oplus c_i,$$

$$c_{i+1}=(a_i\land b_i)\lor\bigl(c_i\land(a_i\oplus b_i)\bigr).$$

Correct initialization plus closure of these transitions yields an induction over operand length, including the overflow step. Ground-truth carry is used **after training** to propose an interpretation and candidate intervals; the transition bounds then verify that interpretation. Merely separating sampled states would not establish this result.

The proof uses exact stored weights interpreted in real arithmetic, rational interval bounds, and rigorous sigmoid enclosures for the MLP. It is not a proof-assistant formalization or a guarantee about all floating-point executions. See the [recorded transition certificates and checkpoint hashes](runs/serial_addition/certificates.json) and [certificate checker](analysis/serial_addition.py).

### Seeing formation, failure, and stability

![Learning curves and learned carry-state distributions for a logic model and an MLP](runs/serial_addition/carry_learning.png)

The top panels show training, unseen short-operand, and longer-operand error for selected successful runs. The logic example has a long plateau, a brief error spike, and a sharp improvement. Its training error remains elevated during the plateau, so that visual pattern alone does **not** establish delayed grokking. We have not yet causally explained the spike through checkpoint-level interventions.

The bottom panels retrospectively color the frozen scalar states by true carry. The interval certificate supplies the stronger evidence: the regions support the correct computation and remain stable under every allowed input transition.

Failures are informative too. Some models fit short training examples perfectly but fail long carry chains. Two additional MLPs pass the finite final tests without receiving our interval certificate; failure of the certificate search is inconclusive. Under the configurations tested, the MLP learns more reliably than the logic model. Different training budgets and selected initialization schemes preclude a broad architectural ranking.

**The result is a learned memory mechanism whose meaning, output behavior, and state transitions can be checked.** The central story is examples of sums → a need for memory → learned carry representations → an inductive certificate. The interactive adder now supports state interventions and synchronized checkpoint inspection. A causal explanation of the error spike remains follow-up work. The selected logic run first receives a certificate at sampled update 7,500, but certification is not continuous afterward; the viewer displays checkpoint-specific status rather than assuming permanent success.

### Verify or reproduce Experiment 2

The committed checkpoints let you verify the result without retraining:

```bash
python -m tests.test_serial_addition
python -m tests.test_serial_certificate
python -m analysis.plot_serial_addition
python -m tools.build_serial_viz
python -m tests.test_serial_visualization
```

The first test also checks an explicitly constructed seven-clause capacity witness against independent integer sums. That witness is separate from—and is not counted among—the randomly initialized learned successes. The certificate test verifies checkpoint hashes, all invariant transitions and initial cases, and rejects corrupted sum heads.

The explorer rebuilds from the committed compact [visualization data](runs/serial_addition/visualization_data.json), containing 201 frozen checkpoints for each selected model. Its test rechecks all 289 displayed positive invariant certificates and creates numerical fixtures; browser validation separately compared 196 displayed sum/state values against PyTorch and checked interventions. Regenerating that compact dataset with `python -m analysis.export_serial_viz` requires the intermediate training checkpoints, which are retained locally or recreated by training.

To train from scratch, use a clean checkout without generated run folders, or preserve and move the relevant existing folder first; the trainer refuses to overwrite an existing run:

```bash
python -m experiments.serial_addition --kind logic --width 32
python -m experiments.serial_addition --kind logic --width 32 --resume --steps 50000
```

Use `--kind mlp` for the baseline, `--width 16` for the smaller cell, and `--init signed` for the alternate logic initialization. After all six configurations have outputs, `python -m analysis.serial_addition --validation-seed 928177` regenerates the final validation and certificate report. Per-run settings, metrics, and final resumable checkpoints are under [runs/serial_addition/](runs/serial_addition/).

## Experiment 3: Learning a programmable accumulator (in progress)

The next experiment expands learned carry into a four-bit register machine. Each instruction is `ADD x`, `HOLD`, or `RESET`: addition wraps modulo 16, hold preserves the register, and reset clears it. The model sees the command and four operand bits together and predicts the four register bits after each instruction. A separate four-dimensional recurrent state starts at zero and receives **no direct supervision**. Its coordinates are not assigned register-bit meanings, and true register values are never fed back during training.

Both architectures use one shared recurrent cell: eleven inputs (three command indicators, four operand bits, four latent coordinates), a hidden layer, and eight outputs (four visible predictions and four next-state coordinates). Logic widths 64 and 128 have 1,216 and 2,432 parameters; the corresponding MLPs have 1,288 and 2,568. Four initialization seeds per configuration give 16 runs. Training uses Adam at 0.003, batches of 64, and output-only mean squared error, with a planned budget of 50,000 updates and checkpoints every 500.

The fixed training set contains 512 eight-instruction programs and covers all 288 valid register/instruction transitions. Monitoring uses 128 unseen eight-instruction programs and 64 programs of length 32. This tests new compositions of familiar transitions, rather than withholding individual instructions. The generator uses ADD/HOLD/RESET probabilities 0.60/0.25/0.15, with uniform ADD operands. Only one dataset split is currently tested.

Fresh stress tests include 256-instruction programs with and without resets, 1,024 repeated increments, repeated additions of 15, long holds beginning from every register value, and reset/overflow combinations. These distinguish short-example fitting from stable memory over long programs. Passing them is finite evidence, not an arbitrary-length certificate. Training is in progress; no successful accumulator or grokking claim is made yet.

```bash
python -m tests.test_accumulator
python -m experiments.accumulator --kind logic --width 128 --steps 50000
python -m experiments.accumulator --kind mlp --width 128 --steps 50000
python -m analysis.accumulator
```

Use width 64 for the smaller models and `--resume` to extend an existing run. The tests independently check all 288 transitions, disjoint training/held-out programs, and gradient flow into the unsupervised memory outputs.

## Experiment 4: One network, all 256 rules — WSP, MLP, and Logic

Can one small network execute every elementary cellular automaton rule, with the rule supplied as an eight-bit input? We compare **weight-space programming (WSP)**, which directly constructs a correct set of weights, with **MLP** and **Logic** networks trained from random initialization. Each network shares its weights across all 256 rules. The task is to learn or implement the rule interpreter, rather than train a separate model for each rule.

### WSP: an exact constructed reference

Open [the fixed-network explorer](docs/universal-ca.html), change the rule bits, and click a cell to inspect its clause activations. The displayed evolution is computed from exported network weights, with an independent rule lookup checking every output.

This is **one hand-programmed network**, not 256 separately fitted networks. Eight rule bits are additional inputs. The weights remain fixed: a shared recurrent encoder copies each input bit into its scalar state, supplying left and right neighbors in two scans. An 11-input, eight-clause decoder tests each neighborhood together with its corresponding rule bit; an OR head combines the results. There are **99 dense weight slots, 42 nonzero weights**, and no training. No minimality claim is made.

The [construction](models/universal_ca.py) uses the existing signed Lukasiewicz gates. The [verification](tests/test_universal_ca.py) exhausts all 2,048 rule/neighborhood combinations, checks every binary input sequence of lengths 1–8 for every rule (918,016 output bits), and checks another 2,113,536 bits in repeated evolution. The encoder identity and the exhaustive binary decoder map establish closure under repeated updates, giving arbitrary finite widths and numbers of updates with zero boundaries. This covers all elementary binary radius-one rules; it does not cover arbitrary CA alphabets or neighborhoods.

```bash
python -m tests.test_universal_ca
python -m tools.build_universal_ca
```

The [verification report](runs/universal_ca/verification.json) and [fixed weights](runs/universal_ca/weights.json) distinguish this capacity construction from the learned results above. Rule numbering and enumeration follow [Wolfram's elementary CA classification](https://www.wolframscience.com/nks/p55--more-cellular-automata/).

### MLP and Logic: learning the shared interpreter

We trained a single randomly initialized network per run to execute all 256 rules. The eight rule bits are supplied as inputs; neither neighbor-memory states nor conjunction activations are supervised, and the constructed weights are never used for initialization. Each rule contributes the same 32 eight-cell training strings (8,192 rule/string pairs total), covering all eight local neighborhoods. The remaining 224 strings per rule form the held-out set, and one fixed 64-cell row per rule monitors length generalization. All rules appear in training: this tests generalization to sequences and lengths, not to unseen rules.

The screen uses four initialization seeds for each combination of logic/MLP and decoder width 8/32. Logic models have 99/387 parameters; the MLP counterparts have 110/422. The scalar recurrent encoder is learned in every run. Logic heads are initialized positive with random signed clause weights; MLP hidden biases start at 0.1. Adam uses learning rates 0.003 through update 20k, 0.0003 through 50k, 0.00003 through 80k, and 0.000003 through 100k. Every 1,000 updates we record MSE, per-rule errors, and full optimizer checkpoints. All 16 runs completed 100k updates. These results cover one data split and selected initialization settings.

### Results and training curves

- **WSP:** one 99-weight network, with 42 nonzero weights, implements all 256 rules exactly without training. Its encoder and decoder construction establish correctness for arbitrary finite binary rows and repeated updates with zero boundaries.
- **MLP:** 0/4 runs succeed at 110 parameters; 4/4 succeed at 422 parameters. Successful runs first pass all monitoring sets at sampled updates 1k–2k.
- **Logic:** 1/4 runs succeeds at 99 weights; 4/4 succeed at 387 weights. The small successful run first passes all monitors at 2k; every wider run passes by the first 1k evaluation.

Success here means zero output-bit errors on training, held-out, and long-row monitoring sets at the final checkpoint. WSP is a capacity reference, not another learned success. The smaller Logic result demonstrates that training can find a solution in the same 99-weight architecture as WSP; it does not establish a minimal parameter count or a broad architectural advantage.

![Training and held-out MSE, and rules passing all monitoring sets, for every seed](runs/learn_all_rules/learning_curves_all.png)

Training and held-out losses closely track each other. Successful runs generalize while fitting; these curves do **not** establish delayed grokking. Unsuccessful small models plateau, with several reaching 240 of 256 rules. Evaluations every 1,000 updates only coarsely resolve the early transitions. The plot includes all seeds, raw measurements without smoothing, and explicit learning-rate change markers. See the [selected 99-weight run](runs/learn_all_rules/learning_curves_99_weights.png) and [per-seed curve summary](runs/learn_all_rules/curve_summary.json).

### Validation: binary decisions versus repeated continuous feedback

All nine successful learned final checkpoints pass every binary input sequence of lengths 1–8 for every rule (918,016 output bits per model). Each also passes 64-generation, 129-cell rollouts for all 256 rules from fixed fresh random initial rows, both with binary thresholding between generations and with raw continuous outputs fed back (2,113,536 output bits per feedback mode). The latter is stronger than a one-step classification check because numerical output deviations can propagate through later updates.

The 99-weight Logic checkpoint at 2k already passes the exhaustive binary-sequence checks and binary-feedback rollouts, but makes 46,662 bit errors in the continuous-feedback rollout. Its final 100k checkpoint makes zero errors in that same diagnostic. Thus binary decision accuracy precedes stable continuous-feedback behavior on this test.

The rollout results are finite validation. They use seed 902671; initial rows are fresh relative to training and monitoring, but the same diagnostic is reused across models and the early/final comparison. The [validation script](analysis/validate_learned_rules.py) records checkpoint hashes and all error counts in per-checkpoint JSON reports under [the experiment evidence](runs/learn_all_rules/).

**The learned 99-weight Logic model now also has an arbitrary-row-length decision certificate at update 100k.** Exact rational bounds show that its encoder maps every binary input to that same bit regardless of previous state in [0,1]. The decoder passes all 4,608 combinations of rule and interior/boundary neighborhoods with strict decision margins. This establishes all256 rules for arbitrary finite binary rows and repeated evolution **with binary thresholding between generations**. It does not certify raw continuous-feedback dynamics, floating-point rounding, or the other learned models. See the [certificate](runs/learn_all_rules/logic_w8/certificate_seed1_step100000.json) and [checker](analysis/certify_rule_interpreter.py). Stored floating-point weights are treated as exact real numbers using rational arithmetic; this is not a proof-assistant formalization.

All16 runs are being extended to one million updates with the final Adam learning rate, 0.000003, and preserved moments. The reported plots and validation above describe the saved100k checkpoints. Longer training tests stability and possible further learning; finite training duration alone cannot establish arbitrary generalization.

### When the interpreter crystallizes

We replayed every update0–3000 of the successful99-weight Logic run (seed1), retaining the selected model's weights at every step. All four independently saved checkpoints at0,1000,2000,3000 match the replay bit for bit across all four training seeds. The replay preserves Adam moments and the original minibatch RNG.

![Per-update formation of neighbor memory, all-rule correctness, and individual clause predicates](runs/rule_interpreter_crystallization/formation.png)

Three milestones separate distinct properties:

- **Update546:** the recurrent encoder becomes exactly `h_next = x` on binary inputs for every prior state in [0,1]. It now remembers the adjacent bit and discards earlier history.
- **Update1509:** the complete decoder first passes our exact arbitrary-row-length binary decision certificate across all256 rules and all boundary cases. Every earlier replayed update has an exact nonpositive bound witness for this certificate. This statement concerns the certificate's onset, not a claim that an interval failure alone proves behavioral failure.
- **Update1969:** all eight individually thresholded weighted clause contributions match their eventual WSP predicates over all2048 Boolean inputs, as checked in float64 at every update. Those matches persist through the end of the3000-update replay. At100k, all eight predicates are additionally verified with exact rational arithmetic.

The last actual error at1508 is **Rule150, neighborhood100**, whose correct output is1. Its prediction moves from0.4965402316 to0.5002331066 at1509. Only clause4 contributes to that case at those two checkpoints. Replacing all clause weights while retaining the old heads does not fix it, nor does replacing the heads alone. Reverting either of two individual program-input weights (r2 or r6 into clause4), or its head weight, independently restores the error; these reversions are also checked with exact rational arithmetic. No single changed decoder weight suffices to fix the old model on all2048 binary cases. The complete update has L2 norm0.006733 against a weight norm6.31739.

The whole computation becomes correct before every clause has its final individual Boolean interpretation. At1509, **85 positive rule/neighborhood cases** have no individual weighted clause contribution above0.5, but their sum crosses the decision threshold. For example, Rule17 on100 produces0.83771 by combining contributions0.36231 and0.47540. These are measured contributions, not an inferred hidden program.

![WSP and learned decoder weights, with columns aligned by their verified Boolean predicates](runs/rule_interpreter_crystallization/wsp_weight_comparison.png)

At100k, the learned clauses correspond to neighborhoods `110, 010, 000, 101, 100, 001, 111, 011`, respectively. For each clause j, thresholding its weighted contribution at0.5 is exactly equivalent to **“the neighborhood matches its assigned pattern AND that pattern's rule bit is1.”** This is the same Boolean basis used in WSP, up to clause permutation. The analog activations are not identical: learned clauses can retain subthreshold responses on other cases, and head weights compensate for different activation scales. We therefore distinguish exact Boolean predicate equivalence from equality of the continuous computations.

The [mechanism report](runs/rule_interpreter_crystallization/mechanism.json), [exact bounds and clause alignment](runs/rule_interpreter_crystallization/analysis.json), and frozen before/after checkpoints support these claims. They describe one selected successful seed and do not establish delayed grokking or a universal learning trajectory.

### Verify or reproduce Experiment 4

```bash
python -m tests.test_learn_all_rules
python -m analysis.validate_learned_rules --kind logic --width 8 --seed 1 --step 100000
python -m analysis.certify_rule_interpreter
python -m tests.test_rule_interpreter_crystallization
python -m analysis.plot_learn_all_rules
```

To retrain, use a clean output directory (the trainer refuses to overwrite an existing run):

```bash
python -m experiments.learn_all_rules --kind logic --width 8
```

Use `--kind mlp` or `--width 32` for the controls, and `--resume --steps N` to extend a run. The [trainer](experiments/learn_all_rules.py) saves the exact data split and settings under `runs/learn_all_rules/`.

### Follow-up: CA feature transfer to addition (in progress)

We are testing whether the learned CA decoder supplies useful features for bit-serial addition. Four conditions use the same 104-parameter logic adder: random features, learned-CA features, WSP features, and shuffled learned-CA features. The decoder's L/C/R inputs map to operand bits a/b and latent memory h; its eight rule inputs are fixed to one. All 88 clause weights remain in the model, and 16 fresh head weights produce the sum and next memory. The CA encoder and original output head are discarded. Positive clause weights on constant-one inputs contribute nothing and may have zero gradients; the 104 figure counts parameter slots, not independent effective degrees of freedom.

Eight paired seeds per condition share identical new heads, the original192/64 four-bit addition split, full-batch sum-only supervision, and an Adam schedule of 0.003/0.0003/0.00003/0.000003 at updates0/20k/50k/80k, for100k updates. Shuffling independently permutes each input row of the learned clause matrix, preserving its exact weight distribution while disrupting the feature arrangement. The learned source is the selected99-weight CA seed1 checkpoint at100k; the eight transfer seeds are not independent pretraining replications. These conditions test decoder-feature transfer through a declared interface, not whole-network transfer or transfer of the bidirectional encoder.

The [trainer](experiments/ca_transfer_addition.py) saves per-seed MSE, accuracy, and optimizer checkpoints every250 updates. The [validator](analysis/ca_transfer_addition.py) tests fresh64/256/1024-bit sums and long carry chains, then searches for exact inductive carry-state certificates. Carry labels are used only for post-training analysis. Runs are in progress; no transfer advantage is claimed yet.

```bash
python -m tests.test_ca_transfer_addition
python -m experiments.ca_transfer_addition --condition learned
python -m analysis.ca_transfer_addition --step 100000
```

Use `random`, `wsp`, or `shuffled` for the other conditions. Validation requires the requested checkpoints for all four arms.

## Other experiments and repository scope

### Published MLP grokking positive control

The absence of delayed generalization in our CA runs does not establish that logic networks cannot grok. Before interpreting that absence, we are reproducing [Ouail Kitouni's minimal MLP example](https://github.com/okitouni/simple-grokking), which accompanies his discussion of [*Towards Understanding Grokking*](https://arxiv.org/abs/2205.10343). This is a reproduction of the author's standalone example, not a claim to reproduce every experiment in that paper.

The task is 53-class prediction of `(a+b) mod 53`: 1,685 training pairs and all 1,124 remaining pairs held out. A shared learned 128-dimensional embedding feeds a `256 -> 128 -> 53` ReLU MLP. We import the unmodified source at revision `8ff526cb39d1c9d21ecf2892550c9759916104d3`, preserving seed 2, the data shuffle before initialization, default initialization, full-batch cross-entropy, and AdamW at learning rate 0.03 for 10,000 updates. The author's two settings differ only in weight decay: 0.03 for delayed generalization and 5 for rapid generalization. Upstream does not pin dependency versions; our protocol records the installed PyTorch version.

The [instrumented runner](experiments/mlp_grokking_control.py) saves the split, optimizer state and weights every 100 updates, with training and held-out metrics every 10. Both metrics are measured after the same update (the original logger mixes pre-update training and post-update validation). An independent execution of the original training loop reproduced every model tensor bitwise at update 100.

**Positive control reproduced.** The 46,517-parameter MLP with weight decay 0.03 first reaches perfect training accuracy at update 20, while held-out accuracy remains 0.09% through update 500. Held-out accuracy reaches 99% at update 4,810 and 100% at 5,620. With weight decay 5, the corresponding first perfect training and held-out observations are updates 50 and 270. Both runs finish at 10,000 updates with zero errors on both sets. These are observations at 10-update resolution for the author's seed 2, not a multi-seed robustness claim. We now have a delayed-generalization positive control against which to design a logic comparison; these results do not yet establish whether logic groks on this task.

![MLP modular-addition positive control: accuracy and cross-entropy for both weight decay settings](runs/mlp_grokking_control/curves.png)

```bash
git clone https://github.com/okitouni/simple-grokking ext/simple-grokking
git -C ext/simple-grokking checkout 8ff526cb39d1c9d21ecf2892550c9759916104d3
python -m pip install tqdm
python -m experiments.mlp_grokking_control --mode grokking
python -m experiments.mlp_grokking_control --mode comprehension
python -m analysis.plot_mlp_grokking_control
```

**Logic comparison (running).** The [logic runner](experiments/logic_grokking_control.py) reuses the exact saved modulo-53 split and shared 128-dimensional embedding initialization. Sigmoid bounds embedding values before a 256-input, 128-clause AND layer and 53 OR heads; truth outputs convert to logits for cross-entropy. This gives 46,336 trainable parameters versus the MLP's 46,517. It uses true clamp gradients, full-batch AdamW, and no connectivity search or supervised initialization. The representation interface and output transformation differ explicitly from the MLP; this is an architecture comparison, not an otherwise identical computation.

The first screen crosses clause initialization scales 0.006/0.012, learning rates 0.0003/0.003/0.03, and weight decays 0.03/5, with seed 2 and 10,000 updates per setting. Signed head weights have initial mass 2. Metrics include hidden/output saturation so optimization failure can be distinguished from fitting without generalization. Checkpoints retain optimizer state every 1,000 updates. This budget is a learnability screen, not a negative grokking result. Held-out monitoring is exploratory; promising configurations need independent seeds and splits.

```bash
python -m experiments.logic_grokking_control
python -m analysis.plot_logic_grokking_control
```

**Constraint ablations (first screen complete).** The initial 12-condition logic screen completed without learning the task: best recorded training accuracy was 3.74%, and best held-out accuracy was 2.31% (chance 1/53). All six low-weight-decay runs finished with all output truth values saturated. This is a failure to fit, not evidence against grokking or a proof of insufficient capacity.

For bounded inputs, a signed AND gate can be rewritten exactly as `ReLU(xW + b)`, with `b = 1 - sum(positive W)`: its preactivation cannot exceed one, so its upper clamp is redundant. A signed OR head has preactivation `hV + sum(negative magnitudes of V)`, followed by an upper clamp. Thus ordinary ReLU and our logic share a hidden activation function; substantive restrictions include weight-dependent biases, bounded embeddings, and the output clamp/conversion. Forward identities do not prescribe a derivative at nondifferentiable boundaries.

The [paired ablation runner](experiments/gate_constraint_ablation.py) tests eight variants at learning rates 0.0003, 0.003, and 0.03, with weight decay 0.03, seed 2, the original split, and 10,000 updates:

- Original constrained logic and a forward-identical straight-through variant. The latter passes gradients through both the gate clamp and the epsilon guard before logit; it is explicitly a surrogate-gradient experiment.
- Constrained hidden ReLU with raw affine head scores, removing the output clamp and logit conversion together.
- Free output bias, followed by free hidden bias. Each starts from the exact same function as its preceding raw-head variant; biases then become independent parameters.
- The same free-bias network with hidden biases centered on mean training preactivations. This changes initialization only and uses no labels.
- The original MLP and the same MLP with sigmoid-bounded embeddings. These share every initial parameter and isolate input bounding.

The logic-derived variants share embedding and gate weights; MLP controls retain the upstream MLP initialization. Parameter counts are recorded, including added biases. Diagnostics include the fraction of hidden units that switch across training inputs, inactive activations, output saturation, prediction diversity, and parameter-gradient norms. The [identity checks](tests/test_gate_constraint_ablation.py) verify original logic equivalence on all 2,809 operand pairs, equal initial functions for the bias-release contrasts, and exact upstream MLP initialization. Comparisons measure optimization under the specified settings. Expressivity exclusions require separate proofs or constructive capacity tests; informative contrasts will need additional seeds.

```bash
python -m tests.test_gate_constraint_ablation
python -m experiments.gate_constraint_ablation
python -m analysis.plot_gate_constraint_ablation
```

At learning rate 0.003, removing the output clamp and logit conversion together restored perfect training fit and reached 36.7% held-out accuracy. Freeing the output bias raised held-out accuracy to 56.0%; additionally freeing hidden biases yielded only 0.36%. These are single-seed 10,000-update results. The raw-head variants are not bounded OR outputs, so the follow-up below isolates the logit conversion while retaining logical forward semantics.

**Output-logit isolation (first screen complete).** The [follow-up](experiments/no_logit_ablation.py) retains both logical AND/OR clamps, tied biases, the original initialization and split, and AdamW weight decay 0.03. It removes only the output logit transformation, feeding bounded truth scores directly to cross-entropy. True clamp derivatives and identity straight-through derivatives at both gates are compared at learning rates 0.0003/0.003/0.03 for 10,000 updates. There is no added temperature or output rescaling. The earlier `logic` and `logic_ste` runs provide matched logit controls. Bounded scores cannot drive 53-class cross-entropy to zero (minimum `log(e + 52) - 1`), even with perfect classification; classification error and gate diagnostics are therefore central. [Tests](tests/test_no_logit_ablation.py) check unchanged forward truth values, identical paired initialization, and the intended saturated-gradient contrast. All six runs completed. Without logit, true-gradient runs reached at most 32.76% training accuracy; the best final training accuracy was 28.31%, with 0.53% held-out accuracy at learning rate 0.003. Straight-through runs reached at most 2.43% training accuracy across recorded checkpoints. At learning rate 0.003, the true-gradient model had tied top scores on 89.6% of training examples; reading its pre-clamp scores did not recover fitting (15.2% training accuracy). Removing logit alone was therefore insufficient under these settings. This single-seed screen retains logical forward semantics throughout and does not rule out other initialization or optimization regimes. See [curves](runs/no_logit_ablation/curves.png) and [ranking diagnostics](runs/no_logit_ablation/ranking_diagnostic.json).

```bash
python -m tests.test_no_logit_ablation
python -m experiments.no_logit_ablation
python -m analysis.plot_no_logit_ablation
```

### Bounded neurons without logical constraints

The [activation comparison](experiments/activation_comparison.py) separates the neuron question from symbolic interpretation. All models use the original shared 128-dimensional embedding, a free affine `256 -> 128` hidden layer, and a free linear `128 -> 53` output head: 46,517 parameters, unbounded embeddings, no tied biases, and no output clamp or logit conversion. The only activation choices are ReLU, clipped ReLU on `[0,1]` with its true derivative, and the same clipped forward values with an identity straight-through derivative.

Thirty-six runs cross three paired initialization seeds (2/3/4), learning rates 0.003/0.03, and native versus calibrated initialization. Calibration uses training inputs without labels to give each hidden preactivation mean zero and standard deviation 0.5; exactly the same affine transformation is applied for all activations. Within each seed/initialization group every initial parameter tensor is identical. All runs reuse the original modulo-53 split, full-batch cross-entropy and AdamW weight decay 0.03 for 10,000 updates. This tests initialization robustness on one task/split, not general superiority across datasets.

Metrics include first observed 99%/100% fit, training-only wall/CPU time, held-out accuracy, inactive/upper-saturated activations, constant units, preactivation RMS, weight/gradient norms, and the cosine between true and surrogate gradients on a fixed training probe. Evaluation is every 10 updates through 1,000, then every 100. Checkpoints retain optimizer state every 1,000 updates and at first threshold crossings. Missing fit times are censored, not recorded as successful fits at the budget limit. Concurrent-training wall times are not clean throughput comparisons.

A separate serial CPU benchmark, run before launching the sweep, measured median full-batch update costs of 4.05 ms (ReLU), 5.07 ms (clipped ReLU), and 4.08 ms (straight-through clipped ReLU), using one CPU thread, 30 warmup updates, and three order-rotated blocks of 300 updates. This implementation/machine-specific result measures per-update cost, not time to reach a solution. [Benchmark data](runs/activation_comparison/benchmark.json).

**Results: all 36 runs completed.** ReLU and clipped ReLU each reached and retained perfect training fit in 12/12 runs; straight-through clipping reached it in 0/12, ending at 33.7%–51.9% training accuracy. At learning rate 0.03, all six ReLU runs generalized perfectly by the end of 10,000 updates, while clipped ReLU remained below 1% held-out accuracy in every run across both learning rates. With native initialization and learning rate 0.03, first observed perfect fit occurred at update 20 for all three ReLU seeds and updates 40/40/50 for clipped ReLU. Calibrated initialization did not rescue straight-through fitting. For native initialization at learning rate 0.03, straight-through parameter norms grew to roughly 450–480, versus about 70 for ReLU, and true/surrogate gradient cosine fell to roughly 0.04–0.06. These are finite-budget findings on one split, not a general claim that clipped neurons cannot generalize or that other surrogate gradients cannot work.

[Accuracy curves](runs/activation_comparison/curves.png), [fitting speed](runs/activation_comparison/fit_speed.png), [neuron dynamics](runs/activation_comparison/dynamics.png), and [per-run results](runs/activation_comparison/report.json).

**Capacity witness.** A learned ReLU solution can be converted into a same-width clipped-neuron solution on this finite input domain. Choose `M` larger than every hidden ReLU activation over all 2,809 input pairs; divide hidden weights and biases by `M`, and multiply output weights by `M`. Then `clip(z/M, 0, 1) = ReLU(z)/M`, preserving logits in real arithmetic. The [construction](analysis/clipped_capacity_witness.py) used `M = 26.1202` and exhaustively verified zero errors for both clipped and straight-through forward models. Float32 logits differ by at most 0.0000191. This is a constructed capacity witness, not successful clipped-network training. Rescaling increases the parameter norm from 69.9 to 332.2, so it does not preserve the effect of weight decay; capacity and regularized optimization remain distinct. [Witness and provenance](runs/activation_comparison/clipped_capacity_witness.json).

```bash
python -m tests.test_activation_comparison
python -m analysis.benchmark_activations
python -m experiments.activation_comparison
python -m analysis.activation_comparison
python -m analysis.clipped_capacity_witness
```

### Hidden bias tie versus activation

The [factorial experiment](experiments/hidden_bias_factorial.py) crosses a tied or free hidden bias with ReLU, clipped ReLU, or straight-through clipped ReLU. Each variant uses the same sigmoid-bounded learned embeddings, 256-input/128-unit hidden layer, and **free linear 53-class output head**. There is no output clamp or logit transformation. The bounded input interface differs from the preceding unbounded-embedding sweep; all conclusions here are within this new matched comparison.

For each seed, hidden weights are initialized uniformly in `[-0.006, 0.006]`. Tied bias is `1 - sum(positive W)`; free bias starts at exactly that value but becomes an independent parameter. The output weights and bias are shared initially across all six arms. Thus every arm starts with identical outputs, and releasing the bias changes its subsequent optimization rather than its initial function. Tied models have 46,389 parameters and free-bias models 46,517. AdamW decays the additional free biases too, so this contrast includes the induced regularization difference.

Thirty-six runs use three paired seeds (2/3/4), two learning rates (0.003/0.03), the original modulo-53 split, full-batch cross-entropy, weight decay 0.03, and 10,000 updates. Metrics and checkpoints follow the activation-comparison protocol. With bounded inputs, tied ReLU and tied clipped ReLU are algebraically equivalent away from derivative conventions at kinks; their duplicate runs are a consistency control, not independent evidence about two function classes. [Tests](tests/test_hidden_bias_factorial.py) verify all six initial functions, parameter counts, equivalence to the previous bias-release controls, and a paired optimization check. The [analysis](analysis/hidden_bias_factorial.py) also compares final tensors of the tied ReLU/clipped arms.

**Results: all 36 runs completed.** At learning rate 0.003, both true-gradient activations fit all three seeds with either bias setting. Tied hidden bias reaches 55.96%, 79.00%, and 46.09% held-out accuracy across seeds 2/3/4, versus a median 0.44% for free-bias ReLU and 3.47% for free-bias clipped ReLU. Median first perfect training fit is update 1,300 with the tie, 610 for free-bias ReLU, and 520 for free-bias clipped ReLU. The tie therefore fits more slowly but generalizes better within this budget in all three paired seeds. Straight-through variants do not fit perfectly; at learning rate 0.03, none of the six variants fits perfectly in any seed.

All six tied ReLU/clipped pairs have bitwise-identical final parameter tensors. The seed-2 tied/free ReLU runs also reproduce their previous bias-release controls bitwise at update 10,000. These controls support the intended isolation. Free-bias models contain the tied solutions in their function class, so the observed tied advantage concerns learning dynamics and/or induced regularization, not greater expressivity. The output head remains free and unclipped throughout; this is evidence about a constrained logical hidden layer, not a fully logical output network. Generalization is still incomplete, and only one data split was tested.

[Learning curves](runs/hidden_bias_factorial/curves.png), [fit/generalization comparison](runs/hidden_bias_factorial/comparison.png), and [all results](runs/hidden_bias_factorial/report.json).

```bash
python -m tests.test_hidden_bias_factorial
python -m experiments.hidden_bias_factorial
python -m analysis.hidden_bias_factorial
```

**Long continuation (running; delayed generalization observed in all three tied seeds).** The [continuation runner](experiments/extend_hidden_bias.py) restores the 10,000-update model, AdamW moments/counters and RNG for the three tied-ReLU models and six matched free-bias ReLU/clipped models at learning rate 0.003, extending each to 100,000 total updates. Learning rate, weight decay, data and loss remain unchanged. Redundant tied-clipped copies are omitted because their final states matched tied ReLU bitwise. Original evidence remains in `runs/hidden_bias_factorial`; new results and source checkpoint hashes are recorded in `runs/hidden_bias_extended`. Monitoring stays at 100-update intervals, with full checkpoints every 5,000 updates and at first 99%/100% accuracy crossings. The [monitor](analysis/hidden_bias_extended.py) reports first perfect train/held-out accuracy and the duration of the current uninterrupted sequence of jointly perfect monitoring checkpoints. A one-off crossing is not treated as persistent success. All three tied models have now reached perfect held-out accuracy: seed 2 at update 21,300 (training fit at 1,400), seed 3 at 14,700 (training fit at 1,100), and seed 4 at 20,600 (training fit at 1,300). Each remains jointly perfect at every recorded check through update 24,000. The [exhaustive verifier](analysis/verify_hidden_bias_success.py) checks all 2,809 operand pairs at each first-perfect checkpoint, with zero errors for all three. This establishes delayed generalization for the constrained logical hidden layer with a free linear head on this split; continuation to 100k and the free-bias controls are still running. The [resume test](tests/test_activation_resume.py) replays an original 9k checkpoint to 10k and verifies every model, optimizer and RNG tensor bitwise; it requires the locally retained intermediate checkpoint.

```bash
python -m experiments.extend_hidden_bias
python -m analysis.hidden_bias_extended
```

### Improving fitting while retaining OR semantics

The [OR-fitting screen](experiments/or_semantics_fit.py) keeps both signed weighted AND and OR gates, their weight-dependent biases, and their `[0,1]` clamps. The shared learned embeddings remain sigmoid-bounded. There are no free biases, no linear output replacement, and no logit conversion. Predictions are always the argmax of the OR truth values. [Tests](tests/test_or_semantics_fit.py) compare the implementation directly with the literal-based AND/OR equations and verify that true and straight-through variants have identical forward outputs.

Thirty-two seed-2 trials cross four objectives, two initializations, true/straight-through gradients, and learning rates 0.00003/0.0003, with the same original split, full-batch AdamW, weight decay 0.03, and 10,000 updates. Objectives are direct cross-entropy on truth values, cross-entropy on truth values divided by temperature 0.1, balanced squared error giving positive and negative classes equal total weight, and temperature-scaled cross-entropy plus `mean(relu(q - 1)^2)` on OR preactivation `q`. Temperature changes the training objective only; the overshoot penalty supplies a recovery gradient beyond the output clamp without changing the inference gate. Different loss values are not comparable across objectives. Initializations are the previous signed head weights or positive per-column rescaling, using unlabeled training inputs, to initial mean class support `1/53`. The latter changes weights once at initialization; it is not dynamic output normalization.

In the completed standard-initialization, true-gradient subset at learning rate 0.0003, final training accuracy was 27.24% for direct CE, 79.88% for temperature-scaled CE, 75.85% for balanced squared error, and 81.31% for temperature-scaled CE with the overshoot penalty. Held-out accuracy remained near zero. The [continuation](experiments/extend_or_semantics.py) provisionally extends the two temperature-scaled CE candidates to 50,000 updates, preserving optimizer state and all settings, while the rest of the screen was still running. Selection used training fit, not held-out accuracy. A [resume test](tests/test_or_semantics_resume.py) reproduces their guarded 9k-to-10k checkpoint, including model/optimizer/RNG tensors, bitwise. All 32 screening runs and both 50k continuations have now completed. Class-prior initialization improved the 10k temperature-scaled CE fit to 89.50%, and the guarded version to 90.68%. No straight-through setting fitted; its best observed training accuracy was 4.45%.

**Perfect fitting with original AND/OR semantics.** The standard-initialization temperature-scaled CE run first fitted at update 28,100, with 34 later imperfect monitoring checks before retaining perfect fit from 41,600 through 50,000. The guarded run first fitted at 32,600 and remained perfect at every recorded check through 50,000. Final held-out accuracy was 5.96% and 3.29%, respectively: this is fitting success, not grokking. The [independent verifier](analysis/verify_or_fit.py) evaluates the saved models using literal-form signed AND/OR equations, reproducing all predicted classes and zero training errors; maximum numerical differences are below 0.000002. Neither fitted model uses the extra True predicate described below.

[Full screen](runs/or_semantics_fit/comparison.png), [extended fitting curves](runs/or_semantics_extended/fit_curves.png), and [verification](runs/or_semantics_extended/verification.json). These are exploratory seed-2 results on one split; the apparent stabilization benefit needs replication. The direct-CE baseline was screened to 10k, not continued to 50k, so the causal comparison at equal duration is the 10k screen; the longer runs establish existence of a fitted semantic-OR model under the selected objectives.

**Separate capacity construction with a constant True predicate.** For free scores `s = hV + b`, write `N = sum(negative magnitudes of V)` and `P = sum(positive V)`. Choose a common `C >= max(N - b)` and positive `alpha` such that `alpha * max(C + b + P) < 1`. An OR head using weights `alpha*V` plus a constant True predicate with weights `alpha*(C+b-N)` then computes `alpha*(s+C)` for every bounded hidden vector. It preserves class rankings while obeying the signed OR equation. These constant-predicate weights replace the free biases, keeping the same parameter count, but the head has an additional constant input. The fixed shift and scale are absorbed into weights; there is no inference-time min-max normalization.

The [construction](analysis/or_constant_capacity.py) converted an already learned logical-hidden solution and checked all 2,809 operand pairs with zero classification errors. The resulting truth values lie roughly between 0.410 and 0.634: this is a ranking/classification witness, not exact one-hot Boolean truth output. It is also not an OR training success or a capacity proof for the original head without the added True predicate. [Witness details](runs/or_semantics_fit/constant_true_witness.json).

```bash
python -m tests.test_or_semantics_fit
python -m experiments.or_semantics_fit
python -m analysis.or_semantics_fit
python -m experiments.extend_or_semantics
python -m analysis.or_semantics_fit --root runs/or_semantics_extended
python -m analysis.or_constant_capacity
```

### CNF versus DNF training dynamics

**Transferring the successful recipe to modulo-97 (running).** The [new experiment](experiments/cnf_mod97.py) applies guarded native CNF to the earlier one-hot addition task: 194 inputs, 344 OR clauses, 97 AND heads, and 100,104 weights. The regenerated split is checked tensor-for-tensor against the archived data: 4,704 training examples, 2,352 validation examples, and 2,353 reserved test examples. Seeds 2/3/4 receive an initial 200k full-batch updates with AdamW learning rate 0.0003 and weight decay 0.03, `CE(p/0.1) + mean(relu(-q)^2)`, true clamp gradients, clause initialization uniform in ±0.006, and head initialization uniform in ±2/344. Both logical clamps and tied biases remain; there is no learned embedding or logit conversion. This is a transfer of the whole successful recipe, not a gate-only ablation against the older minibatch runs. Validation is monitored every 100 updates; optimizer/RNG checkpoints are retained every 10k and at first perfect training/validation accuracy. The reserved test is not evaluated. [Tests](tests/test_cnf_mod97.py) verify literal-form gate semantics, the mirrored recovery objective, and a training/checkpoint smoke run. See the [protocol](runs/cnf_mod97/plan.json).

**Historical fitting screen revisited (running).** The [CNF historical screen](experiments/cnf_historical.py) repeats all 12 settings of the original modulo-53 logic comparator with OR-hidden/AND-output gates. It retains the original logit-based cross entropy, initialization tensors, data split, parameter count, true clamp gradients, learning rates and weight decays; no boundary guard or loss temperature is added. Archived DNF results provide a matched comparison at 10k updates. CNF runs continue to 50k as an exploratory fitting screen, not a negative grokking test. [Tests](tests/test_restricted_cnf.py) check the CNF literal equations and identical initial tensors. The [plan](runs/cnf_historical/plan.json) records all settings. This separates a gate-order change from the objective changes in the successful guarded CNF experiment below.

**Budget extended to 1.5M total updates.** While the three guarded native CNF seeds were around 218k, we queued a [further continuation](experiments/extend_cnf_long.py) from their completed 500k checkpoints to 1,500,000. Each continuation starts automatically after its source finishes, restoring weights, AdamW state and RNG with no changes to training settings. The 500k experiment described below is now an intermediate stage. The [queued protocol](runs/cnf_long/plan.json) records this exploratory extension; `python -m analysis.cnf_extended --root runs/cnf_long` reports its status. Monitoring and checkpoint intervals remain 100 and 10,000 updates, respectively. Training continues after first perfect generalization to measure retention. Failure within a finite budget would not establish that this architecture cannot grok.

The [CNF comparison](experiments/cnf_comparison.py) swaps AND-hidden/OR-output (DNF) for OR-hidden/AND-output (CNF), preserving signed gate equations, tied biases, both clamps, sigmoid-bounded embeddings, and all 46,336 parameter slots. Native CNF starts with exactly the same embedding and gate tensors as DNF, and a high output still denotes class support. Both forms use the original seed-2 split, full-batch AdamW at learning rate 0.0003 and weight decay 0.03, temperature-scaled CE with temperature 0.1, true gradients, and 50,000 updates. A second objective adds the boundary-recovery penalty: `relu(q-1)^2` for the OR output, mirrored to `relu(-q)^2` for the AND output. The completed DNF runs from the preceding experiment are reused as archived matched controls.

Two additional CNF runs are De Morgan controls rather than native CNF: negate hidden weights `W`, keep the same embedding and head weights `V`, and complement the final CNF output. Then `1 - CNF(-W,V)` equals `DNF(W,V)` in real arithmetic. The mirrored guard also matches. [Tests](tests/test_cnf_comparison.py) verify native literal-form semantics, identical native initial parameters, exact reproduction of the archived DNF forward computation, and float64 De Morgan forward/loss/mapped-gradient equivalence, including saturation. Float32 training trajectories can diverge through rounding even for this equivalent parameterization; the [analysis](analysis/cnf_comparison.py) explicitly reports those differences.

The paired DNF/CNF comparison uses seed 2. Native CNF is allowed to start with a different function despite identical tensors; the complemented control isolates an equivalent rewrite. Neither comparison changes the dataset or introduces a free output head.

After guarded native CNF seed 2 reached roughly 64% held-out accuracy at update 13,800, [two additional CNF seeds](experiments/cnf_replication.py) were launched with the identical guarded configuration and 50k budget. These are exploratory replications on the same data split, not new paired DNF comparisons. Their selection timing and unchanged settings are recorded in the replication plan.

**Results: all six new runs completed at 50,000 updates.** Native CNF first fitted the training set at update 2,800 with either objective and retained perfect fit thereafter, versus DNF at 28,100 without the guard and 32,600 with it. Final native CNF held-out accuracy was 37.81% without the guard and 79.98% with it; the matched DNF results were 5.96% and 3.29%. The complemented CNF controls fitted at 27,700 and 40,600 and ended at 4.18% and 4.09% held-out accuracy. Their behavior supports separating a native-CNF change from an algebraically equivalent rewrite, although float32 trajectory differences are real and reported rather than assumed away.

Guarded native CNF seeds 2/3/4 fitted at updates 2,800/2,800/2,700 and ended at 79.98%/76.16%/82.47% held-out accuracy. All retained perfect training fit; none reached perfect held-out accuracy within 50k. These are three initialization seeds on the original shared split, not independent data replications or proof of a universal CNF advantage. Both gate equations, clamps, weight-dependent biases, and true clamp gradients remain in place.

**Long continuation (running).** The [extension](experiments/extend_cnf.py) resumes all three guarded native CNF seeds from 50k to **500,000 total updates**, preserving weights, AdamW moments/counters, and RNG. Learning rate 0.0003, weight decay 0.03, temperature 0.1, the mirrored boundary guard, and the data split remain unchanged. This is an exploratory extension selected after observing the promising 50k generalization curves. A [resume check](tests/test_cnf_resume.py) replayed seed 2 from 45k to 50k and reproduced every model, optimizer, and RNG tensor bitwise. Evaluations occur every 100 updates; checkpoints every 10k and at first perfect held-out accuracy. Training continues after first success to measure retention. Run `python -m analysis.cnf_extended` for current accuracy, first 99%/100% crossings, subsequent failures, and the uninterrupted tail of jointly perfect train/held-out checks. No perfect-generalization claim is made for these unfinished continuations.

The [checkpoint verifier](analysis/verify_cnf_comparison.py) independently evaluates literal-form OR/AND gates in float64 and checks the affine implementation to tight tolerance. Float32 rounding deviations are explicitly reported; there were zero predicted-class disagreements on the train and held-out sets across all six checkpoints. This is a numerical check, not an exact symbolic certificate. [Learning curves](runs/cnf_comparison/curves.png), [guarded replications](runs/cnf_comparison/replications.png), [results](runs/cnf_comparison/report.json), and [verification](runs/cnf_comparison/verification.json).

```bash
python -m tests.test_cnf_comparison
python -m experiments.cnf_comparison
python -m analysis.cnf_comparison
python -m experiments.cnf_replication
python -m analysis.verify_cnf_comparison
```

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
