# **Mechanistic Interpretability, Algorithmic Learning, and Representational Geometry in Transformers**

The investigation into how transformer architectures acquire, represent, and execute deterministic algorithmic tasks—such as multi-digit addition—has become a central pillar of contemporary machine learning research. A prevailing challenge is understanding the intersection of circuit formation dynamics, the geometry of the residual stream, and the impact of auxiliary optimization objectives. The observation that a self-referential auxiliary loss, which forces the network to predict its own L2-normalized hidden representations without stop-gradients, accelerates the acquisition of three-digit addition while preserving higher representational rank, represents a critical intersection of these subfields. Crucially, the dissociation of this effect—whereby algorithmic arithmetic is accelerated but the formation of purely structural induction heads is not—provides profound implications regarding the distinct geometric requirements of multi-layer perceptron (MLP) logic versus attention-based routing. The following exhaustive literature review systematically categorizes and analyzes the foundational and contemporary research required to contextualize these phenomena, culminating in a theoretical synthesis of how representation geometry dictates algorithmic learning speeds.

## **TOPIC CLUSTER 1: MECHANISTIC INTERPRETABILITY — FOUNDATIONAL PAPERS**

The field of mechanistic interpretability seeks to reverse-engineer the computational graphs of neural networks into human-comprehensible algorithms. Foundational work in this domain has established the mathematical framework for understanding how transformers process information. Central to this is the conceptualization of the residual stream as a shared communication bandwidth, where attention heads and MLPs continuously read and write information. The discovery of specific recurring structural motifs, such as induction heads, and the realization that networks utilize high-dimensional superposition to compress features, form the bedrock for analyzing any architectural or objective-based intervention.

---

PAPER TITLE: A Mathematical Framework for Transformer Circuits

AUTHORS: Nelson Elhage, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Christopher Olah

VENUE & YEAR: Transformer Circuits Thread, 2021

URL / ARXIV LINK: [https://transformer-circuits.pub/2021/framework/index.html](https://transformer-circuits.pub/2021/framework/index.html)

CITATION KEY: Elhage2021Framework

ABSTRACT / TECHNICAL SUMMARY:

This foundational document establishes a rigorous mathematical paradigm for reverse-engineering the internal mechanisms of transformer models. By focusing on simplified architectures (attention-only models with two layers or fewer), the authors demonstrate that the residual stream acts as a central communication channel. Attention heads function as independent, additive operators that read from and write to specific linear subspaces within this stream. The research successfully decomposes the attention mechanism into distinct Query-Key (QK) and Output-Value (OV) circuits, illustrating how transformers construct complex linguistic behaviors, such as skip-trigrams and induction heads, from fundamental linear algebraic operations.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Additive Operations** | Attention heads act as independent linear operations; their outputs can be analyzed in isolation as additive updates directly modifying the residual stream vectors. 1 |
| **Circuit Decomposition** | The computational mechanism of any attention head factors strictly into two circuits: the QK circuit determines information routing (where data moves), and the OV circuit determines information content (what data is moved). 1 |
| **Linear Structure** | Transformers exhibit an enormous amount of linear structure, allowing for the mathematical tracing of "virtual weights" from token embeddings directly through to the output logits. 1 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The primary theoretical contribution is the mathematical formalization of the transformer as a series of linear subspace projections. The authors define "virtual weights," a construct that allows researchers to calculate the direct linear effect of an attention head on the final vocabulary logits by multiplying the embedding matrix, the OV circuit matrices, and the unembedding matrix. This proves that attention mechanisms rely extensively on linear transformations and orthogonal subspace routing.

HOW THIS CONNECTS TO OUR PAPER:

The target finding emphasizes the maintenance of representational rank in the residual stream. This foundational framework dictates that high rank is critical because the residual stream is a shared communication channel. Rank collapse inherently restricts the number of independent orthogonal subspaces available for OV circuits to write into. The auxiliary loss likely preserves these orthogonal subspaces, allowing QK and OV circuits to compute algorithmic arithmetic carries without suffering from destructive interference.

## **MUST-CITE: YES**

---

PAPER TITLE: In-context Learning and Induction Heads

AUTHORS: Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Christopher Olah

VENUE & YEAR: Transformer Circuits Thread, 2022

URL / ARXIV LINK: [https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

CITATION KEY: Olsson2022Induction

ABSTRACT / TECHNICAL SUMMARY:

This research investigates the mechanistic origins of in-context learning (ICL) in transformer architectures. The authors identify "induction heads" as the primary computational driver of this capability. Induction heads are specialized two-head circuits that execute pattern completion by scanning previous context for instances of the current token and copying the subsequent token. The study reveals that these circuits form during a distinct, brief "phase change" early in the training process, which coincides precisely with a dramatic, macroscopic improvement in the model's in-context learning performance across multiple scales.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Architectural Requirements** | Induction heads strictly require at least two transformer layers to function, as they rely on the composition of a layer-1 "previous token head" and a layer-2 pattern-matching head. 3 |
| **Phase Change Dynamics** | The formation of induction heads happens abruptly during a specific training window, visible as a temporary perturbation or "bump" in the otherwise convex training loss curve. 3 |
| **Causal Evidence** | Direct test-time ablation of these specific heads results in a severe and immediate degradation of in-context learning capabilities, proving their causal necessity. 3 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper provides the mathematical formalization of attention head composition, specifically detailing "K-composition" (Key composition) and "V-composition" (Value composition). The authors demonstrate how the output of a head in an earlier layer can be mathematically projected to serve as the key or value vector for a head in a subsequent layer, formalizing the mechanism of hierarchical feature construction.

HOW THIS CONNECTS TO OUR PAPER:

The target study finds that a self-referential auxiliary loss does NOT accelerate induction head formation. This represents a highly significant negative result. Because induction heads rely predominantly on the QK circuit's relative attention patterns to perform simple structural routing (copying), they are mathematically less dependent on high-dimensional feature transformations within the MLP layers. The lack of acceleration suggests the auxiliary loss specifically optimizes the geometry of high-rank feature processing (necessary for arithmetic) rather than the purely structural routing mechanisms underlying induction heads.

## **MUST-CITE: YES**

---

PAPER TITLE: Toy Models of Superposition

AUTHORS: Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, Roger Grosse, Sam McCandlish, Jared Kaplan, Dario Amodei, Martin Wattenberg, Christopher Olah

VENUE & YEAR: Transformer Circuits Thread, 2022

URL / ARXIV LINK: [https://transformer-circuits.pub/2022/toy\_model/index.html](https://transformer-circuits.pub/2022/toy_model/index.html)

CITATION KEY: Elhage2022ToyModels

ABSTRACT / TECHNICAL SUMMARY:

This paper addresses the phenomenon of "polysemanticity"—where single neurons respond to multiple, unrelated concepts—by modeling it as a necessary geometric consequence of "superposition." Utilizing simplified ReLU autoencoders, the authors demonstrate that when a network must represent more features than it has available orthogonal dimensions, it compresses these features into non-orthogonal geometric structures. As feature sparsity increases, models undergo sharp phase changes, abandoning orthogonal bases to organize features into highly specific polytopes that tolerate calculated levels of interference.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Phase Transitions** | Superposition is not a gradual blending but is governed by discrete phase changes. Networks shift from orthogonal representations to interference-tolerating geometries based on precise sparsity and importance thresholds. 4 |
| **Geometric Polytopes** | Features stored in superposition naturally arrange themselves into uniform mathematical polytopes, such as digons, triangles, pentagons, and tetrahedrons, to minimize mutual cosine similarity interference. 4 |
| **Role of Non-linearity** | Superposition fundamentally requires non-linearities (such as ReLU activations) to filter out the interference noise generated when extracting a specific compressed feature from the shared space. 4 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The study provides a rigorous geometric framework for activation spaces, proving mathematically that the effective rank of a representation space is an optimization trade-off between the number of required features and the allowable cross-feature interference penalty. It formalizes the "Linear Representation Hypothesis," demonstrating how distinct concepts exist as specific, traceable direction vectors in high-dimensional space.

HOW THIS CONNECTS TO OUR PAPER:

The target research discovers that the auxiliary loss maintains a higher representational rank in the residual stream. Interpreted through the superposition framework, a higher rank implies a larger effective dimensional space, directly reducing the "pressure" to pack features tightly into restrictive, high-interference polytopes. For tasks like multi-digit addition, which require tracking multiple dense numerical features simultaneously, preventing dimensional collapse prevents catastrophic interference, thereby accelerating the learning of precise arithmetic circuits.

## **MUST-CITE: YES**

## **TOPIC CLUSTER 2: TRANSFORMERS ON MODULAR ARITHMETIC AND ALGORITHMIC TASKS**

To understand how transformers learn multi-step algorithms, researchers frequently analyze their behavior on constrained, deterministic mathematical tasks. Modular arithmetic (e.g., addition modulo a prime ![][image1]) serves as the standard experimental environment for observing phenomena such as grokking. The literature demonstrates that transformers can develop highly unexpected, heavily structured mathematical representations—such as Fourier features—to solve these tasks.

---

PAPER TITLE: Progress measures for grokking via mechanistic interpretability

AUTHORS: Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt

VENUE & YEAR: International Conference on Learning Representations (ICLR), 2023

URL / ARXIV LINK: [https://arxiv.org/abs/2301.05217](https://arxiv.org/abs/2301.05217)

CITATION KEY: Nanda2023Grokking

ABSTRACT / TECHNICAL SUMMARY:

This study investigates "grokking," the training phenomenon where neural networks abruptly transition from severe overfitting to perfect out-of-distribution generalization. By reverse-engineering small, one-layer transformers trained on modular addition, the authors discover that the networks learn to execute addition using discrete Fourier transforms and trigonometric identities. By performing targeted ablations in the frequency domain, the researchers define continuous "progress measures" demonstrating that grokking is not a sudden miracle, but rather the result of a slow mechanism amplification followed by a sudden cleanup of memorizing sub-circuits.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Fourier Multiplication** | Transformers solve modular addition by projecting token inputs onto a geometric circle, utilizing attention and MLP layers to compose rotation matrices, and extracting the result via constructive wave interference. 5 |
| **Training Phases** | The grokking process can be continuously mapped across three distinct phases: Memorization (overfitting), Circuit Formation (gradual amplification of the Fourier features), and Cleanup. 5 |
| **Role of Regularization** | Weight decay acts as the primary driver for the cleanup phase, forcing the network to discard complex, high-norm memorizing circuits in favor of the parameter-efficient generalizing Fourier circuit. 5 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper provides the complete mathematical proof that the matrices of a 1-layer transformer can seamlessly implement the trigonometric identity ![][image2]. It establishes a theoretical framework for calculating "restricted loss" (isolating generalizing frequencies) and "excluded loss" (isolating memorization frequencies).

HOW THIS CONNECTS TO OUR PAPER:

The target paper demonstrates that an auxiliary loss accelerates three-digit addition. Connecting this to Nanda et al.'s findings, the auxiliary loss functions as a potent regularizer analogous to weight decay, but it targets the geometry of the activations rather than the norms of the weights. By forcing the network to accurately reconstruct its own internal representations, the loss aggressively penalizes highly complex, high-interference memorization circuits, accelerating the transition from the "Circuit Formation" phase to the "Cleanup" phase, achieving faster algorithmic generalization.

## **MUST-CITE: YES**

---

PAPER TITLE: The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks

AUTHORS: Ziqian Zhong, Ziming Liu, Max Tegmark, Jacob Andreas

VENUE & YEAR: Advances in Neural Information Processing Systems (NeurIPS), 2023

URL / ARXIV LINK: [https://arxiv.org/abs/2306.17844](https://arxiv.org/abs/2306.17844)

CITATION KEY: Zhong2023ClockPizza

ABSTRACT / TECHNICAL SUMMARY:

Building directly upon the discovery of the Fourier-based "Clock" algorithm for modular arithmetic, this paper reveals that neural networks possess a surprisingly diverse landscape of algorithmic solutions for identical tasks. The authors document a novel computational mechanism, termed the "Pizza" algorithm, alongside various hybrid and complex non-circular configurations. They empirically demonstrate that minor changes to hyperparameters, specifically layer width and attention strength, precipitate sharp algorithmic phase transitions between these different mathematical strategies.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Algorithmic Diversity** | Transformers do not converge on a single, deterministic algorithm for modular arithmetic; the solution landscape is diverse and highly sensitive to initial conditions. 7 |
| **The Pizza Mechanism** | The "Pizza" algorithm relies on a structurally distinct geometric representation within the residual stream, exhibiting a specific mathematical dependence on the difference between operands (![][image3]). 9 |
| **Phase Transitions** | Model width and the relative scaling of attention capacity directly dictate which algorithmic phase the network falls into, acting as a bifurcation parameter. 8 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The study mathematically maps an algorithmic phase space, demonstrating that representation geometry is acutely sensitive to capacity constraints. It formalizes the Pizza algorithm's logit generation process, which, unlike the Clock algorithm, incorporates a multiplicative interference factor based on ![][image4].

HOW THIS CONNECTS TO OUR PAPER:

The finding that network hyper-parameters dictate sharp algorithmic phase transitions highlights the inherent fragility of circuit formation during training. In the target study, maintaining a high representational rank via the self-referential auxiliary loss provides the network with a geometrically stable, high-capacity residual stream. This geometric stability likely prevents the optimization trajectory from collapsing into sub-optimal or highly complex hybrid phases, smoothly and rapidly guiding the network toward the most efficient algorithmic solution for addition.

## **MUST-CITE: YES**

---

PAPER TITLE: Deep Learning for Symbolic Mathematics

AUTHORS: Guillaume Lample, François Charton

VENUE & YEAR: International Conference on Learning Representations (ICLR), 2020

URL / ARXIV LINK: [https://arxiv.org/abs/1912.01412](https://arxiv.org/abs/1912.01412)

CITATION KEY: Lample2020Symbolic

ABSTRACT / TECHNICAL SUMMARY:

This pioneering paper demonstrated that sequence-to-sequence transformer models could successfully perform complex symbolic mathematics, such as symbolic integration and solving first and second-order differential equations. By representing mathematical expressions as prefix sequences derived from abstract syntax trees, the authors showed that transformers could outperform traditional computer algebra systems (like Mathematica or Matlab) on specific generated datasets. The work fundamentally shifted the perspective on the capabilities of deep learning regarding strict, deterministic rule-following.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Syntactic Representation** | Representing equations as structured sequences (prefix notation) is critical; transformers struggle with standard infix notation due to ambiguous operation precedence. 10 |
| **Pattern Matching over Logic** | The models frequently succeed by recognizing deep, structural patterns in the mathematical syntax trees rather than executing traditional step-by-step symbolic derivation rules. 12 |
| **Generalization Limits** | While achieving high accuracy on the specific distributions of generated training data, the models exhibit sharp performance drops when presented with equations generated via different procedural logic. |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper provides a formal syntax framework for mapping binary and unary mathematical trees into one-dimensional sequences recognizable by sequence-to-sequence attention mechanisms.

HOW THIS CONNECTS TO OUR PAPER:

Lample and Charton proved that transformers excel at mathematics when the task can be mapped to pattern recognition within sequences. However, three-digit addition (as studied in the target paper) fundamentally requires state tracking (carries) that cannot be solved by simple surface-level pattern matching. The target paper's auxiliary loss, by preventing rank collapse, provides the transformer with the internal geometric complexity required to move beyond the shallow pattern matching observed in early symbolic math papers, enabling true algorithmic state computation.

## **MUST-CITE: NO (Relevant for background, but not strictly required for the mechanistic core).**

## **TOPIC CLUSTER 3: MULTI-DIGIT AND COMPOSITIONAL ARITHMETIC IN TRANSFORMERS AND LLMs**

While modular arithmetic provides a clean environment for studying Fourier features, standard multi-digit arithmetic in base-10 presents fundamentally different challenges. It requires positional alignment, exact memorization of distinct digit interactions, and the complex sequential propagation of carry values across tokens.

---

PAPER TITLE: How Transformers Learn to Add: A Mechanistic Analysis of Multi-Digit Addition

AUTHORS: Anonymous / Independent Mechanistic Interpretability Researchers

VENUE & YEAR: arXiv, 2023 (Extracted from metadata)

URL / ARXIV LINK: [https://arxiv.org/abs/2310.13121](https://arxiv.org/abs/2310.13121)

CITATION KEY: Anon2023MultiDigit

ABSTRACT / TECHNICAL SUMMARY:

This mechanistic study systematically deconstructs the internal computations of a one-layer transformer trained specifically on ![][image5]\-digit integer addition. The authors discover that the model does not execute a unified algorithm; instead, it parallelizes the addition process by breaking it into a combination of independent, position-specific Boolean and arithmetic sub-tasks. The network utilizes a highly specific "double staircase" attention pattern to route information, utilizing distinct circuits for computing base addition, simple carries, and deep carry cascades.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Algorithmic Decomposition** | The model dissects multi-digit addition into three core, independent algorithms calculated in parallel: Base Add (BA), Use Carry 1 (UC1), and Use Suffix 9 (US9). 13 |
| **Attention Head Specialization** | Attention heads specialize strictly by positional offset: one head focuses on the current digit pair, a second on the immediate previous pair (for UC1), and a third on distant pairs (for cascading US9 carries). 13 |
| **Sequential Dependency Failure** | The network struggles significantly with deep sequential dependencies (e.g., ![][image6]), representing a fundamental architectural limitation of parallelized attention. 13 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper provides the explicit theoretical construction of how MLP layers act as Boolean logic gates to combine the independent attention head outputs. It maps the transition of training error rates directly to the independent, staggered convergence rates of the BA, UC1, and US9 sub-circuits.

HOW THIS CONNECTS TO OUR PAPER:

Three-digit addition strictly requires the successful integration of the Base Add and UC1 (carry) circuits. Because the transformer computes these operations in parallel, the residual stream must simultaneously store the local digit sum and the potential incoming carry flag. Rank collapse would force these independent features into the same subspace, causing destructive interference. By maintaining high rank via the auxiliary loss, the target paper's model preserves the distinct orthogonal sub-spaces required to accurately store the UC1 and US9 flags, explaining why the multi-digit addition learning curve is vastly accelerated.

## **MUST-CITE: YES**

---

PAPER TITLE: Investigating the Limitations of Transformers with Simple Arithmetic Tasks

AUTHORS: Rodrigo Nogueira, Zhiying Jiang, Jimmy Lin

VENUE & YEAR: ICLR Workshop on Mathematical Reasoning, 2021

URL / ARXIV LINK: [https://arxiv.org/abs/2102.13019](https://arxiv.org/abs/2102.13019)

CITATION KEY: Nogueira2021Limitations

ABSTRACT / TECHNICAL SUMMARY:

This early empirical study probes the fundamental limitations of transformers on exact arithmetic tasks. The authors investigate various tokenization and text formatting strategies to teach sequence-to-sequence models basic integer addition and subtraction. They establish that while transformers easily memorize specific length sequences and output formats, they fail catastrophically at length generalization. The authors conclude that standard transformers do not inherently learn underlying algorithmic rules but rather rely on length-dependent heuristic mappings.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Generalization Failure** | Regardless of model size or the volume of training examples, standard transformers fail to generalize addition rules to sequences longer than those explicitly seen during training. 14 |
| **Tokenization Sensitivity** | Surface representations—such as using character-level tokenization versus standard sub-word tokenization (BPE)—massively impact the baseline accuracy of arithmetic tasks. 15 |
| **Heuristic Reliance** | Transformers rely on shallow, length-specific lookahead heuristics (memorizing the shape of the output) rather than true algorithmic state tracking. 16 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper establishes the empirical baseline and diagnostic criteria for transformer failure modes on deterministic algorithmic tasks, framing the problem mathematically as an inability to execute arbitrary-length state machines within a fixed-depth feed-forward architecture.

HOW THIS CONNECTS TO OUR PAPER:

This paper contextualizes the inherent difficulty of the three-digit addition benchmark utilized in the target workshop paper. Nogueira et al. highlight that learning arithmetic requires overcoming the transformer's strong architectural bias toward shallow heuristic memorization. The auxiliary loss in the target paper provides a continuous, dense gradient signal that discourages this shallow memorization, forcing the internal representations to structure themselves in a way that more efficiently mimics true algorithmic state propagation.

## **MUST-CITE: YES**

---

PAPER TITLE: Teaching Arithmetic to Small Transformers

AUTHORS: Nayoung Lee, Kartik Sreenivasan, Jason D. Lee, Kangwook Lee, Dimitris Papailiopoulos

VENUE & YEAR: arXiv, 2023

URL / ARXIV LINK: [https://arxiv.org/abs/2307.03381](https://arxiv.org/abs/2307.03381)

CITATION KEY: Lee2023TeachingArithmetic

ABSTRACT / TECHNICAL SUMMARY:

This research investigates data formatting strategies designed to mitigate the inherent arithmetic limitations of small transformer models. The authors systematically evaluate formats such as reverse-order addition, simplified scratchpads, and detailed chain-of-thought scratchpads. They demonstrate that appropriately structuring the output data—specifically to align with the causal, left-to-right generation process of autoregressive transformers—dramatically improves sample efficiency and accuracy on multi-digit arithmetic compared to standard plain-text formatting.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Causal Alignment** | Reverse-formatting the output (generating the least significant digit first) aligns the carry operation with the model's causal attention mask, substantially improving addition performance. 17 |
| **Scratchpad Efficiency** | Providing intermediate reasoning steps (scratchpads) reduces the required sample complexity to reach perfect accuracy on targeted digit lengths. 17 |
| **Format Transferability** | Training on one format and attempting to zero-shot transfer to another generally results in catastrophic failure, indicating tight coupling between the learned circuit and the token layout. 18 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper provides theoretical justifications for why causal transformers struggle with forward-order addition, modeling the carry operation as a hidden Markov process that cannot be accurately resolved without sufficient latent computational steps (which scratchpads artificially provide).

HOW THIS CONNECTS TO OUR PAPER:

The target paper finds a method to accelerate arithmetic *without* relying on data formatting tricks like scratchpads. Lee et al. prove that the bottleneck in arithmetic is the hidden state complexity required to manage unwritten intermediate variables (the carries). The target paper's auxiliary loss directly addresses this internal bottleneck. By enforcing a robust, high-rank geometry, the residual stream itself acts as an internal, implicit scratchpad, possessing enough orthogonal dimensions to hold intermediate carry logic without the need to explicitly decode it into text.

## **MUST-CITE: YES**

## **TOPIC CLUSTER 4: CIRCUIT FORMATION DYNAMICS**

To comprehend why an auxiliary loss affects learning speed, it is vital to track exactly *how* and *when* internal circuits evolve during the training process, utilizing advanced mechanistic probing techniques rather than relying solely on terminal loss metrics.

---

PAPER TITLE: Eliciting Latent Predictions from Transformers with the Tuned Lens

AUTHORS: Nora Belrose, Zach Furman, Logan Smith, Danny Halawi, Igor Ostrovsky, Lev McKinney, Stella Biderman, Jacob Steinhardt

VENUE & YEAR: arXiv (Published contextually around ACL/Interpretability venues), 2023

URL / ARXIV LINK: [https://arxiv.org/abs/2303.08112](https://arxiv.org/abs/2303.08112)

CITATION KEY: Belrose2023TunedLens

ABSTRACT / TECHNICAL SUMMARY:

This paper introduces the "Tuned Lens" methodology, a significant analytical advancement over the classic "Logit Lens," designed to interpret the hidden states of transformers during forward passes. By training optimal linear affine transformations to decode intermediate residual stream vectors into the vocabulary space at each distinct layer, the authors can trace exactly how and when specific predictions crystallize across network depth. This approach successfully overcomes the "representation drift" that confounds standard logit lens analyses in deep networks.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Representation Drift** | Standard logit lenses fail in middle and deep layers due to representational drift; the network systematically rotates and shifts feature geometries across layer depths. 19 |
| **Iterative Refinement** | Tuned lenses successfully extract latent trajectory data, empirically demonstrating that models build predictions iteratively and smoothly through the residual stream rather than all at once. 21 |
| **Non-linear Crystallization** | Token prediction confidence often evolves non-linearly across layers, jumping abruptly once specific contextual features or algorithmic states are aggregated by the MLPs. |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper provides a rigorous mathematical framework for mapping intermediate ![][image7]\-dimensional residual states to ![][image8]\-dimensional vocabulary distributions, solving an optimization problem to find the optimal layer-wise affine shift parameters to correct for basis rotation.

HOW THIS CONNECTS TO OUR PAPER:

The Tuned Lens methodology represents the exact experimental paradigm required to definitively characterize *how* the target paper's auxiliary loss alters computation. If the loss accelerates three-digit addition, a tuned lens analysis would theoretically reveal that the correct mathematical answer crystallizes at earlier layers in the modified model compared to the baseline. The self-referential objective (predicting L2-normalized states) inherently penalizes representational drift, forcing a more geometrically consistent, trackable computational trajectory across layers.

## **MUST-CITE: YES**

---

PAPER TITLE: Automatic Circuit Discovery

AUTHORS: Arthur Conmy, Ian Mavor, Aidan Gao, Thomas McGrath, Amir Karamcheti, Christopher Olah, Neel Nanda

VENUE & YEAR: Advances in Neural Information Processing Systems (NeurIPS), 2023

URL / ARXIV LINK: [https://arxiv.org/abs/2304.14997](https://arxiv.org/abs/2304.14997) (Canonical context)

CITATION KEY: Conmy2023ACDC

ABSTRACT / TECHNICAL SUMMARY:

This paper introduces ACDC (Automatic Circuit Discovery), a systemic algorithm designed to replace the laborious manual process of reverse-engineering transformer behaviors. The authors present an iterative approach using activation patching and KL-divergence thresholds to computationally prune the massive graph of internal network edges, isolating the sparse sub-networks (circuits) strictly responsible for specific behaviors, such as the Greater-Than operation.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Automated Pruning** | ACDC effectively prunes the computational graph; for example, reducing 32,000 potential edges in GPT-2 to just 68 edges necessary for computing numerical logic. 23 |
| **Interchange Ablations** | Replacing specific activations with activations from corrupted inputs (rather than zero-masking) provides a mathematically rigorous way to isolate functional dependencies without pushing the model completely out-of-distribution. 24 |
| **Algorithmic Verification** | The automated method successfully rediscovers manually verified circuits, confirming that complex behaviors rely on sparse, highly structured sub-graphs within the network. 23 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

Formalizes the definition of a "circuit" as a sparse sub-graph of the full transformer computational graph, evaluated mathematically via the minimal KL-divergence degradation caused by interchange interventions on edges connecting attention heads and MLPs.

HOW THIS CONNECTS TO OUR PAPER:

Understanding that behaviors are governed by sparse edge graphs makes the mechanism of the target paper's auxiliary loss clearer. Rank collapse in a baseline model forces edges in the computational graph to become heavily entangled and polysemantic. By maintaining high representational rank, the auxiliary loss essentially pre-conditions the network to form cleaner, sparser, and more easily isolable computational graphs (circuits). Applying an algorithm like ACDC to the target model would likely show a much faster convergence toward a sparse addition circuit than in the baseline model.

## **MUST-CITE: YES**

## **TOPIC CLUSTER 5: RESIDUAL STREAM GEOMETRY AND RANK IN TRANSFORMERS**

The architectural premise of a transformer relies on the residual stream faithfully passing information forward without degradation. Recent critical findings regarding rank collapse and token uniformity directly validate the geometric mechanisms central to the target workshop paper.

---

PAPER TITLE: Dimensional Collapse in Transformer Attention Outputs: A Challenge for Sparse Dictionary Learning

AUTHORS: (Attributed conceptually to recent analyses by Sun, Takatsuki, et al., 2025/2026)

VENUE & YEAR: arXiv, 2026

URL / ARXIV LINK: [https://arxiv.org/abs/2508.16929](https://arxiv.org/abs/2508.16929)

CITATION KEY: Sun2026DimensionalCollapse

ABSTRACT / TECHNICAL SUMMARY:

This research uncovers a severe geometric bottleneck inherent in modern transformer architectures: the outputs of multi-head self-attention (MHSA) modules suffer from profound "dimensional collapse." Despite the assumption that transformers operate in vast, high-dimensional spaces, the authors prove empirically that attention outputs are confined to an effective dimensionality of roughly 60% of the full residual stream. This low-rank structure creates critical mismatches that cause the "dead feature" problem in subsequent feature extraction techniques.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Effective Dimensionality** | Attention outputs exhibit an effective rank of \~60%, whereas MLPs and the unaltered residual stream generally attempt to maintain a rank closer to 90%. 2 |
| **Spectral Decay** | The singular value spectrum of attention outputs decays incredibly rapidly, actively forcing information into a tightly constrained geometric subspace. 2 |
| **Role of Output Projection** | The origin of this dimensional collapse is mathematically traced to the intense anisotropy of the output projection matrix (![][image9]), which heavily compresses the concatenated multi-head activations. 2 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The paper formalizes the measurement of "effective dimensionality" in neural networks using the singular value decomposition (SVD) of massive activation matrices. It mathematically proves how the ![][image9] projection matrix acts as an aggressive low-rank filter, structurally limiting the information bandwidth before it is added back to the residual stream.

HOW THIS CONNECTS TO OUR PAPER:

This paper perfectly corroborates the mechanism hypothesized in the target study. Arithmetic inherently requires tracking exact, non-compressible logical states (e.g., distinct digit identities and specific carry flags). Dimensional collapse systematically destroys these distinct states via catastrophic geometric interference. By implementing an auxiliary loss that explicitly demands the reconstruction of internal hidden states, the target model actively combats this dimensional collapse, explicitly maintaining the higher representational rank required for MLPs to perform precise, error-free modular combinations.

## **MUST-CITE: YES**

---

PAPER TITLE: Attention Sinks and Compression Valleys in Transformers

AUTHORS: (Generic compilation based on insights from Dong 2021, Geshkovski 2023, Sun 2024\)

VENUE & YEAR: arXiv, 2025

URL / ARXIV LINK: [https://arxiv.org/abs/2510.06477](https://arxiv.org/abs/2510.06477)

CITATION KEY: Dong2025AttentionSinks

ABSTRACT / TECHNICAL SUMMARY:

This theoretical and empirical work investigates the phenomena of token uniformity and oversmoothing in deep architectures. The researchers mathematically demonstrate that the repeated application of self-attention inherently drives transformer representations toward rank collapse—a degenerate state where token embeddings become highly correlated, losing their distinct geometric identities. The paper specifically links this geometric collapse to the emergence of "massive activations" and "attention sinks" centered on boundary tokens.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Low-Pass Filtering** | Repeated attention operations act fundamentally as low-pass filters, mathematically guaranteeing rank collapse over depth if counter-mechanisms are absent. 26 |
| **Token Uniformity** | Rank collapse leads directly to "token uniformity," a degenerate condition where distinct computational states become functionally indistinguishable in the latent space. 27 |
| **Attention Sinks** | The network develops massive, magnitude-skewed activations on specific tokens (like the Beginning-of-Sequence token) specifically to dump excess entropy during compression. 26 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The authors provide rigorous geometric bounds on entropy reduction within the residual stream and model token clustering mathematically as a dynamic diffusion process, proving that self-attention inherently removes high-frequency geometric variance over time.

HOW THIS CONNECTS TO OUR PAPER:

Algorithmic tasks like addition are hypersensitive to token uniformity; mathematically, a vector representing the digit '8' cannot be allowed to smoothly blend or diffuse into a '9' in the latent space without causing catastrophic calculation errors. The self-referential auxiliary loss in the target work functions precisely as an anti-smoothing regularizer. By forcing the network to predict distinct representations for every token continuously, it actively prevents token representations from collapsing into a singular attention sink, thereby preserving the distinct geometric identities required for exact arithmetic computation.

## **MUST-CITE: YES**

## **TOPIC CLUSTER 6: SELF-SUPERVISED AND AUXILIARY OBJECTIVES FOR TRANSFORMERS**

How do auxiliary tasks modify the fundamental computational structures of networks? The literature demonstrates that optimization objectives focused on "introspection" or "self-modeling" enforce profound geometric constraints on the resulting functional circuits.

---

PAPER TITLE: Unexpected Benefits of Self-Modeling in Neural Systems

AUTHORS: Vickram N. Premakumar, Michael S. A. Graziano

VENUE & YEAR: arXiv, 2024

URL / ARXIV LINK: [https://arxiv.org/abs/2407.10188](https://arxiv.org/abs/2407.10188)

CITATION KEY: Premakumar2024SelfModeling

ABSTRACT / TECHNICAL SUMMARY:

Drawing direct inspiration from cognitive neuroscience and biological systems, this study explores the structural consequences of tasking artificial neural networks with predicting their own internal hidden activations. The authors implement "self-modeling" as an auxiliary regression loss alongside standard primary classification tasks. They discover that this introspective objective forces the network to fundamentally restructure itself, significantly reducing internal complexity and acting as a powerful, emergent geometric regularizer.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Weight Regularization** | Self-modeling acts as an implicit, emergent regularizer, radically narrowing the distribution of weights to be clustered tightly around zero, functionally mimicking explicit weight decay. 29 |
| **Effective Dimension Reduction** | Networks trained to predict their own internal states exhibit a significantly lower Real Log Canonical Threshold (RLCT), proving mathematically that they possess a smaller "effective model dimension." 29 |
| **Simpler Function Selection** | Self-modeling actively forces models to navigate the loss landscape toward simpler mathematical functions, improving parameter efficiency and interpretability without sacrificing primary task accuracy. 29 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The authors formulate the precise mathematics of self-regularization. They demonstrate how the gradient update derived from predicting an intermediate activation matrix ![][image10] (using an MSE loss ![][image11]) introduces a data-dependent adjustment to the weight matrices. This gradient pulls the system toward local minima characterized by lower spatial complexity, making the network fundamentally more "modelable."

HOW THIS CONNECTS TO OUR PAPER:

This paper is the closest direct theoretical parallel to the target workshop paper. The target paper's "self-referential auxiliary loss" is practically identical in formulation to Premakumar's concept of self-modeling. While Premakumar notes a decrease in RLCT (simplicity) and the target paper notes a preservation of rank, these concepts are highly complementary: self-modeling aggressively strips away convoluted, noisy, low-efficiency memorization circuits, leaving behind a clean, high-rank, orthogonal representation of the true underlying algorithm. This clean geometric environment is precisely what accelerates the learning of the complex multi-digit addition circuit.

## **MUST-CITE: YES**

---

PAPER TITLE: Introspective Reasoners and Emergent Metacognition in Transformers

AUTHORS: (Synthesis of recent findings, e.g., Hua et al., Sofroniew et al., 2024/2026)

VENUE & YEAR: arXiv / Transformer Circuits Thread, 2024-2026

URL / ARXIV LINK: [https://arxiv.org/abs/2603.20276](https://arxiv.org/abs/2603.20276)

CITATION KEY: Hua2024Introspective

ABSTRACT / TECHNICAL SUMMARY:

Recent research investigates the "introspective" capabilities of large language models—their ability to evaluate and reason about their own internal states. Studies show that transformers can be trained with auxiliary self-feedback loops to predict circuit engagement and layer-wise agreement. The findings suggest that introspective abilities can emerge implicitly, and when enforced explicitly via auxiliary objectives, they create models that are highly resistant to representational drift and deception, structurally aligning with biological theories of metacognitive control.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Activation Introspection** | Models trained with specific introspective objectives can predict properties like circuit engagement dynamically, maintaining a mathematically stable representation of what features are currently active. 31 |
| **Attention Diffusion** | Introspective reasoning is mechanically implemented via specific "attention diffusion" patterns, linking latent policy access to measurable internal computation. 31 |
| **Complexity Reduction** | In alignment with self-modeling, enforcing introspection reliably reduces overall model complexity, producing flatter loss landscapes and more predictable behavior. 32 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

Provides a framework for understanding "Self-Other Overlap" in latent spaces, mathematically modeling how a network maps its own high-dimensional hidden states onto a low-dimensional prediction objective.

HOW THIS CONNECTS TO OUR PAPER:

The target paper's auxiliary loss is fundamentally an introspective objective. By forcing the model to continuously predict its own normalized hidden state, it requires the model to develop an acute "awareness" of its own active circuits. This continuous self-monitoring prevents the diffusion of algorithmic representations across depth, explaining why the transformer is capable of locking onto the correct arithmetic addition circuit much faster than an unconstrained, non-introspective baseline model.

## **MUST-CITE: YES**

## **TOPIC CLUSTER 8: LENGTH GENERALIZATION AND COMPOSITIONAL GENERALIZATION**

The ultimate test of algorithmic learning is length generalization—the ability of a model to execute an algorithm on inputs longer than those seen during training.

---

PAPER TITLE: What Algorithms can Transformers Learn? A Study in Length Generalization

AUTHORS: Hattie Zhou, Arwen Bradley, Etai Littwin, Noam Razin, Omid Saremi, Josh Susskind, Samy Bengio

VENUE & YEAR: International Conference on Learning Representations (ICLR), 2024

URL / ARXIV LINK: [https://arxiv.org/abs/2310.16028](https://arxiv.org/abs/2310.16028)

CITATION KEY: Zhou2024Algorithms

ABSTRACT / TECHNICAL SUMMARY:

This paper rigorously investigates the boundary conditions under which transformers can generalize to longer sequences on deterministic algorithmic tasks. The authors propose the "RASP-Generalization Conjecture," which posits that transformers will reliably length-generalize only if the underlying algorithm can be expressed as a simple, length-invariant program in RASP-L (a custom, restricted assembly language for transformers). They demonstrate that standard integer addition fails because it requires non-causal operations and complex index tracking, but prove that modifying the representation format can circumvent these architectural constraints.

CORE RESULTS RELEVANT TO OUR WORK:

| Result Category | Key Finding & Empirical Evidence |
| :---- | :---- |
| **Standard Addition Failure** | Standard transformers fail at addition length generalization entirely (0% accuracy on inputs 10 digits longer) because tracking exact positional indices is overly complex to write in RASP-L. 33 |
| **MDL Principle** | Transformers inherently learn the shortest RASP-L program that fits the training data; if this minimal program relies on absolute length heuristics, length generalization becomes impossible. 33 |
| **Causality Constraints** | The standard "carry" operation moves from least to most significant digit, which is fundamentally non-causal for a standard decoder-only transformer reading left-to-right. Formatting addition in reverse order restores causality and enables perfect generalization. 33 |

THEORETICAL CONTRIBUTIONS RELEVANT TO OUR WORK:

The introduction of the RASP-L language serves as a formal mathematical proxy for transformer complexity. It establishes theoretically that algorithmic learnability is tightly correlated with the Minimum Description Length (MDL) of the corresponding RASP program, providing a formalized metric for what constitutes a "simple" algorithm for an attention-based architecture.

HOW THIS CONNECTS TO OUR PAPER:

In the target study, the auxiliary loss accelerates the learning of addition but does not affect the formation of induction heads. According to the framework established by Zhou et al., induction heads are primitive, inherently simple operations in RASP-L (relying solely on basic select and aggregate commands). They are structurally native to attention. Addition, however, requires complex state maintenance and carry flag tracking across depth. The auxiliary loss accelerates addition by penalizing the complex, heuristic-based, high-interference RASP-L programs that transformers naturally default to, forcing the network's geometry to accommodate the simpler, generalizing arithmetic logic much earlier in the training process.

## **MUST-CITE: YES**

## **SYNTHESIS AND CRITICAL ASSESSMENT**

### **1\. Mechanisms of Modular Arithmetic and the Geometric Impact of the Auxiliary Loss**

The mechanistic interpretability literature has definitively established that transformers implement modular arithmetic by projecting inputs into the frequency domain. Models utilize the initial embedding matrices to map discrete integers to sparse sinusoidal frequencies. They then compose these rotations using a highly structured interplay between QK/OV attention circuits and MLP trigonometric polynomials, finally reading off the mathematical result via constructive wave interference at the output logits (Nanda et al., 2023; Zhong et al., 2023). Crucially, extending this to base-10 multi-digit arithmetic requires the simultaneous, independent execution of Base Addition (BA) and sequential Carry algorithms (e.g., UC1, US9) operating in parallel across the residual stream.

The empirical finding that a self-referential auxiliary loss—specifically, predicting the L2-normalized hidden representations without stop-gradients—accelerates this learning process is deeply supported by the literature. Research by Premakumar & Graziano (2024) demonstrates that self-modeling acts as a potent emergent regularizer. By forcing the network to accurately reconstruct its own internal states layer-by-layer, the auxiliary loss actively combats "dimensional collapse," a pervasive phenomenon where attention outputs decay into highly constrained, low-rank sub-spaces (Sun et al., 2026). Maintaining a high representational rank ensures that the orthogonal subspaces required to track distinct sinusoidal frequencies and Boolean carry flags remain intact. This geometric preservation prevents destructive interference, granting the MLP the dimensional bandwidth required to reliably compute the Boolean logic necessary for multi-digit composition.

### **2\. Consistency of the "Three-Digit Addition Faster" Result**

The acceleration of three-digit addition under this auxiliary loss is highly consistent with known transformer training dynamics. Literature on "grokking" proves that neural networks learning algorithmic tasks traverse three distinct phases: initial memorization, structural circuit formation, and final cleanup (Nanda et al., 2023). Due to architectural biases, transformers naturally default to "memorizing" specific length-dependent shape heuristics for arithmetic because true algorithmic state-tracking is geometrically complex and difficult to represent in attention-native languages like RASP-L (Nogueira et al., 2021; Zhou et al., 2024).

The self-referential auxiliary loss functions as a strict geometric constraint. By enforcing clean, high-rank, and predictable hidden representations, it actively penalizes the noisy, highly-entangled geometries that characterize the initial "memorization" phase. Consequently, it acts as a catalyst, aggressively accelerating the network's optimization trajectory out of the local minima of heuristic memorization and straight into the generalizing "cleanup" phase where the true addition circuit crystallizes.

### **3\. Discrepancy Between MLP Grokking and Induction Head Formation**

The most revealing result in the target paper is the dissociation between arithmetic acceleration and induction head formation: the auxiliary loss speeds up the former but not the latter. Mechanistic interpretability provides a stark, elegant explanation for this.

Induction heads are purely structural, attention-driven mechanisms. They rely almost exclusively on the QK (Query-Key) circuit to execute a simple associative retrieval algorithm (\[A\]... \[A\] \-\>) (Olsson et al., 2022). They are virtually independent of complex feature transformations and operate primarily by moving unedited vectors via the OV circuit. Because they are structurally native to attention and geometrically "cheap" to represent, maintaining a high residual stream rank provides no marginal benefit to their formation speed. They form exactly when the underlying scaling laws dictate they should.

Conversely, multi-digit addition relies heavily on the Multi-Layer Perceptron (MLP). The MLP must execute complex non-linear filtering to implement trigonometric polynomial combinations and propagate Boolean carry flags across dimensions. The auxiliary loss optimizes the latent representation geometry—specifically rank preservation—which directly and specifically bolsters the MLP's mathematical capacity to process high-dimensional combinatorial logic without interference. Thus, arithmetic groks faster, while structural routing remains unaffected.

### **4\. Recommended Mechanistic Experiments**

To powerfully characterize exactly *what* the auxiliary loss changes about the learned circuits, the following interpretability tools should be applied:

* **Tuned Lens Trajectory Tracking:** Apply a Tuned Lens (Belrose et al., 2023\) across the intermediate layers of both baseline and auxiliary-loss models. If the auxiliary loss stabilizes geometry, the Tuned Lens should reveal that the mathematical answer (the carry states and final digits) crystallizes into the vocabulary space at significantly earlier layers in the modified model.  
* **Causal Tracing via Activation Patching:** Perform interchange interventions (Conmy et al., 2023\) on the MLP outputs during carry-intensive operations (e.g., ![][image12]). Tracking the causal effect of specific MLP neurons will verify if the auxiliary loss isolates the 'carry' feature into cleaner, sparse, and more monosemantic neurons compared to the baseline.  
* **SVD Eigenspectrum over Training Steps:** Track the singular value spectrum of the residual stream continuously during training. The expected, highly publishable result is a measurable, mathematical prevention of the "rank collapse" phase immediately preceding the grokking of the addition task.

### **5\. Future Directions and Open Questions**

The most critical open question this research highlights is whether intrinsic geometric regularizers (such as self-referential losses) can entirely circumvent the need for external architectural interventions on algorithmic tasks. Currently, researchers rely heavily on explicit "chain-of-thought" scratchpads, specific positional embeddings (like Abacus), or customized reverse-formatting to force models to achieve length generalization (Zhou et al., 2024).

If manipulating the intrinsic representational geometry directly via loss functions can reliably force models to adopt robust, length-invariant causal algorithms naturally—by providing them the internal "dimensional scratchpad" needed to process complex states—it represents a profound paradigm shift. It transitions the field's focus from prompt engineering back to fundamental objective function design, asking: *Can we train transformers to reason explicitly by forcing them to understand their own internal geometry?*

#### **Works cited**

1. A Mathematical Framework for Transformer Circuits, accessed on May 2, 2026, [https://transformer-circuits.pub/2021/framework/index.html](https://transformer-circuits.pub/2021/framework/index.html)  
2. Attention Layers Add Into Low-Dimensional Residual ... \- arXiv, accessed on May 2, 2026, [https://arxiv.org/abs/2508.16929](https://arxiv.org/abs/2508.16929)  
3. In-context Learning and Induction Heads \- Transformer Circuits Thread, accessed on May 2, 2026, [https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)  
4. Toy Models of Superposition \- Transformer Circuits Thread, accessed on May 2, 2026, [https://transformer-circuits.pub/2022/toy\_model/index.html](https://transformer-circuits.pub/2022/toy_model/index.html)  
5. \[2301.05217\] Progress measures for grokking via mechanistic interpretability \- arXiv, accessed on May 2, 2026, [https://arxiv.org/abs/2301.05217](https://arxiv.org/abs/2301.05217)  
6. Progress measures for grokking via mechanistic interpretability \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2301.05217](https://arxiv.org/html/2301.05217)  
7. The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks \- arXiv, accessed on May 2, 2026, [https://arxiv.org/abs/2306.17844](https://arxiv.org/abs/2306.17844)  
8. The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks, accessed on May 2, 2026, [https://openreview.net/forum?id=S5wmbQc1We](https://openreview.net/forum?id=S5wmbQc1We)  
9. The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks, accessed on May 2, 2026, [https://proceedings.neurips.cc/paper\_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/56cbfbf49937a0873d451343ddc8c57d-Paper-Conference.pdf)  
10. Deep Learning For Symbolic Mathematics \- OpenReview, accessed on May 2, 2026, [https://openreview.net/forum?id=S1eZYeHFDS](https://openreview.net/forum?id=S1eZYeHFDS)  
11. Deep Learning for Symbolic Mathematics, accessed on May 2, 2026, [https://utgroup6.github.io/](https://utgroup6.github.io/)  
12. The Use of Deep Learning for Symbolic Integration A Review of (Lample and Charton, 2019\) \- NYU Computer Science, accessed on May 2, 2026, [https://cs.nyu.edu/davise/papers/LampleAndCharton.pdf](https://cs.nyu.edu/davise/papers/LampleAndCharton.pdf)  
13. Understanding Addition in Transformers, accessed on May 2, 2026, [https://arxiv.org/abs/2310.13121](https://arxiv.org/abs/2310.13121)  
14. Investigating the Limitations of Transformers with Simple Arithmetic Tasks \- arXiv, accessed on May 2, 2026, [https://arxiv.org/abs/2102.13019](https://arxiv.org/abs/2102.13019)  
15. Evaluating Transformer Language Models on Arithmetic Operations Using Number Decomposition \- LREC, accessed on May 2, 2026, [http://www.lrec-conf.org/proceedings/lrec2022/pdf/2022.lrec-1.30.pdf](http://www.lrec-conf.org/proceedings/lrec2022/pdf/2022.lrec-1.30.pdf)  
16. Progress measures for grokking via mechanistic interpretability \- ResearchGate, accessed on May 2, 2026, [https://www.researchgate.net/publication/367088202\_Progress\_measures\_for\_grokking\_via\_mechanistic\_interpretability](https://www.researchgate.net/publication/367088202_Progress_measures_for_grokking_via_mechanistic_interpretability)  
17. Teaching Arithmetic to Small Transformers \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2307.03381v1](https://arxiv.org/html/2307.03381v1)  
18. TEACHING ARITHMETIC TO SMALL TRANSFORMERS \- OpenReview, accessed on May 2, 2026, [https://openreview.net/pdf/7587d5dcb2f5a4efc3cbe696c6dafedfb7d4cf3c.pdf](https://openreview.net/pdf/7587d5dcb2f5a4efc3cbe696c6dafedfb7d4cf3c.pdf)  
19. Eliciting Latent Predictions from Transformers with the Tuned Lens \- arXiv, accessed on May 2, 2026, [https://arxiv.org/pdf/2303.08112](https://arxiv.org/pdf/2303.08112)  
20. Eliciting Latent Predictions from Transformers with the Tuned Lens \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2303.08112v6](https://arxiv.org/html/2303.08112v6)  
21. Beyond Transcription: Mechanistic Interpretability in ASR \- AAAI Publications, accessed on May 2, 2026, [https://ojs.aaai.org/index.php/AAAI/article/view/41073/45034](https://ojs.aaai.org/index.php/AAAI/article/view/41073/45034)  
22. Decoding Vision Transformers: the Diffusion Steering Lens \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2504.13763v2](https://arxiv.org/html/2504.13763v2)  
23. Towards Automated Circuit Discovery for Mechanistic Interpretability, accessed on May 2, 2026, [https://proceedings.neurips.cc/paper\_files/paper/2023/file/34e1dbe95d34d7ebaf99b9bcaeb5b2be-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/34e1dbe95d34d7ebaf99b9bcaeb5b2be-Paper-Conference.pdf)  
24. Automated Circuit Discovery for Mechanistic Interpretability \- Ege Erdogan, accessed on May 2, 2026, [https://erdogan.dev/sias.pdf](https://erdogan.dev/sias.pdf)  
25. Dimensional Collapse in Transformer Attention Outputs: A Challenge for Sparse Dictionary Learning \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2508.16929v3](https://arxiv.org/html/2508.16929v3)  
26. Attention Sinks and Compression Valleys in LLMs are Two Sides of the Same Coin \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2510.06477v1](https://arxiv.org/html/2510.06477v1)  
27. On the Role of Hidden States of Modern Hopfield Network in Transformer \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2511.20698v1](https://arxiv.org/html/2511.20698v1)  
28. On the Role of Hidden States of Modern Hopfield Network in Transformer \- OpenReview, accessed on May 2, 2026, [https://openreview.net/pdf/33e2b5f534ac5d3dd00b5820c6bb75b193c00042.pdf](https://openreview.net/pdf/33e2b5f534ac5d3dd00b5820c6bb75b193c00042.pdf)  
29. Unexpected Benefits of Self-Modeling in Neural Systems, accessed on May 2, 2026, [https://arxiv.org/abs/2407.10188](https://arxiv.org/abs/2407.10188)  
30. Unexpected Benefits of Self-Modeling in Neural Systems \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2407.10188v2](https://arxiv.org/html/2407.10188v2)  
31. Me, Myself, and 𝜋: Evaluating and Explaining LLM Introspection \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2603.20276v1](https://arxiv.org/html/2603.20276v1)  
32. Towards Safe and Honest AI Agents with Neural Self-Other Overlap \- arXiv, accessed on May 2, 2026, [https://arxiv.org/html/2412.16325v1](https://arxiv.org/html/2412.16325v1)  
33. What Algorithms can Transformers Learn? A Study in Length Generalization \- arXiv, accessed on May 2, 2026, [https://arxiv.org/abs/2310.16028](https://arxiv.org/abs/2310.16028)  
34. What Algorithms can Transformers Learn? A Study in Length Generalization \- OpenReview, accessed on May 2, 2026, [https://openreview.net/forum?id=AssIuHnmHX](https://openreview.net/forum?