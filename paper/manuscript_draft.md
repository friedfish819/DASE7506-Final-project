# CanvasAgent: Closing the Loop Between Program Generation and Visual Verification for Vector Drawing

Member A, Member B, and Member C
DASE7506 Course Project
[Student ID 1], [Student ID 2], [Student ID 3]
[Email 1], [Email 2], [Email 3]

## Abstract

Text-conditioned image generators can produce compelling raster scenes, but their outputs are difficult to audit, edit, and reproduce per object. This paper studies a narrower and more controllable problem: generating and repairing editable vector drawings from constrained scene descriptions. We present CanvasAgent, a compact closed-loop system trained from scratch without pretrained language or vision models. Each instruction is parsed into explicit visual constraints and a canonical abstract syntax tree (AST). A decoder-only Transformer generates a drawing program, a deterministic renderer converts the AST into SVG and a 72×72 raster image, a text-conditioned visual verifier predicts whether each constraint is satisfied, and a learned candidate scorer selects structured edits for a verifier-gated controller. We build a 30,000-scene benchmark with train, validation, in-distribution test, and compositional test splits. The 0.83M-parameter generator parses 100% of its outputs and satisfies all constraints in 58.0% of validation scenes. The 377,857-parameter verifier reaches 97.50% per-constraint accuracy and 0.8886 constraint AUC on validation, but its compositional generalization is poor. The closed loop raises all-constraint success from 58.0% to 79.72% on validation, from 56.8% to 78.8% on a 500-scene ID test, and from 44.2% to 71.9% on 1,000 compositional scenes. Gains are concentrated in explicit connection repairs, and verifier false negatives remain the main bottleneck. Code, configurations, checkpoints, and reproduction instructions are available at [PUBLIC GITHUB URL TO BE INSERTED].

**Index Terms**—Vector graphics, program generation, visual verification, closed-loop agents, compositional generalization, reproducible benchmark.

## I. Introduction

Recent language and image models have made natural-language generation a practical interface for creative software. A user can describe a scene and receive a realistic image in seconds. Yet a raster image is an opaque final product: individual objects cannot be reliably selected, edited, or checked, and a second generation may alter unrelated content. Vector graphics offer a different interface. SVG documents expose named shapes, colors, coordinates, and relations, and they remain editable after generation [1]. This paper asks whether a small system can predict such structures directly and then improve them through a visible verification loop.

Our work is motivated by three observations. First, Transformers can map text to structured token sequences [2], and language models can synthesize programs or code-like representations from instructions [3], [4]. Constrained semantic parsing further suggests that an explicit output grammar can reduce invalid predictions [5]. Second, text-conditioned visual encoders can compare language and images [6], while recent vector-generation systems exploit diffusion, differentiable rendering, or hierarchical geometry to synthesize SVG-like content [7]–[9]. Third, iterative refinement and tool use can improve model outputs, but self-correction is not automatically reliable [10]–[14]. A closed-loop system therefore needs an external signal that is selective enough to reject harmful edits.

A direct text-to-SVG model could be trained end to end, but such a model would make it difficult to distinguish syntax errors, semantic attribute errors, rendering mistakes, and verifier mistakes. We instead choose an explicit decomposition. The generator predicts a short symbolic program, the renderer has no learned parameters, and every intermediate state can be parsed and audited. This decomposition lets us measure whether a failure comes from the language model, from the visual checker, or from the controller. It also supports a useful educational interface: a user can inspect the initial drawing, the predicted verifier probability, the proposed edit, the edited AST, and the final SVG in one trace.

The system targets a deliberately constrained visual language of geometric primitives on a grid. This finite vocabulary makes the semantics complete and testable. An object has a finite shape, color, coordinate, and size. A relation has a finite direction. A connection has a source, target, color, and style. We can therefore compute an exact success label from the AST without subjective annotation. The benchmark is small enough to reproduce on a laptop while still exposing nontrivial failures in compositional binding, negative verification, and iterative control.

We formulate the research problem as follows: given a controlled natural-language description with explicit object attributes and relations, can a compact from-scratch generator produce a valid editable program, and can a learned visual verifier plus a learned revision policy improve complete-scene constraint satisfaction without access to the target program? We separate this question into three measurable questions. How often does one-shot symbolic generation satisfy every constraint? How accurately can a small model verify constraints from the rendered image and instruction? Does verifier-gated editing improve aggregate correctness without introducing too many regressions?

We present CanvasAgent, illustrated in Fig. 1. The system uses a canonical AST as the only interface between generation, rendering, verification, and editing. A decoder-only Transformer emits DSL tokens under grammar constraints. A deterministic renderer creates both SVG and a low-resolution raster input. A visual verifier combines an instruction encoder, a convolutional image encoder, structured constraint features, and expected object locations. A learned candidate scorer ranks structured edit actions, and a controller accepts an action only when the visual verifier score improves. The process stops after at most three committed edits or when every predicted constraint exceeds a high-confidence threshold.

The project makes four contributions. First, it defines a reproducible constrained text-to-vector benchmark with 30,000 unique instructions and programs across four splits, including a compositional holdout over unseen shape-color pairs. Second, it trains a compact 825,728-parameter program generator from random initialization and shows that grammar-constrained decoding eliminates invalid syntax while leaving connection attributes as the dominant semantic error. Third, it trains a 377,857-parameter constraint-conditioned visual verifier and reports both its strong in-distribution calibration and its clear compositional failure. Fourth, it trains a 28,417-parameter edit-ranking model and evaluates the full loop on validation, ID-test, and compositional scenes. The resulting system improves complete-scene success by 21.7 to 27.7 percentage points, while the error analysis shows that most accepted repairs concern connections and that verifier recall limits the attainable gain.

The implementation also includes executable acceptance checks for every module. The checks verify schema compatibility, AST round trips, rendering, model loading, full evaluation artifacts, static galleries, and the local HTTP demo. The repository records checkpoint hashes and keeps the data split manifest separate from generated outputs. Inspectability is part of the research design because intermediate programs and verification decisions determine whether a closed-loop result is reproducible.

The compositional test establishes the main operating boundary. The verifier rejects many valid images containing unseen shape-color combinations, and its sample-level global-score AUC is close to chance. The agent nevertheless improves deterministic all-constraint success by using the explicit symbolic constraints supplied with the instruction. The result demonstrates a constrained repair loop with explicit intent; broad visual reasoning over arbitrary drawings remains future work.

[[FIG:architecture]]

## II. Related Work

### A. Language Models and Program Synthesis

The Transformer architecture [2] underlies most recent language models, and large autoregressive models can perform new tasks from a small number of examples [15]. Code-oriented models extend this capability to executable programs [3], while program-synthesis studies examine how sampling and reranking affect functional correctness [4]. Constrained semantic parsing demonstrates that decoding restrictions can make structured outputs substantially more reliable [5]. CanvasAgent follows this line but deliberately uses a small decoder trained from scratch. The output vocabulary, grammar, and semantic checker are fixed, so syntax validity can be separated from semantic drawing quality.

Our generator is a controlled code model for a finite drawing language. Its 61-token vocabulary represents drawing operations, shapes, colors, coordinates, sizes, and connection attributes. This restriction makes experiments inexpensive and auditable. Open-domain geometry, arbitrary SVG paths, and unseen object categories define natural extensions of the current benchmark.

### B. Vector Graphics Generation

Vector graphics represent geometry rather than pixels. SVG is a standard declarative format with explicit shapes and attributes [1]. DeepSVG models hierarchical vector structure for animation [8]. VectorFusion obtains vector output by abstracting a pixel diffusion model [7], and SVGDreamer studies text-guided SVG synthesis with diffusion [9]. These methods can represent complex curves and achieve rich visual detail, but their generative process is considerably larger and harder to audit than a short symbolic program.

CanvasAgent intentionally occupies a different point in the design space. It supports only circles, squares, triangles, stars, straight connections, and a fixed grid. In exchange, every generated token can be parsed, every scene can be rendered deterministically, and each constraint can be checked independently. The project therefore complements high-capacity vector generators by providing a transparent testbed for verification and closed-loop repair.

### C. Visual Verification and Grounded Reasoning

Vision-language models learn transferable image-text representations from natural supervision [6]. Program-execution approaches connect visual reasoning to explicit operations [16], and neural module networks compose learned modules according to a structural description [17]. A related line trains verifiers or reward models to judge candidate solutions [18], [19]. Verification is attractive because a checker can be reused across many samples and can expose a dense signal rather than a single terminal reward.

The verifier is tailored to this controlled setting. It receives the instruction, the explicit constraint list, expected object locations, and a 72×72 rendering. Its task is to estimate satisfaction for each constraint. This design provides useful localization and calibration, and its results are interpreted with symbolic prompt information available.

### D. Iterative Refinement and Agents

Self-Refine uses model-generated feedback to revise an answer [10], Reflexion stores verbal feedback across attempts [11], ReAct interleaves reasoning and actions [13], and Toolformer learns when to call external tools [14]. These methods show that iteration and external operations can extend a language model beyond a single forward pass. However, self-correction can fail when the model's own feedback is wrong or poorly calibrated [12]. Compositional generalization is another known weakness: models may handle components separately but fail when they must be combined in new ways [20].

CanvasAgent replaces free-form self-critique with a separately trained visual verifier and a symbolic edit space. The controller proposes candidate AST edits, verifies the resulting image, and accepts an edit only if the predicted score improves. This structure makes iteration observable and bounded.

## III. Task, Representation, and Data

### A. Problem Definition

An instruction describes one to four objects on a 9×9 grid. Every object has a shape, a color, an integer x and y coordinate, and a relative size. Instructions may additionally specify a spatial relation between two objects and one or more directed connections. A program is a canonical AST:

```text
program := BOS object+ relation* EOS
object  := ADD shape color x y size
relation:= CONNECT source target color style
```

The parser accepts only canonical token order and returns an explicit error for malformed output. The renderer receives the parsed AST. Each scene is paired with a list of structured constraints: object count, shape, color, size, position, optional spatial relation, and optional connection. A deterministic checker evaluates these constraints against the final AST.

The training benchmark deliberately uses a finite vocabulary. Shapes are circle, square, triangle, and star; colors are red, blue, green, and yellow; coordinates range from 0 to 8; connection styles are arrow and line. The learned results cover relative sizes 1 and 2. Size 3 is supported by the renderer and interactive interface, with prompt-locked decoding outside the frozen benchmark.

### B. Visual Semantics

The origin is the top-left cell. An object at coordinate (x, y) is centered in that cell. A size value controls relative shape scale within the cell; it is not a width measured in grid cells. This choice avoids objects crossing the canvas boundary when positions are sampled independently. Spatial relations are defined by coordinate order, and near denotes Manhattan distance at most two cells in the generated data. A connection stores a source object, target object, color, and style.

The same AST drives two renderings. The first is a deterministic 360×360 SVG used for human inspection and interaction. The second is a 72×72 raster used by the verifier. Keeping both views derived from one AST reduces train-test mismatch and makes the visual evidence traceable.

### C. Dataset and Splits

The dataset contains 30,000 unique scenes. Table I summarizes the split sizes and objectives. All normalized instructions and all AST fingerprints are unique across splits. No validation or test scene is copied into training.

The compositional holdout removes four shape-color pairs from train, validation, and ID-test targets: green circles, yellow squares, blue triangles, and red stars. Every compositional test scene requires at least one held-out pair and at least three objects. The split contains 655 three-object and 345 four-object scenes, with 1,459 out-of-distribution tags. It therefore tests whether the components can combine familiar shapes and colors in unseen pairings.

Train instructions average 229.98 characters with a maximum of 395. Programs average 20.74 tokens and range from 8 to 36 tokens. Scene generation is deterministic from recorded seeds. The manifest, split counts, seed policy, and leakage checks are included in the repository.

[[TABLE:dataset]]

## IV. Method

### A. Grammar-Constrained Program Generator

The generator is a decoder-only Transformer trained from random initialization. It has four layers, four attention heads, a hidden dimension of 128, a feed-forward dimension of 512, and 825,728 parameters. Instructions are tokenized with a 61-token vocabulary, concatenated with a separator token, and used as the decoder prefix. The model predicts the canonical DSL sequence.

Training proceeds in three stages. Stage 1 uses 8,000 examples for eight epochs to learn the basic instruction-to-program mapping. Stage 2 uses all 24,000 training examples for four epochs to improve coordinate and connection coverage. Stage 3 performs two additional epochs with a connection-weighted loss. Because the stage-3 objective is weighted, its loss is compared only within that stage; checkpoint selection also uses semantic constraint evaluation.

Teacher forcing is used during optimization. The instruction and separator are prepended to the target program, and cross-entropy is applied to program tokens while prompt labels are masked. The connection-weighted stage increases the loss on relation and connection tokens to counter their low frequency and high semantic impact. The training configuration fixes the random seed, learning-rate schedule, warmup steps, batch size, dropout, and gradient clipping. These settings are stored in JSON configuration files.

At inference, a finite-state grammar mask restricts every next token to the legal continuation. This guarantees that emitted sequences respect token order, object arity, coordinate ranges, size values, and connection structure. The parser still validates the final sequence. Semantic correctness remains a separate requirement: a legal program can choose the wrong object attribute or connection.

For the interactive demo, a separate prompt-locking option restricts the generator's size field to the explicit value parsed from the user's instruction. This option ensures that all three visual size levels can be demonstrated despite the main training set containing only sizes 1 and 2. Benchmark results in this paper are produced without prompt locking.

### B. Constraint-Conditioned Visual Verifier

The renderer produces a 72×72 RGB image from the candidate AST. A two-layer text Transformer encodes the instruction. A small convolutional network encodes the image into a 9×9 spatial feature map. The constraint encoder combines shape, color, size, position, relation, and connection arguments with the text representation. Cross-attention aligns the constraint with the image, and direct features sampled at expected object locations provide additional localization cues. A shared prediction head outputs a probability for each constraint.

The complete verifier has 377,857 parameters and is initialized from random weights. It is trained on positive images, targeted negative perturbations, and generator outputs. Negative perturbations include object removal, color changes, shape changes, size changes, position changes, and connection-attribute changes. Class-balanced losses and a localization objective encourage the model to attend to the referenced objects.

The constraint encoder represents each constraint as a fixed-dimensional vector. Numeric coordinates are normalized to the grid, categorical attributes are embedded, and the text representation is pooled into the same dimension. The image features retain a 9×9 layout so that attention can align a constraint with a spatial cell. The verifier predicts every constraint independently and aggregates the probabilities for the scene score. This independent-head design supports dense error analysis but ignores correlations between constraints, such as the tendency of a single object error to affect shape, color, and position simultaneously.

Probabilities are calibrated on validation data with temperature scaling. The selected temperature is 0.65 and the decision threshold is 0.745. Calibration reduces validation binary cross-entropy from 0.1204 to 0.0996. The controller uses calibrated probabilities when deciding whether to stop or attempt a repair.

### C. Learned Revision Candidate Ranking

The revision policy edits structured candidates directly. Candidate generation considers set-shape, recolor, resize, move, add-object, remove-object, add-connection, and set-connection actions. Candidates are derived from low-confidence constraints and the verifier's current state. The policy then scores whether a candidate is likely to produce a positive immediate gain.

Candidate features encode the operation type, the affected object or connection, the old and new attributes, geometric changes, and the target constraint's verifier probability. Context features summarize the current scene, the number of objects and connections, and the distribution of unsatisfied checks. The scorer operates on verifier-derived context and structured edit features, which keeps the revision model small enough for CPU inference and isolates its learning problem from image encoding.

For each candidate, the model receives a 38-dimensional context vector and a 51-dimensional action vector. A two-layer MLP with hidden size 128 predicts candidate gain and contains 28,417 parameters. Training data contains 1,235 revision groups and 27,196 candidates. Of the groups, 435 come from actual generator failures and 800 come from controlled perturbations. A group-level split yields 1,050 training groups and 185 validation groups. On validation, the selected scorer achieves 99.06% top-1 accuracy for selecting a candidate with maximum immediate constraint-satisfaction gain.

The candidate sets contain violated or low-confidence constraints, so the ranking metric measures selection within this constructed action space. The training target is computed by the deterministic constraint checker, while verifier probabilities are used as input features and for runtime acceptance. End-to-end repair performance is reported separately in Section VI.

### D. Verifier-Gated Controller

The controller starts with one generated AST and one verifier pass. If every calibrated constraint probability is at least 0.99, it stops. Otherwise it constructs at most 24 candidates, scores them with the revision policy, and tests up to two top-ranked candidates. A candidate is accepted only if its verifier global score exceeds the current score by a positive margin. The loop permits at most three committed edits and performs a final verification before submission.

This acceptance rule creates a conservative bias. False negatives can prevent useful edits because the controller may believe that an incorrect scene is already complete. False positives can also cause a correct scene to be modified. Both behaviors are visible in the full validation results.

Table II summarizes model sizes and primary inputs; detailed training scales and checkpoint hashes are recorded in the repository. All training and inference experiments run on CPU. The system therefore tests whether a small, transparent pipeline can provide measurable loop gains under limited compute.

[[TABLE:models]]

## V. Experimental Setup

### A. Metrics

For program generation, we report valid parse rate, exact-program rate, all-constraint satisfaction, and per-constraint-kind accuracy. Exact-program and all-constraint rates coincide on the evaluated splits because the checker covers every structured scene attribute.

For verification, we report per-constraint accuracy, precision, recall, F1, AUC, expected calibration error (ECE), sample-level all-satisfied accuracy, positive retention, and negative error detection. Positive retention measures the fraction of valid images for which every constraint is accepted. Negative error detection measures the fraction of targeted negative images for which at least one violated constraint is rejected.

For the closed-loop agent, we compare initial and final all-constraint success using the deterministic checker. We also report absolute success gain, paired bootstrap confidence intervals, final Wilson intervals, average accepted edits, average verifier calls, and scene-level transition counts. Paired bootstrap intervals use 2,000 resamples over the same scenes.

### B. Splits and Scope

Generator metrics use the full 2,500-example validation split, a 500-example sample of the 2,500-scene ID test, and the full 1,000-scene compositional split. Verifier metrics use the full validation, ID-test, and compositional images with paired positive and negative variants. Agent metrics use the full 2,500-example validation split, the 500-example ID-test sample, and the full 1,000-example compositional split. The 100-scene development subset serves as a diagnostic ablation.

The agent receives the instruction-visible constraint list, which contains explicit object attributes and relations. The target AST, SVG, raster, and hidden evaluator labels remain unavailable. The task is therefore structured semantic repair: the user's symbolic intent is known, and the mapping from that intent to a correct rendered program remains imperfect.

All models and evaluations run on the same CPU environment with Python 3.12 and PyTorch 2.7.1. The generator training summaries record 931 seconds for the 8,000-example stage, 1,342 seconds for the four-epoch full-data stage, and 673 seconds for the connection-weighted stage. The final verifier fine-tuning run records 774 seconds. The revision MLP trains in approximately 71 seconds for 30 epochs. These values estimate reproduction cost on the recorded CPU.

Checkpoint selection is performed on validation data. The generator uses semantic constraint evaluation in addition to weighted loss. The verifier uses validation loss and calibration diagnostics. The revision scorer uses a group-level validation split so that candidates from the same scene remain within one split. ID-test and compositional artifacts are generated after the selected checkpoints are frozen.

## VI. Results

### A. One-Shot Program Generation

The generator parses 100% of validation, ID-test, and compositional outputs. On the full validation split, it satisfies every constraint in 58.0% of scenes. Shape, color, size, position, and spatial-relation accuracies each exceed 99.96%; connection accuracy is 50.41%. The same pattern appears on the ID-test sample: all non-connection categories are perfect after rounding, and connection accuracy is 50.44%.

The compositional generator still produces valid programs, but complete success falls to 44.2%. Shape, position, and spatial relation remain perfect, size reaches 99.91%, and color reaches 94.92%. Connection accuracy is 47.18%. The gap between near-perfect object attributes and weak connection performance explains the objectives of the verifier and reviser: a useful checker should expose ambiguous connection style or color, and the repair policy should prioritize connection changes.

Inference latency is approximately 77.8 ms per validation instruction, 100.2 ms per ID-test instruction, and 117.1 ms per compositional instruction on CPU. The larger compositional sequences are slower because they contain at least three objects.

The exact-program rate equals the all-constraint rate on the evaluated splits because the constraint set covers every field of the canonical program. A valid but wrong program can still receive a high parsing score, which is why syntax validity alone would be misleading. The model's local attribute accuracy shows that most object-level decisions are learned successfully; the low complete-scene rate is caused by the conjunction of many attributes and the specific frequency imbalance of connections.

### B. Visual Verification

Table III summarizes verifier generalization. On validation, the verifier reaches 97.50% constraint accuracy, 0.8886 AUC, and 0.0094 ECE. Sample-level all-satisfied accuracy is 78.28%. It retains 99.04% of positive images and detects 57.52% of negative images. On the full ID test, accuracy and AUC remain nearly unchanged at 97.50% and 0.8928.

Position is the easiest constraint, with AUC 0.9833 on ID test, followed by count and spatial relation. Shape and color are harder despite very high per-kind classification accuracy because the positive class dominates. The result is a calibration pattern that favors valid scenes: many invalid scenes receive high scores, which is harmful when the controller relies on the verifier to decide whether to continue.

On validation, object-count AUC is 0.9775, spatial-relation AUC is 0.9093, and connection AUC is 0.7919. Shape, color, and size remain weaker at 0.7363, 0.7328, and 0.8080 respectively. These values show that a scalar accuracy can conceal different error geometries. The verifier is excellent at locating objects and detecting gross count or position changes, but less reliable at binding subtle categorical attributes.

Compositional verification exposes the main failure mode. Per-constraint accuracy falls to 86.45% and AUC to 0.7075. Sample-level all-satisfied accuracy is 44.3%, positive retention is 13.4%, and sample global-score AUC is 0.4458. Shape AUC is 0.4472 and color AUC is 0.4686. The model often rejects valid unseen shape-color pairings, and high per-constraint accuracy yields weaker scene-level verification.

[[TABLE:verifier]]

### C. Closed-Loop Repair

Table IV summarizes the three split-level comparisons. The controller improves complete-scene success on every evaluated split. On the 2,500 validation scenes, all-constraint success rises from 58.0% to 79.72%, a gain of 21.72 percentage points. The paired bootstrap 95% confidence interval is [20.04, 23.40] points, and the final Wilson interval is [78.10%, 81.25%]. Mean accepted edits are 0.2508 and mean verification calls are 2.4664.

Transitions on validation are 1,431 correct-to-correct, 562 incorrect-to-correct, 488 incorrect-to-incorrect, and 19 correct-to-incorrect. The gain includes 19 regressions; 488 invalid scenes remain invalid because no acceptable repair is found. The controller is conservative and its verifier is imperfect. A separate 100-scene development diagnostic provides additional context: open-loop candidate generation improves success from 61.0% to 73.0%, while verifier gating raises it to 75.0%. This diagnostic indicates that explicit constraint-directed candidates provide most of the gain and that the verifier gate adds a smaller additional improvement.

The ID-test sample shows the same trend: success rises from 56.8% to 78.8%, a gain of 22.0 points with an interval of [18.4, 25.8]. Four correct scenes regress, while 114 incorrect scenes are repaired. On the compositional split, success rises from 44.2% to 71.9%, a gain of 27.7 points with an interval of [24.9, 30.6]. Only one correct scene regresses and 278 incorrect scenes are repaired.

Constraint accuracy also improves, but by a smaller margin because complete success is a conjunction. Validation constraint accuracy rises from 96.61% to 98.40%. ID-test constraint accuracy rises from 96.51% to 98.34%. Compositional constraint accuracy rises from 95.73% to 98.09%. The loop repairs a concentrated set of checks while leaving the hardest verifier false negatives unchanged.

Fig. 2 shows the three initial-to-final comparisons. The compositional gain is larger in absolute percentage points. The verifier's positive retention remains low, while the agent combines explicit constraints with a candidate space that directly encodes missing or changed attributes. Visual verification serves as the acceptance gate.

[[FIG:results]]

[[TABLE:agent]]

### D. Error Analysis and Qualitative Behavior

On validation, 624 of 627 accepted actions are SET_CONNECTION. The remaining actions are one ADD_CONNECTION, one ADD_OBJECT, and one RESIZE. Connection violations dominate both the initial and final error sets: 1,099 connection checks fail before repair and 518 remain afterward. The loop repairs 603 connection checks, two size checks, and one check in each of several other categories. Twenty-two connection checks regress.

The compositional accepted actions are more diverse: 331 SET_CONNECTION, 62 RECOLOR, and one RESIZE. The loop repairs 329 connection checks and 62 color checks, but 206 connection checks and 108 color checks remain unsatisfied. These counts show that the policy can act beyond the dominant validation error, yet the action distribution is still narrow relative to the full edit vocabulary.

Fig. 3 presents a validation scene with an incorrect connection. The initial program draws the wrong arrow structure. After two accepted SET_CONNECTION edits, the final SVG matches the target. The figure also illustrates why structured traces are useful: each intermediate AST and verification score can be inspected without rerunning the model.

Error analysis exposes two recurring failure patterns. In the first, the generated scene is wrong but the verifier marks all constraints as satisfied; the controller then stops without attempting a repair. In the second, a correct scene is changed because the verifier score improves even though the deterministic checker later reports a regression. These cases explain why final success remains below 80% despite a verifier with 97.5% per-constraint accuracy.

[[FIG:qualitative]]

## VII. Discussion and Limitations

The main empirical lesson is that constrained symbolic generation and visual verification are complementary. The generator is almost perfect on local object attributes, yet its connection error rate is near 50%. The verifier assigns high average per-constraint accuracy, while its negative recall and compositional positive retention are much weaker. The controller uses explicit constraints to repair many connection failures; verifier false negatives remain the limiting case.

The study covers a controlled synthetic domain with four shapes, four colors, a 9×9 grid, one to four objects, and a small number of connections. The benchmark's value comes from explicit constraints and reproducible outputs; arbitrary SVG, natural photographs, and open-domain drawing instructions define separate tasks.

Success is defined by formal AST constraints, while human perception forms a separate evaluation dimension. A program can satisfy all formal constraints while using an awkward arrow, an overlapping object, or a visually ambiguous overlap. Conversely, a formally incorrect scene can still look plausible at low resolution. This difference is visible when the verifier assigns a high probability to a wrong connection.

The learned results cover object sizes 1 and 2. The interactive demo's size-3 mode uses prompt locking, and a full three-level study would require regenerating the splits and retraining all three models.

The agent receives explicit symbolic constraints derived from the user's prompt, and the target program and rendered target remain hidden. This setting measures constrained semantic repair: the user's symbolic intent is known, and the mapping from that intent to a correct program remains uncertain.

The revision training set contains synthetic groups built around known errors. The 99.06% top-1 candidate-ranking accuracy measures selection within those groups. Training targets come from the deterministic constraint checker, while the verifier supplies features and the runtime acceptance signal. The constructed ranking metric and the lower end-to-end success rate describe different levels of the task.

The controller examines at most 24 candidates and at most two top-ranked options per step. This budget prevents expensive search and makes the trace easy to audit; a correct edit outside the candidate set is unreachable. The controller also uses a global scalar score for acceptance. A change that improves one important constraint while slightly reducing several easy constraints may be rejected even if the deterministic all-satisfied result would improve.

The evaluation protocol fixes three conditions: positions are sampled independently of object size, verification uses a fixed rendering palette, and revision training includes controlled perturbations. Larger objects can therefore overlap and connections may be short. Generator and agent ID-test results use 500 scenes, while the full 2,500 ID split supports verifier evaluation and runtime control.

All success labels come from a deterministic constraint checker. Human preference, arrow legibility, and aesthetic quality form a separate study. The SVG renderer is intentionally simple; production use would require richer geometry and typography.

The verifier combines expected object locations with the instruction's structured constraints, forming a text-conditioned, location-aware checker. This design improves localization and depends on symbolic grounding. Errors in the instruction representation or location extraction can propagate into verification. Future work should compare this architecture with an image-only verifier and with a verifier trained on human preference or rendered-edit pairs.

The compositionality result suggests two concrete directions. One is data augmentation over unseen shape-color pairs with explicit invariance objectives. Another is a verifier that separates object recognition, attribute binding, and relation checking instead of sharing one binary head. The second approach may reduce the positive-retention collapse caused by unfamiliar bindings.

An alternative direction is compositional, counterfactual verification. A model could compare two rendered variants that differ only in the claimed attribute. Such paired views could make shape-color binding easier because the relevant change is isolated. A second extension is to train a verifier on its own observed errors with active sampling, focusing on negatives that currently receive high probabilities.

Finally, the controller can distinguish symbolic certainty from visual uncertainty. When an explicit constraint names a connection color or object size, a symbolic audit can detect a mismatch without relying on a noisy visual score. A hybrid controller could use the deterministic checker for structural fields and reserve the visual verifier for genuinely ambiguous properties. The reported results use the learned verifier-gated policy; a hybrid symbolic-audit controller is future work.

## VIII. Conclusion

CanvasAgent is a reproducible testbed for closed-loop text-to-vector drawing. A small from-scratch Transformer generates canonical programs, a deterministic renderer exposes their visual consequences, a constraint-conditioned verifier scores the result, and a learned action scorer repairs selected failures. The full loop improves complete-scene success by 21.7 points on validation, 22.0 points on a 500-scene ID test, and 27.7 points on 1,000 compositional scenes. These gains demonstrate the value of combining symbolic constraints, visual feedback, and bounded edits.

The connection-heavy repair profile and verifier false negatives define where closed-loop verification creates the greatest value. The benchmark, checkpoints, and trace interface provide a foundation for extending the task to all size levels, richer geometry, stronger compositionality, and hybrid symbolic-visual acceptance.

## Reproducibility Statement

The repository contains the source code, configuration files, executable AST parser, deterministic renderer, model checkpoints, checkpoint hashes, evaluation commands, and generation commands. The public static page displays frozen results without requiring Python. The interactive page runs the real models locally with `python scripts/run_demo_server.py --port 8000`; it binds to localhost and has no external service dependency. Full model artifacts use fixed random seeds and are included in the repository. Generated training data can be recreated from the checked-in configuration and manifest.

## Contribution Statement

Member A designed the canonical DSL and data protocol, implemented the scene generator and instruction tokenizer, trained the program generator, and produced the generator evaluation and gallery. Member B implemented the rasterizer, visual verifier, calibration pipeline, verifier evaluation, and attention visualizations. Member C implemented the edit-action schema, candidate enumeration, learned revision scorer, closed-loop controller, interactive demonstration, and failure-case analysis. All members jointly reviewed the evaluation protocol, verified the reported results, and edited the manuscript.

## AI Use Disclosure

The authors used an AI coding and writing assistant to structure code, draft documentation, produce figures, and edit prose. The authors reviewed the generated material, ran the implementation and tests locally, and checked every reported number against the project artifacts. All claims are tied to the included repository evidence or cited literature.

## References

[1] W3C, “Scalable Vector Graphics (SVG) 2,” W3C Candidate Recommendation, Oct. 2018. [Online]. Available: https://www.w3.org/TR/SVG2/

[2] A. Vaswani et al., “Attention is all you need,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017, pp. 5998-6008. [Online]. Available: https://arxiv.org/abs/1706.03762

[3] M. Chen et al., “Evaluating large language models trained on code,” arXiv:2107.03374, 2021.

[4] J. Austin et al., “Program synthesis with large language models,” arXiv:2108.07732, 2021.

[5] R. Shin et al., “Constrained language models yield few-shot semantic parsers,” in Proc. Conf. Empirical Methods Natural Language Process. (EMNLP), 2021, pp. 7699-7715, doi: 10.18653/v1/2021.emnlp-main.608.

[6] A. Radford et al., “Learning transferable visual models from natural language supervision,” in Proc. Int. Conf. Machine Learning (ICML), 2021, pp. 8748-8763. [Online]. Available: https://arxiv.org/abs/2103.00020

[7] A. Jain, A. Xie, and P. Abbeel, “VectorFusion: Text-to-SVG by abstracting pixel-based diffusion models,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2023. [Online]. Available: https://arxiv.org/abs/2211.11319

[8] A. Carlier, M. Danelljan, A. Alahi, and R. Timofte, “DeepSVG: A hierarchical generative network for vector graphics animation,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2020. [Online]. Available: https://arxiv.org/abs/2007.11301

[9] X. Xing et al., “SVGDreamer: Text guided SVG generation with diffusion model,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024. [Online]. Available: https://arxiv.org/abs/2312.16476

[10] A. Madaan et al., “Self-Refine: Iterative refinement with self-feedback,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2023. [Online]. Available: https://arxiv.org/abs/2303.17651

[11] N. Shinn et al., “Reflexion: Language agents with verbal reinforcement learning,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2023. [Online]. Available: https://arxiv.org/abs/2303.11366

[12] J. Huang et al., “Large language models cannot self-correct reasoning yet,” in Proc. Int. Conf. Learning Representations (ICLR), 2024. [Online]. Available: https://arxiv.org/abs/2310.01798

[13] S. Yao et al., “ReAct: Synergizing reasoning and acting in language models,” in Proc. Int. Conf. Learning Representations (ICLR), 2023. [Online]. Available: https://arxiv.org/abs/2210.03629

[14] T. Schick et al., “Toolformer: Language models can teach themselves to use tools,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2023. [Online]. Available: https://arxiv.org/abs/2302.04761

[15] T. B. Brown et al., “Language models are few-shot learners,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2020, pp. 1877-1901. [Online]. Available: https://arxiv.org/abs/2005.14165

[16] J. Johnson et al., “Inferring and executing programs for visual reasoning,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 2989-2998, doi: 10.1109/ICCV.2017.325.

[17] J. Andreas, M. Rohrbach, T. Darrell, and D. Klein, “Neural module networks,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 39-48, doi: 10.1109/CVPR.2016.12.

[18] K. Cobbe et al., “Training verifiers to solve math word problems,” arXiv:2110.14168, 2021.

[19] H. Lightman et al., “Let’s verify step by step,” in Proc. Int. Conf. Learning Representations (ICLR), 2024. [Online]. Available: https://arxiv.org/abs/2305.20050

[20] O. Press, M. Zhang, S. Min, L. Schmidt, N. A. Smith, and M. Lewis, “Measuring and narrowing the compositionality gap in language models,” in Findings of EMNLP, 2023. [Online]. Available: https://arxiv.org/abs/2210.03350

## Appendix: Chinese Abstract

本文研究受限但可审计的“文本到矢量绘图”问题。CanvasAgent 将场景描述解析为显式约束和规范 AST，以从零训练的小型解码器生成绘图程序，并用确定性渲染器同时产生 SVG 和低分辨率图像。视觉验证器逐约束判断满足性，学习式候选评分器对结构化编辑排序，控制器仅在接受候选提高验证分数时修改程序。实验包含三万个唯一场景，并设置未见形状—颜色组合的组合泛化测试。生成器合法解析率为 100%，完整场景一次成功率为 58.0%；闭环将验证集成功率提升至 79.72%，并将 1000 个组合场景的成功率从 44.2% 提升到 71.9%。结果同时揭示边界：修复主要集中于连接属性，验证器对未见形状—颜色组合的正样本保持率仅 13.4%，且闭环会使少量原本正确的场景退化。本文的主要价值是提供一个可复现、可检查的测试平台，清晰呈现程序生成、视觉验证与闭环修复的收益和限制。

**关键词**—矢量图形，程序生成，视觉验证，闭环智能体，组合泛化，可复现实验。
