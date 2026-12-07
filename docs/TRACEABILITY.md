# Scientific Traceability

## 1. Purpose

This document maps scientifically meaningful concepts to their specification, implementation, validation, and evidence.

The central rule is:

> No mathematically meaningful implementation may exist only in code.

Every scientifically meaningful feature should be traceable through:

$$
\boxed{
\text{scientific concept}
\rightarrow
\text{specification}
\rightarrow
\text{implementation}
\rightarrow
\text{test}
\rightarrow
\text{experiment/benchmark}
}
$$

## 2. Evidence categories

Use these labels in design notes and traceability entries.

### Established method

A mechanism substantially follows prior literature or an established numerical method.

Record the reference, relevant equation/section, and deviations in this repository.

### Project adaptation

A known method changed for this repository or CFD setting. Record source method, exact adaptation, reason, and validation.

### Project hypothesis

A new or unvalidated research idea. Record the hypothesis, intended mechanism, required ablation/comparison, and current evidence.

### Measured result

An empirical result obtained from a specified experiment or benchmark. Record enough context to reproduce it.

## 3. M0-M13 traceability table

| Concept | Type | Specification | Implementation | Validation | Evidence status |
|---|---|---|---|---|---|
| CFD field + mesh + task as core abstraction | Project design | `README.md`, `docs/SCIENTIFIC_SPEC.md` | Architecture-wide | Documentation review | Frozen M0 |
| Graph vertices represent CFD mesh nodes | Project design | `docs/SCIENTIFIC_SPEC.md` §3, `docs/M2_DATA_CONTRACTS.md` | `graph_attention.data.Mesh` | `tests/unit/test_data_contracts.py` | Implemented M2 contract |
| Native cell connectivity preserved from CFD source | Project design | `docs/SCIENTIFIC_SPEC.md` §2-4, `docs/M3_2_AVBP_HDF5.md` | `Mesh.cell_connectivity`, `AVBPHDF5Dataset` | unit tests + real AVBP check | Implemented M3.2; real-file validated 2026-09-02 |
| Explicit AVBP snapshot-to-mesh association | Project data/provenance contract | `docs/M3_2_AVBP_HDF5.md` | `AVBPSampleSpec`, `AVBPHDF5Dataset.sample_specs` | unit tests + real AVBP pair | Implemented M3.2; real-file validated 2026-09-02 |
| Per-process reuse of shared AVBP meshes | Software/data-I/O optimization | `docs/M3_2_AVBP_HDF5.md` | `AVBPHDF5Dataset._mesh_cache` | mesh-identity reuse test | Implemented M3.2; performance unclaimed |
| Hex cell connectivity to sparse node edges | Project geometry transform | `docs/M3_2_AVBP_HDF5.md` | `graph_attention.geometry.hex_connectivity_to_edge_index` | `tests/unit/test_geometry_connectivity.py` | Implemented M3.2; periodic cross-boundary topology excluded |
| AVBP periodic topology | Deferred geometry extension | `docs/M3_2_AVBP_HDF5.md` | not implemented | real HIT file establishes periodic metadata exists | Deferred; do not claim complete physical topology for periodic cases |
| AVBP named-field HDF5 reading | Project adaptation of existing project reader | `docs/M3_2_AVBP_HDF5.md`, `docs/SCIENTIFIC_SPEC.md` §5-7 | `AVBP_FIELD_CATALOG`, `AVBPHDF5Dataset` | unit/config tests + real AVBP pair | Implemented M3.2; real-file validated 2026-09-02 |
| Synthetic variable-mesh contract exerciser | Software test infrastructure | `docs/M3_1_SYNTHETIC_DATA.md` | `graph_attention.data.SyntheticMeshDataset` | `tests/unit/test_synthetic_data.py`, config tests | Implemented M3.1 / non-physical |
| Generic case-level reference-state directive | Project scientific convention using coherent convective scaling | `docs/M3_3_NONDIMENSIONALIZATION.md`, `docs/SCIENTIFIC_SPEC.md` §8-11 | `ReferenceScale`, `ReferenceScope`, `ReferenceScales`, `ConvectiveNondimensionalizer` | `tests/unit/test_data_contracts.py`, `tests/unit/test_nondimensionalization.py` | Field-transform runtime target-validated on Calypso; real HIT end-to-end validation 2026-09-03 |
| Authoritative declared case reference documents | Project scientific/provenance convention | `docs/M3_3_NONDIMENSIONALIZATION.md` §10-11 | `CaseDefinition`, `load_case_definition`, `AVBPHDF5Dataset.case_definitions`, `Sample.case_id` | `tests/unit/test_case_definition.py`, `tests/unit/test_avbp_hdf5.py`, real `HIT_LES_FORCED` case file | Implemented and target-validated M3.3 |
| Explicit reference values with non-evaluated derivation metadata | Project reproducibility convention | `docs/M3_3_NONDIMENSIONALIZATION.md` §10 | `load_case_definition` | literal-value/schema tests + real `HIT_LES_FORCED` case load | Implemented and target-validated M3.3 |
| Baseline coordinate nondimensionalization `x/L_ref` | Project scientific/numerical convention | `docs/SCIENTIFIC_SPEC.md` §8.1, `docs/NUMERICAL_CONVENTIONS.md` §13, `docs/M3_3_NONDIMENSIONALIZATION.md` §4, §13 | `ConvectiveNondimensionalizer.nondimensionalize_coordinates`, `dimensionalize_coordinates` | coordinate scale/failure/round-trip tests + real HIT validation | Target-validated 2026-09-03; real HIT dimensionless span = 1 on all three axes |
| `Re`, `Ma`, and related quantities as regime descriptors | Project scientific convention | `docs/M3_3_NONDIMENSIONALIZATION.md` §5, §10, `docs/SCIENTIFIC_SPEC.md` §10, `docs/M5_TASK_BASELINE.md` §5 | `RegimeParameter`, `RegimeParameters`, `NodeRegressionTask` conditioning selection | contract/case/AVBP tests + M5 conditioning order/availability/definition tests | Persistence target-validated M3.3; model-visible M5 selection target-validated 2026-09-03 |
| `HIT_LES_FORCED` real nondimensionalization validation | Measured result | `docs/M3_3_NONDIMENSIONALIZATION.md` | `scripts/validate_m3_3_avbp.py`, `cases/HIT_LES_FORCED.yaml` | real AVBP snapshot + mesh on Calypso; 35,937 nodes, 32,768 hex cells; float64 round trips within `1e-12` tolerances | TARGET_VALIDATED 2026-09-03 for frozen M3.3 baseline preprocessing scope |
| Packed disconnected variable-graph batching | Established graph batching pattern + project requirements | `docs/ARCHITECTURE.md` §5, `docs/NUMERICAL_CONVENTIONS.md` §2-3, `docs/M4_PACKED_BATCHING.md` | `PackedBatch`, `pack_samples` | `tests/unit/test_packed_batching.py` + full 81-test Calypso suite; exact offsets/`ptr`/`batch_index`, no cross-sample edges, named field/metadata preservation | TARGET_VALIDATED 2026-09-03 for M4 software/numerical scope; performance evidence ANALYTICAL |
| Node/edge computational budgets | Project systems design | `docs/ARCHITECTURE.md` §6-7, `docs/NUMERICAL_CONVENTIONS.md` §4, `docs/M4_PACKED_BATCHING.md` | `MicrobatchBudget`, `partition_samples_by_budget` | `tests/unit/test_packed_batching.py` + full Calypso suite; exact boundaries, node/edge limiting, invalid/oversized cases, order preservation | TARGET_VALIDATED 2026-09-03; concrete hardware limits remain run configuration; performance evidence ANALYTICAL |
| Explicit train/validation/test sample identity | Project anti-leakage/reproducibility contract | `docs/REPRODUCIBILITY.md` §3, §7, `docs/M5_TASK_BASELINE.md` §6 | `SplitManifest` | `tests/unit/test_data_splits.py` | TARGET_VALIDATED M5 2026-09-03; generic random split generation intentionally absent |
| Task-specific named channel selection | Project scientific contract | `docs/SCIENTIFIC_SPEC.md` §6, §16, `docs/M5_TASK_BASELINE.md` §2-3 | `NodeRegressionTask`, `NodeRegressionBatch` | `tests/unit/test_task_regression.py`, config integration | TARGET_VALIDATED M5 2026-09-03 |
| Per-graph physical preprocessing composed into task representation | Project scientific/numerical integration | `docs/M3_3_NONDIMENSIONALIZATION.md`, `docs/M5_TASK_BASELINE.md` §4 | `NodeRegressionTask._preprocess_physical` using `ConvectiveNondimensionalizer` | M5 two-case packed nondimensionalization test | TARGET_VALIDATED M5 2026-09-03; source batch remains dimensional |
| Node-local affine baseline `y_i = W[x_i,c_g] + b` | Null geometric baseline | `docs/M5_TASK_BASELINE.md` §7-9, `docs/SCIENTIFIC_SPEC.md` §16 | `NodeLinearBaseline` | baseline shape, conditioning, packed-vs-independent, and permutation tests | TARGET_VALIDATED M5 2026-09-03; no CFD performance claim |
| Sample-balanced train-only statistical scaling | Project numerical convention for variable meshes | `docs/NUMERICAL_CONVENTIONS.md` §18, `docs/M6_TRAINING_CORRECTNESS.md` §2-4 | `ChannelStandardizer`, `TaskStandardizers`, `fit_train_standardizers` | `tests/unit/test_training_scaling.py` + full 122-test Calypso gate | TARGET_VALIDATED M6 2026-09-03; performance evidence ANALYTICAL |
| Statistical batch independent of microbatch composition | Project numerical requirement | `docs/NUMERICAL_CONVENTIONS.md` §5, §18, `docs/M6_TRAINING_CORRECTNESS.md` §6 | `train_equal_sample_optimizer_step` | `tests/unit/test_training_step.py` gradient/update partition-equivalence test | TARGET_VALIDATED M6 2026-09-03 |
| Per-sample MSE with optional spatial weights | Project baseline regression objective + established weighted integration form | `docs/SCIENTIFIC_SPEC.md` §17, `docs/NUMERICAL_CONVENTIONS.md` §6, §18 | `sample_reduced_mse` | `tests/unit/test_training_losses.py` + full M6 Calypso gate | TARGET_VALIDATED M6 2026-09-03; AVBP physical node-quadrature semantics remain unresolved |
| DDP global sample-weight consistency | Project distributed-training requirement | `docs/NUMERICAL_CONVENTIONS.md` §7, §18, `docs/M6_TRAINING_CORRECTNESS.md` §7-10 | `equal_sample_ddp_backward_scale`, `train_equal_sample_optimizer_step` | analytical unit test + `scripts/validate_m6_ddp.py` two-rank global-update comparison | TARGET_VALIDATED correctness on Calypso CPU/Gloo 2026-09-03; GPU/NCCL performance unclaimed |
| Autocast-compatible regression loss | Project numerical training convention using native PyTorch autocast | `docs/NUMERICAL_CONVENTIONS.md` §14, §18, `docs/M6_TRAINING_CORRECTNESS.md` §9 | `sample_reduced_mse`, `train_equal_sample_optimizer_step` | CPU BF16 unit smoke test | TARGET_VALIDATED for tested CPU path in M6; CUDA BF16/FP16 target validation deferred |
| Field catalogue with semantic roles | Project data contract | `docs/SCIENTIFIC_SPEC.md` §5-7, `docs/M2_DATA_CONTRACTS.md` | `FieldSpec`, `FieldCatalog`, `AVBP_FIELD_CATALOG` | field-contract and AVBP-reader tests | Implemented M2/M3.2 |
| Stored vs derived field provenance | Project scientific contract | `docs/SCIENTIFIC_SPEC.md` §7, `docs/M2_DATA_CONTRACTS.md` | `FieldSpec.stored`, `FieldSpec.provenance` | field-contract tests | Implemented M2 contract |
| Explicit case-level reference semantics | Project scientific contract | `docs/SCIENTIFIC_SPEC.md` §8-11, `docs/M2_DATA_CONTRACTS.md`, `docs/M3_3_NONDIMENSIONALIZATION.md` | `ReferenceScale`, `ReferenceScope`, `ReferenceScales.scheme`, `CaseDefinition` | reference-contract, case-definition, nondimensionalization tests + real HIT case | M3.3 runtime implemented and target-validated 2026-09-03 |
| Physical nondimensionalization before statistical scaling | Project scientific/numerical convention | `docs/SCIENTIFIC_SPEC.md` §8-12, §17, `docs/NUMERICAL_CONVENTIONS.md` §8-10, §18 | `ConvectiveNondimensionalizer`; `fit_train_standardizers` | M3.3 transform/real-HIT tests + M6 train-only scaling tests | Physical runtime and M6 train-only scaler target-validated on Calypso |
| Inference-available reference/conditioning quantities only | Project anti-leakage rule | `docs/SCIENTIFIC_SPEC.md` §9-10, `docs/M3_3_NONDIMENSIONALIZATION.md`, `docs/M5_TASK_BASELINE.md` §5 | reference validation in `ConvectiveNondimensionalizer`; conditioning validation in `NodeRegressionTask` | unavailable/snapshot reference tests + M5 unavailable-conditioning test | Physical references target-validated M3.3; conditioning selection target-validated M5 |
| Explicit resolution descriptor | Project multiresolution requirement | `docs/SCIENTIFIC_SPEC.md` §12 | geometry/preprocessing | resolution metadata tests | Planned |
| Node-renumbering equivariance | Fundamental graph-model property | `docs/SCIENTIFIC_SPEC.md` §13, §18-19, `docs/M5_TASK_BASELINE.md` §9, `docs/M8_SPARSE_TRANSFORMER.md` §9, `docs/M9_GEOMETRIC_ATTENTION.md` §9 | `NodeLinearBaseline`, `SparseGraphTransformer`, `GeometricSparseGraphTransformer` | baseline permutation test + M8 and M9 consistent node/edge/coordinate permutation tests | TARGET_VALIDATED for M5/M8/M9 software/scientific scope |
| Translation-invariant relative edge displacement | Project geometry/scientific convention | `docs/SCIENTIFIC_SPEC.md` §14, §19, `docs/M9_GEOMETRIC_ATTENTION.md` §2-4 | `graph_attention.geometry.edge_relative_displacement` | `tests/unit/test_geometry_relative.py`, M9 model translation test | TARGET_VALIDATED M9 software/scientific scope; GH200 target benchmark job `403939` |
| Translation/rotation/etc. claims require explicit proof/test | Project scientific rule | `docs/SCIENTIFIC_SPEC.md` §14 | model-specific | property-specific tests | M9 claims translation invariance only; no rotation/reflection/scale claim |
| Data/Geometry/Task/Model/Trainer ownership | Project software-science design | `docs/ARCHITECTURE.md` §3 | data contracts/splits, geometry transforms, M4 packing, M5 task/model separation, M6 training primitives, M7 benchmark tooling, M8 sparse model, M9 relative geometry + geometric model, M10 slice adapter/topology/runner, M11 flow-matching task/runner | review/tests | Frozen M0 / instantiated M1-M11 |
| Performance evidence levels | Project engineering rule | `docs/BENCHMARK_PROTOCOL.md` | `graph_attention.utils.benchmarking`, `scripts/benchmark_m7.py`, `scripts/benchmark_m8.py`, `scripts/benchmark_m9.py` | benchmark utility/CLI tests + target benchmark gates | TARGET_VALIDATED M7/M8/M9 reference paths |
| Framework/null-baseline performance reference | Measured result | `docs/BENCHMARK_PROTOCOL.md`, `docs/M7_BENCHMARKS.md` §13 | `scripts/benchmark_m7.py` | Slurm job `400132`, clean SHA `79b156e27842618a54a0be18a81ea76c994ac140`, NVIDIA GH200 480GB, FP32 | TARGET_VALIDATED 2026-09-04: S3 forward/training 0.0760/2.4206 ms; real HIT 0.0549/1.5733 ms; null-model/framework evidence only |
| Sparse one-hop scaled dot-product attention on supplied mesh edges | Project adaptation of established scaled dot-product and graph-neighborhood attention | `docs/SCIENTIFIC_SPEC.md` §18, `docs/M8_SPARSE_TRANSFORMER.md` §2-5 | `SparseMultiheadAttention`, `SparseGraphTransformerBlock`, `SparseGraphTransformer` | explicit-neighbor reference, edge-order tolerance, packed-vs-independent, node-renumbering, empty-edge and training-path tests | TARGET_VALIDATED M8 software/scientific scope; single-GH200 performance target-validated in job `400187` |
| Stabilized sparse attention reduction with FP32 score/softmax under BF16/FP16 projections | Project numerical stability policy | `docs/NUMERICAL_CONVENTIONS.md` §19, `docs/M8_SPARSE_TRANSFORMER.md` §8 | `SparseMultiheadAttention` | explicit FP32 reference test + CPU BF16 autocast finite-output smoke | FP32 target path validated M8; CUDA BF16/FP16 target validation deferred |
| Sparse-transformer performance reference | Measured result | `docs/BENCHMARK_PROTOCOL.md`, `docs/M8_SPARSE_TRANSFORMER.md` §17 | `scripts/benchmark_m8.py` | jobs `400187` and `400194`, one NVIDIA GH200 480GB, FP32, clean SHA `dea85e8645d614992a34003b1998d4f1a7e58261` | TARGET_VALIDATED: S3 forward/training 3.0808/90.3210 ms; real HIT 5.3406/17.7296 ms; degree stress shows >10x training penalty when an extreme hub is introduced at nearly fixed N/E |
| Relative-displacement geometric attention bias | Project adaptation | `docs/SCIENTIFIC_SPEC.md` §19, `docs/M9_GEOMETRIC_ATTENTION.md` §1-6 | `GeometricSparseMultiheadAttention`, `GeometricSparseGraphTransformerBlock`, `GeometricSparseGraphTransformer` | explicit geometric-attention reference, geometry sensitivity, translation, packed-vs-independent, node-renumbering, training integration tests | TARGET_VALIDATED M9 software/scientific and FP32 single-GH200 performance scope; job `403939` |
| M9 geometry uses displacement only, no explicit distance | Project scientific/ablation decision | `docs/M9_GEOMETRIC_ATTENTION.md` §2, `docs/NUMERICAL_CONVENTIONS.md` §20 | `edge_relative_displacement`, `GeometricSparseMultiheadAttention.geometry_mlp` | relative-geometry tests + M9 explicit reference | TARGET_VALIDATED for frozen M9 reference; explicit-distance inductive bias remains a separate deferred ablation |
| Geometric sparse-transformer performance reference | Measured result | `docs/M9_GEOMETRIC_ATTENTION.md` §10-11 | `scripts/benchmark_m9.py` | job `403939`, one NVIDIA GH200 480GB, FP32, clean SHA `83e160846badb151eef0a09c2f1e2234da22bc24` | TARGET_VALIDATED 2026-09-07: S3 forward/training 3.4138/90.9458 ms; real HIT forward/training medians 5.7989/18.7044 ms; modest overhead versus M8 and no new performance pathology observed |
| diffusion4avbp fixed-slice artifact adapter | Project data/provenance adaptation | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §2 | `PrecomputedSlicePTDataset` | `tests/unit/test_slice_pt.py` + real-artifact preflight | TARGET_VALIDATED M10 2026-09-07 on 1,488 real slices |
| Grouped split by source 3-D snapshot | Project anti-leakage convention reproduced from diffusion4avbp | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §3 | `make_grouped_split_manifest`, `PrecomputedSlicePTDataset.group_id` | `tests/unit/test_grouped_splits.py` + real split-overlap check | TARGET_VALIDATED M10: 260/55/57 source groups with zero overlap |
| Shared canonical 2-D slice coordinates preserved as model geometry | Project geometry convention | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §4 | `PrecomputedSlicePTDataset` | exact shared-coordinate and x/y/z extraction-orientation independence tests + real preflight | TARGET_VALIDATED M10: real coordinates `(1089,2)`, grid `33x33` |
| Slice extraction orientation excluded from first model input | Project ablation-control decision | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §4 | slice metadata retained as provenance only | `tests/unit/test_slice_pt.py` verifies axis/slice-coordinate changes do not change `Mesh.coords` | Implemented M10 correction; explicit orientation conditioning deferred |
| Non-periodic bidirectional Cartesian 4-neighbour slice topology | Project geometry hypothesis for first controlled ablation | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §5 | `cartesian_4_neighbor_edge_index` | exact 2x3 reference, edge-case tests, real preflight | TARGET_VALIDATED M10: 4,224 directed edges per 33x33 slice; periodic wrap deliberately deferred |
| HIT slice task `[rhou,rhov,rhow,rhoE] -> rho` | Project scientific ablation task | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §1, §6 | `configs/task/hit_density_regression.yaml`, `NodeRegressionTask` | config/task integration + GH200 training smoke | Training path TARGET_VALIDATED in job `404059`; learning evidence pending |
| M8-vs-M9 held-out learning comparison | Project hypothesis | `docs/SCIENTIFIC_SPEC.md` §20, `docs/M10_HIT_SLICE_ABLATION.md` §7-9 | `scripts/train_slice_ablation.py` | matched one-epoch smoke, then frozen full runs; multiple seeds if difference is small | GH200 job `404059` passed; no learning-quality claim yet |
| Full-state straight Gaussian flow matching | Project adaptation of established flow matching | `docs/SCIENTIFIC_SPEC.md` §21, `docs/M11_FLOW_MATCHING.md` §1-3 | `FlowMatchingTask` | `tests/unit/test_flow_matching_task.py` + real GPU smoke required | Implemented M11; software/target validation pending |
| Gaussian source sampled after train-only standardization | Project numerical/scientific convention | `docs/SCIENTIFIC_SPEC.md` §21, `docs/M11_FLOW_MATCHING.md` §2 | `fit_train_standardizers` + `FlowMatchingTask.make_training_problem` | flow-path/scaling tests + target smoke required | Implemented M11; validation pending |
| One raw scalar flow time per physical graph | Project minimal conditioning baseline | `docs/SCIENTIFIC_SPEC.md` §21, `docs/M11_FLOW_MATCHING.md` §4 | `FlowMatchingTask` + existing M8/M9 graph conditioning | exact graph-time/path unit test | Implemented M11; richer time embeddings deferred |
| Deterministic sample-ID-keyed flow validation and generation source | Project reproducibility convention | `docs/M11_FLOW_MATCHING.md` §7-8 | `FlowMatchingTask` | batch-order invariance and sampler tests | Implemented M11; target validation pending |
| Euler/Heun flow ODE sampling | Established explicit integration + project adaptation | `docs/SCIENTIFIC_SPEC.md` §21, `docs/M11_FLOW_MATCHING.md` §8 | `FlowMatchingTask.sample_standardized` | analytical Heun test + target generation smoke required | Implemented M11; adaptive solvers deferred |
| HIT-slice flow-matching training/generation runner | Project experiment integration | `docs/M11_FLOW_MATCHING.md` §9-10 | `scripts/train_slice_flow_matching.py`, M11 configs | config tests + real GPU smoke required | Implemented M11; target evidence pending |
| Per-channel flattened empirical Wasserstein-1 generation diagnostic | Project diagnostic | `docs/M11_FLOW_MATCHING.md` §10 | `_marginal_generation_metrics` | exact empirical W1 unit test | Implemented M11; explicitly not spatial/joint quality evidence |
| Full-state discrete cosine diffusion with epsilon prediction | Project adaptation of DDPM + improved cosine schedule | `docs/SCIENTIFIC_SPEC.md` §22, `docs/M13_DIFFUSION.md` | `DiffusionDenoisingTask.make_training_problem` | `tests/unit/test_diffusion_task.py`; full software gate + GPU smoke required | Implemented M13; software/target validation pending |
| One normalized discrete diffusion time per physical graph | Project controlled-comparison convention | `docs/SCIENTIFIC_SPEC.md` §22, `docs/NUMERICAL_CONVENTIONS.md` §22 | `DiffusionDenoisingTask` + existing graph conditioning path | exact forward-process/time-conditioning test | Implemented M13; richer time embeddings intentionally deferred |
| Generalized DDIM eta with ancestral-DDPM full-grid limit | Project adaptation of DDIM | `docs/SCIENTIFIC_SPEC.md` §22, `docs/NUMERICAL_CONVENTIONS.md` §22 | `DiffusionDenoisingTask.sample_standardized`, `sampler_name` | sampler-label and clean-state-independence tests + GPU generation smoke required | Implemented M13; target validation pending |
| Standalone diffusion training/generation split | Project reproducibility/experiment design | `docs/M13_DIFFUSION.md`, `docs/REPRODUCIBILITY.md` §12 | `scripts/train_slice_diffusion.py`, `scripts/generate_slice_diffusion.py` | saved-standardizer reload test + smoke required | Implemented M13; generation runtime pending target validation |
| Explicit unpaired generated/reference identifiers | Project generative-evaluation contract | `docs/SCIENTIFIC_SPEC.md` §22, `docs/M13_DIFFUSION.md` | diffusion generation artifact + generation benchmark compatibility | diffusion-generation tests + legacy benchmark compatibility test | Implemented M13; old flow artifacts remain supported through legacy `sample_ids` |

## 4. Future model traceability template

When a scientific model component is added, create an entry containing:

```text
Concept:
Status: established method | project adaptation | project hypothesis
Reference:
Relevant paper equation/section:
Scientific definition:
Assumptions:
Repository modification:
Implementation path:
Configuration keys:
Scientific tests:
Numerical tests:
Benchmark evidence:
Known limitations:
```

## 5. M8 sparse-attention genealogy

```text
Concept:
    sparse graph self-attention on supplied one-hop mesh edges
Status:
    project adaptation of established scaled dot-product attention and graph-neighborhood attention
References:
    Vaswani et al., Attention Is All You Need, NeurIPS 2017, arXiv:1706.03762
    Veličković et al., Graph Attention Networks, ICLR 2018, arXiv:1710.10903
Project-specific definition:
    Transformer-style multi-head scaled dot-product scores are evaluated only on supplied directed edges;
    this is not the additive GAT scoring equation.
Repository modification:
    no implicit self-loops, topology augmentation, or geometric attention terms are added in M8.
Implementation path:
    src/graph_attention/models/sparse_transformer.py
Configuration:
    configs/model/sparse_transformer.yaml
Scientific tests:
    sparse versus explicit-neighbor reference
    edge-list reordering tolerance
    node-renumbering equivariance
    disconnected packed versus independent execution
Numerical tests:
    empty-edge finite behavior
    CPU BF16 autocast smoke
    invalid edge/configuration failure behavior
Benchmark evidence:
    TARGET_VALIDATED on one NVIDIA GH200 in jobs 400187 and 400194;
    see docs/M8_SPARSE_TRANSFORMER.md §17
Known limitations:
    no coordinate/edge geometry, no periodic cross-boundary HIT augmentation, no fused sparse kernel,
    no CUDA low-precision or multi-node performance evidence yet
```

## 6. M9 relative-geometry genealogy

```text
Concept:
    learned additive attention-score bias from source-minus-target relative displacement
Status:
    project adaptation
References:
    Vaswani et al., Attention Is All You Need, NeurIPS 2017, arXiv:1706.03762
    Pfaff et al., Learning Mesh-Based Simulation with Graph Networks, ICLR 2021, arXiv:2010.03409
Project-specific definition:
    delta_r_ij = r_j - r_i for directed source j -> target/query i;
    b_ij = MLP(delta_r_ij) gives one additive scalar per attention head;
    s_ij^h = q_i^T k_j / sqrt(d_h) + b_ij^h.
Repository modification:
    relative displacement only; no explicit distance, absolute position, normalized direction,
    value-message geometry, self-loop/topology augmentation, or rotation-equivariant tensor machinery.
Implementation path:
    src/graph_attention/geometry/relative.py
    src/graph_attention/models/geometric_transformer.py
Configuration:
    configs/model/geometric_sparse_transformer.yaml
Scientific tests:
    displacement sign/reverse-edge relation
    translation invariance
    explicit geometric-attention reference
    geometry sensitivity
    node-renumbering equivariance
    disconnected packed versus independent execution
Numerical tests:
    invalid shape/dtype/index/non-finite coordinate failures
    inherited M8 stable sparse softmax
Benchmark evidence:
    TARGET_VALIDATED on one NVIDIA GH200 in Slurm job 403939, FP32,
    clean SHA 83e160846badb151eef0a09c2f1e2234da22bc24;
    S3 forward/training medians 3.4138/90.9458 ms;
    real HIT forward/training medians 5.7989/18.7044 ms.
Known limitations:
    no rotation/reflection/scale equivariance claim, no periodic cross-boundary HIT augmentation,
    no explicit-distance ablation, no fused sparse-geometric kernel, no CUDA low-precision/multi-node evidence
```

## 7. M10 HIT-slice learning-ablation genealogy

```text
Concept:
    controlled learning comparison of topology-only M8 versus relative-geometry M9
Status:
    project hypothesis
Source artifact:
    diffusion4avbp precomputed fixed Cartesian 2-D slice dataset
Scientific definition:
    task [rhou, rhov, rhow, rhoE] -> rho;
    split groups are authoritative metadata.source_stem values;
    stored shared 2-D coordinates are preserved directly as model geometry;
    extraction axis/slice-coordinate metadata are provenance only, not model inputs;
    M9 uses canonical 2-D relative displacement with spatial_dim=2;
    topology is non-periodic bidirectional Cartesian 4-neighbour connectivity.
Repository modification:
    adds the data adapter, deterministic slice geometry, grouped split generation,
    experiment configuration, and dedicated first-ablation training runner;
    M8/M9 equations and M6 loss/scaling are reused unchanged.
Implementation path:
    src/graph_attention/data/slice_pt.py
    src/graph_attention/data/splits.py
    src/graph_attention/geometry/cartesian.py
    scripts/train_slice_ablation.py
Configuration:
    configs/data/hit_slice_pt.yaml
    configs/task/hit_density_regression.yaml
    configs/ablation/hit_slice.yaml
Scientific tests:
    metadata-based grouping
    exact shared 2-D coordinate preservation
    extraction-orientation independence of model coordinates
    grouped split zero-overlap
    exact Cartesian topology reference
Experiment evidence:
    real artifact preflight passed on 1,488 slices;
    grouped split 260/55/57 source groups with zero overlap;
    one-epoch matched M8/M9 GH200 training smoke passed in job 404059.
Known limitations:
    canonical 2-D geometry is not a global 3-D directional frame;
    periodic wrap edges and explicit slice-orientation conditioning are deferred;
    first runner is single-process FP32;
    one seed is insufficient for a robustness claim if M8/M9 differences are small
```

## 8. M11 HIT-slice flow-matching genealogy

```text
Concept:
    unconditional straight-path flow matching of the full five-channel HIT slice state
Status:
    project adaptation of established flow matching and straight-flow ideas
References:
    Lipman et al., Flow Matching for Generative Modeling, ICLR 2023, arXiv:2210.02747
    Liu et al., Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow,
    ICLR 2023, arXiv:2209.03003
Project-specific definition:
    physical nondimensionalization -> train-only sample-balanced standardization gives x1;
    x0 ~ N(0,I), t_g ~ U(0,1);
    x_t = (1-t_g)x0 + t_g*x1;
    v* = x1 - x0;
    raw scalar t_g is appended as one graph-level conditioning channel.
Repository modification:
    reuses NodeRegressionTask preparation, M6 scaling/loss/optimizer semantics,
    M10 grouped split/topology, and frozen M8/M9 backbones;
    adds flow-path construction, deterministic validation/sampling RNG,
    Euler/Heun ODE sampling, generation artifacts, and a dedicated runner.
Implementation path:
    src/graph_attention/tasks/flow_matching.py
    scripts/train_slice_flow_matching.py
Configuration:
    configs/task/hit_flow_matching.yaml
    configs/generative/hit_slice_flow_matching.yaml
Scientific tests:
    exact straight interpolation/velocity target
    one graph time broadcast to all its nodes
    sample-ID deterministic validation independent of batch order
    no clean-state leakage into deterministic sampling source
Numerical tests:
    analytical Heun integration for v=t
    exact empirical marginal Wasserstein-1 diagnostic
Experiment evidence:
    pending full software gate and real M9 GPU smoke
Known limitations:
    raw scalar time only; no AdaLN/Fourier time embedding;
    no nonlinear/OT coupling, diffusion task, periodic topology, DDP, low precision,
    adaptive ODE solver, or spatial/spectral/joint generation-quality evidence yet
```

## 9. M13 HIT-slice diffusion genealogy

```text
Concept:
    unconditional discrete diffusion of the full five-channel HIT slice state
Status:
    project adaptation of established DDPM/DDIM methods
References:
    Ho et al., Denoising Diffusion Probabilistic Models, NeurIPS 2020, arXiv:2006.11239
    Nichol and Dhariwal, Improved Denoising Diffusion Probabilistic Models,
    ICML 2021, arXiv:2102.09672
    Song et al., Denoising Diffusion Implicit Models, ICLR 2021, arXiv:2010.02502
Project-specific definition:
    physical nondimensionalization -> train-only sample-balanced standardization gives x0;
    T=1000, cosine schedule with s=0.008;
    one integer t_g in [1,T] per graph and epsilon ~ N(0,I);
    x_t = sqrt(alpha_bar_t)*x0 + sqrt(1-alpha_bar_t)*epsilon;
    epsilon prediction with equal-sample MSE;
    normalized scalar tau=t/T is appended through the existing graph conditioning path.
Repository modification:
    adapts the diffusion process to packed disconnected graphs without modifying M9/M12;
    adds deterministic sample-keyed validation noise, generalized DDIM eta sampling,
    standalone train/generate workflows, saved-standardizer reload, exact test-split replay,
    and explicit unpaired generated/reference IDs.
Implementation path:
    src/graph_attention/tasks/diffusion.py
    scripts/train_slice_diffusion.py
    scripts/generate_slice_diffusion.py
    src/graph_attention/evaluation/generation_benchmark.py
Configuration:
    configs/task/hit_diffusion.yaml
    configs/generative/hit_slice_diffusion.yaml
    configs/generate_slice_diffusion.yaml
Scientific tests:
    exact forward noising equation and one normalized graph time
    deterministic validation independent of batch order
    generation independence from clean held-out state values
    explicit generated/reference population-ID semantics
Numerical tests:
    eta/sampler-limit classification
    persisted standardizer reload without refitting
    legacy generation-benchmark artifact compatibility
Experiment evidence:
    software gate and Calypso/GH200 training/generation smoke pending
Known limitations:
    no SNR weighting, v/x0 prediction, learned variance, clipping/thresholding,
    richer time embedding, DDP, low-precision target validation, or conditional generation yet;
    no learning-quality claim before a controlled trained diffusion run is benchmarked
```

## 9.1. Full-volume 3-D HIT generation benchmark genealogy

```text
Concept:
    unpaired full-volume 3-D distribution and spectral evaluation for generated HIT
Status:
    project scientific/numerical benchmark convention
Project-specific definition:
    generated and held-out test populations are compared in nondimensional conservative state;
    the endpoint-inclusive 33^3 periodic HIT storage grid is reduced to the unique 32^3
    periodic grid only for FFT analysis by dropping the maximum-coordinate plane on x/y/z;
    3-D orthonormal FFT radial shells retain 0 < k <= min-axis Nyquist;
    velocity energy uses u=rhou/rho, v=rhov/rho, w=rhow/rho with per-snapshot means removed.
Implementation path:
    src/graph_attention/evaluation/spectra_3d.py
    src/graph_attention/evaluation/generation_benchmark_3d.py
    scripts/benchmark_generation_3d.py
Configuration:
    configs/benchmark_generation_3d.yaml
Scientific/numerical tests:
    permuted-node structured 3-D grid reconstruction with periodic endpoint removal;
    resolved periodic velocity mode recovers the expected integrated specific TKE.
Evidence status:
    IMPLEMENTED; target-cluster end-to-end generation/benchmark validation pending.
Known limitations:
    requires a complete uniform Cartesian 3-D mesh for FFT diagnostics;
    periodic endpoint removal is a post-processing convention only and does not repair
    the currently deferred periodic cross-boundary graph topology;
    true full-volume ray-cast qualitative field plots are now enabled; see docs/M40_3D_VOLUME_BENCHMARK.md.
```

## 9.2. Full-volume 3-D HIT spatial-statistics genealogy

```text
Concept:
    real-space validation of generated 3-D HIT beyond one-point PDFs and spectra
Status:
    project scientific benchmark convention
Project-specific definition:
    velocity is reconstructed from conservative variables;
    periodic axis-aligned separations on the unique 32^3 HIT grid are averaged across x/y/z;
    report longitudinal/transverse/vector correlations;
    report S2 longitudinal, S2 vector, S3 longitudinal, S4 longitudinal, and longitudinal flatness;
    report population mean and 10-90% snapshot bands;
    qualitative inference examples show central x/y/z slices for a few unpaired generated/test volumes.
Implementation path:
    src/graph_attention/evaluation/spatial_statistics_3d.py
    src/graph_attention/evaluation/plotting_3d.py
    src/graph_attention/evaluation/generation_benchmark_3d.py
Configuration:
    configs/benchmark_generation_3d.yaml
Validation:
    analytic periodic sinusoid test for longitudinal correlation, S2, S3, and normalized separation;
    benchmark Slurm gate checks produced CSVs and plots.
Evidence status:
    IMPLEMENTED; target-cluster benchmark rerun pending.
Known limitations:
    spatial statistics use Cartesian-axis separations rather than a full radial all-pairs estimator;
    the current 32^3 grid offers only limited inertial-range scale separation;
    snapshot panels are explicitly unpaired qualitative examples.
Detailed equation-level physics and implementation-specific limits:
    docs/3D_SPATIAL_STATISTICS_PHYSICS.md
```

## DiNAT-DiT self-attention ablation

```text
Concept:
    add the center/self token to both local and exact-two-hop DiNAT-DiT attention windows
Implementation:
    src/graph_attention/models/dinat_dit.py
    configs/model/dinat_dit.yaml
    src/graph_attention/training/model_factory.py
Semantics:
    local attention = self union one-hop
    dilated attention = self union exact-two-hop
    raw exact-two-hop geometry remains self-free
Backward compatibility:
    constructor default is false; historical resolved configs therefore keep no-self behavior
Default:
    configs/model/dinat_dit.yaml keeps include_self_attention=false during the ablation stage
M39 override:
    model.include_self_attention=true
Validation:
    unit test checks exactly one self edge per node in both layer types and zero self displacement
2-D ablation:
    M39 uses the M33/M34 2-D HIT Flow Matching setup with h128 L10 H4, batch 128, seed 42,
    scatter backend matched to M33, 1000 epochs, and self attention enabled
```

## 10. Change procedure

When code changes a scientifically meaningful mechanism:

1. update the scientific definition first or in the same change;
2. update this traceability table;
3. update or add scientific tests;
4. record the evidence status;
5. do not mark a performance or scientific hypothesis as established merely because tests pass.

## 11. Citation policy

When a mechanism comes from literature, preserve enough citation detail to identify the exact source and idea used.

Do not attribute a project-specific synthesis to one paper unless that paper actually contains the claimed formulation.

When several ideas are combined, record the genealogy explicitly.


## M40: 3-D self plus local, exact-two-hop unchanged

- Control: M37 3-D DiNAT-DiT Flow Matching (h128, L10, H4, B16, seed 42,
  1000 epochs, torch_sparse).
- Intervention: local one-hop attention includes exactly one (i,i) self-edge
  per node in even layers; exact-two-hop dilated layers **exclude** (i,i).
- New config override: `+model.include_local_self_attention=true` and
  `model.include_self_attention=false`. Former M39 include_self_attention
  behaviour is preserved.
- GPU preflight: `scripts/probe_3d_max_batch.py --model dinat
  --include-local-self-attention --max-batch 16`; requires passing B16.
- Training: `scripts/slurm/m40_3d_dinat_local_self_flow_train.slurm`
- Full 3-D generation: `scripts/slurm/m40_3d_dinat_local_self_flow_generate.slurm`
- M37/M40 3-D quality benchmark:
  `scripts/slurm/m37_m40_3d_local_self_quality_compare.slurm`
- Unit tests assert 3-D local self-loops, zero self-relative displacement,
  preserved self-free exact-two-hop topology, init metadata, and backward after
  sparse cached inference.


## 9.3. True 3-D full-volume rendering genealogy

- Purpose: qualitative visual comparison of 3-D HIT conservative scalar fields
  from unpaired DNS, M37 and M40 populations. No paired reconstruction claim.
- Scientific definition: trilinear emission/absorption ray casting through all
  32^3 unique periodic voxels, **not** central slices or three intersecting planes.
- Colormap: RdBu_r, matching 2-D and existing 3-D slice diagnostics.
- Cross-population control: one jointly computed 1%-99% scalar range per
  variable and one identical opacity transfer, camera, and ray integration
  scheme for DNS, M37, M40.
- Implementation:
  src/graph_attention/evaluation/volume_rendering_3d.py;
  scripts/plot_m37_m40_3d_volumes.py;
  src/graph_attention/evaluation/generation_benchmark_3d.py.
- Configuration: configs/benchmark_generation_3d.yaml, plots.volume_3d and
  plots.volume_resolution, plots.volume_steps, plots.volume_optical_depth.
- Validation: tests/unit/test_volume_rendering_3d.py checks responsiveness
  to an off-plane interior voxel and matched-population plot creation.
- Launch: scripts/slurm/m37_m40_3d_local_self_quality_compare.slurm.
- Documentation: docs/M40_3D_VOLUME_BENCHMARK.md.
- Status: implemented in main; target-cluster rendering/test execution pending.

### M41.1 validation hardening

Software-only executor/cache hardening and benchmark instrumentation; no change
to attention equations, training objectives or sampling conventions.
`tests/unit/test_partitioned_dinat.py` covers directed/empty neighborhoods, CSR,
inference caches, spatial-bin compaction and actual 50-step Heun parity.
`scripts/benchmark_m41_partitioned.py` gates the pretrained checkpoint at every
layer and after generation. **TARGET_VALIDATED** on Calypso GH200, 2026-10-12,
Slurm job `461023`, clean commit `2c28a89`: 47 selected tests passed, one
optional DGL test skipped; all five 1/2/4/8/16-block layouts passed against
real M37 `best.pt` at FP32, `atol=rtol=2e-4`, with preserved 209,088 local and
608,058 exact-two-hop edges, no tolerance violations, and identical initial
Heun noise / 100 calls. Largest across-layout per-layer/output/Heun absolute
errors: 5.943e-5 / 5.317e-5 / 1.907e-6. At 16 partitions the median forward
was 232.88 ms versus 31.50 ms unpartitioned (+639%); peak allocated GPU memory
was 0.216 GiB versus 0.440 GiB. The full repo suite was not part of this job.
See `docs/M41_1_HALO_PARTITIONED_DINAT.md` for full data and
`docs/M41_1_HALO_PARTITIONING.md` for the numerical contract.

### M41.2 owned-query single-GPU halo optimization (GH200 target-validated)

- Scientific contract: retain M37's original global local and exact-two-hop
  source/target edges and per-target softmax. Each layer computes nodewise
  normalization, QKV, attention output projection and MLP exactly once over
  the global resident graph; only the sparse aggregation operates on owner
  query nodes with full read/halo key/value neighborhoods.
- Design: original M41.1 ownership plan is retained, while a rectangular
  `|owned| x |owned+halo|` CSR pattern replaces the unused square cached
  topology. No M37 training, checkpoint, objective or sampler modifications.
- Implementation: `src/graph_attention/models/owned_query_dinat.py`;
  opt-in `--executor owned_query` in
  `scripts/benchmark_m41_partitioned.py`. The default remains
  `layerwise_full` for validated M41.1.
- Tests: `tests/unit/test_owned_query_dinat.py` covers forward and
  intermediate-layer equivalence, all self-loop modes, directed/empty
  rows, inference-cache tensors, immutable weights, CUDA CSR and 50-step
  Heun. Global nodewise modules are checked for exactly one execution
  per layer. `tests/unit/test_m41_2_summary.py` checks A/B pairing.
- Experiment: `scripts/slurm/m41_2_owned_query_m37.slurm` compares both
  executors, each against the original M37 checkpoint, on matched held-out
  35,937-node graphs and 1/2/4/8/16 spatial partitions. Output includes
  per-layer/Heun errors and paired runtime/peak-memory CSV.
- Current evidence: **TARGET_VALIDATED numerical equivalence and measured
  single-GPU performance**, 2026-10-12, Slurm job `461158`, clean
  commit `f3d9e5bf`, 68 tests passed (one optional DGL test skipped),
  all five M41.1/M41.2 layout pairs passing the real M37 checkpoint,
  50-step Heun and ten intermediate-layer comparisons under FP32
  `atol=rtol=2e-4`. Maximum M41.2 layer/output/Heun absolute errors:
  `5.889e-5 / 4.444e-5 / 1.907e-6`. At 16 partitions, owned-query
  forward is 126.44 ms versus 238.88 ms for M41.1 (1.889x speedup),
  while peak allocated memory rises 0.216 -> 0.377 GiB (+74%);
  unpartitioned M37 forward was 30.76 ms. Correctness does not
  imply efficient high-partition execution. The validated M41.1
  baseline is job `461023` (commit `2c28a89`).
- Follow-up profiling: **TARGET-EXECUTED** on GH200, Slurm job
  `461247`, 2026-10-12, clean main `eb1935f2`; 68 selected tests
  passed/one optional DGL skipped, 1 and 16 partition layouts both
  passed checkpoint and Heun equivalence. At 16 partitions, M41.2
  forward 199.56 ms vs M41.1 307.82 ms (1.542x speedup), but
  M37 42.16 ms. Operator profile: 640 sampled-CSR matmuls
  (10 layers x 16 partitions x 4 heads), 160 scatter reductions,
  3,841 copies and 6,512 `empty` allocations. M41.2 sampled-CSR
  reports ~12.96 ms PyTorch self CPU time vs ~2.82 ms sampled-CSR
  GPU time, supporting launch/dispatch fragmentation as a primary
  target. Operator CPU and GPU event times must not be summed.
  The previous run `461158` had a faster M37 reference, so
  cross-run comparisons should not be treated as clock-normalized.
  Full evidence and proposed experimental CUDA Graph replay:
  `docs/M41_2_OWNED_QUERY_ATTENTION.md`.

### M41.3 single-GPU CPU-host-streamed layerwise DiNAT (GH200 verified, large mesh pending)

- Purpose: the original M41.1/M41.2 single-GPU partitioned executors
  still retain global transformer hidden states on GPU. M41.3 keeps
  **two complete hidden-state buffers on CPU** and evaluates only
  one owned-plus-complete-halo partition at a time on the GPU.
- Mathematics: trained M37 unchanged, directed incoming 1-hop and
  exact-two-hop neighborhoods with original geometric bias and
  optional self loops; at each layer, every partition reads the
  immutable previous-layer host buffer, writes **owned nodes only**
  to a distinct next-layer host buffer; the next layer begins after
  all owned updates complete.
- Code: `src/graph_attention/models/streamed_dinat.py` with CPU-only
  `StreamedDiNATPlan` metadata, original M41.2 rectangular CSR,
  partition-local QKV/attention/MLP and CPU streaming. Physical output
  returns to input device for the original Flow Matching Heun sampler.
- Tests: `tests/unit/test_streamed_dinat.py` for all self-loop modes,
  spatial/interleaved ownership, directed/empty graphs, intermediate
  and final output parity, trained-weight immutability, CPU topology
  residency and 50-step Heun parity; CUDA partition size checks.
  `tests/unit/test_m41_3_summary.py` enforces report provenance
  and does not mark failed numerical gates as performance successes.
- GH200 experiment: `scripts/slurm/m41_3_host_streamed_m37.slurm`
  compares opt-in `--executor streamed` versus validated M41.2,
  using the existing reference M37 checkpoint and 100-evaluation
  Heun run. Strict paired comparison in
  `scripts/summarize_m41_3.py`.
- Current status: **GH200 M37 numerical parity PASSED on 2026-10-12**
  (job 461341; 5 partition layouts; layer, output, 50-step Heun).
  P16 forward medians: M41.2 161.96 ms, M41.3 348.08 ms;
  peak allocated GPU M41.2 0.377 GiB, M41.3 0.119 GiB.
  P16 output max error 4.07e-5, Heun max error 9.54e-7.
  The reference benchmark retains its original graph and data on GPU;
  these allocations do not establish a full `257^3` peak.
  Large-mesh graph construction and CPU graph-memory scaling remain
  unvalidated. Evidence:
  <https://drive.google.com/drive/folders/1u3ASJVKPZ9UQ0ic0QzL9eUvSBqBM4kTa>.
  Design and benchmark: `docs/M41_3_HOST_STREAMED_DINAT.md`.
- Large-mesh dataset uploaded in Drive: `Re150/Ma0.3` mesh
  `mesh.mesh.h5` (1.68 GB) and `solut_hit_00000001.h5` (2.65 GB).
  Added `scripts/preflight_m41_3_large_hdf5.py`,
  `tests/unit/test_m41_3_large_hdf5_preflight.py`, and
  `scripts/slurm/m41_3_257cube_preflight.slurm`: CPU-only HDF5
  layout, field, index-base and memory preflight, without constructing
  full global edge or two-hop tensors. End-to-end 257^3 inference
  is **not yet implemented or validated**.

### Standalone global Physics-Token DiT — Transolver-style learned states (pilot pending)

- Purpose: test *global learned physical-state tokens* as a new, independent
  Flow Matching architecture before considering any hybrid with DiNAT-DiT.
  This is **not** an M37/M41 variant; existing model weights and M42/dnstoles
  remain unchanged. Source: Transolver (Wu et al., ICML 2024,
  arXiv:2402.02366), irregular-mesh Physics-Attention.
- Model: `src/graph_attention/models/physics_token_dit.py` defines
  `PhysicsTokenMultiheadAttention` and
  `PhysicsTokenDiTGraphTransformer`. Each head learns soft assignments
  of physical nodes to `num_tokens` (default 64), pools globally
  weighted state tokens, applies attention among tokens, and deslices
  back to each original node. No graph edges in attention.
- Fair controlled initialization: matched existing Full DiT
  non-attention backbone tensors under seed 42, independent
  physics-token attention initialization seed 43. Preserve existing
  AdaLN-Zero, Flow Matching time scale, physical standardization and
  original training/generation runners. Hydra configuration:
  `configs/model/physics_token_dit.yaml`.
- Optional `token_chunk_size` recomputes slice assignments in
  two passes for smaller GPU attention workspace; **not** whole-graph
  GPU hidden-state streaming. Chunked/un-chunked forward and gradient
  parity are in `tests/unit/test_physics_token_dit.py`, plus graph
  isolation, permutation equivariance, formula, 50-step Heun smoke,
  invalid configs and factory seeding.
- GH200 pilot: `scripts/slurm/physics_token_dit_3d_train.slurm`,
  identical 3-D HIT task/data/split, `H128/L10/4 heads`, global
  tokens 64, 10 epochs by default, microbatch 4 and accumulation 4
  (nominal batch 16). A 10-epoch pilot is **not** a convergence-matched
  quality comparison against 1000-epoch M37/M38; extend to 1000
  epochs after tests and memory validation.
- Later checkpoint generation (unchanged 50-step Heun):
  `scripts/slurm/physics_token_dit_3d_generate.slurm`.
- Pilot run 461354 (GH200, 2026-10-12; repository
  `79a525faba21f0c1ef6980080af98abebf5fbcfa`) stopped at its
  pretraining pytest gate: **30 passed, 2 failed**. The physics-token
  batch-isolation test incorrectly supplied noncontiguous graph labels,
  whereas the shared DiT contract requires contiguous packed graphs.
  A pre-existing config regression test incorrectly demanded exact
  equality with M37's attention-specific YAML options
  `include_self_attention` and `sparse_attention_backend`.
  Both **tests only** were corrected, and the unsupported interleaved
  layout now has a rejection regression test. Neither architecture
  nor model weights changed.
- GH200 job **462860**, started 2026-10-13 with commit
  `6b65f01aafcf55019f18693e3f7871084708b123`:
  **32 regression tests passed**. Standalone Physics-Token DiT
  completed its configured 10-epoch pilot (epochs 0–9) without
  failure. Best validation Flow Matching velocity MSE **1.42555245**
  at epoch 9, held-out test MSE **1.46680478**; 2,938,285 parameters.
  Mean epoch compute time **85.7592 s**, fit wall **859.527 s**,
  peak GPU allocated **22.1048 GiB**, reserved **22.7324 GiB**.
  Data: 35,937 nodes/sample, 1,262 samples (883/189/190
  train/validation/test), microbatch 4, gradient accumulation 4,
  64 tokens/head, 10 layers, hidden 128, four heads, FP32.
  The validation loss fell from 1.75708 to 1.42555, with slower
  improvement after epoch 3. This validates training integration,
  **not** convergence or generated-field spectral quality.
- Status: **10-EPOCH GH200 TRAINING PILOT PASSED**.
  No generative spectra or `257^3` scaling claims.
  Run directory:
  `/scratch/coop/theret/GraphAttention_runs/physics_token_3d_flow_h128_l10_h4_g64_b4_acc4`.
  Further steps: optional 50-step Heun generation smoke on this
  checkpoint and resume same configuration to 100 epochs before
  assessing a 1000-epoch matched convergence comparison.
  Full design/limitations: `docs/PHYSICS_TOKEN_DIT_BASELINE.md`.

### M41.3 257^3 real-mesh topology gate (GH200 job 464614)

- Metadata preflight run **464614** passed **10/10** tests on
  `calypso-grace04`, 2026-10-14. HDF5 mesh has 16,974,593
  float64-coordinate nodes and 16,777,216 hexahedral cells. Flattened
  uint64 connectivity has 134,217,728 entries, globally **one-based**
  with min=1 and max=16,974,593; all five conservative fields are
  float64 and node-aligned. No graph or inference was constructed.
- The strict follow-up in
  `scripts/qualify_m41_3_cartesian_mesh.py` verifies a bijective
  uniform-coordinate lattice and every cell's canonical 12 M37 local
  hex edges, processing the HDF5 in bounded slabs. Only if complete
  qualification passes does it persist the two Cartesian permutation
  maps and permit the direct Cartesian candidate.
- `src/graph_attention/geometry/cartesian_halo.py` builds owned
  plus halo one-hop/exact-two-hop directed edges per partition, using
  the proven Cartesian inverse mapping instead of global edge tensors.
  The candidate graph edges are compared to a hex-derived oracle
  with randomized node ordering in
  `tests/unit/test_m41_3_cartesian_mesh.py`.
- Next GH200 verification:
  `scripts/slurm/m41_3_257cube_qualify.slurm`, requesting Grace,
  one GPU, four CPUs and four hours with **no explicit memory cap**.
  Its CPU-only qualification must pass before integration into the
  M41.3 CPU-streamed CSR/geometry plan.
- Status: **metadata verified; 257^3 topology qualification NOT YET RUN**.
  Complete details: `docs/M41_3_257CUBE_TOPOLOGY_GATE.md`.

### M41.4 — Generic unstructured halo CSR before 257^3 inference

- Objective: retire the full-graph one-hop-plus-two-hop construction
  requirement in M41.3 without specializing the scientific framework to
  Cartesian HIT. Keep original M37 weights and exact one-hop /
  exact-two-hop definitions, owned-query softmax and layerwise
  previous-layer Jacobi refresh.
- Implemented prototype:
  src/graph_attention/geometry/external_csr.py builds a one-hop incoming
  CSR by streaming hex/tet HDF5 element connectivity and externally
  deduplicating target buckets on disk. A generic directed edge-block
  interface handles graph inputs with other supported edge sources.
  src/graph_attention/geometry/partition_csr.py extracts only per-owned
  one-hop/exact-two-hop edges with optional self-loop policy, works with
  any contiguous owner assignment. No global exact-two-hop graph.
- Adapter: src/graph_attention/models/disk_streamed_dinat.py
  constructs the original OwnedQueryPartition/CSR and StreamedDiNATPlan
  interfaces from partition files. Unchanged M41.3 forward executor;
  on-demand disk or CPU-RAM preloading.
- Regression gate: tests/unit/test_m41_4_generic_csr.py verifies
  irregular shuffled hexahedral and tetrahedral input graph
  construction, exact-two-hop exclusion/deduplication and full M37
  output parity including self-loop variants; additionally verifies
  complete numerical forward parity on a truly unstructured tet mesh.
- Grace stages:
  scripts/slurm/m41_4_generic_257_prepare.slurm runs the unstructured
  gate BEFORE touching 257^3, then builds CSR/partitions from the real
  one-based 257^3 HDF5 mesh; requires one Grace GPU, four CPUs, four
  hours, no explicit --mem. Next:
  scripts/slurm/m41_4_generic_257_infer.slurm first performs one
  full-resolution forward, then optionally a resumable 50-step
  Heun generation using 100 NFEs.
- **Status updated 2026-10-14: real 257^3 full forward PASSED
  on Grace job 464853.** The inferred generic partitions were successfully
  loaded; the uploaded report has no end-to-end CSR preparation timing.
  Peak GPU memory 2.2552 GiB allocated, 7.6797 GiB reserved,
  forward time 158.2297 s, output [16,974,593,5] finite.
  CPU RSS was not recorded in that run; later runner versions measure it.
  Original M41.3 small-graph parity remains unchanged.
  No same-size unpartitioned M37 reference exists; this demonstrates
  executable scalability, not 257^3 M37 numerical parity or physical quality.
  Details: docs/M41_4_GENERIC_UNSTRUCTURED_HALO.md.

### M41.4 CPU RSS profiling and lazy inference-mode bug — 2026-10-14

- Actual real graph preparation: 16,974,593 nodes, 64 coordinate
  partitions, 101,451,264 directed one-hop physical graph edges and
  303,167,994 exact-two-hop edges across owned partitions. Preparation
  total was 96.632 s (prepare.json). Largest owned/read sets were
  274,625 / 312,064 nodes. No Cartesian fast path was invoked.
- Grace job 464863, commit 7dd94c0b: preloaded CSR partition
  metadata, 8.854 s setup, 23.0956 GiB CPU RSS after plan load,
  31.7054 GiB peak process RSS through full forward,
  171.2683 s completed 257^3 forward,
  2.2552 GiB allocated GPU peak, 7.6797 GiB reserved peak.
  Output [16,974,593,5] was finite.
- Grace job 464864: lazy plan loaded in ~0.2 s at 1.24 GiB CPU RSS,
  but failed DURING forward with "Cannot set version_counter for
  inference tensor" in sparse CSR CUDA staging. This is NOT a
  completed lazy measurement.
- Diagnosis: lazy CSR component tensors were built inside
  torch.inference_mode(), unlike the preloaded plan. Fix in
  DiskPartitionCollection.__getitem__: @torch.inference_mode(False)
  around the entire materialization (not only sparse_csr_tensor).
  Unit tests now exercise lazy and preloaded forward parity on
  irregular hex/tet meshes under inference mode, including
  CSR component inference-tensor checks. Minimal PyTorch CPU
  reproducer verifies the guard resolves the tensor lifecycle issue.
- The corrected lazy GH200 forward subsequently passed job 464888.
  Details: docs/M41_4_GENERIC_UNSTRUCTURED_HALO.md.


### M41.4 lazy full-resolution forward confirmed — Grace job 464888, 2026-10-14

- Code revision 2ffa461802903f80c4eb9c1e86be69a47b03c81d
  on calypso-grace04, same M37 checkpoint as job 464863.
  Lazy-CSR inference-mode regression **7/7 passed** before forward.
- **16,974,593 nodes × five output channels**, 64 generic
  unstructured-capable partitions, full output finite.
  Forward **108.94849112 s**, plan opening **0.14267161 s**,
  total Python **110.43804057 s**. Original M37 weights unchanged.
- Host RSS **1.24047852 GiB after plan opening**, peak process RSS
  **19.98260498 GiB during entire forward**. GPU allocated peak
  **2.25520754 GiB**, reserved peak **7.67968750 GiB**.
- Compared to job 464863 preloaded: process RSS peak
  31.7054 -> 19.9826 GiB (-37.0%); forward 171.2683 ->
  108.9485 s (-36.4%). Single trials on different hosts:
  do not attribute the speed improvement solely to lazy loading
  without repetitions. Per-channel outputs have consistent summary
  statistics; no full elementwise equality comparison or complete
  unpartitioned M37 257^3 baseline.
- Status: **M41.4 257^3 lazy forward successfully demonstrated**,
  next performance gates are reproducibility and partition-count
  scaling. No generative-quality assessment is being pursued.

### M41.4 repeated GH200 and partition-count scalability sweep (ready for Grace)

- Scope **only computational scalability**. The established single-model
  257^3 lazy forward on job 464888 was 108.948 s, peak process RSS
  19.983 GiB, peak GPU allocation 2.255 GiB. Preloaded job 464863
  was 171.268 s, process RSS peak 31.705 GiB. These are prior
  one-trial observations on different Grace hosts, not controlled
  repeated evidence.
- New generic CSR layout tool: scripts/m41_4_repartition.py reuses
  100% of the immutable 64-partition base one-hop CSR and model
  coordinates with symlinks; recomputes owned-query exact-two-hop
  only for 16 (4x2x2), 32 (4x4x2), and 128 (8x4x4) blocks.
  Reuses the existing 64-partition topology directly.
  Verifies global incoming one-hop and exact-two-hop total counts
  for each layout; avoids any Cartesian special case or global A^2.
- New runner: scripts/benchmark_m41_4_scalability.py uses a
  fresh subprocess for every forward on one allocated Grace node.
  Repeated series: 64 partitions, lazy vs preload, three runs each,
  alternated AB/BA/AB. Sweep series: 16,32,64,128 partitions,
  lazy mode, two runs each. Same M37 checkpoint and deterministic
  input seed; no Heun and no generative quality evaluation.
- New traceability: scripts/m41_4_generic_large.py records forward
  seed and complete output SHA-256. First trial per strategy/layout
  writes full float32 output, outside the forward time measurement.
  scripts/summarize_m41_4_scalability.py reports median/mean/stddev
  forward time, process RSS, GPU peaks, halo read amplification,
  plan setup, and chunked **elementwise** max-abs/RMS/relative-L2
  consistency against 64-partition lazy reference at atol=rtol=2e-4.
  Outputs: scaling_summary.json, .csv and .md.
- Grace scripts: scripts/slurm/m41_4_257_scaling_prepare.slurm and
  scripts/slurm/m41_4_257_scaling_bench.slurm. Both use grace,
  gpu:1, cpus-per-task=4, time=04:00:00 with **no --mem limit**.
  The preparation script runs previous irregular-mesh M37
  numerical equivalence tests and new unit regressions before
  processing the real 257^3 graph.
- **Status: code prepared; new repartition experiments and repeated
  forward measurements NOT YET RUN on Grace**. Do not claim scaling
  curves or an optimal partition count until results arrive.
  See docs/M41_4_SCALABILITY_SWEEP.md.


### M41.4 scaling preparation job 464928 — failure and correction

- Job 464928 on calypso-grace04, revision 2b349a16, stopped during
  pytest collection with a SyntaxError in
  scripts/benchmark_m41_4_scalability.py line 35: the
  _plan crossover list comprehension missed a closing parenthesis.
  No 16/32/128 partition plans were constructed. The original
  64-partition graph/CSR was not changed.
- Fixed the unmatched parenthesis; both scaling Slurm scripts now
  run python -m py_compile for the new scripts before pytest or
  launching a GH200 benchmark. The original irregular-mesh regression
  suite remains a prerequisite to repartitioning.
- Status: patch committed; corrected preparation job not yet run.
  Reuse scripts/slurm/m41_4_257_scaling_prepare.slurm after git pull.

### M41.4 scaling preparation completed — Grace job 464950 (2026-10-14)

- Grace host calypso-grace03, source revision
  1afe690954128cde0229bfc7473c0301bd0aa75a.
  Static Python compilation passed; **11 unit tests passed**,
  with one nonfatal PyTorch sparse-CSR beta warning.
- Reused the existing real 257^3 one-hop disk CSR; global topology
  remained 101,451,264 directed one-hop edges and 303,167,994
  directed exact-two-hop edges under every ownership assignment.
  16, 32 and 128-partition plans were created successfully.
- 16 partitions (4x2x2): max owned 1,081,665; max read 1,165,192;
  1,328,176 extra halo reads across parts (factor 1.07824494);
  repartition 57.2888 s (halo construction 56.0791 s).
- 32 partitions (4x4x2): max owned 545,025; max read 603,396;
  1,864,792 extra halo reads (factor 1.10985783);
  repartition 55.0841 s (halo construction 53.9862 s).
- 128 partitions (8x4x4): max owned 139,425; max read 164,480;
  3,486,976 extra halo reads (factor 1.20542325);
  repartition 49.9054 s (halo construction 48.7657 s).
- No Cartesian-specific optimization was used. Singularity emitted
  only harmless read-only CUDA compat filesystem cleanup warnings
  on stderr. Note: matching global edge *counts* is not a substitute
  for the forthcoming elementwise output comparison.
- **Status: all requested partition-count variants PREPARED.
  Repeated forward and 16/32/64/128 scalability benchmarks NOT
  YET RUN.** Next: sbatch scripts/slurm/m41_4_257_scaling_bench.slurm
  with default repeated series at 64 partitions.


### M41.4 controlled 64-partition repeated benchmarking — 2026-10-15

- User-provided scaling_summary.json: **status=complete**, 6 successful
  257^3 M37 full-forward runs. Same trained checkpoint
  SHA-256 01cf4dd6e6199d8b086d5737e6399059f520f25e386c02f6ab4eb4e7cc5764e8,
  seed 5678, same 64 generic partitions (4x4x4). Paired
  lazy/preload execution was alternating on a single Grace allocation.
- **Lazy metadata** (3 runs): forward median 109.93632978 s,
  mean 110.94150744 s, stddev 2.21175632 s, range
  109.41085269–113.47733984 s. Plan setup median 0.14882411 s.
  Peak process CPU RSS median 19.94598389 GiB; GPU allocated peak
  2.25520754 GiB, reserved peak 7.67968750 GiB.
- **Preloaded metadata** (3 runs): forward median 160.52806298 s,
  mean 158.81935265 s, stddev 14.71946937 s, range
  143.32010042–172.60989456 s. Plan setup median 8.09983721 s.
  Peak process CPU RSS median 31.69207764 GiB; GPU allocated peak
  2.25520754 GiB, reserved peak 7.67968750 GiB.
- Paired median difference: lazy is 50.5917 s (31.52%) faster
  and consumes 11.7461 GiB (37.06%) less peak process RSS.
  These measurements corroborate the previous single-run trend.
  Three trials still do not isolate cache/NUMA placement and
  filesystem effects or establish universality across workloads.
- First saved lazy_r01 vs preload_r01 outputs (both full
  [16,974,593,5], 84,872,965 values):
  max absolute error 3.0994415283203125e-06,
  RMS 2.9439706098298345e-07,
  relative L2 2.91160194768591e-07,
  zero entries violating atol=rtol=2e-4.
  These are *partitioned-to-partitioned* comparisons, not
  same-size unpartitioned M37 parity.
- Output SHA-256 counts were three distinct values in each of
  the three-run strategy groups. Outputs are therefore not
  bitwise deterministic; the attached report only performs a
  complete elementwise comparison for the first stored output
  from each strategy. Do not claim all six are elementwise equal.
- **Next stage NOT YET RUN**: 16/32/64/128 partition-count sweep,
  two fresh-process lazy forwards per layout, with saved first-trial
  full-output comparisons against the 64-partition lazy baseline.
  Use M41_4_SCALING_SERIES=sweep and the existing scaling bench
  Slurm job; do not rebuild the global CSR.


### M41.4 full 257^3 partition-count scalability sweep — 2026-10-15

- Uploaded complete scaling_summary(1).json, scaling_summary.md and
  scaling_summary.csv. All **14/14** forwards completed: the previous
  paired 64-partition lazy/preload experiment (3+3 forwards), plus
  eight new lazy forwards (2 each at 16, 32, 64, 128 partitions).
  Identical graph, strict M37 checkpoint SHA-256
  01cf4dd6e6199d8b086d5737e6399059f520f25e386c02f6ab4eb4e7cc5764e8
  and random seed 5678. No Cartesian topology shortcut.
- Fixed-graph sweep results (median over two forward runs each):
    partitions | spatial bins | latency seconds | peak CPU RSS GiB |
    peak GPU allocated GiB | peak GPU reserved GiB | read amplification
    16   | 4x2x2 | 108.27666 | 23.14008 | 8.67859 | 31.76367 | 1.078245
    32   | 4x4x2 | 106.28746 | 20.99243 | 4.41387 | 18.82227 | 1.109858
    64   | 4x4x4 | 110.61497 | 19.95197 | 2.25521 |  7.67969 | 1.141713
    128  | 8x4x4 | 119.09893 | 19.47910 | 1.17587 |  4.44336 | 1.205423
- Forward run ranges (seconds):
  16: 107.58132–108.97200;
  32: 105.14218–107.43273;
  64: 108.47022–112.75972;
  128: 116.10270–122.09517.
  Forward median at 32 partitions is ~3.91% shorter than 64's;
  increasing to 128 raises latency ~12.05% relative to 32.
  Sample size n=2 is too small to establish a robust optimum.
- The GPU peak allocated memory approximately halves at each
  doubling of partition count, from 8.68 GiB (16) to 1.18 GiB
  (128); CPU process RSS moves much less, consistent with global
  hidden-state buffer memory floor. Two FP32 hidden-state buffers
  at N=16,974,593 and H=128 alone account for 16.1882 GiB.
  This buffer calculation is theoretical; it does not decompose
  measured RSS into precise tensor contributions.
- First full saved forward for each of 16,32,64,128 and earlier
  64-preload was compared to original 64-lazy first run.
  Every comparison covered 84,872,965 elements, max absolute
  error at most 3.337860107421875e-6,
  relative L2 approximately 2.91e-7, and **zero tolerance
  violations at atol=rtol=2e-4**.
  14 individual output hashes are not all equal; only the six
  saved outputs received chunked elementwise comparison, so do
  not claim exact bitwise reproducibility or unpartitioned
  full-M37 257^3 parity.
- **Result:** 32-partition lazy is the fastest *measured*
  candidate for fixed-graph forward latency. 64 lazy gives
  nearly half as much allocated GPU memory at a modest
  latency penalty (~4.1% relative to the 32-partition time).
  16 is dominated by 32 on both measured runtime and memory
  in this data. 128 is appropriate if minimizing GPU memory
  is more important than latency.
- **Status: full partition-count sweep COMPLETE**, no additional
  graph preparation required. Recommended next computational
  investigation: additional repetitions comparing 32 and 64
  with matched Grace node and profiling to separate CPU host
  operations, partition metadata load, CPU->GPU transfers,
  sparse attention and layerwise synchronization.
  No generative-quality or spectral analysis is included.
  See docs/M41_4_SCALABILITY_SWEEP.md.


### M41.5 matched-host 32-vs-64 repetition and stage profiling (implementation)

- Motivation: M41.4 fixed 257^3 sweep gave 32 lazy median
  106.2875 s (n=2) versus 64 lazy 110.6150 s (n=2),
  with peak GPU allocated 4.414 vs 2.255 GiB.
  Two runs per layout were insufficient to prove a stable ~4%
  speed advantage or diagnose bottlenecks.
- New optional StreamedStageProfiler:
  src/graph_attention/models/streamed_stage_profile.py;
  src/graph_attention/models/streamed_dinat.py adds stage_profiler
  parameter (None by default). Captures disjoint synchronized
  wall-clock totals for lazy CPU partition assembly, host hidden
  gathers, hidden+index H2D, QKV, CSR/geometry H2D, geometric
  sparse attention context, output projection, MLP, owned D2H,
  CPU scatter, and Jacobi pointer swap. Also records initial/final
  projection, per-layer times and even/odd local/exact-2-hop
  attention differences. Synchronized profiles intentionally add
  overhead; these are not pure GPU kernel timings.
- scripts/m41_4_generic_large.py adds opt-in --profile-stages,
  only for single forward, and writes stage_profile to the existing
  forward.json contract. Normal forwards remain unprofiled.
- scripts/benchmark_m41_5_paired_profile.py runs 6 AB/BA
  alternating matched-host 32/64 unprofiled repetitions EACH
  in fresh subprocesses (12 baseline timings), then one separate
  profiled diagnostic forward per layout (2 more forwards).
  Verifies same checkpoint, seed, graph, lazy strategy and
  complete first-trial elementwise output parity; writes
  progress.json and summary.json with stage and layer breakdowns.
  Reuses previously prepared 32/64 partitions, no CSR rebuild.
- scripts/slurm/m41_5_257_paired_profile.slurm reserves
  Grace, 1 GPU, 4 CPUs, 4 hours, no explicit --mem. Runs
  Python syntax-compilation preflight, existing M41.3+M41.4
  numerical regressions and new M41.5 unit tests before GPU trials.
- tests/unit/test_streamed_dinat.py verifies optional profiling
  leaves numerical predictions unchanged on a small graph.
  tests/unit/test_m41_5_paired_profile.py checks AB/BA order,
  immutable 32/64 CSR mapping and profile metadata integrity.
- **Status: code prepared on GitHub, Grace job NOT YET RUN**.
  Do not report new CPU/GPU stage time shares or 32-vs-64
  performance statistics until the user's benchmark summary arrives.
  Instructions: docs/M41_5_PAIRED_PROFILE.md.


### M41.5 GH200 repeated pair benchmark and dominant metadata bottleneck (2026-10-15)

- User-provided summary(20261015-125017).json:
  **status=complete**, Grace host calypso-grace02; same full
  16,974,593-node graph, M37 checkpoint digest
  01cf4dd6e6199d8b086d5737e6399059f520f25e386c02f6ab4eb4e7cc5764e8,
  seed=5678. Six matched 32-vs-64 lazy trials each, AB/BA
  alternating order, plus one synchronized stage profile per layout.
- Measured unprofiled medians: **32 parts 108.92652 s,
  20.96698 GiB process peak RSS, 5.00052 GiB allocated GPU**;
  **64 parts 113.94136 s, 19.81638 GiB process peak RSS,
  2.54939 GiB allocated GPU**. All six paired trial
  differences favored 32; mean 32-minus-64 -5.29196 s,
  median speed advantage about 4.40%. Profiling changes
  execution synchronization; profile and benchmark timings
  must not be interchanged.
- Synchronized profiler diagnosed **partition_metadata_load /
  CPU CSR and displacement assembly** at 87.22078 s
  (78.57% of profiled 111.1940 s) for 32 parts, and
  91.96117 s (78.53% of profiled 117.2821 s) for 64.
  Sparse geometric attention only 6.88949 s (32) and
  6.562996 s (64); 32 one-hop vs two-hop attention
  2.2365 vs 4.6530 s. The metadata category includes
  CPU NPZ parsing, index casts, rectangular CSR creation,
  raw-coordinate displacement construction, and timing
  synchronization: NOT simply disk read bandwidth.
- Source diagnosis: lazy DiskPartitionCollection.__getitem__
  rebuilds *both* local and exact-two-hop attention plans
  on all 12 model passes (initial + ten alternating layers
  + final), despite only one edge family used per transformer
  layer and neither used for initial/final projections.
  This creates 384/768 materialized partition objects at
  32/64 parts respectively; stage_call counts include 12
  additional iterator exhaustion events.
  The bottleneck makes CPU metadata reuse / on-demand
  active-topology assembly the highest-priority M41.6 target.
- Numerical consistency: first saved 32 vs 64 full outputs,
  84,872,965 elements, max_abs 3.33786e-6,
  relative_L2 2.911468e-7, violations 0 at
  atol=rtol=2e-4; no 257^3 unpartitioned M37 reference.
- Caution: GPU allocated peaks from M41.5 increased compared
  with M41.4 (32: 4.41387->5.00052 GiB; 64:
  2.25521->2.54939 GiB). The optional stage-instrumented
  refactor held the staged GPU CSR topology in a local variable
  through the MLP, whereas the original staged CSR was
  constructed as a transient _owned_context argument.
  A small follow-up patch now releases staged_topology
  immediately after the attention context to restore the
  original lifetime. **This is a likely cause, not yet
  GH200-validated; require fresh memory/profile parity
  measurements before claiming recovered peaks.**
- Detailed results and next M41.6 optimization target:
  docs/M41_5_PAIRED_PROFILE.md. M41.5 test COMPLETE.


### M41.6 optimized lazy metadata loading + mmap A/B/C benchmark (code ready)

- Goal: remove the identified 78.5% synchronized forward time in
  M41.5 lazy partition metadata preparation while keeping EXACT
  original M37 graph edges, geometric offsets, weights, and
  layerwise Jacobi hidden-buffer synchronization.
- The existing M41.4 lazy full metadata reconstruction remains
  available as metadata_mode=baseline (default). New
  src/graph_attention/models/selective_disk_dinat.py implements
  selective NPZ stage materialization: only owner IDs for initial/
  final, and only one required local/exact-two-hop family per
  transformer block. The alternate mmap mode reads precompiled
  immutable .npy arrays for owned/read/CSR/displacement lazily,
  without globally preloading all partition metadata into RAM.
- For compiled mode, scripts/m41_6_compile_metadata.py generates
  per-partition CPU CSR and source-minus-target displacement ONCE,
  one physical partition at a time, from saved M41.4 NPZs;
  original CSR and partition files remain immutable.
  A completed cache is manifest-stamped, checks graph node/part
  count and source partition manifest SHA-256, refuses overwrite,
  and consumes additional scratch disk space.
- src/graph_attention/models/streamed_dinat.py dispatches a stage
  name to optimized providers while preserving legacy iteration,
  and _owned_context checks original CSR columns for empty
  attention and skips only verified identity edge permutation.
  No model parameters, attention edge definition, numerical
  schedule or mathematical attention formula changed.
- StreamedStageProfiler now adds separately accounted CPU
  metadata-detail timers for NPZ member extraction, index casts,
  CSR assembly, raw-coordinate geometry displacement, mmap array
  opening, and mmap CSR-wrapper creation. Parent stage timing is
  NOT double-counted. mmap's deferred page faults and synchronized
  CUDA timing overhead require careful interpretation.
- scripts/m41_4_generic_large.py adds explicit
  --metadata-mode baseline|selective|mmap and
  --metadata-cache-dir (required for mmap).
  Production Heun is deliberately restricted to the established
  baseline mode until the optimization is validated.
- tests/unit/test_m41_6_metadata.py compares the three modes
  on shuffled irregular hex meshes including optional self
  attention, validates full forward outputs at 2e-4, verifies
  normal CSR tensor version counters under inference_mode(),
  and tests stale mmap cache rejection and CLI plan guards.
- Grace stage 1: scripts/slurm/m41_6_257_metadata_prepare.slurm
  runs Python compile + M41.3/4/5/6 regression tests before
  compiling mmap cache files for ALREADY PREPARED 32 and 64
  partition layouts.
- Grace stage 2: scripts/slurm/m41_6_257_metadata_bench.slurm
  launches scripts/benchmark_m41_6_metadata.py:
  three clean-process UNPROFILED repeats for each 32/64 layout
  x baseline/selective/mmap loader (18 forwards), then six
  SEPARATE synchronized diagnostic forwards and full first-trial
  elementwise [16,974,593,5] checks. Same M37 checkpoint,
  graph, and input seed. Results in
  GraphAttention_runs/m41_6_257_metadata_benchmark/summary.json.
  Scripts request grace, 1 GPU, 4 CPUs, 4h, NO explicit --mem.
- **Status update 2026-10-16: 257^3 benchmark complete**, 18
  unprofiled and 6 diagnostic forwards (summary/progress uploaded).
  All six saved full-output comparisons passed atol=rtol=2e-4.
  Detailed performance and limitations are recorded below and in
  docs/M41_6_METADATA_OPTIMIZATION.md. Stage-1 pytest log was not
  included in uploaded artifacts.


### M41.6 measured full-resolution metadata optimization — 2026-10-16

- User-supplied summary(20261016-080737).json and progress.json:
  **status=complete** (both), exactly 18 unprofiled + 6
  synchronized diagnostic forwards, N=16,974,593 nodes, unchanged
  M37 best.pt checkpoint SHA-256
  01cf4dd6e6199d8b086d5737e6399059f520f25e386c02f6ab4eb4e7cc5764e8,
  seed=5678, 32/64 saved layouts and baseline/selective/mmap modes.
- Three-run forward median time at **32 parts**:
  baseline 112.6702 s, selective **60.6660 s**, mmap 61.7896 s.
  64 parts: baseline 119.7291 s, selective **63.9071 s**,
  mmap 59.6087 s. Selective achieves 46.16%/46.62%
  less wall time (~1.86x/1.87x) than respective baselines.
  These are new M41.6 measurements, not earlier M41.5 baselines.
- Mmap latency highly variable: at 32 partitions stddev
  13.125 s and range 47.358–73.563 s, versus selective
  stddev 3.202 s; at 64 stddev 16.582 s and range
  55.580–86.102 s, versus selective stddev 1.786 s.
  The 64 mmap **mean** 67.097 s is slower than selective
  mean 64.457 s despite mmap's better single median.
- CPU process peak RSS medians (GiB):
  32 baseline 21.0725, selective 20.0785, mmap 19.3442;
  64 baseline 19.8607, selective 19.2952, mmap 18.8331.
  GPU peak allocated identical across all modes within each
  layout: 4.67175 GiB (32) and 2.38414 GiB (64).
  GPU reserved 18.82227 GiB (32), 7.67969 GiB (64).
- Synchronized diagnostics show metadata load/assembly time
  32: **89.798 / 39.126 / 8.142** seconds
  baseline/selective/mmap. 64: **91.370 / 40.014 / 11.533**.
  Sparse attention roughly unchanged ~6.5-6.9 s.
  32 baseline CPU metadata substeps: CSR ~49.043 s,
  geometry ~16.998 s, NPZ ~16.516 s, indices ~6.205 s.
  32 selective: CSR ~19.384, geometry ~7.127,
  NPZ ~7.896, indices ~4.199. Selective avoids
  constructing the unused edge family and unneeded
  initial/final projection topology.
- Mmap has shifted costs: synchronized H2D topology/geometry
  time 11.301 s (32) / 11.411 s (64), compared with
  selective 0.324 s / 0.394 s. D2H owned-state readback
  also rises to 9.937 s (32) / 8.048 s (64)
  versus 3.801 s / 5.857 s selective. Suspect
  deferred page faults, but page-fault/I/O counters are
  absent. Mmap explicit metadata time is NOT total I/O.
- **Numerical parity**: six saved complete [16,974,593,5]
  outputs, 84,872,965 values each, compared to
  64-partition baseline. Maximum abs discrepancy <=
  3.337860107421875e-6, relative L2 ~2.91e-7,
  **zero tolerance violations** at atol=rtol=2e-4.
  This is partitioned numerical consistency, not
  unpartitioned M37 parity or proof of bitwise equality.
- **Host mismatch**: progress.json says initial host
  calypso-grace02; summary.json says finishing host
  calypso-grace01. The code preserves progress host
  but reports current host when creating the final summary.
  Resumption on a different allocation/host is plausible,
  and no per-trial host metadata is stored. Do NOT claim
  all three repeats within a mode ran on an identical host.
  This can confound mmap variance and cache comparisons.
- Practical low-latency **recommended mode: 32 selective**,
  60.666 s median at CPU peak 20.078 GiB and GPU allocated
  4.672 GiB. Low-HBM alternative: **64 selective**,
  63.907 s at CPU peak 19.295 GiB, GPU 2.384 GiB.
  Mmap remains experimental pending matched-host cache,
  page-fault and per-trial I/O measurements. The next
  computational optimization should reduce selective
  CPU CSR assembly or stabilize mmap file residency.
  No physics quality evaluation or M42 work performed.
  See docs/M41_6_METADATA_OPTIMIZATION.md.


### M43-B1 real full-graph mixed-resolution training memory gate (implementation)

- Context: stop M41 computational inference scalability optimization
  after M41.6. Begin Experiment B: train ONE unchanged M37 model across
  different 3D mesh resolutions before conditional super-resolution.
  No modification to separate M42 dataset preparation repository.
- User-performed archive inventory: 16 HIT_DNS_COMP simulations,
  1,647 snapshots; 65^3 300 snapshots at Re54,
  129^3 300 at Re94, 193^3 242 at Re070,
  257^3 784 at Re080/Re090/Re150, 513^3 21 at Re160.
- Immediate feasibility gate: real AVBP snapshots
  Re54/Ma0.3 (65^3) versus Re94/Ma0.3 (129^3),
  actual hexahedral local/exact-two-hop graph,
  Flow Matching time scale 1000, M37 h128/l10/h4,
  torch_sparse, same no-extra-self-loop policy.
  Each child performs two real single-GPU full-graph
  forward + backward + AdamW updates, separate process
  on one Grace allocation, batch size one.
- scripts/m43_b1_training_step.py: read real HDF5,
  build exact M37 graph, record topology build and transfer
  separately, execute real autograd updates and report
  CUDA allocated/reserved peak, CPU process RSS,
  per-step forward/backward/optimizer times, loss finiteness,
  host, Slurm ID, model size and graph edges.
- scripts/m43_b1_memory_gate.py: read-only HDF5
  metadata gate checking cells/node/5 field dimensions,
  pick middle sorted snapshot in a unique SOLUT directory;
  run independent fresh-process probes with incremental
  output, resumable signatures and exclusive lock.
  Saves caught CUDA OOM and other failures without
  starting a long training job. Overall nonzero exit
  unless BOTH resolutions finish.
- Probe uses one-snapshot diagnostic z-score and
  box-length coordinate normalization solely to prevent
  unrepresentative raw dimensional field amplitudes.
  These are NOT valid M6 train-only scaling values,
  and the memory test's losses must not be interpreted
  as scientific training. Actual mixed-run setup needs
  case-level physical references, grouped temporal splits
  and sample-balanced standardization.
- Slurm launcher scripts/slurm/m43_b1_mixed_resolution_memory_probe.slurm
  requests Grace one GPU, 4 CPUs, 4 hours, NO --mem;
  runs Python compile, focused small-HDF5 and model
  gradient regression tests, then both real probes.
- tests/unit/test_m43_b1_training_memory.py verifies
  small hexahedral dataset inspection, fail-closed
  snapshot ambiguity, safe preflight output, and
  CPU Flow Matching loss/backprop/AdamW via original M37
  small-model path.
- Details: docs/M43_B1_MULTIRES_TRAINING_MEMORY_GATE.md.
- **Status: implementation prepared on GitHub; no new
  Grace train-memory results or 65^3/129^3 fit claims yet.**


### M43-B1 actual single-GH200 full-graph training gate — 2026-10-19

- User-uploaded summary(20261019-091244).json from
  calypso-grace03, job 471112, git 6558dc3a1ac686e2957ef5625fa67889f0376589.
  Status not_all_passed; M37 h128/l10/h4 torch_sparse,
  3,051,845 parameters, FP32, five conservative fields.
- Re54/Ma0.3, 65^3 (274,625 nodes, 1,622,400
  one-hop / 4,791,930 exact-two-hop directed edges):
  completed **2/2 real full-graph Flow Matching AdamW
  steps**, wall time step1 3.083 s and step2 2.580 s.
  Second step forward 0.149 s, backward 2.429 s,
  optimizer 0.0015 s; GPU PyTorch peak allocated
  **41.41574 GiB**, reserved **43.03125 GiB**,
  CPU process peak RSS **1.88965 GiB**, graph
  construction 4.8633 s. Two diagnostic FM losses
  2.00077 and 1.99521 are NOT physically comparable
  or train/validation results (single-snapshot z-score).
- Re94/Ma0.3, 129^3 (2,146,689 nodes, 12,780,288
  one-hop / 38,042,874 exact-two-hop directed edges):
  HDF5 loading **passed** (2.53 s); complete CPU graph
  construction **passed** (39.13 s, RSS peak 7.795 GiB);
  model initialization and H2D **passed**.
  First FP32 model forward **CUDA OOM**, 0/2 steps,
  while requesting another 4.10 GiB. GPU device total
  95 GiB HBM, measured max PyTorch allocated **89.32964
  GiB** and reserved **91.93164 GiB** before failure.
  These are failed-run peaks, NOT successful-step memory
  estimates. No block-level bottleneck attribution yet.
- B1 outcome: one unchanged M37 model can train on
  full 65^3 with batch=1; full 129^3 does not fit
  on one Grace GH200 under current eager autograd path.
  Gradient accumulation and M41.6 no-grad streaming
  do not solve a batch-one training forward OOM.
  torch_sparse backend currently requires float32,
  so BF16 is not a drop-in alternative.
- Next proposed narrow gate, *not yet implemented*:
  non-invasive per-block forward memory instrumentation
  plus optional non-reentrant DiT activation checkpointing;
  small-mesh output AND gradient parity; repeat
  65/129^3 actual optimizer steps. If that does not fit,
  consider exact receptive-field halo cropped training.
  No long mixed-resolution run should be launched until
  training-memory viability and case-level scientific
  preprocessing contracts are established.
- Extended outcome and limitations:
  docs/M43_B1_MULTIRES_TRAINING_MEMORY_GATE.md.


### M43-B1b optional M37 activation checkpointing comparison (source ready)

- Trigger: actual M43-B1 2026-10-19 single Grace measurement:
  Re54/Ma0.3 65^3 two train steps passed at 41.416 GiB
  peak PyTorch GPU allocated, 2.58 s warmed step; Re94/Ma0.3
  129^3 first forward failed CUDA OOM, 89.330 GiB observed
  peak before requesting another 4.10 GiB. GPU CUDA HBM
  visible capacity 95.00 GiB; CPU graph construction passed
  at both resolutions. See docs/M43_B1_MULTIRES_TRAINING_MEMORY_GATE.md.
- Implementation: src/graph_attention/models/dinat_dit.py
  now has opt-in activation_checkpointing boolean, DEFAULT
  false. Each existing DiT block uses non-reentrant
  torch.utils.checkpoint.checkpoint with preserve_rng_state,
  passed hidden, time-condition embedding and geometric
  displacement tensors. Its Python callable freezes the
  correct layer, topology and batch assignment for backward
  recomputation. Does not checkpoint in eval/no-grad.
  No extra trainable parameters or change in M37 mathematics.
  Existing pretrained M37 state_dict stays compatible.
- Config and model factory expose optional
  model.activation_checkpointing=true for DiNAT-DiT
  only; other model families remain unchanged.
- Optional after-block memory observer runs once per
  original forward block; reports synchronized live
  and global peak PyTorch GPU allocated/reserved memory
  to an incremental JSON record, including partial
  forward traces if later blocks hit CUDA OOM.
- tests/unit/test_m43_b1b_checkpointing.py validates
  baseline versus checkpointed outputs, complete parameter
  and input/coordinate/time gradients, two matching AdamW
  optimizer updates, dropout RNG preservation, observer
  not rerun on backward recomputation, and eval/no-grad
  bypass. Cases span scatter and torch_sparse attention
  and none/local/both self-edge settings.
- scripts/m43_b1_training_step.py updated to accept
  --activation-checkpointing and --profile-blocks
  without altering default M43-B1 execution.
- scripts/m43_b1b_checkpoint_gate.py runs four fresh
  GPU subprocesses on ONE Grace allocation in order:
  65 baseline, 65 checkpointed, 129 baseline,
  129 checkpointed. All use the same real mid-series
  HDF5 snapshots, seed, h128/l10/h4 M37 setup,
  FP32, batch size one and two complete AdamW
  updates attempted per mode/resolution. The 129
  baseline CUDA OOM is an accepted reference outcome
  but does not prevent attempting 129 checkpointed.
  Small-graph parity is the primary numerical check;
  65 losses receive additional atol=rtol=2e-4 check.
- Grace launch via
  scripts/slurm/m43_b1b_activation_checkpointing.slurm:
  Grace one GPU, four CPUs, four hours, NO explicit
  --mem, clean checkout, PyCompile, focused pytest,
  then four process comparisons. Results under
  GraphAttention_runs/m43_b1b_activation_checkpoint_gate/
  with summary.json and per-case/per-mode report.json
  and process.log; safe resumability and exclusive lock.
- Main goal: establish actual complete forward/backward
  memory and timing for checkpointed 129^3; do NOT
  launch 600-snapshot mixed-resolution training yet.
  No code changes to M42/dnstoles, physics equations,
  filtering/conditioning or SGS closure.
- Documentation docs/M43_B1B_ACTIVATION_CHECKPOINTING.md.
  **Status: implementation and new regression tests
  prepared, not yet executed on Grace. No 129^3
  checkpointed fit or speed claims until job results.**


### M43-B1b actual Grace activation checkpointing result — 2026-10-19

- Source user-uploaded summary(20261019-095457).json,
  status checkpoint_passed; host calypso-grace04,
  Slurm job 471143, git b1615f7a1a31bbd7c28e1b817f63c663c94f30e3.
  M37 DiNAT-DiT h128/l10/h4, FP32 torch_sparse,
  3,051,845 parameters, one sample per step.
- Re54/Ma0.3 65^3, baseline 2/2 optimizer steps,
  peak GPU allocated 41.41574 GiB, step-2 2.58769 s;
  checkpointed 2/2 steps, peak 6.87797 GiB, step-2
  2.72529 s. **83.39% less allocated GPU peak** for
  **5.32% longer diagnostic warm training step**.
  Both step losses EXACTLY matched baseline:
  2.0007710456848145 and 1.9952092170715332.
- Re94/Ma0.3 129^3, baseline failed during first forward
  after finishing block 2 at 68.64 GiB live allocated;
  failed-run peak 89.32964 GiB allocated, no AdamW step.
  Checkpointed COMPLETED **2/2 real full-graph AdamW
  steps** at 53.16558 GiB peak PyTorch allocated,
  58.296875 GiB reserved. Warm second step:
  forward 1.20439 s, backward 20.06284 s,
  optimizer 0.00169 s, total 21.26953 s.
  Backward/recomputation dominated (~94% of step).
- At checkpointed 129^3, post-block live allocated
  was 7.60 GiB after block 1 and 16.82 GiB after
  block 10; full-step GPU peak is higher (53.17 GiB).
  Training-memory feasibility now established on a
  single 95 GiB CUDA HBM Grace allocation for both
  selected resolutions. No long training yet.
- Immediate next objective: a controlled experiment B
  across the six Re54/Re94 cases (600 snapshots),
  with case reference scales, train-only statistical
  normalization, trajectory-aware splits, shared
  checkpointed M37 weights and per-resolution metrics.
  Re and resolution are confounded in available cases.
  Do not treat the per-snapshot diagnostic z-score or
  two-step losses as scientific training metrics.
- Extended measurements, trace and caveats:
  docs/M43_B1B_ACTIVATION_CHECKPOINTING.md.


### M43 Experiment B six-case mixed-resolution M37 training implementation

- Preceding real-GH200 gate M43-B1b checkpointed
  full-graph 129^3 training completed 2/2 true AdamW
  steps at 53.166 GiB allocated peak on a 95 GiB
  device (job 471143); 65^3 checkpointed peak
  6.878 GiB. Memory feasibility is established,
  but no scientific long six-case training yet.
- src/graph_attention/data/multicase_avbp.py:
  explicit HIT_DNS_COMP six physical cases, 3 at
  65^3 (Re54) and 3 at 129^3 (Re94), 100 snapshots
  each; individual MESH/mesh.mesh.h5 and exactly
  one SOLUT or RUN/SOLUT directory; inspect HDF5
  schema without eager data load; sample IDs combine
  case path and snapshot file stem. Exposes per-case
  indices, case ID, resolution and provenance files.
- Physical references: NO guessed rho_ref/U_ref/L_ref.
  Scientific smoke/train modes demand six explicitly
  audited M3.3 case YAMLs with exact case identity,
  coherent reference scheme, explicit required
  scales, units and provenance. Preflight mode does
  not require YAML values and reveals case_info.json
  and RUN/run.params paths. Do not reuse unrelated
  HIT_LES_FORCED reference numeric constants.
- src/graph_attention/data/multicase_split.py:
  case-stratified chronological filename split,
  with index-space embargo on both sides of both
  split boundaries and no cross-split sample IDs.
  With 100 snapshots per case, train/val/test
  fractions 0.70/0.15/0.15 and embargo=2 yield
  68 train + 11 validation + 13 test + 8 excluded
  snapshots per case, totals 408/66/78/48.
  A time-index gap is NOT evidence of physical
  decorrelation without turnover-time audit.
- scripts/train_m43_b_multires.py:
  safe inspect, six-case one-step smoke and explicit
  full scientific train modes. Uses existing M3.3
  per-case physical nondimensionalization, M6
  train-only equal-sample statistical scaling,
  task-owned straight-path Flow Matching,
  M37 10-layer 128-wide 4-head geometric
  DiNAT-DiT with torch_sparse FP32, and new opt-in
  activation checkpointing enabled. No architecture
  change or conditional SR loss.
- Six-way deterministic sample-order interleave
  across cases alternates 65^3/129^3. Microbatch
  size one physical graph, gradients accumulated
  from one of each six cases and divided by six
  before each AdamW step; large host microbatches
  are processed sequentially (not buffered together).
  Separate validation MSE by physical case and by
  mesh resolution; deterministic sample-ID keyed
  validation noise, and test only at best-val model.
- Artifacts: signed source snapshot/mesh manifest
  and reference file hashes, split.json, inspected
  case provenance inventory, frozen reference YAML
  copies and standardizers.pt, best.pt/last.pt,
  history.csv/json and summary.json. Epoch-end
  atomic model checkpoints and manifest-verified
  resume without train/validation leakage.
- tests/unit/test_m43_b_multires.py builds six
  synthetic HDF5 physical cases at two toy
  resolutions, tests metadata-only loading,
  fail-closed reference enforcement, disjoint
  time-buffered split, stable interleaving,
  train-only scaler and a shared train optimizer
  step plus six-case validation on CPU.
- Grace scripts: scripts/slurm/m43_b_multires_inspect_smoke.slurm
  is safe inspect by default, supports explicit
  M43_B_MODE=smoke only after physical refs;
  scripts/slurm/m43_b_multires_train.slurm requires
  M43_B_CONFIRM_LONG_TRAIN=YES and all audited
  case refs before any 16-hour job. One Grace
  GH200 GPU, four CPUs, no explicit --mem cap.
- Re54 vs Re94 *confounds Reynolds and resolution*.
  AVBP SOLUTBOUND periodic graph mapping remains
  outside existing M37 attention topology.
  No claim of scale-only generalization, SGS
  accuracy, conditional SR or trained model until
  real smoke/long-run results are returned.
- Documentation docs/M43_B_MIXED_RESOLUTION_TRAINING.md.
  **Status: source, synthetic tests and launchers
  prepared; real archive metadata/reference audit
  and Grace smoke results still pending.**


### M43-B follow-up audit — numeric time order, checkpoint round-trip and timings (2026-10-19)

- Preserved the pre-existing Experiment B implementation, M37 attention math, and M6 statistics.
- The six-case dataset now orders solution files by numerical timestep suffix and rejects missing/duplicate counters and inconsistent prefixes; accepts HDF5 [N,1] fields/coordinates consistent with the original AVBP reader.
- Temporally blocked splits verify strictly increasing numeric snapshot counters rather than only lexicographical ordering. Physical times, source-realization overlap, and turnover-time decorrelation still require the archive metadata audit; no scientific independence claim is made.
- The one-update Grace smoke path now exercises the common checkpoint restoration routine, including model, AdamW state and Flow Matching generator. A synthetic optimizer/RNG round-trip and signature mismatch test was added.
- Training history and summary now report synchronized forward/backward time by resolution, wall time per optimizer step and physical samples/s in addition to the existing MSE and CUDA peak metrics. CUDA timing synchronization has diagnostic overhead.
- No GPU smoke run or actual scientific training is claimed by this source-only change.


## M46 — all-snapshot HIT similarity (implementation; real-volume validation pending)

| Concept | Type | Specification | Implementation | Validation | Evidence status |
|---|---|---|---|---|---|
| Archive/pilot source inventory, archive-first collision resolution, all snapshots | Project data policy | \`docs/M46_HIT_ALL_SNAPSHOT_SIMILARITY.md\` | \`scripts/m46_hit_similarity.py:inventory\` | \`tests/unit/test_m46_hit_similarity.py\` (synthetic duplicate case) | Implemented; 32-case Calypso inventory pending |
| M3.3-scaled conservative moments on unique periodic grid | Project adaptation of M3.3 and streaming moments | \`docs/M46_HIT_ALL_SNAPSHOT_SIMILARITY.md\`, \`docs/M3_3_NONDIMENSIONALIZATION.md\` | \`scripts/m46_hit_similarity.py:_mesh_index,_analyze_sample,Moments\` | Unit test for node renumbering, numerical moments and small analytic field | Synthetic validated; Calypso unvalidated |
| Fourier kinetic energy and solenoidal/dilatational Helmholtz split | Established Fourier projection, project shell convention | \`docs/M46_HIT_ALL_SNAPSHOT_SIMILARITY.md\` | \`scripts/m46_hit_similarity.py:_spectral\` | Analytic solenoidal/longitudinal sine fields, Parseval | Synthetic validated; 320^3 performance unvalidated |
| Per-case normalized approximate Wasserstein-1 | Project statistical comparison estimator | \`docs/M46_HIT_ALL_SNAPSHOT_SIMILARITY.md\` | \`scripts/m46_hit_similarity.py:_combine\` | Code inspection + synthetic suite; real comparator validation pending | 1024-quantile estimator, not full-field exact W1 |


## M48.4b — teacher-only case-resolved CEDAR normalization audit (2026-11-18)

| Concept | Classification | Scientific definition | Implementation | Tests | Evidence status |
|---|---|---|---|---|---|
| Same full-domain CEDAR residual for diagnostics | Project adaptation / diagnostic | `docs/M48_4_NORMALIZATION_AUDIT.md`: `R=Uf-PUc`, `CR=0`; no patch-local CEDAR | `graph_attention.data.ms_sr_adapter.load_ms_sr_pair`, `graph_attention.data.ms_sr_normalization_audit` | `tests/unit/test_m48_ms_sr.py`, `tests/unit/test_m48_ms_sr_normalization_audit.py` | Real global CEDAR identities qualified by M48.3 job 510080; 44-source audit not yet Calypso-validated |
| Case, ReT-group and pooled normalization moments | Numerical diagnostic, no scaler change | Equal independent-teacher-snapshot mean, population variance and residual RMS, with no residual mean subtraction | `src/graph_attention/data/ms_sr_normalization_audit.py`, `scripts/m48_normalization_audit.py` | Synthetic unequal-grid and unequal-snapshot-count reference, pooled-vs-M48.4a agreement, role/provenance leakage tests | Implemented; real teacher-wide audit pending |
| Case-to-pooled scale and mean offsets | Observational regime-comparison diagnostic | Per-channel coarse mean shift divided by pooled std; case coarse std / pooled std; case residual RMS / pooled RMS; measured residual mean / RMS | `scripts/m48_normalization_audit.py` and CSV/JSON outputs | Synthetic case comparison tests and role exclusion | No scientific acceptability threshold; conclusions await full 44-source output |

The M48.4a two-source training gate completed on Calypso job 510111 with finite losses,
nonzero gradients and conserved global-noise nullspace. This audit does not
retrain either model or modify its normalization.


## M48.4b — frozen all-teacher scaling and matched static/dynamic training (2026-11-18)

| Concept | Classification | Scientific definition | Implementation | Tests | Evidence status |
|---|---|---|---|---|---|
| Frozen 44-source CEDAR scaling | Numerically meaningful preprocessing | \`docs/M48_4B_FROZEN_TRAIN.md\`, \`docs/NUMERICAL_CONVENTIONS.md\` M48.4b; one equal weight per teacher snapshot, pooled component mean/std and residual RMS, no residual centering | \`configs/m48/teacher_44_w1p25_l1_q4_q8.json\`, \`scripts/m48_4b_frozen_train.py\`; original \`ms_sr_training.checked_normalization\` | \`tests/unit/test_m48_4b_frozen_train.py\` (source hash/role and statistic gates) | Teacher 44-source audit observed job 510184; new scaler-loader training code awaits Calypso |
| Matched static/dynamic training | Project architecture ablation, not capacity-matched | Same teacher source order, patch/core, FM time, global CEDAR-projected noise seed, loss, optimizer; separate model modes have unequal parameter and receptive-field budgets | \`scripts/m48_4b_frozen_train.py\`, \`scripts/slurm/m48_4b_frozen_train.slurm\` and reuse of \`scripts/m48_ms_sr_train._one_step\` | Frozen normalization, schedule, deterministic draws, checkpoint resume and two-mode synthetic tests | Implementation prepared; no real 44-source optimizer trajectory or quality conclusion yet |
| Source-owned sampled patch loss and checkpoint resume | Training methodology / software correctness | One equal patch count per source each epoch; per-owned-node MSE; step-seeded global noise; atomic model/optimizer/RNG checkpoint and strict experiment signature | \`scripts/m48_4b_frozen_train.py\` | \`tests/unit/test_m48_4b_frozen_train.py\` | Synthetic properties prepared; GPU resource and timing target qualification pending |

Validation, projected full-domain Heun sampling and CFD turbulence spectra
are outside this step; no new science claim is made from training losses alone.


## M48.4c — configuration-C exact halos and statistical packed GPU microbatches (2026-11-18)

| Mechanism | Classification | Mathematics/reference | Implementation | Tests | Evidence |
|---|---|---|---|---|---|
| Size-12 periodic owned cube with exact stage-specific dependency closure | Existing M45/M48 geometry applied to a larger patch | M45 attention trilinear priors and M48.3 target-driven backward closure; no patch CEDAR | `two_scale_targeted.build_targeted_two_scale_patch`, `scripts/m48_4c_patch_batch.py:preflight_halos` | Existing `tests/unit/test_m48_ms_sr.py` exact full-graph output/gradient tests; new `tests/unit/test_m48_4c_patch_batch.py` seam and dual-grid tests | Exact small-grid algebra established; 12^3 Grace read-set/throughput pending |
| Independent projected FM noise per owned patch | Unchanged physics applied to new patch sampler | `X0=(I-PC)eps` on complete fine lattice, `C X0=0`, `X1=R/sigma_R` | `scripts/m48_4c_patch_batch.py:make_patch` reuses same CEDAR interface and fixed 44-teacher scaler | `tests/unit/test_m48_4c_patch_batch.py` synthetic CEDAR and source independence | CPU synthetic numerical checks prepared; Grace real CEDAR probe pending |
| Packed disjoint fine/coarse graph microbatches | Computational adaptation | Edge offsets and per-graph conditioning preserve separate-graph output/gradient; patch losses averaged with equal sample weight | `scripts/m48_4c_patch_batch.py:pack_patches,packed_loss,accumulated_batch_step` | `tests/unit/test_m48_4c_patch_batch.py` static/dynamic packed-vs-separate output/gradient, m=1,2,4 optimizer parity | Prepared, not cluster validated |
| Matched two-grid teacher GPU benchmark and resumable full-training schedule | Training instrumentation | 16 patches per teacher snapshot/epoch, effective B=4, 44 balanced teacher sources; probe two 48^3/80^3 representatives has distinct fingerprint | `scripts/m48_4b_frozen_train.py`, `scripts/slurm/m48_4c_sampling_benchmark.slurm` | `tests/unit/test_m48_4b_frozen_train.py` cross-grid resume and schedule seal | Benchmark pending; no scientific model-quality claim |

The M48.4c benchmark is single-GPU and compares GPU graph
microbatches 1/2/4 with the **same effective four-patch optimizer
objective**. No DDP or full-lattice Heun generation is introduced.
See `docs/M48_4C_SAMPLING_GPU_BENCHMARK.md`.


## M48.4e — Phase A exact-halo GPU capacity measurement (2026-11-19)

| Item | Classification | Implementation | Qualification | Scientific limitation |
|---|---|---|---|---|
| Frozen 44-teacher grid provenance and manifest-only access | Metadata validation | `scripts/m48_4e_gpu_capacity.py:authentic_teacher_grids` | `tests/unit/test_m48_4e_gpu_capacity.py` | Real HDF5 fields not opened in Phase A |
| Repeated disjoint exact periodic graph geometry | Computational benchmark | `build_geometry`, `pack_repeated_geometry`, `verify_packed_graph` | Unit cross-graph edge checks; parity against M48.4c packing where installed; existing M48 targeted-vs-full tests | One seam-crossing geometry replicated; randomized spatial origins postponed |
| Static/dynamic model forward/backward and AdamW performance | GPU engineering | `_gpu_trial`, isolated subprocess CUDA worker, network width/depth parameters | CPU unit tests + Grace GPU job pending | Synthetic data; no CEDAR nor physical training outcome |
| Safe capacity selection for 48^3/80^3 and 12^3..24^3 patches | GPU efficiency | `run_sweep`, `scripts/slurm/m48_4e_gpu_capacity.slurm` | Isolated OOM trials, memory-headroom gate, atomic per-trial JSON/CSV receipts | Not an optimizer batch-size or patch-size scientific recommendation |

Status: **locally syntax-checked and nine CPU tests passed, one real-repo
parity test skipped in standalone container; GPU Calypso evidence pending**.
No training was started. Documented in
`docs/M48_4E_GPU_CAPACITY_PHASE_A.md`.


## M48.4e A1 — Depth-dependent halo geometry audit (2026-11-19)

| Scope | Code / evidence | Qualification status |
|---|---|---|
| Exact M48 static/dynamic geometry with depth 2/4/6/8, owned cores 12/16/20/24, two periods-compatible grid families, seam and interior origins | `scripts/m48_4e_a1_halo_geometry.py` calls the unchanged production `build_targeted_two_scale_patch` through the shared `scripts/m48_4e_gpu_capacity.py:build_geometry` wrapper | Local Python tests passed; real Calypso geometry sweep pending |
| Teacher-only provenance and physical-period handling | Existing `authentic_teacher_grids`, manifest SHA and 44-teacher frozen normalization selection | Existing metadata qualification reused; no CFD fields opened |
| Read-node/edge support, read amplification, idealized full-coverage layer-work proxies | `geometry_metrics` and `summarize` with exact read/edge sets and analytic full Cartesian reference degrees 6/18, r=2 cross support 27/8 | Comparison metrics only; do not interpret as measured GPU wall-time acceleration |
| CPU-only per-trial memory and time boundaries with fail-closed receipts | `scripts/slurm/m48_4e_a1_halo_geometry.slurm`, worker subprocesses, `summary.json` / `trials.csv` | CPU unit tests passed; cluster job pending |

No model, CEDAR projection, physical training data, or normalization was changed.
Full method and launch contract: `docs/M48_4E_A1_DEPTH_HALO_GEOMETRY.md`.


## M48.4e A2 — Matched full-field versus exact-halo complete tiling (2026-11-19)

| Scope | Implementation | Status / gate |
|---|---|---|
| Exact global two-scale graph | scripts/m48_4e_a2_full_vs_tiled.py full_geometry reuses the production builder with all fine nodes owned (zero closure) | Full periodic graph support/cardinality checks |
| Complete periodic owned tiling | tile_origins and verify_ownership | Only exact divisors; every fine global ID owned exactly once |
| Identical model/inputs/loss/optimizer | make_global_inputs and gpu_step | One global FM time and deterministic synthetic field; same depth/weights; global loss; one gradient clipping and AdamW |
| Prediction and gradient parity | compare_verification | First pre-update output+gradient gate required before comparing speed; numerical mismatch is PARITY_FAILED |
| Memory and throughput | Isolated workers, scripts/slurm/m48_4e_a2_full_vs_tiled.slurm | GPU wall/CUDA times, allocated/reserved memory, CPU graph build and H2D separately |
| Frozen teacher provenance | authentic_teacher_grids | Metadata-only 44 teacher selection; no DNS fields or CEDAR |
| Regression tests | tests/unit/test_m48_4e_a2_full_vs_tiled.py | 6 local controls passed, 2 full-repo numerical CPU tests skipped locally, GPU Calypso evidence pending |

Measured computational comparison under a shared synthetic global FM process; not a convergence result or production independent-patch FM data-loader benchmark. See docs/M48_4E_A2_FULL_VS_TILED.md.


## M48.4e A2.1 / A2.2 — Nonzero attention parity and 80^3 bound (2026-11-19)

| Qualification | Implementation | Status / limitations |
|---|---|---|
| Nontrivial cross-scale/full-vs-patch predictions, gradients, and post-update agreement | scripts/m48_4e_a2_full_vs_tiled.py activation and compare_verification | Benchmark-only nonzero decoder and adaLN gates, two pre-update checks (second after AdamW), attention/cross-scale gradient activity. CPU local: 11 tests passed, 2 full-repo numerical integration tests skipped. GPU Calypso tests pending |
| Evidence gate before scaling | validate_48_parity_gate | 80^3 requires matching 48^3 PASS with same commit, depth, width, heads, teacher provenance, and both active steps |
| 80^3 exact-coverage benchmark | make_geometries and GPU worker residency | 64 p20^3 owned tiles cover 80^3. Host graph bytes capped incrementally; 80^3 tile graphs streamed CPU->GPU, H2D time included in update. Failure budget is UNQUALIFIED, not fabricated comparison |
| Reproducibility | scripts/slurm/m48_4e_a2_full_vs_tiled.slurm | Fail closed on unexpected worker failure or parity mismatch. No CEDAR, no real DNS fields or scientific model training |

Status: implementation committed; full-repo/GH200 numerical and capacity qualification pending. See docs/M48_4E_A2_FULL_VS_TILED.md.


### M49 explicit blocked HIT split

- Specification: M49 blocked temporal HIT_LES_FORCED comparison in
  `docs/SCIENTIFIC_SPEC.md`.
- Membership: `configs/splits/m49_hit_les_forced_blocked50.json` (exact audited IDs,
  including both buffers).
- Implementation: `load_explicit_split_manifest` in
  `src/graph_attention/data/splits.py`, opt-in `generative.split_manifest_file`
  in `scripts/train_generative.py`; existing grouped-random default is unchanged.
- Validation: `tests/unit/test_m49_explicit_split.py`; target-cluster
  training/restart validation pending.
- Classification: experimental data selection / anti-leakage convention, not an
  independence guarantee or change to the generative objective.

### M49 validation generation at checkpoints
- Specification: M49 checkpoint generation diagnostics in SCIENTIFIC_SPEC.
- Implementation: scripts/generate_generative.py (reference_split),
  scripts/evaluate_m49_generation.py, reused M47 metrics and spectra.
- Validation: tests/unit/test_m49_generation_split.py; cluster execution pending.

### M49 archived LES format qualification
- Inventory 518529: 93,007 HDF5 data_* files, split by train/val and three
  case directories; archive HDF schema still unqualified.
- Implementation: scripts/qualify_m49_hit_archive.py with explicit named
  primitive candidate paths, representative time coverage, raw schema
  and original setup preservation, ideal-gas EOS and exploratory Mach/
  box Reynolds diagnostics; no inference from anonymous array shape,
  arbitrary expression execution, data mutation or training integration.
- Validation: tests/unit/test_m49_archive_qualification.py and target
  audit results required. Physical units, vector/spatial axis semantics,
  stationarity, independence and full deduplication remain open.

### M49.2 endpoint reduction
- Specification: M49.2 endpoint-reduction ablation in SCIENTIFIC_SPEC.
- Implementation: data/periodic_endpoints.py, opt-in AVBP directory policy,
  scripts/slurm/m49_dinat_unique_train.slurm.
- Tests: tests/unit/test_m49_periodic_endpoints.py (roundtrip, arbitrary node
  order, induced native graph, invalid endpoint and grid rejection).
- Target execution and physical accuracy not yet measured.

### M49.1 / M49.2 controlled generation
- Implementation: evaluate_m49_generation.py (step parameter, lift to native
  storage, optional boundary diagnostics), compare_m49_sampling.py,
  m49_sampling_study.slurm, m49_dinat_unique_eval.slurm.
- Existing M47.9B periodic face and divergence localization metrics reused.
- Tests: test_m49_sampling_convergence.py, test_m49_periodic_endpoints.py.
- Separate output directories; validation references only. Target execution pending.

### M49.3 relative-only 3-D ablation
- Reuse the existing DiNAT absolute-embedding switch and matched model factory.
- Implementation: scripts/slurm/m49_dinat_relative_train.slurm (shared launcher
  arm dinat_relative), scripts/slurm/m49_dinat_relative_eval.slurm.
- Test: tests/unit/test_m49_relative_only.py (identical parameter initialization,
  absolute projection bypass, retained geometric attention, unused projection
  gradients). The test uses scatter on a small CPU graph; target FP32/Triton
  training and population metrics remain to be measured.
- Compare existing M49 endpoint-inclusive baseline; no change to original run.

### M49.5A periodic source
- Implementation: FlowMatchingTask.sample_standardized optional initial_source_index
  and step_observer; generate_generative diagnostic callback; diagnose_m49_periodic_noise.py.
- Launcher: m49_periodic_noise.slurm; validation only; separate job-tagged outputs.
- Tests: test_m49_periodic_noise.py and test_flow_matching_generation.py.
- No target result yet.

### M49.4 exact-hop scheduling
- Geometry: geometry/connectivity.py (exact_three_hop_edge_index),
  geometry/attention.py, configs/geometry/dinat_exact3.yaml.
- Model: dinat_dit.py and model_factory.py; historical default (1,2).
- Tests: test_m49_exact_three_hop.py, test_m49_hop_schedule.py,
  existing geometry_dilated and dinat_dit tests.
- Nondefault schedules are not qualified for partitioned/streamed execution.
- Target throughput and generated physical accuracy pending.

### M49.4C/D depth benchmark and training
- Real HIT benchmark: scripts/benchmark_m49_depth.py; uses original training
  scalers and first 16 frozen train IDs only. Two warm-up and three timed
  accumulated optimizer updates, plus production validation-mode forward.
- Launchers: m49_depth_benchmark.slurm, m49_depth_train.slurm,
  m49_depth_eval.slurm. Benchmark selects the fastest measured configuration
  with allocated <=85% and reserved <=90% of GPU memory. No safe selection
  means no training. The selected report and current runtime/revision must agree.
- Variants: 10x12 reference, 9x123, 8x123, 20x12, 15x123; all original
  endpoint-inclusive mesh, absolute embedding enabled, FP32, effective batch
  16, frozen blocked split. Receptive-field comparisons use same epoch/update
  budget and measured wall time. First stage 250 epochs; continue to 500/1000.
- Tests: test_m49_depth_benchmark.py plus topology/schedule regressions.
- Timings exclude full data-loader/worker overhead; short benchmark is a
  memory qualification, not a guaranteed long-run peak or scientific result.
  Changing computational microbatch size changes stochastic execution;
  report it and run a matched baseline control where needed.
- Partitioned execution guards reject nondefault hop schedules.
- Target execution and physical evaluation pending.

### M49.4E effective receptive-field audit
- Definition: M49.4E in SCIENTIFIC_SPEC.
- Numerical core: src/graph_attention/evaluation/receptive_field.py.
- Runner: scripts/analyze_m49_receptive_field.py; launcher:
  scripts/slurm/m49_receptive_field.slurm (1h per checkpoint, Grace).
- Reports: summary.json with artifact hashes/provenance/individual radii,
  radial_sensitivity.csv (sum/mean/fraction/cumulative and momentum
  coupling), channel_coupling.csv (25 ordered channel-pair shell sums),
  sensitivity_maps.pt (squared Frobenius maps in native ordering).
- Tests: tests/unit/test_m49_receptive_field.py. Local CPU checks on the
  exact committed numerical helper (blob bbdd1c15dcacdb0c495b724565609df3ad0982ca)
  passed analytic two-channel Jacobian and repeated VJPs, shell sums/radii,
  channel coupling, zero total, and open graph qualification/renumbering.
  The real DiNAT regression, complete checkpoint runner and FP32 Triton
  VJPs are not yet executed on target hardware.
- No claim of measured effective receptive-field size or training changes.

### M49.4E channel-name qualification fix
- Calypso array 519682: all three tasks passed the four prior regression
  tests, then stopped before the first VJP at the channel-name guard.
- The ERF runner had compared task-qualified field.component names against
  the short population-metrics labels. Use the exact AVBP task contract:
  rho.value, rhou.x, rhov.y, rhow.z, rhoE.value; retain strict order checking.
- Added regression against AVBP_FIELD_CATALOG and the actual task
  concatenation routine. No change to the derivatives, weights, training
  or noise. New target execution pending; previous jobs produced no ERF
  measurements.


### M49.6 periodic quotient mesh and model
- Data: periodic_endpoints.py / AVBPDirectoryHDF5Dataset opt-in policy;
  all native hex cells remapped, exact duplicate field equality enforced.
- Geometry: existing hex connectivity and exact-hop construction;
  data_pipeline.py validates the generated axial torus once per cached mesh.
- Task: regression.py converts original box length using coordinate scale;
  train_generative.py and flow_matching.py pass identical model units.
- DiNAT: original relative minimum-image geometry; absolute projection
  bypassed and its unused bbox normalization skipped.
- Evaluation: evaluate_m49_generation.py accepts both unique-node policies,
  records topology, and lifts only for like-for-like physical diagnostics.
- Qualification: test_m49_periodic_endpoints.py includes quotient edge and
  cell equivalence, exact 1/2/3-hop shell counts and displacements,
  nontrivial relative-only cyclic translation and renumbering equivariance,
  packed vs individual predictions and Heun states, finite gradients,
  and real native HIT geometry on one training snapshot. CPU scatter and
  CUDA Triton small-model checks (FP32 tolerance) run before training;
  real-data geometry qualification is opt-in via launcher.
- Launchers: m49_dinat_periodic_train.slurm, m49_dinat_periodic_eval.slurm.
  Same frozen training settings as relative-only except graph and scalers;
  first stage 1000 epochs, max 12 h, strict resume. 180 unpaired validation
  samples per checkpoint, Heun 50 and seed 5678.
- No target test or training results claimed at implementation time.


### M49.6 CUDA forward consistency investigation (job 519737)
- On fea94731, real native HIT mesh preflight passed (32768 nodes,
  L*=0.9999999999999669, degrees 6/18/38), CPU scatter equivariance passed,
  and 11 of 12 tests passed. CUDA Triton training/sampling forward comparison
  failed: 760/2560 values outside rtol=1e-4, atol=3e-5; max abs 8.944869e-4.
  No training started. Read-only CUDA compat warnings were not the failure.
- The two wrappers appear to pass the same arguments. The mismatch does not
  establish the cause, including whether cuSPARSE SDDMM, other CUDA
  reductions, dense ops or numerical settings are responsible.
- Add exact model-call argument comparison, repeated forwards with per-layer
  probes, fixed-operand sparse primitive comparisons against FP64 references,
  same-parameter scatter comparison, and an explicit deterministic-mode
  diagnostic. Run scripts/slurm/m49_periodic_cuda_diagnostic.slurm.
- Preserve the original equivariance/parity tolerances and production
  computation; do not authorize training on the basis of the new diagnostic
  alone. Target execution required to identify a corrective change.


### M49.6 CUDA diagnostic 519756: precision amplification investigation
- Target GH200, PyTorch 2.7.0a0+7c8ec84dab.nv25.03, CUDA 12.8:
  float32 matmul precision high, allow_tf32=True, nondeterministic.
  Exact training/sampling call arguments identical. Initial forward
  max abs 8.944869e-4, relative L2 1.323046e-4, 663/2560 elements
  outside the original gate. Same-backend repeated max abs 9.104013e-4;
  CUDA scatter repeated max abs 9.722710e-4.
- Fixed operands: SDDMM bitwise repeatable in all three layers and
  <=3.37e-7 max abs versus FP64; SpMM <=2.56e-7 versus FP64; softmax
  denominator <=7.30e-6 versus FP64 (relative L2 <=9.36e-8).
  The first QKV and geometry outputs are bitwise repeatable; first
  pre-output projection varies by <=3.58e-7, but its output varies
  by <=7.46e-5. This supports, but does not yet establish, TF32/
  reduced-precision dense amplification of sparse FP32 reduction noise.
  The test stopped before cyclic/packed/backward checks. Deterministic
  diagnostic was unavailable without CUBLAS_WORKSPACE_CONFIG.
- M49_DIAG_PRECISION_SWEEP=1 runs the unchanged full strict test under
  high and highest on the same GPU in separate processes, and reports
  both exit codes; adds a fixed-first-output-projection comparison
  using the exact captured operands, FP64 reference, and both modes.
  No production precision change, new tolerance or kernel change.
  Highest success alone does not qualify production high-mode execution.


### M49.6: defer strict CUDA repeatability as a training gate (user decision)
- Preserve the original strict CUDA parity/translation/renumbering/packed/
  Heun regression and diagnostic launchers, with unchanged tolerances.
  No inference about the unresolved precision mechanism is required.
- M49 periodic training deselects only the strict CUDA parameterization.
  The separate CUDA smoke parameterization exercises the same wrappers,
  confirms identical model-call arguments and checks finite outputs for
  translated, renumbered and packed inputs and Heun sampling, plus finite
  input/parameter gradients and nonzero geometric-bias gradients.
  It deliberately does not assert closeness between separate GPU forwards.
- Retain strict CPU scientific checks, exact periodic mesh and hop-shell
  checks, real training-snapshot preflight and periodic metadata tests.
- This is a software-only qualification-policy change, not a numerical
  fix or a claim of strict CUDA equivariance. Training can start only if
  the remaining preflight checks pass. The original precision policy,
  model, data split, iid source, loss and scientific diagnostics are
  unchanged. M47.10 launchers retain their own existing qualification.
- New smoke arm not yet executed on Grace.


### M49 global integrals
- scripts/audit_m49_global_integrals.py and
  scripts/slurm/m49_global_integrals.slurm: CPU read-only native
  reference audit and unpaired generated distribution comparisons.
- tests/unit/test_m49_global_integrals.py: analytic dimensional
  integrals, uniform periodic quotient of native hex weights,
  endpoint ambiguity, zero-variance reference and invalid-state handling.
- Inspect train/validation mass, momentum and energy statistics before
  selecting any train-derived global constraint or correction. All
  generated finite values enter raw integral statistics; report
  admissibility counts separately. No momentum or energy projection.
- Target data and tests still require execution.


### M49 common generation evaluator extension
- Accept exact immutable epoch_NNNN.pt checkpoints (1..1000) from the
  original FullDiTGraphTransformer baseline and the DiNAT variants,
  checking epoch/global step and frozen model identity; the separate
  sampling study remains restricted to original DiNAT epoch 1000.
- Preserve the existing 180-snapshot unpaired validation, 50-step
  Heun, seed 5678, frozen scaler and physical diagnostics. Full DiT
  reports no sparse hop schedule. New scripts/slurm/m49_full_eval.slurm
  defaults to epoch 75, B1 inference, 12 h Grace limit. Epoch 80 may
  be selected only if its immutable checkpoint exists. Never read a
  changing last.pt as an evaluation milestone.
- tests/unit/test_m49_evaluation_checkpoint.py guards model identity,
  epoch, topology, and sampling-study scope. Target runtime and total
  generation cost not measured. No change to training or model numerics.


### M49 main-checkout evaluation and Full DiT inference batch (user decision)
- Full DiT generation defaults to B8, matching the demonstrated training
  microbatch; M49_EVAL_BATCH_SIZE overrides it. No change to sampler or
  population. Inference peak memory/throughput at B8 remain unmeasured.
- Depth benchmark selection warns rather than rejecting solely on a new
  SHA. Runtime/hardware, GPU memory size, architecture and previously
  measured memory gates remain checked. Measurements are historical on
  a different revision, not a guarantee of present throughput or fit.
- Generic generation summary records execution and source-checkpoint
  provenance, sampling batch, elapsed time and CUDA peak allocated/reserved
  memory. No training numerical or scientific change.
- New benchmark reuse test and target execution pending.


### M49 ordinary main-checkout resume (user decision)
- Use main for new jobs; no new per-experiment clones or required detached
  SHA. Keep existing live jobs untouched. Clean, identified ordinary
  resume revisions may differ: save resume_revision_history boundaries,
  retain frozen resolved config, split, scalers and state restore. M49
  resume launcher uses the saved config directly. Legacy Full DiT's
  missing-provenance migration remains exceptional and unchanged.
- Unit coverage for clean revision transitions and missing/dirty provenance
  in test_m49_resume_revision_history.py. Target execution pending.

## M50 — 3D amplitude diagnostic campaign

- Protocol and launch commands: [M50_AMPLITUDE_DIAGNOSTICS.md](M50_AMPLITUDE_DIAGNOSTICS.md).
- M50.1/2: scripts/m50_population_audit.py and m50_population_audit.slurm.
  Frozen M49 membership, task physical preprocessing, identical unique
  Cartesian reference fields, empirical per-snapshot PDFs, variance
  decomposition, temporal reference autocorrelations and M49 physics.
  Test population remains opt-in after model selection.
- M50.3: scripts/evaluate_m49_generation.py and m49_full_eval.slurm.
  Optional locked, exact-epoch freeze of last.pt to an immutable numbered
  checkpoint; no checkpoint replacement or training change.
- M50.4: scripts/m50_covariance_trajectory.py and
  m50_covariance_trajectory.slurm. Existing task sampler and observer,
  empirical validation straight-path reference, standardized channel
  Fourier moments and rates, scale-aware nondimensional momentum
  Helmholtz powers, terminal reproduction check.
- Numerical and software reference tests: test_m50_population_audit.py,
  test_m50_covariance_trajectory.py, test_m49_evaluation_checkpoint.py.
  No target-cluster validation or new training results claimed.


### M50-P and M51 controlled transport experiments

| Mechanism | Implementation | Reference validation | Evidence |
|---|---|---|---|
| Graphwise weighted mean projection and affine mean path | src/graph_attention/tasks/mean_projection.py; scripts/m50_projection.py | tests/unit/test_m50_projection.py | Pending target execution |
| Train-only joint global prior, matched periodic metrics | scripts/m51_common.py | tests/unit/test_m50_projection.py; frozen native integral audit | Pending target execution |
| Conditional projected linear FM and trig FM | src/graph_attention/tasks/m51_flow_matching.py | tests/unit/test_m51_flow_matching.py | Pending target execution |
| Frozen scaler reuse, matched retraining and generation | scripts/train_m51.py; scripts/train_generative.py; scripts/evaluate_m51.py | hash/membership/shape guards and target launchers | Pending target execution |
| Same-state rate comparison on variant paths | scripts/m50_prescribed_velocity.py | tests/unit/test_m50_prescribed_velocity.py | Pending M51 execution |

Definitions, hypotheses and comparison protocol: docs/M50_AMPLITUDE_DIAGNOSTICS.md
and docs/SCIENTIFIC_SPEC.md.


## M47.12 — precision and periodic-core training

- M47.12-R: scripts/benchmark_m47_12.py reuses M47.11 disposable updates;
  selective checkpointing and hybrid BF16 probes, operator profiling.
  tests/unit/test_m47_12_runtime.py; no production numerical changes.
- M47.12-P v2: scripts/m47_12_partition.py and m47_12_common.py; exact
  wrapped 64^3 core/15-node halo geometry via existing Cartesian edge
  builder, uniform core objective, fresh controlled initialization,
  independent trained-weight FP32 parity gate, E50/E100 RNG alignment,
  signed manifest and original full-mesh reference.
- tests/unit/test_m47_12_partition.py verifies native permutation, wrapped
  topology and weighted core estimator; real E100 gradient qualification
  is mandatory before training. scripts/m47_10_evaluate.py uses the
  full A3 graph and validates the partition signature/RNG/reference.
- scripts/slurm/m47_12_submit.sh and collect_m47_12_analysis.py preserve
  stage dependencies, matching inference and partial-failure bundles.
  Protocol: docs/M47_12_PRECISION_AND_PARTITION_TRAINING.md.
  Evidence: target execution and scientific outcome pending.


### M47.12-P parity gate v2

The uploaded job 525758 v1 parity report showed sub-0.1% relative
output/gradient errors, with gradient/loss checks passed but pointwise
velocity allclose failed. The new 64^3 scratch-run gate requires exact
induced adjacency and bounded full-core/per-channel velocity, localized
absolute error, gradient and loss parity on two crop origins.
See scripts/m47_12_partition.py, tests/unit/test_m47_12_partition.py,
docs/NUMERICAL_CONVENTIONS.md and the M47.12 protocol. Cause of old
residual and real 64^3 result are pending; no model/task change.


### M47.10 A3 training-duration comparison

Use `bash scripts/slurm/m47_10_submit_eval.sh 200 a3_progress` after the
immutable A3 milestones 100, 150 and 200 exist. The 18 array tasks cover
three milestones times six cases; same frozen validation references,
four paired iid Gaussian draws/case and 50-step Heun generation at each.
Re-evaluate E100 at the same evaluation revision. No change to model,
training, sampling or scientific population. Existing evaluator and
collector are reused; a3_progress compares different epochs while
retaining all non-epoch matching guards, verifies A3 training signature
and checkpoint identity, records paired differences, spectral energy
ratios and partial failures. Output under evaluations/job_ID/eNNNN/a3;
automatic compact analysis ZIP after any completion status.
Tests in test_m47_10_collection.py; target execution pending.


### M47.12-P parity gate v3

Job 525975 failed before any epoch: exact topology and all checks except
global gradient relative L2 passed, with 1.07822e-3/1.19471e-3 errors.
V3 introduces independent production (2e-3 gradient L2, other v2 checks
unchanged) and highest PyTorch matmul precision/TF32-disabled (original
1e-3 gradient L2 and strict output allclose) tests on both cores. Require
both modes and exact production math-mode restoration. Tests exercise
failure and restoration; Grace execution pending. The 2e-3 budget is an
explicit post-observation adjustment; no training procedure changed.


### M50 conservative-variable shell spectra

Read-only diagnostic in scripts/m50_conservative_spectra.py, reusing
M50's Cartesian canonicalization, split and report validation. Launcher
scripts/slurm/m50_conservative_spectra.slurm; compact failure-aware collector
scripts/collect_m50_conservative_spectra.sh. Reference tests:
tests/unit/test_m50_conservative_spectra.py (Parseval, single mode,
Nyquist corner, constants, sample weighting, translation and channel
scaling). Numerical convention and report protocol in
NUMERICAL_CONVENTIONS.md and M50_AMPLITUDE_DIAGNOSTICS.md. No training
or generation changes; target execution pending.


### M49 periodic Full DiT
Geometry: geometry/periodic_lattice.py. Model: models/periodic_full_dit.py;
controlled initialization in training/model_factory.py. Two mathematical
variants, bias/flex and bias/tiled execution alternatives, and RoPE/SDPA.
Tests: test_m49_periodic_full_dit.py. Benchmark/training script
scripts/m49_periodic_full.py, launcher scripts/slurm/m49_periodic_full.slurm,
collector scripts/collect_m49_periodic_full.sh. Evaluation reuses M49
checkpoint evaluator. Protocol: M49_PERIODIC_FULL_DIT.md. Actual target
qualification pending; no claim of optimized Flex backward support.


### M49 hybrid DiNAT
Opt-in full_attention_layers in models/dinat_dit.py; shared initialization
in training/model_factory.py; reuses models/periodic_full_dit.py for the
middle global block. Experiment array index 3 in m49_periodic_full.slurm
and scripts/m49_periodic_full.py; collection via existing periodic full
collector. Tests test_m49_hybrid_dinat.py, test_m49_hop_schedule.py,
test_m49_periodic_full_dit.py. M49_HYBRID_DINAT.md records assumptions.
Target qualification pending.


### M47.12 E300 continuation and partition checkpointing probe

Software-only orchestration of the original A3/P1 scientific contracts:
`scripts/slurm/m47_12_submit_long.sh all 526110` submits independent
disposable P1 activation-checkpointing ablation and qualified 50-epoch
resume stages, then matched E200/E250/E300 and nearest GPU-hour
evaluations. Exact reviewed optional model/task blobs are allowed by
the legacy resume guard only; A3/P1 do not enable new full/hybrid
layers or M51 tasks. Original manifests, optimizer/RNG and FP32
checkpointed training preserved. New tests cover time matching and
stage contract; target numerical and capacity qualification pending.
See `docs/M47_12_LONG_CONTINUATION.md`.


### M47.13 trajectory and ensemble investigation

Evaluation-only extension of M47.10/M47.12. Reuse M50.4 quadratic
polarization and accepted-state rate functions; see
`scripts/m47_13_trajectory.py`, `scripts/m47_13_diversity.py`,
`scripts/m47_13_campaign.py` and the opt-in evaluator probe.
`tests/unit/test_m47_13.py` qualifies alignment, zero-mode covariance,
PDF distances, periodic translation, phase concentration and mean shifts.
`scripts/slurm/m47_13_submit.sh` selects independent trajectory, diversity
and intervention phases; CPU preflight and afterany ZIP collection.
Definitions, provenance and limitations in `docs/M47_13_DIAGNOSTICS.md`.
Project hypotheses, target CUDA/runtime qualification pending.
