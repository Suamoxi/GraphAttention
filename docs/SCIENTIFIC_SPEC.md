# Scientific Specification

## 1. Scientific scope

This repository is a scientific machine-learning framework for modelling CFD fields on meshes of varying size, resolution, and topology, with a focus on efficient sparse geometric neural architectures.

The framework may support:

- deterministic regression;
- wall-quantity prediction;
- super-resolution;
- operator learning;
- unconditional or conditional generative modelling;
- diffusion;
- flow matching.

The repository is not defined as an operator-learning framework. Some tasks may learn deterministic operators, while generative tasks may instead learn probability distributions, denoising functions, scores, or vector fields.

The fundamental scientific abstraction is:

$$
\boxed{\text{CFD field} + \text{mesh geometry/topology} + \text{task}}
$$

## 2. Mesh-agnostic versus mesh-free

The framework is **mesh-agnostic**, not mesh-free.

The supplied CFD mesh is scientifically meaningful input. Native connectivity and geometry should be preserved unless a task or controlled ablation explicitly replaces or augments them.

Learned parameters must not depend on:

- mesh identity;
- node count;
- edge count;
- exporter node numbering;
- a fixed topology.

The same learned weights should be applicable to different meshes whose field semantics and task definition are compatible.

## 3. Initial graph entity

For the initial framework:

$$
\boxed{\text{one graph vertex} = \text{one CFD mesh node}}
$$

Cells and faces may provide:

- volume/area weights;
- normals;
- boundary tags;
- local metrics;
- connectivity information;
- derived edge relationships.

They are not initially separate learned graph entities.

Adding cell-centred, face-centred, heterogeneous, or dual-graph representations is a scientific/architectural extension and must be documented and tested as such.

## 4. Native topology and geometry

The model may use native mesh connectivity together with geometric information.

For an edge `i -> j`, common geometric quantities include:

$$
\Delta r_{ij} = r_j-r_i,
$$

$$
d_{ij}=\|\Delta r_{ij}\|,
$$

$$
\hat r_{ij}=\frac{\Delta r_{ij}}{d_{ij}}.
$$

Additional scientifically meaningful geometric quantities may include:

- wall distance;
- surface normal;
- cell/node control volume;
- face area;
- local mesh scale;
- directional metric information;
- boundary type.

The existence of a quantity in a file does not automatically make it a model input. Its role must be explicit.

## 5. Field catalogue

Raw CFD outputs can contain many arrays with identical shapes but different meanings. Dataset shape is therefore not a sufficient scientific descriptor.

Every supported raw quantity belongs to a field catalogue that conceptually records at least:

- canonical name;
- source path;
- spatial support: node/cell/face/global;
- semantic role;
- component structure;
- units or dimensional convention when known;
- provenance;
- whether it is stored or framework-derived.

### 5.1 Semantic roles

Relevant roles include:

- primary physical state;
- species state;
- auxiliary physical quantity;
- derived physical quantity;
- geometry/boundary quantity;
- diagnostic;
- solver/computational metadata;
- forcing/internal state;
- global metadata.

For an AVBP/HIT-style file, for example:

- `/GaseousPhase/rho`, `rhou`, `rhov`, `rhow`, `rhoE` are primary state;
- `/RhoSpecies/*` are species state;
- quantities such as pressure/temperature/viscosity are auxiliary or derived physical fields;
- solver residuals are diagnostics;
- `mpi_rank` is computational metadata;
- restart forcing state is not automatically a physical model input.

## 6. Task-specific channel selection

The dataset defines **what exists**.

The task defines **what is used**.

The model input channel count is task-dependent:

$$
C = C_{\mathrm{task}}.
$$

Channel semantics and order must be explicit by field/component name. Scientific behavior must never depend on anonymous index ranges such as “channels 0:5” without an accompanying semantic contract.

The framework must support scalar, vector, and tensor groups even when their components are stored separately.

For example, `rhou`, `rhov`, and `rhow` are components of a momentum vector, not three unrelated scalar concepts.

## 7. Stored versus derived quantities

Stored and derived quantities must remain distinguishable.

For example, pressure read directly from a solver output and pressure reconstructed from a conservative state may be numerically close but have different provenance.

Any derived quantity must have an explicit, documented transformation and input dependency.

No silent substitution between stored and derived variants is permitted.

## 8. Physical nondimensionalization

Raw dimensional magnitudes from different CFD cases must not be assumed directly comparable.

The required conceptual sequence is:

$$
\boxed{
\text{dimensional CFD}
\rightarrow
\text{physical nondimensionalization}
\rightarrow
\text{training-set statistical scaling}
}
$$

Each case defines physically meaningful reference quantities appropriate to the problem, such as:

$$
U_{\mathrm{ref}},\quad
L_{\mathrm{ref}},\quad
\rho_{\mathrm{ref}},\quad
T_{\mathrm{ref}},\quad
p_{\mathrm{ref}}.
$$

Reference values may vary numerically between cases. Their physical definition and role must be explicit.

### 8.1 Example transformations

Velocity:

$$
\mathbf u^*=\frac{\mathbf u}{U_{\mathrm{ref}}}.
$$

Coordinates:

$$
\mathbf x^*=\frac{\mathbf x}{L_{\mathrm{ref}}}.
$$

Density:

$$
\rho^*=\frac{\rho}{\rho_{\mathrm{ref}}}.
$$

Momentum density:

$$
(\rho\mathbf u)^*=
\frac{\rho\mathbf u}{\rho_{\mathrm{ref}}U_{\mathrm{ref}}}.
$$

Energy density, when consistent with the chosen energy definition:

$$
(\rho E)^*=
\frac{\rho E}{\rho_{\mathrm{ref}}U_{\mathrm{ref}}^2}.
$$

Pressure fluctuation/offset form:

$$
p'^*=
\frac{p-p_{\mathrm{ref}}}{\rho_{\mathrm{ref}}U_{\mathrm{ref}}^2}.
$$

Rate-of-strain:

$$
S_{ij}^*=\frac{L_{\mathrm{ref}}}{U_{\mathrm{ref}}}S_{ij}.
$$

The precise transformation for each field is part of the scientific specification and must not be inferred only from dimensional intuition inside implementation code.

## 9. Reference-scale semantics and inference availability

Reference definitions are part of the scientific model.

A scale defined as a bulk velocity, outer velocity, forcing velocity, RMS velocity, friction velocity, or another characteristic velocity is not interchangeable with the others merely because the units match.

A preprocessing specification must not silently change the semantic definition of a reference quantity across train/validation/test/inference.

Every reference quantity and conditioning variable must be computable from information legitimately available at inference for the task.

Do not use unavailable target information, future information, or hidden DNS quantities to normalize or condition a prediction that would not have access to those quantities in deployment.

Reference quantities are case- or operating-condition-level by default. Snapshot-dependent references are allowed only when snapshot-wise invariance is an explicit scientific objective.

## 10. Physical-regime conditioning

Dimensionless regime parameters may be provided as global conditioning when they distinguish physical regimes represented in the dataset.

Examples include:

$$
Re_{\mathrm{ref}}=
\frac{\rho_{\mathrm{ref}}U_{\mathrm{ref}}L_{\mathrm{ref}}}{\mu_{\mathrm{ref}}},
$$

$$
Ma_{\mathrm{ref}}=\frac{U_{\mathrm{ref}}}{a_{\mathrm{ref}}}.
$$

Other candidates such as `Pr`, `gamma`, forcing parameters, or chemistry parameters should be included only when relevant to the governing physics and meaningfully variable across cases.

Flow-family-specific descriptors such as `Re_lambda`, `Re_tau`, or `Re_theta` do not replace the general reference-scale system. They may be additional metadata or conditioning where consistently defined.

## 11. Heterogeneous flow families

Different geometries or flow families may require different concrete definitions of reference scales.

A channel half-height, nozzle diameter, chord, energy-injection length, or another scale may all serve as `L_ref` in different flow families if their definitions are explicit and scientifically justified.

The mapping from flow family to reference definition must be explicit metadata and must not be inferred from filenames, tensor dimensions, or mesh size.

## 12. Geometry, resolution, and regime are distinct

Dimensionless regime parameters do not replace explicit geometry or mesh-resolution information.

For multiresolution or LES applications, resolution must remain explicitly representable, for example:

$$
\Delta_i^*=\frac{\Delta_i}{L_{\mathrm{ref}}},
$$

where `Delta_i` may be global, local, directional, volume-derived, or metric-derived depending on the mesh and task.

M0 does not prescribe one universal resolution metric. It requires the metric and its definition to be explicit when used.

The model interface conceptually distinguishes:

$$
\boxed{\text{local dimensionless physical state}}
$$

$$
\boxed{\text{geometry and resolution information}}
$$

$$
\boxed{\text{global physical-regime conditioning}}
$$

These categories may interact in the learned architecture but must not be implicitly conflated during preprocessing.

## 13. Node-renumbering equivariance

Node numbering is not a physical property.

Let `P` be a permutation matrix corresponding to a consistent renumbering of mesh nodes. A node-level graph model must satisfy, up to documented numerical tolerance:

$$
f(PX, PR, PAP^T, \ldots)=P f(X,R,A,\ldots).
$$

Here:

- `X` represents node-associated physical state;
- `R` represents node coordinates or node-associated geometry;
- `A` represents graph connectivity;
- all node/edge-associated metadata is transformed consistently.

This requirement preserves the physical mesh. It only changes implementation labels.

Forbidden hidden dependencies include:

- learned embeddings indexed by raw node ID;
- selecting special nodes solely because they appear first in storage order;
- topology augmentation that changes physically under a pure node relabelling;
- scientific behavior depending on edge-list order.

Edge ordering may still cause tiny floating-point reduction differences; tests should use an appropriate numerical tolerance.

## 14. Other invariances/equivariances

Translation, rotation, reflection, and scale invariance/equivariance are not assumed automatically.

If an architecture claims one of these properties, the claim must include:

- mathematical justification;
- assumptions;
- implementation traceability;
- a scientific property test.

For example, using only relative displacement can provide translation-invariant geometric relationships, while absolute coordinates do not.

## 15. Scientific-task independence

The backbone must not assume a unique learning objective.

Examples:

### Deterministic regression

$$
X\rightarrow Y.
$$

### Temporal increment prediction

$$
X_t\rightarrow X_{t+1}-X_t.
$$

### Super-resolution

$$
X_c \rightarrow X_f
$$

or preferably in some settings:

$$
X_f = \mathcal I(X_c)+\delta X_\theta.
$$

### Conditional generative modelling

$$
p_\theta(X_f\mid X_c,G_c,G_f).
$$

### Diffusion

The task constructs noisy states and the appropriate denoising/score/velocity target according to an explicitly specified parameterization.

### Flow matching

The task constructs the interpolation path and target vector field according to an explicitly specified formulation.

The same sparse geometric backbone may support several tasks, but task-specific mathematics must remain in the task layer.

## 16. M5 deterministic node-regression baseline contract

The first concrete task contract is deterministic node-to-node regression on a packed collection of CFD mesh nodes. The task selects ordered named input and target fields from the `FieldCatalog`; the resulting model-facing channel order is the declared field order followed by each field's declared component order.

For a packed batch, the task representation is:

$$
X \in \mathbb{R}^{N_{\mathrm{total}}\times C_{\mathrm{in}}},
\qquad
Y \in \mathbb{R}^{N_{\mathrm{total}}\times C_{\mathrm{out}}}.
$$

When physical nondimensionalization is enabled, every graph is transformed with its own authoritative M3.3 reference state before task fields are concatenated. A packed microbatch therefore does not imply one shared numerical `rho_ref`, `U_ref`, `L_ref`, or `T_ref` across all constituent cases.

Requested dimensionless regime conditioning is graph-level:

$$
c \in \mathbb{R}^{B\times C_{\mathrm{cond}}}.
$$

A conditioning quantity must be explicitly declared available at inference for every graph. The same conditioning name must also carry the same physical definition across graphs used together; identical names with different definitions are not treated as interchangeable quantities.

The M5 null geometric baseline is a node-local affine map. Without global conditioning:

$$
\boxed{\hat y_i=W x_i+b}
$$

and, when graph-level conditioning is explicitly configured:

$$
\boxed{\hat y_i=W[x_i,c_{g(i)}]+b}.
$$

This baseline intentionally ignores coordinates and connectivity. Its purpose is to validate task semantics, global-conditioning plumbing, packed-versus-independent execution, and node-renumbering equivariance before graph-aware models are introduced. It is not a claim that local affine regression is an adequate CFD model.

For the baseline, a consistent node permutation satisfies exactly up to floating-point arithmetic:

$$
f(PX)=P f(X).
$$

M5 does not define a training loss, variable-mesh statistical weighting, optimizer objective, or train-set statistical scaler. Those numerical/scientific choices must remain explicit and are introduced only after their weighting semantics are frozen.

## 17. M6 deterministic regression objective

For the M6 baseline, statistical standardization is fitted from the training split with equal total influence per physical sample rather than equal influence per mesh node. This prevents mesh resolution alone from changing the statistical preprocessing objective.

For standardized target channel $c$, the node-level regression loss is equal-channel MSE:

$$
\ell_{gi}=\frac{1}{C}\sum_{c=1}^{C}(\hat y_{gic}-\hat y^{\mathrm{target}}_{gic})^2.
$$

The loss is then reduced inside each physical sample before samples are combined. Without physical quadrature weights:

$$
L_g=\frac{1}{N_g}\sum_i\ell_{gi}.
$$

When scientifically justified non-negative node integration weights are supplied:

$$
L_g=\frac{\sum_i w_{gi}\ell_{gi}}{\sum_i w_{gi}}.
$$

The initial optimizer-level statistical objective assigns equal weight to each independent physical sample:

$$
\boxed{L_{\mathrm{opt}}=\frac{1}{G}\sum_{g=1}^{G}L_g}.
$$

Computational microbatch composition is not part of this scientific objective. Splitting the same selected physical samples into different node/edge-budget microbatches must preserve the optimizer gradient within numerical tolerance. The same global sample objective must also be preserved across DDP ranks with unequal sample counts.

This equal-sample objective is the initial project convention, not a universal CFD loss prescription. Future tasks may require physical sample weights, uncertainty weighting, surface/volume-specific quadrature, or different channel metrics; each such change is a separate scientifically meaningful task definition.

## 18. M8 sparse one-hop transformer attention

M8 is a project adaptation of Transformer-style scaled dot-product attention to explicitly supplied sparse graph neighborhoods. The score mechanism follows Vaswani et al., *Attention Is All You Need* (NeurIPS 2017, arXiv:1706.03762). Neighborhood-restricted attention is consistent with established graph-attention practice; Veličković et al., *Graph Attention Networks* (ICLR 2018, arXiv:1710.10903) provides relevant graph-neighborhood context, although M8 uses scaled dot-product rather than additive GAT scoring.

For a supplied directed edge `j -> i`, head `h` uses

$$
q_i^{(h)}=W_Q^{(h)}h_i,
\qquad
k_j^{(h)}=W_K^{(h)}h_j,
\qquad
v_j^{(h)}=W_V^{(h)}h_j,
$$

with score

$$
s_{ij}^{(h)}=
\frac{q_i^{(h)\mathsf T}k_j^{(h)}}{\sqrt{d_h}}.
$$

Normalization is performed only over supplied incoming edges for target node `i`:

$$
\alpha_{ij}^{(h)}=
\frac{\exp(s_{ij}^{(h)})}
{\sum_{\ell:(\ell\rightarrow i)\in E}\exp(s_{i\ell}^{(h)})},
$$

and the head message is

$$
m_i^{(h)}=
\sum_{j:(j\rightarrow i)\in E}
\alpha_{ij}^{(h)}v_j^{(h)}.
$$

The block uses pre-normalization residual updates:

$$
\tilde h=h+\operatorname{SparseMHA}(\operatorname{LN}(h),E),
$$

$$
h'=\tilde h+\operatorname{MLP}(\operatorname{LN}(\tilde h)).
$$

M8 consumes `edge_index` as supplied. It does not add self-loops, symmetrize edges, deduplicate edges, create cross-sample edges, or use coordinates/geometric edge features. A node with no incoming attention edges receives a zero sparse-attention message; its local state remains available through the residual path. Explicit self-loops, if supplied by a future geometry transform, are treated as ordinary edges.

The absence of geometry in M8 is intentional. M8 establishes the scientific and computational effect of one-hop sparse attention in isolation. Relative position, distance, mesh scale, directional information, or other geometric attention terms are separate M9 scientific changes and must not be attributed to M8.

The M8 model must remain equivariant to consistent node renumbering and numerically insensitive to pure edge-list reordering within the tolerance expected from sparse floating-point reductions. Packed disconnected execution must agree with independent-graph execution when the supplied topology contains no cross-sample edges.

## 19. M9 relative-displacement geometric attention

M9 extends the M8 attention score with one learned geometric term and leaves the supplied topology and value aggregation unchanged.

For directed edge `j -> i`, the geometry layer defines the target-to-source displacement

$$
\Delta r_{ij}=r_j-r_i.
$$

For physically nondimensionalized tasks this is evaluated from the already nondimensional coordinates, so

$$
\Delta r^*_{ij}=\frac{r_j-r_i}{L_{\mathrm{ref}}}.
$$

Each attention layer maps the displacement to one additive bias per attention head:

$$
b_{ij}=\phi_\theta(\Delta r_{ij})\in\mathbb R^{H_{\mathrm{heads}}},
$$

and uses

$$
\boxed{
s_{ij}^{(h)}=
\frac{q_i^{(h)\mathsf T}k_j^{(h)}}{\sqrt{d_h}}
+b_{ij}^{(h)}.
}
$$

The geometry input is **relative displacement only**. Euclidean distance is not concatenated because it is mathematically derivable from the displacement vector; adding explicit distance later is a separate inductive-bias ablation. Absolute coordinates, normalized direction, local mesh scale, metric tensors, and geometry-conditioned value vectors are not part of the M9 baseline.

Because a global translation cancels in `r_j-r_i`, the geometric contribution is translation invariant. M9 does not claim rotation, reflection, or scale invariance/equivariance: the Cartesian displacement components change under those transformations and the learned geometry map is an ordinary MLP.

The geometry map is a per-layer MLP with hidden width equal to the attention head count. This keeps its edge activation `O(E * num_heads)` rather than introducing a second `O(E * hidden_dim)` geometric representation. The final geometry projection has no additive bias because a constant per-head score shift shared by all incoming edges cancels under softmax.

M9 is a project adaptation combining Transformer scaled dot-product attention with explicit relative mesh geometry. Pfaff et al., *Learning Mesh-Based Simulation with Graph Networks*, ICLR 2021, arXiv:2010.03409, provides relevant precedent for using relative mesh-position information as learned graph-edge geometry. The exact additive per-head score-bias equation above is the repository's project-specific formulation.

## 20. M10 controlled HIT-slice learning ablation

M10 introduces no new attention equation. It defines a controlled experiment for comparing the already frozen M8 and M9 backbones on the same physical data, preprocessing, topology, optimizer settings, and split.

The first task is

$$
\boxed{[\rho u,\rho v,\rho w,\rho E]\rightarrow\rho}.
$$

The source data are precomputed fixed-grid 2-D slices generated by the `diffusion4avbp` Cartesian-slice preprocessing pipeline. Each artifact stores the five conservative fields plus explicit metadata describing its source 3-D snapshot, slicing axis, actual slice coordinate, base slice index, channel names, coordinate policy, and fixed grid shape. Scientific interpretation is taken from this metadata, not inferred from filename tokens.

All slices sharing one `source_stem` are treated as one indivisible split group. The reference split uses seed 42, 70% of source groups for training, 15% for validation, and the remaining groups for testing. This reproduces the source project's grouped-split convention and prevents correlated slices from one 3-D snapshot appearing in multiple splits.

The source artifact defines one shared canonical 2-D coordinate system for every slice:

$$
\boxed{r_i=(x_i,y_i)\in\mathbb R^2.}
$$

Those stored coordinates are used directly by M10. The extraction metadata `axis`, `axis_id`, `slice_index`, `slice_coordinate`, and `base_slice_index` are provenance only and are not embedded into model coordinates or supplied as conditioning in the first ablation.

For the geometry-aware M9 model, relative displacement is therefore evaluated in the canonical 2-D slice frame:

$$
\Delta r_{ij}=
\begin{bmatrix}
x_j-x_i\\
y_j-y_i
\end{bmatrix},
$$

so `spatial_dim=2` for this experiment.

This choice deliberately prevents M9 from receiving hidden slice-orientation information that M8 does not receive. Reconstructing a 3-D coordinate from the extraction plane would make one displacement component identically zero according to slice orientation, allowing M9 to infer whether a sample came from an x-, y-, or z-normal plane. That is outside the intended first M8-vs-M9 comparison.

The physical state still contains the three global momentum components `rhou`, `rhov`, and `rhow`; M10 is therefore a 2-D spatial slice of a 3-D state rather than a 2-D CFD simulation. The canonical 2-D coordinate frame is not claimed to preserve the original global 3-D directional basis. Explicit slice-orientation conditioning or slice-local vector rotation, if later desired, is a separate scientific ablation.

Because the slice artifact does not contain graph connectivity, the first experiment uses a deterministic non-periodic bidirectional Cartesian 4-neighbour graph. For logical node `(a,b)`, valid immediate neighbours are `(a+1,b)`, `(a-1,b)`, `(a,b+1)`, and `(a,b-1)`. No diagonal edges, self-loops, random edges, k-hop augmentation, or periodic wrap edges are added in this initial comparison.

The preprocessing and loss are inherited unchanged from M3.3 and M6:

$$
\text{raw conservative slice fields}
\rightarrow
\text{HIT physical nondimensionalization}
\rightarrow
\text{train-only sample-balanced statistical scaling}
\rightarrow
\text{sample-reduced MSE}.
$$

The M8-versus-M9 scientific hypothesis is that the M9 relative-displacement score bias can improve held-out prediction quality over topology-only M8 attention under otherwise matched conditions. The first run is a single-seed controlled ablation, not a robustness claim. If the measured difference is small, multiple independent seeds are required before attributing it to the architecture.

## 21. M11 unconditional HIT-slice flow matching

M11 introduces the first generative objective while keeping the M8/M9 sparse attention equations and the M10 slice geometry/topology unchanged. The generated state is the complete ordered conservative vector

$$
\boxed{x=[\rho,\rho u,\rho v,\rho w,\rho E].}
$$

The data endpoint is constructed by physical nondimensionalization followed by train-only sample-balanced statistical standardization. In that standardized state space, M11 samples

$$
x_0\sim\mathcal N(0,I),\qquad t_g\sim\mathcal U(0,1)
$$

independently for each physical graph `g`. The same time is broadcast to all nodes of one graph. The straight conditional path and its target velocity are

$$
\boxed{x_{t,gi}=(1-t_g)x_{0,gi}+t_gx_{1,gi}},
$$

$$
\boxed{v^*_{gi}=x_{1,gi}-x_{0,gi}}.
$$

The model learns the vector field

$$
v_\theta(x_t,t,G,R).
$$

The first baseline supplies raw scalar `t` as one graph-level conditioning channel through the existing M8/M9 conditioning path. No sinusoidal/Fourier time embedding, learned time MLP, AdaLN, or per-layer time modulation is part of the frozen M11 baseline.

The velocity objective reuses the M6 sample reduction. With five equal-weight state channels and no physical quadrature weights,

$$
\ell_{gi}=\frac{1}{5}\|v_\theta(x_{t,gi},t_g)-v^*_{gi}\|_2^2,
$$

$$
L_g=\frac{1}{N_g}\sum_i\ell_{gi},
\qquad
\boxed{L=\frac{1}{B}\sum_g L_g}.
$$

Validation times and Gaussian sources are deterministic functions of `(validation_seed, sample_id)` so validation does not depend on batch order. Sampling starts from a deterministic sample-ID-keyed Gaussian source and integrates `dx/dt=v_theta` from `t=0` to `t=1` with either explicit Euler or Heun; the reference inference setting is Heun with 50 uniform steps.

M11 does not define a diffusion beta schedule, discrete diffusion timestep, epsilon/score/x0 target, SNR weighting, DDPM sampler, or DDIM sampler. Those remain a separate later diffusion task so the first generative experiment changes only the task mathematics needed for straight-path flow matching.

## 22. M13 unconditional HIT-slice diffusion

M13 adds a diffusion task while leaving the M9/M12 graph Transformer equations unchanged. It is a project adaptation of the DDPM formulation of Ho et al., *Denoising Diffusion Probabilistic Models* (NeurIPS 2020, arXiv:2006.11239), the cosine cumulative-noise schedule introduced by Nichol and Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (ICML 2021, arXiv:2102.09672), and the generalized DDIM reverse process of Song et al., *Denoising Diffusion Implicit Models* (ICLR 2021, arXiv:2010.02502).

The generated state is the same ordered five-channel conservative vector used by M11:

$$
\boxed{x_0=[\rho,\rho u,\rho v,\rho w,\rho E].}
$$

Physical nondimensionalization and train-only sample-balanced statistical standardization are applied before diffusion noising. The frozen first baseline uses `T=1000` discrete timesteps, cosine offset `s=0.008`, and epsilon prediction. One timestep is sampled independently per physical graph:

$$
t_g\sim\mathcal U\{1,\ldots,T\},
\qquad
\epsilon_{gi}\sim\mathcal N(0,I).
$$

With cumulative signal coefficient $\bar\alpha_t$, the task constructs

$$
\boxed{
x_{t,gi}=\sqrt{\bar\alpha_{t_g}}x_{0,gi}
+\sqrt{1-\bar\alpha_{t_g}}\epsilon_{gi}.
}
$$

The network predicts the exact sampled noise:

$$
\epsilon_\theta(x_t,\tau,G,R),
\qquad
\tau_g=\frac{t_g}{T}\in(0,1].
$$

The normalized scalar `t/T` is appended through the existing graph-level conditioning path. This is an intentional controlled-comparison choice: the generative process changes from M11 flow matching to diffusion without simultaneously introducing sinusoidal/Fourier embeddings, a learned time MLP, AdaLN, or per-layer time modulation.

The objective reuses the M6 equal-sample reduction. For five equal-weight channels,

$$
\ell_{gi}=\frac{1}{5}
\left\|\epsilon_\theta(x_{t,gi},\tau_g)-\epsilon_{gi}\right\|_2^2,
$$

$$
L_g=\frac{1}{N_g}\sum_i\ell_{gi},
\qquad
\boxed{L=\frac{1}{B}\sum_g L_g}.
$$

Validation uses deterministic `(t,epsilon)` pairs derived from `(validation_seed, sample_id)` so validation is independent of loader batch order. Model selection uses validation epsilon MSE. The held-out test epsilon MSE is a denoising-objective diagnostic; generative quality is evaluated separately from independently generated samples.

For reverse sampling, the task first reconstructs

$$
\hat x_0=
\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}
{\sqrt{\bar\alpha_t}}.
$$

For a selected previous timestep $t'<t$, generalized DDIM uses

$$
\sigma_t=\eta
\sqrt{
\frac{1-\bar\alpha_{t'}}{1-\bar\alpha_t}
\left(1-\frac{\bar\alpha_t}{\bar\alpha_{t'}}\right)
},
$$

$$
x_{t'}=
\sqrt{\bar\alpha_{t'}}\hat x_0
+\sqrt{1-\bar\alpha_{t'}-\sigma_t^2}\,\hat\epsilon
+\sigma_t z,
\qquad z\sim\mathcal N(0,I).
$$

The sampling stochasticity parameter is restricted to $0\le\eta\le1$. `eta=0` is deterministic DDIM. `eta=1` with a reduced timestep grid is stochastic accelerated DDIM. Only `eta=1` while visiting every one of the `T` reverse transitions is labelled the ancestral-DDPM limit.

Training and reverse generation are deliberately separate workflows. One trained checkpoint can therefore be evaluated with multiple `(steps, eta, seed)` choices without retraining. Generation reloads the exact saved train-only standardizers and the exact stored test split rather than refitting or resplitting. Generated IDs are independent deterministic RNG keys (`gen_...`); held-out CFD test IDs are stored separately and do not define generated-to-reference target pairs.

For the first controlled M11-versus-M13 sampling-cost comparison, the reference diffusion setting is deterministic DDIM with 100 model evaluations. This is compared against M11 Heun with 50 steps, which also uses 100 model evaluations. Full `T=1000, eta=1` ancestral sampling is a separate cost/quality reference, not the equal-NFE baseline.

M13 does not initially include SNR-weighted loss, `v` prediction, `x0` prediction, learned reverse variance, classifier-free guidance, conditional generation, x0 clipping, richer time embeddings, DDP, or low-precision target validation. Those are separate scientific or numerical changes and must not be attributed to the frozen baseline.


## 23. Full-volume 3-D HIT generation benchmark

The full-volume HIT generation benchmark evaluates independently generated and held-out
test populations in the same nondimensional five-channel conservative state used by
training. Generated sampling keys are not paired targets for individual CFD snapshots;
the benchmark therefore reports population statistics rather than paired reconstruction
error.

For the current `HIT_LES_FORCED` mesh, the stored structured mesh contains
`33 x 33 x 33` nodes for a periodic box discretized by `32 x 32 x 32`
hexahedral cells. The maximum-coordinate planes represent the periodic endpoint.
For FFT-based post-processing only, the benchmark removes the maximum-coordinate
plane on each axis and analyzes the unique `32 x 32 x 32` periodic grid. This
post-processing convention does not add periodic graph edges and does not change the
model input topology.

For a unique Cartesian grid with spacings `dx, dy, dz`, the benchmark uses the
orthonormal three-dimensional discrete Fourier transform and radial wavenumber

$$
k = \sqrt{k_x^2+k_y^2+k_z^2}.
$$

Only modes satisfying

$$
0 < k \le \min\left(\frac{\pi}{dx},\frac{\pi}{dy},\frac{\pi}{dz}\right)
$$

are retained in the radial-shell summaries. Per-channel spectra subtract each
snapshot's spatial mean when configured.

The velocity-based energy diagnostic first reconstructs

$$
u=\frac{\rho u}{\rho},\qquad
v=\frac{\rho v}{\rho},\qquad
w=\frac{\rho w}{\rho}.
$$

After subtracting the per-snapshot component means, the shell energy is constructed
from

$$
\frac{1}{2}\left(|\hat u|^2+|\hat v|^2+|\hat w|^2\right)
$$

with normalization chosen so integrating the retained shell-density spectrum over
wavenumber recovers the resolved specific turbulent kinetic energy represented by
those modes.

The 3-D benchmark also reports pooled channel marginals, train-standardized
Wasserstein-1 distances, cross-channel correlations, conservative-state physical
sanity metrics, local axis-neighbour statistics, and unpaired nearest-reference
descriptor distances. Qualitative **full-volume** field rendering is also
supported for selected unpaired examples using 3-D emission/absorption ray casting.
Every interior ray sample uses trilinear interpolation, a shared RdBu_r scalar
colormap and a shared opacity transfer. DNS, M37, and M40 appear side by side
with the same robust color limits for each variable. This visualization uses
the 32^3 unique periodic voxels, is **not** a planar slice or isosurface,
and does not affect the statistical or spectral metrics. Details and runnable
instructions are in docs/M40_3D_VOLUME_BENCHMARK.md.


## 24. Three-dimensional HIT spatial diagnostics

The full-volume HIT generation benchmark also evaluates real-space turbulent structure,
not only one-point distributions and Fourier spectra.

For the endpoint-inclusive 33^3 stored mesh, the same unique 32^3 periodic grid used
for FFT diagnostics is used for spatial increments. Velocity is reconstructed from the
conservative state as

$$
u_i = \frac{(\rho u_i)}{\rho}.
$$

For integer separation lag m along Cartesian axis a, with periodic wrapping, define

$$
\delta u_i(r e_a) = u_i(x+r e_a)-u_i(x),
\qquad
r/L_{box}=m/N.
$$

The first spatial-correlation baseline averages axis-aligned periodic estimates over
the three Cartesian directions. It reports longitudinal, transverse, and vector
velocity correlations. This is an isotropic-HIT diagnostic; it is not a complete
all-direction pair enumeration.

The structure-function baseline reports

$$
S_{2,L}(r)=\langle(\delta u_L)^2\rangle,
$$

$$
S_{3,L}(r)=\langle(\delta u_L)^3\rangle,
$$

$$
S_{4,L}(r)=\langle(\delta u_L)^4\rangle,
$$

together with the full-vector second-order increment

$$
S_{2,|u|}(r)=\langle|\delta \mathbf u|^2\rangle
$$

and longitudinal flatness

$$
F_L(r)=\frac{S_{4,L}(r)}{S_{2,L}(r)^2}.
$$

Population means and 10--90% snapshot variability bands are compared between generated
and held-out test populations. With the current 32^3 unique grid the default separations
extend to half the box, m=0,...,16.

Detailed mathematical definitions of each normalized correlation, the exact S2/correlation identities, S3 cascade interpretation, flatness, and curve plotting conventions are documented in [docs/3D_SPATIAL_STATISTICS_PHYSICS.md](3D_SPATIAL_STATISTICS_PHYSICS.md).

Visual inference checks use a small deterministic set of unpaired generated and test
snapshots. Existing planar diagnostics show central x-, y-, and z-normal slices.
The full-volume renderer additionally ray casts all 32^3 unique scalar voxels with
common robust color limits, RdBu_r mapping and opacity across DNS, M37 and M40.
Both kinds of figures are qualitative population examples and must not be
interpreted as paired reconstruction targets.


## DiNAT-DiT self-attention topology

The current DiNAT-DiT model supports an explicit `include_self_attention` model option. When enabled, local layers attend over the union of each node with its one-hop mesh neighbours, and dilated layers attend over the union of each node with its exact-two-hop neighbours. The underlying geometry topologies remain unchanged: exact-two-hop still means graph distance exactly two, and self loops are injected only at the attention stage.

For a self edge `(i,i)`, the relative displacement is exactly zero, so the learned geometric score bias is evaluated at zero displacement. This allows each attention head to learn an explicit preference for the center token in addition to the residual connection.

Backward compatibility is deliberate: the Python constructor defaults `include_self_attention` to false, so historical resolved configs that do not contain the field reproduce the previous no-self architecture. The current `configs/model/dinat_dit.yaml` keeps it false by default while the M39 2-D ablation enables it explicitly. This avoids changing historical experiment semantics before validation.


## M40 3-D local-only self-attention ablation

M40 tests a single topological change relative to M37 on the full 3-D
HIT_LES_FORCED mesh: NAT/local (even-indexed) DiT layers attend over each node
itself in addition to its one-hop neighbours; DiNAT (odd-indexed) layers
still attend over exact-two-hop neighbours **without** self-attention.
For node i:

- local neighbourhood: N_1(i) union {i}
- dilated neighbourhood: N_exact2(i), excluding i

The trainable architecture, initialization, Flow Matching task, 1000-epoch
budget, seed 42, 50-step Heun sampler, 3-D dataset, and sparse backend
match M37. Use batch 16, gradient accumulation 1 to match the M37 run.
A fresh CUDA memory probe tests batch 16 before training; never reduce the
batch silently, since that would confound the controlled comparison.

Options are independent: include_self_attention=true retains M39's
self-edges in **both** local and dilated layers, while
include_local_self_attention=true with include_self_attention=false enables
**only** local self-edges. Defaults remain false for reproducibility of
historical M37 and M39 resolved configurations. No changes to the
exact-two-hop geometry itself are allowed.


## M46 empirical HIT similarity across all stored snapshots

M46 characterizes the empirical mixture of available HIT snapshots. The data policy accepts
all snapshots and imposes no stationarity/quality gate; acceptance is not a claim of
statistical stationarity or independent samples. Each snapshot is spatially reduced before
case comparisons, so grid node count does not determine sample importance.

M3.3 physical references remain case-specific, explicit and inference-available.
Folder labels containing measured turbulent Mach numbers are metadata identifiers,
not automatically valid a priori conditioning parameters. The analysis compares
dimensionless conservative fields, kinetic energy, velocity spectra and compressible
Helmholtz energy partition; forcing-family differences are preserved in the dataset
provenance. Numerical methods and limitations are documented in
\`docs/M46_HIT_ALL_SNAPSHOT_SIMILARITY.md\`; the model/trainer is unchanged.


### M49: blocked temporal HIT_LES_FORCED comparison

The Full DiT / DiNAT architecture comparison uses a frozen explicit sample-ID
manifest rather than randomly interleaving one correlated simulation trajectory.
The audited 1,261 numbered snapshots are ordered by numeric filename index
(physical output times not verified). The duplicate `last_solution` is excluded
at discovery. The manifest assigns 800 snapshots to training, excludes 50,
assigns 180 to validation, excludes 50, and assigns 181 to held-out test.
All active training snapshots are retained and shuffled during optimization.
The 50-snapshot buffers are a project experimental choice motivated by global
TKE decorrelation; neither full-field independence nor stationarity is asserted.
The observed energy drift means this chronological split also tests a modest
distribution shift. Train-only statistical scaling and equal-sample loss are
unchanged. The nominal optimizer batch is 16 (microbatch 8, accumulation 2),
with 50 complete optimizer updates per training epoch. The held-out test is not
evaluated during training. No architecture or Flow Matching equation changes.

### M49 checkpoint generation diagnostics

At completed epochs 25, 100, 250, 500, 750 and 1000, generate 180 unpaired
HIT fields using identical sample-keyed Gaussian streams (seed 5678),
50-step Heun Flow Matching, frozen training scalers, and all 180 original
validation reference fields. No held-out test field is evaluated.
The generic generator supports explicit validation reference membership.
Report marginal W1 on 4096 deterministic unique nodes per finite field,
all-stored-node admissibility, endpoint seams, velocity spectra, spatial
correlation, TKE, velocity covariance and Helmholtz/spectral tensor
diagnostics using the 32^3 unique periodic FFT grid in physical units.
Population curves use admissible fields; invalid samples are reported,
not clipped or replaced. This is an exploratory model-selection diagnostic,
not an independent trajectory validation or proof of convergence.

### M49.2 endpoint-reduction ablation (project hypothesis)

For the explicitly endpoint-inclusive HIT_LES_FORCED mesh, retain the native
nodes with Cartesian indices 0..31 along each axis of the stored 33^3 lattice.
Each discarded node maps to its representative by index modulo 32; its five
conservative field values must match exactly before removal. Reject unqualified
grids, unequal endpoint values and unsupported weights. Keep only native hex
cells whose vertices are all retained (31^3 cells); graph connectivity is
the open induced subgraph, NOT the toroidal graph. Preserve original sample
IDs, field semantics and physical scales. Refit training-only standardizers
on unique points; use the original blocked split, model, optimizer, sample
batch and seed. Bounding-box coordinate normalization now uses the retained
span, so the comparison changes endpoint weighting, positional normalization
and boundary stencil coverage together. Same seeds do not imply matched
physical noise across different node counts. Retrain from initialization;
do not resume an endpoint-inclusive checkpoint. Endpoint lifting is export/
evaluation only; zero duplicate mismatch after lifting is by construction,
not learned periodicity. One-cell wrap increments remain a genuine metric.

### M49.1 Heun refinement and M49.2 evaluation

At the fixed original epoch-1000 checkpoint, evaluate Heun 50, 100 and 200
steps using identical sample-keyed Gaussian draws, reference membership,
batch size, device and FP32 configuration. Report the existing M49 physical
metrics and matched per-channel standardized L2/RMSE on unique nodes. The
200-step solution is a numerical reference, not an exact solution; lower
step-to-step difference does not imply improved physical accuracy. Repeat
50 steps in a new output directory and compare with historical tensors if
available. For the endpoint-reduction ablation, lift unique predictions
to the original node order for comparable existing diagnostics, but label
duplicate equality as constructed. Reuse M47.9B wrap-vs-interior RMS and
periodic centered div/curl boundary localization; the physical wrap is
one cell apart and normally nonzero. Compare identical training budgets
and sampling settings, not paired realizations across different meshes.

### M49.3 3-D absolute-coordinate ablation (project hypothesis)

Compare the existing 1000-epoch M49 DiNAT on the original endpoint-inclusive
33^3 HIT_LES_FORCED mesh with a new run differing only in
model.use_absolute_coordinate_embedding=false. Keep the coordinate projection
parameters instantiated (and unused) to preserve the matched initialization
and state-dict contract. Relative geometric attention is unchanged. The
open one-hop/exact-two-hop graph, frozen chronological membership, physical
references, train-only sample-balanced scaling, Gaussian training/validation/
generation source, optimizer, seed, FP32 and 8x2 batch policy remain unchanged.
No node removal, periodic graph, periodic source, constraint or ODE refinement
in this ablation. Compare the same six checkpoint budgets (25,100,250,500,750,
1000) on the original 180 validation references and Heun 50, seed 5678.
The test population stays held out. One seed is a controlled exploratory
comparison, not evidence of seed-robust improvement. A future periodic source
on endpoint-inclusive storage requires one independent Gaussian per unique
physical location, with identical copies at equivalent endpoints. It changes
the source distribution and must be treated as a separate experiment.

### M49.5A periodic-source inference diagnostic

On the original endpoint-inclusive 33^3 HIT mesh, draw exactly the historical
sample-keyed Gaussian in both arms. The tied arm copies each discarded
endpoint from its coordinate-derived unique representative at t=0 only.
Its covariance is P P^T with unit marginal variance; distinct physical
locations remain independent. Training, learned velocity, graph, Heun 50
solver, reference IDs and seed 5678 are unchanged. Observe accepted states
at steps 0,5,10,25,40,45,49,50, reporting pooled standardized endpoint-to-
representative RMS by channel, and final existing M49 physical metrics.
Do not interpret tied-source inference as in-distribution or as enforced
periodicity: the velocity can immediately break endpoint equality.

### M49.4 configurable exact-hop DiNAT (project adaptation)

For a directed local Boolean adjacency A1, A2 is the exact shortest-path
two-hop shell; A3 = supp(A2 A1) minus the identity and A1/A2 supports.
Compose sparse edges by shared intermediate vertex, coalesce repeated paths,
and remove shorter connections. No dense adjacency or mask is materialized.
The collator constructs shells once per cached native mesh; packed graphs
remain disconnected. In each block select hop from a repeated explicit
schedule, default (1,2), with separate topology/displacement/CSR cache per
hop. Self loops retain their existing meaning (all scheduled hops or local
one-hop only). The new (1,2,3) schedule changes neither geometric attention
equations nor Triton kernels. Nondefault schedules support full-mesh execution
only; existing partitioned/streamed executors are not qualified for them.
For open 33^3 Cartesian HIT, directed counts are 209088,608058,1243828.
A schedule's sum of hop lengths bounds one velocity evaluation's spatial
reach; it is not a measured effective receptive field or a bound on the
complete iterative generation process.

### M49.4E effective receptive field (project diagnostic)

For the fixed trained Flow Matching velocity model, with time, coordinates,
graph and graph-level conditioning fixed, evaluate the first derivative
J[i,j,a,b] = d v[i,a] / d x[j,b] in standardized convective conservative
state space. Freeze model parameters and use evaluation mode, not
inference/no-grad mode. One reverse-mode VJP per output channel at a
selected query node returns its full input derivative. Square derivatives
in float64 on CPU and sum over the named channel pairs to obtain
S_i(j) = ||J_ij||_F^2. For each shortest-path distance r from the query,
report the number of nodes, sum H(r), per-node mean G(r), and cumulative
fraction F(r) = sum_{s<=r} H(s) / sum_s H(s). R50/R90/R95 are the first
integer shell with cumulative fraction >=0.5/0.9/0.95; undefined if
the total sensitivity is zero. Separate momentum diagonal and off-diagonal
squared derivatives and retain all 25 ordered input/output channel pairs.
These are sensitivity statistics, not physical kinetic energies, attention
weights, signed correlations, or evidence of conservation or solenoidality.

First protocol: original open 33^3 HIT_LES_FORCED graph, original frozen
train scalers, validation positions N//4 and 3*N//4, one Gaussian per
stored node using the existing sample-keyed sampling source (seed 5678,
keys are reference IDs), reused at t=0,0.5,0.95 and across compatible
checkpoints. Probe x_t=(1-t)z+t*x_data with the existing time embedding.
Query Cartesian indices (16,16,16), (0,16,16), (0,0,0), independent of
exporter ordering. Verify complete open axial connectivity before using
Manhattan distance. Include all duplicated endpoints as independent input
degrees of freedom because the source model was trained on that graph.
Express path lengths in nondimensional units using the qualified spacing.
Use FP32 model evaluation and VJPs, production forward call (including
segmented graph_sizes), microbatch 1, original configured attention
backend. Report sensitivity beyond the sum-of-hop-length upper bound,
without masking it. One forward per sample/time is retained across
the three query nodes; five reverse VJPs per query. Default checkpoints
250,500,1000: 18 forwards and 270 backward evaluations across three jobs.
No training, source change, solver differentiation, or test field access.
The limited samples/locations/times are exploratory, not a population
estimate. Periodic/unique-node graphs and Full DiT need separate
qualification of distance and memory assumptions. The full ODE flow
can propagate information further than one learned velocity evaluation.


### M49.6 periodic quotient DiNAT (project adaptation)

Opt-in periodic_endpoint_policy=periodic_quotient, qualified only on native
endpoint-inclusive cubic HIT_LES_FORCED. Retain coordinate-derived canonical
representatives in native order; remap all original hexahedron vertices
through the existing endpoint correspondence (not the induced open submesh).
The geometry layer constructs and deduplicates native edges on these quotient
cells. Validate elementary native cells, cubic spacing, complete periodic
axial degree and minimum-image one-hop displacement. Exact-hop shells are
computed from that graph. On 33^3 stored / 32^3 physical locations: 32768
nodes, 32768 hex cells, 196608 directed one-hop edges, 589824 exact-two-hop
and 1245184 exact-three-hop edges.

All duplicate field values must agree exactly; no averaging, raw file
changes, or invented physical correspondence. Original box length L,
not the retained bounding box 31*dx, is divided by the same reference
coordinate length as the inputs. Metadata supplies the scalar length to
both training and generation. The original minimum-image function uses
target-to-source wrapped displacements in [-L*/2,L*/2). Both training and
sampling use segmented packed adaLN for this new policy.

Initial experiment: 10 layers, (1,2), relative-only embedding, iid Gaussian
on the unique physical nodes, FP32, same original effective batch 16,
frozen blocked membership, re-fit train-only scalers on the unique mesh.
No conservation projection, covariance prior, weighted loss, hop expansion
or solver change. Reconstruct stored endpoints only for existing metrics
and export. Zero endpoint jump is tautological; assess actual periodic
wrap increments, bulk divergence and spectra separately. Translation
equivariance is expected for cyclic shifts on this cubic lattice (up to
floating point), not rotational isotropy or divergence/conservation.
Full-mesh only; mixed periodic/open batches, unequal scalar lengths,
non-cubic/partially periodic meshes, weighted meshes and partitioned
execution are not qualified.


### M49 global integral audit (project diagnostic)
For uniform periodic HIT, use the 32^3 physical representatives and
uniform quadrature V/N, where V is the product of the original box side
lengths in meters. The reference fields retain native precision; FP64
nondimensionalization and accumulation. Saved generated nondimensional
FP32 states are accumulated in FP64 and dimensionalized with the frozen
named reference scales. Report mass [kg], momentum [kg m/s], and total
energy [J], as well as nondimensional means and their distributions.
For the original 33^3 representation, also report native equal-volume
hex quadrature (each cell contributes V_cell/8 at each vertex). Its
pushforward on the periodic quotient must be uniform; for inconsistent
generated endpoints, report the difference from the canonical unique
node quadrature explicitly. The two conventions coincide for valid
endpoint-identical fields. The audit uses only the frozen 800 training
and 180 validation snapshots and saved canonical unpaired validation
generations, checking reference IDs, native field order and FP32 reference
arrays. No test access, correction, clipping or new training. Mass is
a candidate invariant, subject to the actual simulation's balance;
forced global momentum and energy are not assumed fixed. Near-zero
reference variation is reported in absolute units rather than dividing
by a near-zero global mean or temporal variance.


### M50-P/M51 mean-constrained and alternative-path experiments

These are project hypotheses, not established sample-quality improvements.
For physical integration weights w_i, define m(q)=sum_i w_i*q_i/sum_i w_i
and Pq=q-m(q). For the qualified periodic HIT quotient w_i are uniform;
unknown meshes must supply physical weights. M50-P compares changing only
m(q) at the endpoint with a projected velocity P*v_theta+(m1-m0) on
m(t)=(1-t)*m0+t*m1. Only mass is constant for this case; the other four
global quantities are sampled jointly from the training population.

M51-A learns a linear conditional Flow Matching transport between P*x0
and P*x1 in the zero-mean subspace, supervised by target global momentum
and total energy. At inference sample these four means jointly from the
frozen train-only empirical prior, restore the fixed mass, and reconstruct
x=P*x+m1. M51-B learns the independent Gaussian trigonometric path
x_t=cos(pi*t/2)*x0+sin(pi*t/2)*x1 with its analytical time derivative as
target. Both use the same frozen affine standardization and equal-sample
MSE; projected output is part of the task in A. No incompressibility or
fixed momentum/energy constraint. See M50_AMPLITUDE_DIAGNOSTICS.md for
protocol, scope and qualifications.


### M47.12-P — random periodic-core Flow Matching (project hypothesis)

Use the qualified unique-node A3 periodic HIT graph, fixed train-only
standardizers, existing conditional linear iid Gaussian FM task and
unchanged relative-only 10-block DiNAT. For 128^3 parents choose a
uniformly translated 64^3 core per parent/epoch. Its 15-cell dependency
halo (94^3 read box) covers the sum of alternating one/two-hop radii;
loss is computed on the core only. Minimum-image geometry uses the
original period, not the crop width. For parent loss L = sum_i w_i e_i /
sum_i w_i, estimate L by (N/N_core) sum_{i in core} w_i e_i / sum_i w_i;
uniform translations give the original objective in expectation when
halo-core predictions agree. Per-parent losses remain equally weighted.
64^3 parents and all inference/validation use the full graph. One fresh
seed-42 run to E100; no inherited trained weights, no test-set access,
no projection/prior or sampler change. Fewer supervised nodes alter
gradient variance; exact core parity is a numerical qualification, not
evidence of statistical equivalence or successful covariance learning.
See M47_12_PRECISION_AND_PARTITION_TRAINING.md.


### M50 conservative-variable spectral report supplement

Apply the established Parseval identity to spatially centered conservative
variables on the common unique HIT cube. Evaluate saved M49 and M51
populations without changing the model, generation path, global means,
or data split. Use full-cube scalar shell power (absolute and
variance-normalized), so that the complete nonzero spectrum accounts
for each variable's within-realization variance. Unlike kinetic-energy
spectra, these powers are not specific kinetic energy and do not involve
division by density or a solenoidal projection. See
M50_AMPLITUDE_DIAGNOSTICS.md for protocol and limitations.


### M49 periodic global-attention extension
Project adaptation: global attention on the existing periodic quotient,
with no absolute coordinate projection. Compare minimum-image learned
relative bias (same equation as DiNAT) and fixed integer axial Fourier
RoPE (relative phase rotations of queries/keys). Both retain full softmax,
self pairs and adaLN-Zero. Same frozen M49 split, scalers and linear
Flow Matching path. No conservation or isotropy claim. See
M49_PERIODIC_FULL_DIT.md for definitions, qualification and limitations.


### Nine-layer hybrid DiNAT (M49)
Project hypothesis: replace attention in block 5 by all-pairs periodic
relative-bias FlexAttention, leaving blocks 1-4 and 6-9 as alternating
one-/two-hop attention, adaLN-Zero, initialization and FM objective
unchanged. Global self pairs included. Restricted to the qualified periodic
Cartesian quotient. Compare depth-matched sparse control when isolating
connectivity. See M49_HYBRID_DINAT.md.


### M47.13 generative path and diversity diagnostics

Project adaptation: compare matched Gaussian-to-DNS linear reference
probability paths with accepted Heun states and the learned tangent on
both distributions. Diagnose momentum Helmholtz rates and alignment,
zero-mode ensemble variance rates, marginal/joint conservative PDFs,
physical velocity when density is positive, and translation-aware
endpoint diversity. Separate training-thinned descriptive reference from
validation; do not touch test. Project hypothesis: prescribed training-only
global mean trajectories may improve fluctuation statistics. B1 endpoint
shift and B2 constant global tangent correction are opt-in inference
ablations, not Navier-Stokes-time conservation. No change to training.
See M47_13_DIAGNOSTICS.md.
