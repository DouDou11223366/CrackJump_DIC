# CausalSensor++

CausalSensor++ searches for low-cost interventions in driving simulations under a finite evaluation budget. M3-J allocates evaluations to geometric proposals and local refinement of verified positives. Given an evaluated history, the selector finds the least expensive positive and the least expensive positive that preserves the reference interaction.

## Run the example

Use Python 3.12. The example and unit tests run on a CPU with the dependencies in requirements.txt. Once installed, they run offline.

~~~sh
python -m pip install -r requirements.txt
python examples/demo.py
python -m unittest discover -s tests -v
~~~

The example supplies a fabricated scene and a deterministic mock evaluator. It exercises the original M3-J scheduler, the unrestricted and event-preserving selections, and selection across three response strengths. In this fixture it completes 12 queries and refines at slots 7, 9, and 11. The reported costs belong to the synthetic fixture.

## Use the search and selector

[examples/demo.py](examples/demo.py) constructs the scene seed, passes an evaluator callback to M3, and reads the returned records. The callback takes the ordered intervention objects and supplies per-model evaluated outcomes and evidence. [src/risk_audit.py](src/risk_audit.py) verifies the timed prefix and selects an eligible result. Strict event retention matches both the ordered edit axes and the full witness set of response model, event type, and affected object.

~~~sh
python src/risk_audit.py path/to/history.json
~~~

The JSON input supplies a scene identifier and one or more method histories under the histories key. Each history contains ordered records with intervention parameters, a request key, cost, completion time, and the full evaluator return. The example shows how the scheduler produces those records and how to pass them to the selector. The optional observed_speed_mps map supports target-speed pricing. Use a fresh output directory for a new search.

## File guide

### Search and refinement

| File | Responsibility |
| --- | --- |
| [src/m3_seed.py](src/m3_seed.py) | M3-J search loop, geometric seed scheduling, and budgeted refinement slots |
| [src/cpebo.py](src/cpebo.py) | Positive anchors, local interventions, and candidate scoring |
| [src/r10j_policy_multimechanism.py](src/r10j_policy_multimechanism.py) | Geometry-based proposal stream used by M3-J |
| [src/r10i_multimechanism_frontier.py](src/r10i_multimechanism_frontier.py) | Shared one- and two-target intervention proposal routines |
| [src/r10h_physics_seeded_frontier.py](src/r10h_physics_seeded_frontier.py) | Physics-informed seed proposals for different interaction mechanisms |
| [src/r10f_event_boundary.py](src/r10f_event_boundary.py) | Two-stage discovery and cost contraction routines |
| [src/r10d_frontier.py](src/r10d_frontier.py) | Budget configuration, request keys, and validated boundary search |
| [src/r10c_equal_budget_frontier.py](src/r10c_equal_budget_frontier.py) | Supporting search policies and full-evaluation budget handling |
| [src/r10_frontier.py](src/r10_frontier.py) | Continuous search foundations, intervention cost, and outcome classification |
| [src/r11_budgeted_mechanism_frontier.py](src/r11_budgeted_mechanism_frontier.py) | Mechanism ordering, verified anchors, and search signature helpers |

### Simulation and response laws

| File | Responsibility |
| --- | --- |
| [src/s3s4_closedloop.py](src/s3s4_closedloop.py) | Scene and agent state representations, input loading, and vehicle integration |
| [src/twinworld.py](src/twinworld.py) | Paired worlds, common exogenous inputs, and simulation state histories |
| [src/r10_consistent_worlds.py](src/r10_consistent_worlds.py) | Rollouts with a common plant and controller across the response hypotheses |
| [src/r10e_model_set.py](src/r10e_model_set.py) | Factual eligibility and paired event support across response laws |
| [src/r10b_credibility.py](src/r10b_credibility.py) | Factual baselines, model-set gating, and paired physical evidence |
| [src/r10_graph_dynamics.py](src/r10_graph_dynamics.py) | Continuous interventions, graph features, and action-sensitive dynamics |
| [src/r10b_interaction_residual.py](src/r10b_interaction_residual.py) | Physical-prior and fitted graph-residual response implementation |
| [src/r10c_interaction_model.py](src/r10c_interaction_model.py) | Graph-gated response architecture and fitting routine |
| [src/ocjid.py](src/ocjid.py) | Observation-conditioned joint dynamics, intent, and route responses |
| [src/jiicd.py](src/jiicd.py) | Supporting interaction and intent routines for multi-agent dynamics |
| [src/r3_model.py](src/r3_model.py) | Observed-state control corrections and route following |
| [src/r2_routes.py](src/r2_routes.py) | Candidate routes from observed state and static lane geometry |
| [src/jiicd_map.py](src/jiicd_map.py) | Static map parsing and geometric helpers |
| [src/s6_planner.py](src/s6_planner.py) | Reactive planning and nominal peer predictions |
| [src/s7_planners.py](src/s7_planners.py) | Lightweight progress-based planner implementations |
| [src/s17_active_planner.py](src/s17_active_planner.py) | Main controller with sampled action constraints |
| [src/eh_controller.py](src/eh_controller.py) | Alternative IDM and Pure Pursuit controller |

### Event evidence and result selection

| File | Responsibility |
| --- | --- |
| [src/r3_risk.py](src/r3_risk.py) | Oriented-box and continuous risk geometry |
| [src/s5s6_event_risk.py](src/s5s6_event_risk.py) | Pairwise risk signals and event geometry |
| [src/s10_events.py](src/s10_events.py) | Risk thresholds and attribution of events to an agent and a time |
| [src/s11_road.py](src/s11_road.py) | Vehicle footprint and drivable polygon geometry |
| [src/s12_road.py](src/s12_road.py) | Sampled road qualification with explicit unknown outcomes |
| [src/s15_events.py](src/s15_events.py) | Event qualification on a time grid, short runs, and missing samples |
| [src/eh_diagnostics.py](src/eh_diagnostics.py) | Witness, motion, and footprint summaries derived from evaluated states |
| [src/event_margin_loss.py](src/event_margin_loss.py) | Event-window margins and scalar feedback for the TPE comparator |
| [src/risk_audit.py](src/risk_audit.py) | Valid history checks, intervention costs, and strict witness-based selection |
| [src/retention.py](src/retention.py) | Select one intervention that retains the event across all supplied strengths |
| [src/cost_bounds.py](src/cost_bounds.py) | Bounds on utility contrasts when target speeds are unknown |
| [src/explain.py](src/explain.py) | Combine recorded-history selection, common-response checks, and cost bounds |

### Example and repository files

| File | Responsibility |
| --- | --- |
| [examples/demo.py](examples/demo.py) | Standalone CPU example with a synthetic scene and mock evaluator |
| [tests/test_event_rules.py](tests/test_event_rules.py) | Boundary tests for event duration, unknown samples, margins, and query accounting |
| [tests/test_paper.py](tests/test_paper.py) | Tests for synthetic search, witness constraints, retention, and cost bounds |
| [requirements.txt](requirements.txt) | Versions of NumPy and SciPy used by the example and tests |
| [.gitignore](.gitignore) | Ignore local environments, caches, datasets, outputs, and checkpoints |
| [LICENSE](LICENSE) | MIT license for the repository's source code and documentation |
| README.md | Setup, worked example, file inventory, and scope |

## Reproducibility scope

The public repository supports inspection and synthetic verification of the method. Dataset-based rollouts additionally require study-specific records and maps, fitted parameters, the original experiment adapters, and their timing environment. The synthetic example uses a deterministic mock evaluator and an engine clock. The experiment's own outer CPU accounting applies to its recorded comparisons.

Optional dataset loading uses pandas and PyArrow. Polygon footprint checks use Shapely 2. Model fitting in r10c_interaction_model.py uses PyTorch. These optional dependencies are separate from the synthetic example. AV2 trajectories and maps are available from the dataset provider under its terms. [Argoverse 2 data](https://www.argoverse.org/av2.html)
