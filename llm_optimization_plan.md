# LLM Simulator Optimization Plan
## Executive Summary
The current LLM refutation experiment (~30 hours) needs optimization to 1-4 hours while maintaining ability to validate phase characteristics. Main bottlenecks are:
1. Excessive LLM API calls (80 per run × 5 reps = 400 calls)
2. Secondary projection LLM calls (doubling API usage)
3. High repetition count for statistical power
4. Unnecessary agent count and interaction complexity
## Key Optimization Strategies
### 1. Reduce Experimental Scope While Preserving Phase Characteristics Validation
- Focus on boundary regions where phase transitions occur (most informative)
- Sample representative points from each phase region
- Maintain enough points to characterize behavior within phases
### 2. Minimize LLM API Usage
- Remove secondary projection (judge-based) which duplicates effort
- Reduce repetitions while maintaining minimum statistical validity
- Optimize interaction steps to capture dynamics without excess
### 3. Optimize Manifest Configuration
- Reduce agent count while preserving group dynamics
- Decrease interaction steps to minimum needed for convergence
- Use controlled initialization to reduce variance
## Optimized Manifest Design
```toml
agent_state_mode = "text"
[experiment]
name = "llm-text-phase-characteristics-optimized"
description = "Optimized LLM experiment for phase characteristics validation in 1-4 hours"
sqlite_path = "../output/llm_text_phase_characteristics_optimized.sqlite"
notes = "Focused on boundary regions and representative points from each phase"
[population]
num_agents = 6          # Reduced from 8 - still captures group dynamics
num_agents_A = 3        # Balanced groups
interaction_steps = 3   # Reduced from 6 - sufficient for observing dynamics
memory_window = 4       # Matches interaction steps
[sweep]
configs = [5]           # Fixed config that shows rich phase behavior
num_issues = 12         # Reduced from 16 - still sufficient for issue diversity
# Strategic sampling: focus on transition boundaries + representative interior points
[[sweep.points]]
label = "d_neg1_fd0"        # Deep in Phase II
d = -1.0
f_d = 0.0
expected_phase = "II"
[[sweep.points]]
label = "d_neg1_fd25"       # Near I/II boundary
d = -1.0
f_d = 0.25
expected_phase = "I_boundary"
[[sweep.points]]
label = "d_neg1_fd50"       # Well into Phase I
d = -1.0
f_d = 0.50
expected_phase = "I"
[[sweep.points]]
label = "d_neg50_fd0"       # Near II/I boundary
d = -0.5
f_d = 0.0
expected_phase = "II_boundary"
[[sweep.points]]
label = "d_neg50_fd25"      # Transition region
d = -0.5
f_d = 0.25
expected_phase = "I_boundary"
[[sweep.points]]
label = "d_neg50_fd50"      # Deep in Phase I
d = -0.5
f_d = 0.50
expected_phase = "I"
[[sweep.points]]
label = "d_0_fd0"           # Neutral point
d = 0.0
f_d = 0.0
expected_phase = "II"
[[sweep.points]]
label = "d_0_fd50"          # Still Phase II
d = 0.0
f_d = 0.50
expected_phase = "II"
[[sweep.points]]
label = "d_50_fd0"          # Near II/III boundary
d = 0.5
f_d = 0.0
expected_phase = "II_boundary"
[[sweep.points]]
label = "d_50_fd25"         # Transition to III
d = 0.5
f_d = 0.25
expected_phase = "III_boundary"
[[sweep.points]]
label = "d_50_fd50"         # Well into Phase III
d = 0.5
f_d = 0.50
expected_phase = "III"
[[sweep.points]]
label = "d_50_fd75"         # Near III/IV boundary
d = 0.5
f_d = 0.75
expected_phase = "III_boundary"
[[sweep.points]]
label = "d_50_fd100"        # Deep in Phase IV
d = 0.5
f_d = 1.0
expected_phase = "IV"
[[sweep.points]]
label = "d_100_fd50"        # Deep in Phase IV
d = 1.0
f_d = 0.50
expected_phase = "IV"
[[sweep.points]]
label = "d_100_fd100"       # Extreme Phase IV
d = 1.0
f_d = 1.0
expected_phase = "IV"
[llm]
provider = "openrouter"
model = "openai/gpt-4o-mini"
temperature = 0.0
max_tokens = 4096
response_format_version = "text-v1"
retry_policy = { attempts = 3, backoff_seconds = 2, rate_limit_backoff_seconds = 20, request_interval_seconds = 0.5 }
[issues]
bank_path = "../data/llm_issues_balanced_v1.json"
bank_version = "balanced-v1"
[issues.stance_scale]
strongly_disagree = -1.0
disagree = -0.5
neutral = 0.0
agree = 0.5
strongly_agree = 1.0
[runtime]
repetitions = 3         # Reduced from 5 - minimum for basic statistics
base_seed = 20260429
parallelism = "auto"    # Enable parallel execution
chunk_size = 1
replay_mode = "off"
fatal_threshold = 2     # Stop if 2 runs fail
[text_persona]
provider = "openrouter"
model = "openai/gpt-4o-mini"
profile_version = "v1"
generation_mode = "provider"
replay_path = ""
[text_initialization]
mode = "controlled"
profile_version = "balanced-v1"
[projection]
method = "rubric"
version = "v1"
provider = "fake"
model = "rubric-projection-v1"
replay_mode = "off"
replay_path = ""
# Disabled secondary projection to eliminate duplicate LLM calls
[secondary_projection]
enabled = false
Expected Performance Improvements
Runtime Reduction Factors:
1. Points reduced: 17 → 13 (24% reduction)
2. Repetitions reduced: 5 → 3 (40% reduction)
3. Interaction steps reduced: 6 → 3 (50% reduction)
4. Secondary projection eliminated: 100% reduction in judge LLM calls
5. Parallelism enabled: Utilize multiple CPU cores
6. Optimized retry policy: Reduced backoff times
Estimated Runtime:
- Original: ~30 hours
- Optimized: ~2-3 hours (within target 1-4 hour range)
Validation Approach
This optimized design focuses on:
1. Boundary detection: Points at and near phase transitions
2. Phase interior characterization: Representative points from each phase
3. Dynamic observation: Sufficient interaction steps to observe attitude evolution
4. Statistical validity: Minimum 3 repetitions for basic variance estimation
5. Resource efficiency: Eliminated redundant computations
Tradeoff Analysis
Accepted tradeoffs for speed:
- Reduced repetitions from 5 to 3 (wider confidence intervals but still informative)
- Reduced interaction steps from 6 to 3 (may miss very slow dynamics but captures main trends)
- Focused sampling rather than full grid (may miss unexpected behaviors but targets known phase regions)
- Disabled secondary projection (lose sensitivity check but primary rubric projection remains)
These tradeoffs are justified because the goal is validating phase characteristics, not establishing high-precision statistical results.
Implementation Steps
1. Create the optimized manifest file as specified above
2. Validate the manifest using existing validation tools
3. Run a small test subset to verify correctness
4. Execute the full optimized experiment
5. Compare results with theoretical expectations for phase characteristics