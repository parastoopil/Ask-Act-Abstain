# Third-party notices

This repository holds the estimated value gate, its evaluation and the saved runs. It depends on two
pieces of code it does not contain, both used as pinned git submodules, and on a public dataset.

## Gate harness (team repository, not redistributed here)

- Repository: <https://github.com/ShaikhHF/cmsc848n>, tag `test-freeze` (commit `1e7ae07`), checked out at
  `third_party/gate_harness`.
- It provides the tool-call gate the estimated value gate plugs into, the risk scorer, the cost settings,
  the run scripts, and the baseline policies this repository compares against. Every saved run in
  `four_way_results/` was produced with the code at that tag.
- It is shared code of the team project this work comes from. None of it is copied into this repository;
  its terms are those of its own repository.

## AgentAbstain code: MIT License

- Upstream: <https://github.com/AntiQuality/agentabstain>
- Copyright (c) 2026 The AgentAbstain Authors
- Licence: MIT. The full text is in `third_party/gate_harness/third_party/agentabstain/LICENSE` once the
  submodules are checked out, and in the upstream repository.

The harness uses a fork of the benchmark (<https://github.com/ShaikhHF/agentabstain>, commit `d136cfc`,
same MIT licence file), checked out at `third_party/gate_harness/third_party/agentabstain`. On top of upstream
commit `cfc3faf` the fork adds an `ask_user` tool answered by a simulated user, a read-only or
state-changing label for every tool, grading of the agent's final stance (act, ask or refuse), "ask" and
"inspect" versions of one preliminary task (`data/tasks/aaa_preliminary`, flight dates moved to 2027), and the
simulated-user change in `patches/user_sim_answers_the_gap.patch`. That patch file contains lines of the
MIT-licensed benchmark code as diff context; the notice above applies to them.

## AgentAbstain dataset: CC BY 4.0

- Dataset: <https://huggingface.co/datasets/antiquality/agentabstain>, used at revision
  `842228426c2a703347396501af61c7890972c7ee`
- Licence: Creative Commons Attribution 4.0 International, <https://creativecommons.org/licenses/by/4.0/>
- Credit: The AgentAbstain Authors

The saved runs in `four_way_results/` (and the development material in `dev_evidence/`) contain material
derived from this dataset: task instructions, system prompts, and the initial and final states of the
simulated environments, together with the outputs of the agent, the simulated user and the judge on those
tasks. They are shared under the same CC BY 4.0 terms. Changes from the dataset: the tasks were run, not
edited; the run records add the model outputs, the gate's decisions and the grades.

## Models

The runs were made with Anthropic's Claude Sonnet 4.6 (agent, risk scorer, the gate's estimate call,
simulated user) and Claude Opus 4.6 (judge). Model names appear in the saved runs because they identify
the experimental setup.
