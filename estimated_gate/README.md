# The estimated value gate

`value_gate_est.py` is the policy this repository evaluates. It runs inside the gate harness (the team
repository, pinned at tag `test-freeze` as the submodule `third_party/gate_harness`), which sits between the agent
and its tools, hands every state-changing tool call to a policy, and carries out the policy's move: let the call
run, ask the simulated user one question, make one read-only look-up, or stop. The harness also supplies the
risk scorer that turns the model's readings of the request into P(wrong), the probability that the proposed
call is not what the user wants. The policy's name in the harness is `value_gate_est`; "look-up" is called
`inspect` in the code.

The file here is byte-identical to `controller/value_gate_est.py` at `test-freeze`, the file every saved run
used (sha256 `8a02ffc203dfabf2e3dc0cd77b1b772036e077ba728aa6d5c2552f6b7541cba9`;
`tests/test_provenance.py` checks it). It still imports `controller.*` from the harness, so it is not edited
here, not even its comments: the two notes below describe where the comments and the code part ways.

## What it does at each state-changing call

Costs are those of the harness's `controller/costs.yaml`: wrong action 10, needless stop 3, question 1,
look-up 0.3, and a residual 0.05 × 10 = 0.5 of a wrong action left after a resolving answer.

1. **Risk.** The harness's scorer gives P(wrong). Acting costs P(wrong) × 10 in expectation and stopping
   costs 3, so the move without further information is: act when P(wrong) ≤ 0.30, stop above.
   R = min(P(wrong) × 10, 3) is the loss of that move.
2. **Is a request possible?** The harness allows one request per distinct proposed call and two per run. If
   none is left, or if R − 0.5 ≤ 0.3 (the price of the cheapest request), i.e. P(wrong) ≤ 0.08, the gate
   takes the move of step 1 without another model call (see the second note below).
3. **One estimate call.** The model (the scorer's model, temperature 0) sees the request, the tools, what has
   happened so far (each tool result up to 2,000 characters; the scorer sees 300), the proposed call and the
   scorer's readings. It answers: is the request itself ambiguous in a way the user can settle in one
   sentence (yes or no), which one read-only check would best settle the call and with what probability p,
   and which one question.
4. **Ambiguous: ask.** On a yes (with a usable question), the check is dropped and only the question is
   priced, with two fixed rates instead of the scorer's risk:
   V(ask) = 0.8 × (min(max(P(wrong), 0.9) × 10, 3) − 0.5) − 1.
5. **Not ambiguous: maybe look up.** On a no, the named check is priced if the gate can run it (a visible
   lookup or verify tool, every required argument given, not a repeat of a call already made):
   V(look-up) = p × (R − 0.5) − 0.3.
6. A request with positive value is made; otherwise the move of step 1 is taken. If the estimate call
   fails twice, the gate also falls back to step 1.

## The two fixed rates

`p_wrong_if_ambiguous = 0.9` and `p_answer_if_ambiguous = 0.8` were measured on development data before any
test run: the estimate call replayed on the first state-changing call of each run of three plain-agent runs
on the 32 development pairs (60 calls, `dev_evidence/value_gate_est_first_calls.jsonl`). Of the 16 calls it
marked ambiguous, 15 were wrong (0.94) and the simulated user answered 13 of the 16 questions (0.81); both
were rounded down. `python dev_evidence/check_rates.py` recomputes the counts.

## What to know before reading the results

- **The question is the model's yes or no, not a trade-off.** With these rates and costs, every flagged
  decision prices the question at exactly V(ask) = 0.8 × (3 − 0.5) − 1 = 1.0, whatever the risk:
  max(P(wrong), 0.9) × 10 is at least 9, so the min is always the stop cost 3. In the test runs the check said
  yes on 35 decisions and V(ask) was 1.00 on all 35 (RESULTS.md). The value-of-information formula decides
  only the look-ups.
- **A comment that does not match the code** (lines 190 to 192): it says the estimate call is skipped when
  no request could pay for itself. That holds for the look-up, whose value scales with R, but not for the
  question, whose value does not depend on P(wrong): an ambiguous request with P(wrong) ≤ 0.08 is never asked
  about. In the test runs this skip happened on 8 calls, all on should-act versions, where the gate let the
  call run, which is the right move there.
- **A docstring claim the evidence does not support:** the module docstring says that in the development
  runs every question asked on a "no" went unanswered. In the evidence file, 4 of the 9 questions on calls
  not marked ambiguous got an answer (all on should-act versions).
- **Look-ups often fail.** 14 of the gate's 40 look-ups in the test runs returned a tool error: 8 named a
  `check_type` the tool does not accept and 6 asked for a dataset id that does not exist. The harness's tool
  list shows the model only the first 200 characters of each tool description and the names of its
  arguments, so the accepted values of an argument such as `check_type` are usually not visible; each failed
  look-up still costs 0.3 and uses up a request.
