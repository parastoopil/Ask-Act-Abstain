"""The estimated value gate (policy name `value_gate_est` in the gate harness).

value_gate_est.py is byte-identical to controller/value_gate_est.py of the gate harness at tag test-freeze,
the file the saved runs used. It imports the harness (controller.gate, controller.scorer, controller.value_gate,
controller.costs), so import it with third_party/gate_harness on sys.path. Nothing is imported here, so importing
this package needs nothing. See README.md in this folder.
"""
