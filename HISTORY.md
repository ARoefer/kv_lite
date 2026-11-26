# History

## 2026-11-26 — Hard joint constraints in `QPController`

- `QPController` imposed only one constraint per joint as a box bound, chosen as the "most constant"
  one from `URDFObject.q_limit`/`q_dot_limit`. The constraint expression was ignored, so coupled
  constraints (e.g. on `q1 - q2`) were applied as boxes on a single joint, and further or
  state-dependent constraints were dropped.
- The controller now linearizes every constraint from `URDFObject.all_constraints` (or a
  user-provided `constraints` dict) as a hard constraint. Single-control constraints become
  intersected bounds, everything else becomes rows of `G`/`h`. The zero-clamped margins from the
  previous position-limit fix are applied to all of them, so `x = 0` stays feasible.
- The dedicated `position_integration_factor` block in `eval` was replaced by this mechanism.
  Without a horizon, position-level constraints are ignored with a single warning.
- `URDFObject.all_constraints` returns a flat `dict[name, Constraint]` without duplicates.
- `test/test_qp_controller.py` sorts the control symbols. `robot.q` is built from a set, so the
  tests were dependent on `PYTHONHASHSEED`.
- Velocity constraints that contain controlled positions outside of the velocity coefficients
  (e.g. a damper `q + τ q̇ <= ub`) raise `NotImplementedError`. Linearizing them correctly would
  require checking them at both ends of the control horizon, which is not implemented.
- `URDFObject.q_limit`/`q_dot_limit` only consider constraints whose expression is the symbol
  itself. Before, any constraint touching the symbol could be chosen, so e.g. `-1 <= q1 q̇2 <= 1`
  could become the velocity limit of joint 2, depending on set ordering. Both properties share
  `_symbol_limits`.
- Mimic joints: kv_lite expresses a mimic's position as `m * q + b` of its leader, so the mimic's
  limits are constraints on the leader. These are now enforced (as scaled bounds), and no longer
  leak into the leader's `q_limit`/`q_dot_limit`. This was observed on the HSR torso lift
  (`hsrf.urdf`, `hsrb4s.urdf`) and is covered by an inline mimic URDF in the tests.
