import numpy    as np
import warnings

from dataclasses import dataclass
from enum        import Enum
from functools   import cached_property
from pathlib     import Path

try:
    from qpsolvers   import solve_qp
except ModuleNotFoundError as NO_QPSOLVERS:
    _NO_QPSOLVERS = NO_QPSOLVERS
    solve_qp = None


from .       import spatial as kv
from .       import urdf
from .model  import Constraint


# Numeric stand-in for unbounded margins, keeps G/h and lb/ub finite for the solvers
_INF_BOUND = 1e6

# Returned by `_linearize_constraint` for position-level constraints when no horizon is given
_NEEDS_HORIZON = object()

class ObjectiveTypes(Enum):
    EQUALITY=0
    INEQUALITY=1


@dataclass
class Objective:
    type : ObjectiveTypes
    # Always a flattened vector
    expr : kv.KVArray
    gain : kv.KVArray
    weight : float | kv.KVArray | None=None

    def __post_init__(self):
        if not isinstance(self.expr, kv.KVArray):
            if isinstance(self.expr, np.ndarray):
                self.expr = kv.KVArray(self.expr)
            else:
                self.expr = kv.KVArray([self.expr])
        
        self.expr = self.expr.reshape((-1,))
        gain = kv.ones(self.expr.shape)
        self.gain   = gain * self.gain
        if self.weight is not None:
            if self.weight == 0:
                self.weight = None
            else:
                weight = kv.ones(self.expr.shape)
                self.weight = weight * self.weight

    @property
    def ndim(self) -> int:
        return len(self.expr)

    @property
    def is_soft(self) -> bool:
        return not self.is_hard

    @property
    def is_hard(self) -> bool:
        return self.weight is None



def _build_objective_matrix(objectives : dict[str, Objective],
                            control_symbols : list[kv.KVSymbol],
                            slack_padding : int=0) -> tuple[kv.KVArray, kv.KVArray, dict[str, tuple[int, int]], int]:
    # Putting soft constraints in a block makes matrix building easier
    objectives = dict([(n, o) for n, o in objectives.items() if o.is_hard] + [(n, o) for n, o in objectives.items() if o.is_soft])
    
    # Each dimension of each objective gets its own slack variable if it is soft
    soft_dims  = sum([o.ndim for o in objectives.values() if o.is_soft])

    left_col_blocks = kv.vstack([o.expr.jacobian(control_symbols) for o in objectives.values()])
    if slack_padding > 0:
        M = kv.hstack((left_col_blocks, kv.zeros((len(left_col_blocks), slack_padding))))
    else:
        M = left_col_blocks
    
    if soft_dims > 0:
        right_col = kv.vstack((kv.zeros((len(left_col_blocks) - soft_dims, soft_dims)),
                               kv.eye(sum([o.ndim for o in objectives.values() if o.is_soft]))))
        diag_weights = kv.hstack([o.weight for o in objectives.values() if o.is_soft])
        M = kv.hstack((M, right_col))
    else:
        diag_weights = None

    V = kv.hstack([o.gain for o in objectives.values()])

    objective_ranges = {}
    start = 0
    for on, o in objectives.items():
        objective_ranges[on] = (start, start + o.ndim - 1)
        start = start + o.ndim

    return M, V, objective_ranges, soft_dims, diag_weights


def _is_zero(e) -> bool:
    return e.is_zero if isinstance(e, kv.KVExpr) else e == 0


def _linearize_constraint(name            : str | Path,
                          constraint      : Constraint,
                          control_symbols : list[kv.KVSymbol],
                          horizon         : float | None,
                          vel_bound_scale : float) -> tuple[kv.KVArray, kv.KVExpr, kv.KVExpr] | object | None:
    """Linearizes `lb <= expr <= ub` in the control velocities x as `lo <= J x <= hi`.

    Position-level constraints `c(q)` are projected over `horizon` seconds: J = dc/dq,
    lo = (lb - c) / horizon, hi = (ub - c) / horizon.
    Velocity-level constraints `c(q, q_dot)` must be affine in the controlled velocities, and controlled
    positions may only appear in the coefficients of the velocities, as in a tangent `J(q) q_dot`:
    J = dc/dq_dot, lo = (lb - c|q_dot=0) * vel_bound_scale, hi = (ub - c|q_dot=0) * vel_bound_scale.
    Velocities of uncontrolled symbols are assumed to be zero. All other symbols are parameters
    which are read from the observation.

    Returns:
        (J, lo, hi) with J of shape (len(control_symbols),), None if the constraint
        is not influenced by the controls, or `_NEEDS_HORIZON` for a position-level
        constraint without a horizon.

    Raises:
        NotImplementedError: For constraints on accelerations or higher derivatives, velocity
                             constraints which are not affine in the controlled velocities, or
                             which contain controlled positions outside of the velocity coefficients.
    """
    expr = constraint.expr
    if not kv.is_symbolic(expr):
        return None

    vel_symbols = [s.derivative() for s in control_symbols]
    vel_set     = set(vel_symbols)

    if len(higher:=[s for s in expr.symbols if s.type > kv.KVSymbol.TYPE_VELOCITY]) > 0:
        raise NotImplementedError(f'Constraint {name} is defined over derivatives beyond velocity: {higher}')

    if len(uncontrolled_vel:=[s for s in expr.symbols if s.type == kv.KVSymbol.TYPE_VELOCITY and s not in vel_set]) > 0:
        expr = expr.substitute({s: 0 for s in uncontrolled_vel})

    # Constraint is formulated over velocities
    if len(expr.symbols & vel_set) > 0:
        J = expr.jacobian(vel_symbols).reshape((-1,))
        if len(J.symbols & vel_set) > 0:
            raise NotImplementedError(f'Constraint {name} is not affine in the controlled velocities.')
        c0     = expr.substitute({s: 0 for s in vel_symbols})
        if kv.is_symbolic(c0) and len(c0.symbols & set(control_symbols)) > 0:
            raise NotImplementedError(f'Constraint {name} mixes controlled positions and velocities outside of a tangent J(q) q_dot.')
        lo, hi = (constraint.lb - c0) * vel_bound_scale, (constraint.ub - c0) * vel_bound_scale
    # Constraint is formulated over positions
    elif len(expr.symbols & set(control_symbols)) > 0:
        if horizon is None:
            return _NEEDS_HORIZON
        J      = expr.jacobian(control_symbols).reshape((-1,))
        lo, hi = (constraint.lb - expr) / horizon, (constraint.ub - expr) / horizon
    else:
        return None

    if all(_is_zero(e) for e in J):
        return None
    return J, lo, hi


@dataclass
class _ConstraintSet:
    """Hard constraints `lo(q) <= J(q) x <= hi(q)` on the controls, split into box bounds
       on single controls and general rows for G/h.
    """
    box_idx     : np.ndarray        # Index of the bounded control per box row
    box_gain    : np.ndarray        # Constant coefficient `a` of `lo <= a * x_i <= hi`
    box_margins : kv.KVArray | None # (n_box, 2) [lo, hi]
    row_J       : kv.KVArray | None # (n_rows, n_controls)
    row_margins : kv.KVArray | None # (n_rows, 2) [lo, hi]

    @property
    def symbols(self) -> set[kv.Symbol]:
        return set().union(*[a.symbols for a in (self.box_margins, self.row_J, self.row_margins) if a is not None])

    def eval_box(self, q_obs : dict[kv.Symbol, float]) -> tuple[np.ndarray, np.ndarray]:
        """Velocity bounds (lo, hi) for the controls in `box_idx` with margins clamped to keep x = 0 feasible."""
        m      = np.clip(self.box_margins(q_obs), -_INF_BOUND, _INF_BOUND)
        lo, hi = np.minimum(m[:, 0], 0) / self.box_gain, np.maximum(m[:, 1], 0) / self.box_gain
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def eval_rows(self, q_obs : dict[kv.Symbol, float], n_x : int) -> tuple[np.ndarray, np.ndarray]:
        """Rows (G, h) of `G x <= h` over the full decision vector of size `n_x`, margins clamped as in `eval_box`."""
        J      = self.row_J(q_obs)
        m      = np.clip(self.row_margins(q_obs), -_INF_BOUND, _INF_BOUND)
        G      = np.zeros((2 * len(J), n_x))
        G[:len(J), :J.shape[1]] =  J
        G[len(J):, :J.shape[1]] = -J
        return G, np.hstack((np.maximum(m[:, 1], 0), -np.minimum(m[:, 0], 0)))


def _build_constraint_set(constraints     : dict[str | Path, Constraint],
                          control_symbols : list[kv.KVSymbol],
                          horizon         : float | None,
                          vel_bound_scale : float) -> _ConstraintSet:
    """Linearizes all constraints and sorts them into box bounds and general rows.
       A constraint is a box bound if its Jacobian has a single, constant non-zero entry.
    """
    box_idx, box_gain, box_margins = [], [], []
    row_J, row_margins             = [], []
    ignored                        = []
    for name, c in constraints.items():
        if (lin:=_linearize_constraint(name, c, control_symbols, horizon, vel_bound_scale)) is None:
            continue
        if lin is _NEEDS_HORIZON:
            ignored.append(str(name))
            continue
        J, lo, hi = lin
        nz        = [i for i, e in enumerate(J) if not _is_zero(e)]
        if len(nz) == 1 and not kv.is_symbolic(J[nz[0]]):
            box_idx.append(nz[0])
            box_gain.append(float(J[nz[0]]))
            box_margins.append([lo, hi])
        else:
            row_J.append(J)
            row_margins.append([lo, hi])

    if len(ignored) > 0:
        warnings.warn(f'No position_integration_factor given. Ignoring position-level constraints: {", ".join(ignored)}')

    return _ConstraintSet(box_idx     = np.asarray(box_idx, dtype=int),
                          box_gain    = np.asarray(box_gain, dtype=float),
                          box_margins = kv.array(box_margins) if len(box_margins) > 0 else None,
                          row_J       = kv.vstack(row_J)      if len(row_J) > 0       else None,
                          row_margins = kv.array(row_margins) if len(row_margins) > 0 else None)


class QPController:
    def __init__(self, robot : urdf.URDFObject,
                       objectives : dict[str, Objective],
                       control_symbols : list[kv.KVSymbol],
                       control_costs : dict[kv.KVSymbol],
                       default_control_cost=0.1,
                       dampening_factor : float=None,
                       vel_bound_scale : float=1.0,
                       position_integration_factor : float=None,
                       regularization_weight : dict[kv.Symbol, float] | float=None,
                       regularization_target : dict[kv.Symbol, float]=None,
                       lambda_damping : float=0,
                       solver : str='daqp',
                       constraints : dict[str | Path, Constraint]=None):
        """Instantiates a new QP-controller. 

        Args:
            robot (urdf.URDFObject): Robot object which is meant to be controlled.
            objectives (dict[str, Objective]): Named objectives to satisfy. Objectives with a weight != None
                                               will be interpreted as soft-objectives and receive a weighted
                                               slack variable. 
            control_symbols (list[kv.KVSymbol]): List of symbols to produce velocity values for.
            control_costs (dict[kv.KVSymbol]): Cost of using individual controls to satisfy problem.
            default_control_cost (float, optional): Default cost of control. Implicitly steady error of soft objectives.
                                                    Defaults to 0.1.
            dampening_factor (float, optional): Limits the range of the next inferred command to
                                                a fraction of the velocity limits. Functions like a
                                                curde acceleration limit. Defaults to None.
            vel_bound_scale (float, optional): Overall scaling factor to limit the maximum velocity. Defaults to 1.0.
            position_integration_factor (float, optional): Expected time in seconds between updates.
                                                           If given, position-level constraints are linearized over
                                                           this horizon so the velocity commands do not overshoot them.
                                                           Without it, position-level constraints are ignored. Defaults to None.
            regularization_weight (dict[kv.Symbol, float] | float, optional): Enables a regularization towards a target
                                                                              position. Defaults to None.
            regularization_target (dict[kv.Symbol, float], optional): Overrides default regularization target which is
                                                                      the center of the position limits. Defaults to None.
            lambda_damping (float, optional): If given, controls the scale of a regularization towards
                                              the last generated command. Defaults to 0.
            solver (str, optional): Name of the solver to use. Can be anything
                                    that can be loaded from `qpsolvers`. Defaults to 'daqp'.
            constraints (dict[str | Path, Constraint], optional): Constraints imposed as hard constraints on the QP.
                                                                  Constraints on a single control become bounds, all
                                                                  others rows of G. Margins to the bounds are clamped
                                                                  so that a zero command is always admissible.
                                                                  Defaults to `robot.all_constraints`.

        Raises:
            ImportError: When `qpsolvers` is not installed.
            ValueError: If a regularization target is given without a weight.
        """        """"""
        if solve_qp is None:
            raise ImportError(f'You do not have the "qpsolvers" package installed. Original exception: {_NO_QPSOLVERS}')

        self._robot  = robot
        self._solver = solver

        self._control_symbols = control_symbols
        self._eq_objectives   = {n: o for n, o in objectives.items() if o.type == ObjectiveTypes.EQUALITY}
        self._ineq_objectives = {n: o for n, o in objectives.items() if o.type == ObjectiveTypes.INEQUALITY}
        self._position_integration_factor = position_integration_factor

        self._dampening_factor = dampening_factor
        self._lamda_damping = lambda_damping

        # 
        if len(self._eq_objectives) > 0:
            self._A, self._b, A_obj_ranges, A_softdims, A_softweights = _build_objective_matrix(self._eq_objectives, control_symbols)
        else:
            self._A, self._b, A_obj_ranges, A_softdims, A_softweights = None, None, {}, 0, None

        if len(self._ineq_objectives) > 0:
            self._G, self._h, G_obj_ranges, G_softdims, G_softweights = _build_objective_matrix(self._ineq_objectives, control_symbols, slack_padding=A_softdims)
        else:
            self._G, self._h, G_obj_ranges, G_softdims, G_softweights = None, None, {}, 0, None

        if self._A is not None and G_softdims > 0:
            self._A = kv.hstack((self._A, kv.zeros((len(self._A), G_softdims))))

        self._costs = kv.diag(kv.hstack(([control_costs.get(v, default_control_cost) for v in control_symbols],
                                         (A_softweights if A_softweights is not None else []),
                                         (G_softweights if G_softweights is not None else []),
                                        )))
        self._costs += np.eye(len(self._costs)) * 2 * self._lamda_damping
        self._objective_cost_masks = {}
        cost_offset = len(control_symbols)
        for name in A_obj_ranges.keys():
            if not (o:=self._eq_objectives[name]).is_soft:
                continue

            cost_diag_mask = np.zeros(len(self._costs), dtype=bool)
            cost_diag_mask[cost_offset:cost_offset+o.ndim] = True
            self._objective_cost_masks[name] = cost_diag_mask
            cost_offset += o.ndim

        for name in G_obj_ranges.keys():
            if not (o:=self._ineq_objectives[name]).is_soft:
                continue

            cost_diag_mask = np.zeros(len(self._costs), dtype=bool)
            cost_diag_mask[cost_offset:cost_offset+o.ndim] = True
            self._objective_cost_masks[name] = cost_diag_mask
            cost_offset += o.ndim

        self._q_vel_limits = np.vstack([dict(zip(robot.q, robot.q_dot_limit)).get(s, [-1e6, 1e6]) for s in self._control_symbols]) * vel_bound_scale
        self._q_pos_limits = np.vstack([dict(zip(robot.q, robot.q_limit)).get(s, [-1e6, 1e6])     for s in self._control_symbols])
        if (extra_dims:=(G_softdims + A_softdims)) > 0:
            self._x_limits = np.vstack([self._q_vel_limits, [[-1e6, 1e6]]*extra_dims])
        else:
            self._x_limits = self._q_vel_limits.copy()

        self._constraints = _build_constraint_set(robot.all_constraints if constraints is None else constraints,
                                                  control_symbols,
                                                  position_integration_factor,
                                                  vel_bound_scale)

        self._regularization_weight = regularization_weight
        if regularization_weight is not None:
            # Holds this information for the entire x vector
            self._has_reg_target = np.zeros(len(self._x_limits), dtype=bool)
            if isinstance(regularization_weight, dict):
                self._regularization_weight = np.array([regularization_weight.get(c, 0) for c in self._control_symbols])
            else:
                self._regularization_weight = np.ones(len(self._control_symbols)) * regularization_weight

            if regularization_target is None:
                self._regularization_target = self._q_pos_limits.sum(axis=-1)[:len(self._control_symbols)] * 0.5
                self._has_reg_target[:len(self._control_symbols)] = self._regularization_weight != 0.0
            else:
                self._regularization_target = np.zeros(len(self._control_symbols))
                for x, c in enumerate(self._control_symbols):
                    if c in regularization_target:
                        if isinstance(regularization_weight, dict) and c not in regularization_weight:
                            raise ValueError(f'{c} has regularization target but no weight.')
                        self._has_reg_target[x] = True
                        self._regularization_target[x] = regularization_target[c]

        self.reset()

    @property
    def robot(self) -> urdf.URDFObject:
        return self._robot

    def reset(self):
        self._last_x_dot = None
        self._last_P     = None
        self._last_b     = None
        self._last_h     = None
        self._last_q     = None

    def last_objective_costs(self) -> dict[str, np.ndarray]:
        """Returns the results of the last evaluation."""
        if self._last_P is None:
            raise ValueError('Need to eval at least once.')
        
        return {n: self._last_P[m, m] for n, m in self._objective_cost_masks.items()}

    def eval(self, q_obs : dict[kv.Symbol, float]) -> dict[kv.Symbol, float]:
        """Produces a new velocity command, given current observations.

        Args:
            q_obs (dict[kv.Symbol, float]): State observation.

        Raises:
            ValueError: If QP-solver does not produce a solution.

        Returns:
            dict[kv.Symbol, float]: Map of command symbols to commands.
        """
        # (J(EE_vel))
        if self._last_x_dot is None:
            self._last_x_dot = np.zeros(len(self._x_limits))

        q_pos = np.asarray([q_obs[c] for c in self._control_symbols])

        # TODO: ADD ACCELERATION BOUND
        q = np.zeros(self._costs.shape[0])
        if self._regularization_weight is not None:
            q[:len(q_pos)] = (q_pos - self._regularization_target) * self._regularization_weight
            q[~self._has_reg_target] = 0

        q[:len(self._control_symbols)] -= 2 * self._lamda_damping * self._last_x_dot[:len(self._control_symbols)]

        self._last_q = q

        P = self._costs(q_obs)
        self._last_P = P
        A = self._A(q_obs) if self._A is not None else None
        b = self._b(q_obs) if self._b is not None else None
        self._last_b = b

        G = self._G(q_obs) if self._G is not None else None
        h = self._h(q_obs) if self._h is not None else None
        self._last_h = h

        if self._dampening_factor is not None:
            limits = (self._x_limits * self._dampening_factor) + self._last_x_dot[..., None]
            # Always clamp back to the original limits
            limits = np.asarray([np.max((limits.T[0], self._x_limits.T[0]), axis=0),
                                 np.min((limits.T[1], self._x_limits.T[1]), axis=0)]).T
        else:
            limits = self._x_limits

        if self._constraints.box_margins is not None:
            # Intersects the bounds with all box constraints. Their margins are clamped at zero,
            # so past a limit a control may not move further out but is never forced back.
            limits         = limits.copy()
            box_lo, box_hi = self._constraints.eval_box(q_obs)
            np.maximum.at(limits[:, 0], self._constraints.box_idx, box_lo)
            np.minimum.at(limits[:, 1], self._constraints.box_idx, box_hi)

        if self._constraints.row_J is not None:
            G_c, h_c = self._constraints.eval_rows(q_obs, len(self._x_limits))
            G        = G_c if G is None else np.vstack((G, G_c))
            h        = h_c if h is None else np.hstack((h, h_c))

        x_dot = solve_qp(P=P, q=q,
                         A=A, b=b, G=G, h=h,
                         lb=limits.T[0],
                         ub=limits.T[1],
                         solver=self._solver)
        if x_dot is None:
            raise ValueError('Solver has not returned anything. Indicates that there is no solution.')
        self._last_x_dot = x_dot
        return dict(zip(self._control_symbols, x_dot))
    
    def eval_objectives(self, q_obs : dict[kv.Symbol, float]) -> dict[str, np.ndarray]:
        """Evaluates all registered objectives given a state observation."""
        out = {}
        for n, o in list(self._eq_objectives.items()) + list(self._ineq_objectives.items()):
            out[n] = o.expr(q_obs)
        return out

    def is_satisfied(self, tol=1e-4) -> bool:
        """Short-hand to check if all objectives were satisfied by the last command
           to within tolerance.
        """
        if self._last_x_dot is None:
            return False
        return (np.abs(self._last_x_dot) <= tol).all()

    @cached_property
    def symbols(self) -> set[kv.Symbol]:
        return ((self._A.symbols if self._A is not None else set())
                | (self._G.symbols if self._G is not None else set())
                | (self._costs.symbols if self._costs is not None else set())
                | (self._b.symbols if self._b is not None else set())
                | (self._h.symbols if self._h is not None else set())
                | self._constraints.symbols
        )
                
