# Copyright (c) 2026 Adrian Röfer, Robot Learning Lab, University of Freiburg
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Hard constraint handling of ``QPController``.

A two-joint arm whose objective asks every joint for a fixed velocity: the command that
comes back is then exactly the velocity bound the controller derived for that joint.
Additional constraints are registered on the robot's model before building the controller.
"""

import numpy  as np
import pytest

from pathlib import Path

import kv_lite as kv

from kv_lite.control import QPController, Objective, ObjectiveTypes
from kv_lite.model   import Constraint


URDF = """<robot name="arm">
  <link name="base"/><link name="l1"/><link name="l2"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" velocity="2.0" effort="1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.5" upper="0.5" velocity="2.0" effort="1"/></joint>
</robot>"""

HORIZON = 0.1    # [s] position_integration_factor
V_MAX   = 2.0    # [rad/s] velocity limit of both joints
PUSH    = 10.0   # [rad/s] requested velocity, beyond V_MAX so that the bounds always bind


def _robot() -> kv.urdf.URDFObject:
    return kv.urdf.load_urdf(kv.Model(), URDF)


def _controller(goal_vel    : np.ndarray,
                weight      : float | None=1000.0,
                constraints : dict[str, Constraint]=None,
                controls    : list[str]=None,
                horizon     : float | None=HORIZON) -> tuple[QPController, list]:
    """Controller asking each controlled joint for ``goal_vel``, soft by default so the bounds win.
       ``constraints`` are added to the model, ``controls`` selects the controlled joints by name.
    """
    robot = _robot()
    for cn, c in (constraints or {}).items():
        robot.model.add_constraint(cn, c)
    q     = sorted(robot.q) if controls is None else [robot.get_joint(j).position for j in controls]
    track = Objective(ObjectiveTypes.EQUALITY, expr=kv.array(q), gain=np.asarray(goal_vel, float), weight=weight)
    return QPController(robot, {'track': track}, control_symbols=q, control_costs={},
                        position_integration_factor=horizon), q


def _q(name : str) -> kv.KVSymbol:
    """Position symbol of joint ``name`` of the test arm."""
    return kv.Position(Path('arm') / name)


def _command(ctrl : QPController, q : list, positions : list[float]) -> np.ndarray:
    cmd = ctrl.eval(dict(zip(q, positions)))
    return np.array([cmd[s] for s in q])


def test_velocity_is_capped_to_reach_the_limit_within_the_horizon():
    ctrl, q = _controller([PUSH, -PUSH])
    cmd     = _command(ctrl, q, [0.95, -0.45])
    np.testing.assert_allclose(cmd, [0.05 / HORIZON, -0.05 / HORIZON], atol=1e-6)


def test_far_from_the_limits_the_velocity_limits_apply():
    ctrl, q = _controller([PUSH, -PUSH])
    np.testing.assert_allclose(_command(ctrl, q, [0.0, 0.0]), [V_MAX, -V_MAX], atol=1e-6)


def test_velocity_limits_are_not_overwritten_by_a_solve():
    ctrl, q = _controller([PUSH, PUSH])
    before  = ctrl._x_limits.copy()
    _command(ctrl, q, [0.99, 0.49])
    np.testing.assert_array_equal(ctrl._x_limits, before)
    np.testing.assert_allclose(_command(ctrl, q, [0.0, 0.0]), [V_MAX, V_MAX], atol=1e-6)


@pytest.mark.parametrize('weight', [1000.0, None])
def test_past_a_limit_the_qp_stays_feasible(weight):
    """A joint far past its limit may not move further out, and is not forced back."""
    ctrl, q = _controller([0.0, 0.0], weight=weight)
    np.testing.assert_allclose(_command(ctrl, q, [1.5, -1.0]), [0.0, 0.0], atol=1e-6)


def test_past_a_limit_the_joint_may_move_back_but_not_further_out():
    ctrl, q = _controller([PUSH, -PUSH])                 # both pushing further out
    np.testing.assert_allclose(_command(ctrl, q, [1.5, -1.0]), [0.0, 0.0], atol=1e-6)

    ctrl, q = _controller([-PUSH, PUSH])                 # both heading back inside
    np.testing.assert_allclose(_command(ctrl, q, [1.5, -1.0]), [-V_MAX, V_MAX], atol=1e-6)


def test_all_constraints_lists_every_joint_constraint_once():
    robot = _robot()
    robot.model.add_constraint('coupled', Constraint(-np.inf, 0.5, _q('j1') + _q('j2')))
    names = {str(n) for n in robot.all_constraints}
    assert names == {'coupled'} | {f'arm/{j}/{t}' for j in ('j1', 'j2') for t in ('position', 'velocity')}


def test_coupled_position_constraint_is_respected():
    ctrl, q = _controller([PUSH, PUSH], constraints={'coupled': Constraint(-np.inf, 0.5, _q('j1') + _q('j2'))})
    cmd     = _command(ctrl, q, [0.2, 0.2])
    np.testing.assert_allclose(cmd, [0.5, 0.5], atol=1e-5)     # (0.5 - 0.4) / HORIZON, split evenly


def test_state_dependent_bound_with_uncontrolled_parameter():
    """j2 <= j1 with only j2 controlled: j1 is read from the observation, its own limits are skipped."""
    ctrl, q = _controller([PUSH], constraints={'follow': Constraint(-np.inf, _q('j1'), _q('j2'))}, controls=['j2'])
    cmd     = ctrl.eval({_q('j1'): 0.3, _q('j2'): 0.2})
    np.testing.assert_allclose(cmd[_q('j2')], 0.1 / HORIZON, atol=1e-5)


def test_multiple_box_constraints_on_one_joint_are_intersected():
    ctrl, q = _controller([PUSH, PUSH], constraints={'slow': Constraint(-0.3, 0.3, _q('j1').derivative())})
    np.testing.assert_allclose(_command(ctrl, q, [0.0, 0.0]), [0.3, V_MAX], atol=1e-5)


def test_velocity_constraint_on_sum_of_joint_velocities():
    q_dot_sum = _q('j1').derivative() + _q('j2').derivative()
    ctrl, q   = _controller([PUSH, PUSH], constraints={'sum_vel': Constraint(-1.0, 1.0, q_dot_sum)})
    cmd       = _command(ctrl, q, [0.0, 0.0])
    np.testing.assert_allclose(cmd, [0.5, 0.5], atol=1e-5)


@pytest.mark.parametrize('weight', [1000.0, None])
def test_past_a_coupled_limit_the_qp_stays_feasible(weight):
    coupled = {'coupled': Constraint(-np.inf, 0.5, _q('j1') + _q('j2'))}
    ctrl, q = _controller([0.0, 0.0], weight=weight, constraints=coupled)
    np.testing.assert_allclose(_command(ctrl, q, [0.4, 0.4]), [0.0, 0.0], atol=1e-5)


def test_past_a_coupled_limit_the_joints_may_move_back_but_not_further_out():
    coupled = {'coupled': Constraint(-np.inf, 0.5, _q('j1') + _q('j2'))}
    ctrl, q = _controller([PUSH, PUSH], constraints=coupled)
    assert _command(ctrl, q, [0.4, 0.4]).sum() <= 1e-5

    ctrl, q = _controller([-PUSH, -PUSH], constraints=coupled)
    np.testing.assert_allclose(_command(ctrl, q, [0.4, 0.4]), [-V_MAX, -V_MAX], atol=1e-5)


def test_without_horizon_position_constraints_are_ignored_with_a_warning():
    with pytest.warns(UserWarning, match='position_integration_factor'):
        ctrl, q = _controller([PUSH, PUSH], horizon=None)
    np.testing.assert_allclose(_command(ctrl, q, [0.95, 0.45]), [V_MAX, V_MAX], atol=1e-5)


def test_velocity_constraint_that_is_not_affine_raises():
    with pytest.raises(NotImplementedError):
        _controller([PUSH, PUSH], constraints={'quad': Constraint(-1.0, 1.0, _q('j1').derivative() ** 2)})


def test_velocity_constraint_with_an_additive_controlled_position_raises():
    damper = Constraint(-np.inf, 0.5, _q('j1') + 0.5 * _q('j1').derivative())
    with pytest.raises(NotImplementedError, match='mixes controlled positions and velocities'):
        _controller([PUSH, PUSH], constraints={'damper': damper})


def test_velocity_constraint_with_position_dependent_coefficient_is_accepted():
    """Positions in the coefficients of a tangent J(q) q_dot are evaluated from the observation."""
    scaled  = Constraint(-1.0, 1.0, _q('j1') * _q('j2').derivative())
    ctrl, q = _controller([PUSH, PUSH], constraints={'scaled': scaled})
    np.testing.assert_allclose(_command(ctrl, q, [0.8, 0.0]), [V_MAX, 1.0 / 0.8], atol=1e-5)


def test_joint_limits_ignore_constraints_on_other_expressions():
    robot = _robot()
    robot.model.add_constraint('scaled',  Constraint(-1.0, 1.0, _q('j1') * _q('j2').derivative()))
    robot.model.add_constraint('coupled', Constraint(-0.1, 0.1, _q('j1') + _q('j2')))
    order = [robot.q.index(_q(j)) for j in ('j1', 'j2')]
    np.testing.assert_array_equal(robot.q_dot_limit[order], [[-V_MAX, V_MAX], [-V_MAX, V_MAX]])
    np.testing.assert_array_equal(robot.q_limit[order],     [[-1.0, 1.0], [-0.5, 0.5]])


# The mimic joint's limits are tighter than the leader's own: lift in [0, 0.5], |lift_dot| <= 0.4
MIMIC_URDF = """<robot name="lifter">
  <link name="base"/><link name="lift_link"/><link name="torso_link"/>
  <joint name="lift" type="prismatic"><parent link="base"/><child link="lift_link"/><axis xyz="0 0 1"/>
    <limit lower="0.0" upper="1.0" velocity="1.0" effort="1"/></joint>
  <joint name="torso" type="prismatic"><parent link="lift_link"/><child link="torso_link"/><axis xyz="0 0 1"/>
    <limit lower="-0.25" upper="0.0" velocity="0.2" effort="1"/>
    <mimic joint="lift" multiplier="-0.5" offset="0.0"/></joint>
</robot>"""


def _mimic_controller(goal_vel : float) -> tuple[QPController, kv.KVSymbol]:
    robot = kv.urdf.load_urdf(kv.Model(), MIMIC_URDF)
    lift  = robot.get_joint('lift').position
    track = Objective(ObjectiveTypes.EQUALITY, expr=kv.array([lift]), gain=np.array([goal_vel]), weight=1000.0)
    return QPController(robot, {'track': track}, control_symbols=[lift], control_costs={},
                        position_integration_factor=HORIZON), lift


def test_mimic_constraints_do_not_replace_the_leader_joint_limits():
    robot = kv.urdf.load_urdf(kv.Model(), MIMIC_URDF)
    assert robot.q == [robot.get_joint('lift').position]
    np.testing.assert_array_equal(robot.q_limit,     [[0.0, 1.0]])
    np.testing.assert_array_equal(robot.q_dot_limit, [[-1.0, 1.0]])


@pytest.mark.parametrize('goal_vel, position, expected', [( PUSH, 0.0,  0.4),               # mimic velocity limit
                                                          ( PUSH, 0.48, 0.02 / HORIZON),    # mimic position limit
                                                          (-PUSH, 0.02, -0.02 / HORIZON),   # shared lower limit
                                                          ( PUSH, 0.6,  0.0)])              # past the mimic limit
def test_mimic_joint_limits_constrain_the_leader(goal_vel, position, expected):
    ctrl, lift = _mimic_controller(goal_vel)
    np.testing.assert_allclose(ctrl.eval({lift: position})[lift], expected, atol=1e-5)
