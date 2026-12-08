"""Batched tree arithmetic must preserve scalar values and meta-gradients."""
import math

import numpy as np
import pytest
import torch

from thinker.planning_tree import PlanningTreeContext, TorchNode, tree_representation


def scalar_representation(roots, cursors, context, resets, depths, steps, phases,
                          enc_type=0, enc_f_type=0, mask_type=0):
    rows = []
    for root, cursor, reset, depth, step, phase in zip(roots, cursors, resets, depths, steps, phases):
        tail = torch.stack((context.scalar(reset), context.gamma ** int(depth),
                            context.scalar(math.log1p(step)), context.scalar(math.log1p(depth)),
                            context.scalar(int(phase == 0 and step == 0))))
        rows.append(torch.cat((root.statistics(True, enc_type, enc_f_type, mask_type),
                               cursor.statistics(False, enc_type, enc_f_type, mask_type), tail)))
    return torch.stack(rows)


def example_trees(context, batch=4, actions=3, depth=7):
    rng = np.random.RandomState(47)
    roots, cursors = [], []
    for env in range(batch):
        root = TorchNode(context, None, 0, 0., actions)
        nodes = [root]
        for level in range(depth):
            node = nodes[-1] if env % 2 == 0 else nodes[rng.randint(len(nodes))]
            node.expand(rng.randn(), rng.randn(), False, [],
                        raw_value=200. * (-1)**level if level % 3 == 0 else None)
            if not node.children:
                for a in range(actions):
                    TorchNode(context, node, a, float(rng.randn()), actions)
            node.visit()
            nodes.append(node.children[level % actions])
        # Refresh and revisit an existing node, as tree carry/model refresh do.
        nodes[1].expand(-.4, .7, env % 2 == 0, [])
        nodes[1].visit()
        roots.append(root)
        cursors.append(nodes[-2])
    return roots, cursors


@pytest.mark.parametrize('mask', range(6))
@pytest.mark.parametrize('encoding', [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_batch_matches_scalar_values_and_two_gamma_derivatives(mask, encoding, dtype):
    gamma = torch.tensor(.87, dtype=dtype, requires_grad=True)
    context = PlanningTreeContext(gamma, reward_clip=1.)
    roots, cursors = example_trees(context)
    args = (roots, cursors, context, [0, 1, 0, 1], [0, 1, 4, 3], [0, 3, 8, 5],
            [0, 0, 1, 0], *encoding, mask)
    actual, expected = tree_representation(*args), scalar_representation(*args)
    tolerance = dict(rtol=2e-5, atol=2e-5) if dtype == torch.float32 else dict(rtol=1e-12, atol=1e-11)
    torch.testing.assert_close(actual, expected, **tolerance)
    weight = torch.linspace(.1, 1., actual.numel(), dtype=dtype).view_as(actual)
    a1 = torch.autograd.grad((actual.square()*weight).sum(), gamma, create_graph=True)[0]
    e1 = torch.autograd.grad((expected.square()*weight).sum(), gamma, create_graph=True)[0]
    torch.testing.assert_close(a1, e1, **tolerance)
    a2 = torch.autograd.grad(a1, gamma)[0]
    e2 = torch.autograd.grad(e1, gamma)[0]
    torch.testing.assert_close(a2, e2, **tolerance)
    # Snapshot must survive live-node mutation and revalue without a stale graph.
    roots[0].expand(100., -200., True, [])
    context.set_gamma(torch.tensor(.72, dtype=dtype, requires_grad=True))
    snapshot_args = context.last_token
    torch.testing.assert_close(context.cached_tree_reps(), scalar_representation(*snapshot_args), **tolerance)
    context.set_gamma(torch.tensor(.87, dtype=dtype))
    torch.testing.assert_close(context.cached_tree_reps(), actual.detach(), rtol=0, atol=0)


def test_batch_max_keeps_first_tie_gradient():
    gamma = torch.tensor(.5, dtype=torch.float64, requires_grad=True)
    context = PlanningTreeContext(gamma)
    root = TorchNode(context, None, 0, 0., 2)
    root.expand(1., 0., False, [])
    root.visit()  # return=1, derivative=0; first tie must win.
    child = TorchNode(context, root, 0, 0., 2)
    TorchNode(context, root, 1, 0., 2)
    child.expand(-1., 2., False, [])
    child.visit()  # return=1+g*(-1+g*2)=1, derivative=1 at g=.5.
    args = ([root], [child], context, [0], [1], [1], [0])
    actual, expected = tree_representation(*args), scalar_representation(*args)
    pos = 5*2+5  # detailed root max_q
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual[0, pos], gamma)[0],
                               torch.autograd.grad(expected[0, pos], gamma)[0], rtol=0, atol=0)


def test_batch_empty_tree_without_gamma_grad():
    context = PlanningTreeContext(.99)
    node = TorchNode(context, None, 0, 0., 2)
    args = ([node], [node], context, [0], [0], [0], [0])
    actual = tree_representation(*args)
    torch.testing.assert_close(actual, scalar_representation(*args), rtol=0, atol=0)
    assert not actual.requires_grad
