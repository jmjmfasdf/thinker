"""Differentiable arithmetic for the native Dynamic Thinker state machine.

Topology, legal actions and environment scheduling remain in cenv.  Native
nodes own a TorchNode only for the opt-in ``torch`` backend.  Return expressions
are stored as reward/value terms, not evaluated tensors: changing gamma can
revalue a carried tree without clearing its evidence or retaining old graphs.
"""
from dataclasses import dataclass
import copy
import math

import numpy as np

import torch


@dataclass(frozen=True)
class ReturnTerm:
    r: float
    v: float
    raw_value: bool = False


class PlanningTreeContext:
    def __init__(self, gamma, device="cpu", *, reward_clip=-1.0):
        self.device = torch.device(device)
        self.reward_clip = float(reward_clip)
        self.last_token = None
        self.gamma = torch.as_tensor(gamma, device=self.device)
        if not self.gamma.is_floating_point():
            self.gamma = self.gamma.float()
        self.set_gamma(self.gamma)

    def set_gamma(self, gamma):
        gamma = torch.as_tensor(gamma, device=self.device)
        if not gamma.is_floating_point():
            gamma = gamma.float()
        if gamma.numel() != 1 or not bool(torch.isfinite(gamma)) or not 0 < float(gamma.detach()) < 1:
            raise ValueError("planning gamma must be a finite scalar in (0, 1)")
        self.gamma = gamma.reshape(())

    def scalar(self, value):
        return self.gamma.new_tensor(value)

    def value(self, value, raw=False):
        value = self.scalar(value)
        if raw and self.reward_clip > 0:
            bound = self.reward_clip / (1 - self.gamma)
            value = torch.clamp(value, -bound, bound)
        return value

    def evaluate(self, terms, value, raw=False):
        result = self.value(value, raw)
        for reward in reversed(terms):
            result = self.scalar(reward) + self.gamma * result
        return result

    def cached_tree_reps(self):
        if self.last_token is None:
            return None
        return tree_representation(*self.last_token, record=False)


class TorchNode:
    def __init__(self, context, parent, action, logit, num_actions):
        self.context = context
        self.parent = parent
        self.action = int(action)
        self.logit = float(logit)
        self.num_actions = int(num_actions)
        self.children = []
        if parent is not None:
            parent.children.append(self)
        self.r = self.v = 0.0
        self.raw_value = False
        self.done = self.visited = False
        self.rollout_n = 0
        # Each saved path runs leaf -> this node.  Native node_refresh updates
        # r along every matching path, but v only at the path's leaf.
        self.paths = []
        self.trail = []
        self.trail_value = 0.0
        self.trail_value_raw = False

    def expand(self, reward, value, done, logits, raw_value=None):
        self.r, self.v, self.done = float(reward), float(value), bool(done)
        self.raw_value = raw_value is not None and not done
        if self.raw_value:
            self.v = float(raw_value)
        for child, logit in zip(self.children, logits):
            child.logit = float(logit)

    def visit(self):
        self.trail = []
        new_rollout = not self.visited
        path = []
        node = self
        while node is not None:
            node.trail.append(self.r)
            node.trail_value = self.v
            node.trail_value_raw = self.raw_value
            path.append(node)
            if new_rollout:
                node.paths.append(tuple(path))
            node = node.parent
        self.visited = True
        self.rollout_n += 1

    def returns(self):
        return [self.context.evaluate([n.r for n in reversed(path)], path[0].v,
                                      path[0].raw_value) for path in self.paths]

    def frozen_token(self, children=True):
        node = copy.copy(self)
        node.parent = None
        node.trail = list(self.trail)
        node.paths = [tuple(ReturnTerm(n.r, n.v, n.raw_value) for n in path) for path in self.paths]
        node.children = [n.frozen_token(False) for n in self.children] if children else []
        return node

    def mean(self):
        values = self.returns()
        return torch.stack(values).mean() if values else self.context.scalar(0)

    def maximum(self):
        values = self.returns()
        # max(dim) chooses the first tie, as the native strict > loop does.
        return torch.stack(values).max(dim=0).values if values else self.context.scalar(0)

    def max_q(self):
        return (self.maximum() - self.r) / self.context.gamma

    def statistics(self, detailed, enc_type=0, enc_f_type=0, mask_type=0):
        ctx = self.context
        width = 5 * self.num_actions + (6 if detailed else 3)
        if mask_type == 3:
            return ctx.gamma.new_zeros(width)

        def encode(x):
            if not enc_type:
                return x
            if enc_f_type == 0:
                return x.sign() * (torch.sqrt(x.abs() + 1) - 1) + .001 * x
            return x.sign() * torch.log1p(x.abs())

        zero = ctx.scalar(0)
        action = [ctx.scalar(int(i == self.action)) for i in range(self.num_actions)]
        out = action + [encode(ctx.scalar(self.r)), ctx.scalar(self.done),
                        encode(ctx.value(self.v, self.raw_value)) if mask_type != 2 else zero]
        policies, means, maxima, counts = [], [], [], []
        for index in range(self.num_actions):
            child = self.children[index] if index < len(self.children) else None
            policies.append(ctx.scalar(child.logit) if child is not None and mask_type != 2 else zero)
            visible = child is not None and mask_type not in (1, 2) and not (mask_type == 5 and not detailed)
            means.append(encode(child.mean()) if visible else zero)
            maxima.append(encode(child.maximum()) if visible and mask_type != 4 else zero)
            counts.append(ctx.scalar(math.log1p(child.rollout_n)) if visible else zero)
        out += policies + means + maxima + counts
        if detailed:
            if mask_type in (1, 2, 4):
                out += [zero, zero, zero]
            else:
                trail_r = ctx.evaluate(self.trail, 0.)
                rollout = ctx.evaluate(self.trail, self.trail_value, self.trail_value_raw)
                out += [encode((trail_r - self.r) / ctx.gamma),
                        encode((rollout - self.r) / ctx.gamma), encode(self.max_q())]
        return torch.stack(out)


def tree_representation(roots, cursors, context, resets, depths, steps, phases,
                        enc_type=0, enc_f_type=0, mask_type=0, *, record=True):
    # cenv's control engine deliberately runs under no_grad.  The tree-only
    # scope reconnects gamma without making the frozen world model trainable.
    if record:
        context.last_token = ([n.frozen_token() for n in roots], [n.frozen_token() for n in cursors],
                              context, tuple(resets), tuple(depths), tuple(steps), tuple(phases),
                              enc_type, enc_f_type, mask_type)
    with torch.set_grad_enabled(context.gamma.requires_grad):
        return _batched_tree_representation(
            roots, cursors, context, resets, depths, steps, phases,
            enc_type, enc_f_type, mask_type)


def _batched_tree_representation(roots, cursors, ctx, resets, depths, steps, phases,
                                 enc_type, enc_f_type, mask_type):
    """Pack CPU topology once, then evaluate all paths in parallel on device.

    Horner evaluation retains the scalar reward order. Padding is skipped, so
    short paths retain their original discount and bootstrap. Reductions reuse
    the same evaluated paths; max(dim) retains first-tie gradient semantics.
    Only Python/NumPy values survive this call (in last_token), never graphs.
    """
    batch, actions = len(roots), roots[0].num_actions
    root_width, cursor_width = 5 * actions + 6, 5 * actions + 3
    width = root_width + cursor_width + 5
    literals = np.zeros((batch, width), dtype=np.float64)
    encoded = np.zeros((batch, width), dtype=np.bool_)
    # Every expression is (leaf bootstrap, raw flag, leaf-first rewards).
    expressions, destinations, reductions, derived = [], [], [], []
    groups, node_groups = [], {}

    def expression(value, raw=False, rewards=()):
        index = len(expressions)
        expressions.append((value, raw, rewards))
        return index

    def group(node):
        key = id(node)
        if key not in node_groups:
            node_groups[key] = len(groups)
            groups.append([expression(path[0].v, path[0].raw_value,
                                      tuple(n.r for n in path)) for path in node.paths])
        return node_groups[key]

    for row, (root, cursor) in enumerate(zip(roots, cursors)):
        for node, offset, detailed in ((root, 0, True), (cursor, root_width, False)):
            if mask_type == 3:
                continue
            out = literals[row, offset:]
            enc = encoded[row, offset:]
            out[node.action] = 1
            out[actions:actions+2] = node.r, node.done
            enc[actions] = True
            if mask_type != 2:
                destinations.append((row * width + offset + actions + 2,
                                     expression(node.v, node.raw_value)))
                enc[actions+2] = True
            for i, child in enumerate(node.children[:actions]):
                if mask_type != 2:
                    out[actions+3+i] = child.logit
                visible = mask_type not in (1, 2) and not (mask_type == 5 and not detailed)
                if visible:
                    g = group(child)
                    reductions.append((row * width + offset + 2*actions+3+i, g, False))
                    enc[2*actions+3+i] = True
                    if mask_type != 4:
                        reductions.append((row * width + offset + 3*actions+3+i, g, True))
                        enc[3*actions+3+i] = True
                    out[4*actions+3+i] = math.log1p(child.rollout_n)
            if detailed and mask_type not in (1, 2, 4):
                pos = row * width + offset + 5*actions+3
                rewards = tuple(reversed(node.trail))
                derived.append((pos, expression(0., rewards=rewards), False, node.r))
                derived.append((pos+1, expression(node.trail_value, node.trail_value_raw, rewards),
                                False, node.r))
                derived.append((pos+2, group(node), True, node.r))
                enc[5*actions+3:5*actions+6] = True
        literals[row, -5:] = (resets[row], 0., math.log1p(steps[row]),
                               math.log1p(depths[row]), int(phases[row] == 0 and steps[row] == 0))

    gamma = ctx.gamma
    out = gamma.new_tensor(literals).flatten()
    # A sentinel handles empty paths/groups, including fully masked trees.
    depth = max((len(e[2]) for e in expressions), default=0)
    packed = np.zeros((depth + 3, len(expressions) + 1), dtype=np.float64)
    for i, (value, raw, rewards) in enumerate(expressions):
        packed[0, i], packed[1, i], packed[2, i] = value, raw, len(rewards)
        packed[3:3+len(rewards), i] = rewards
    data = gamma.new_tensor(packed)
    values = data[0]
    if ctx.reward_clip > 0:
        bound = ctx.reward_clip / (1 - gamma)
        values = torch.where(data[1].bool(), torch.clamp(values, -bound, bound), values)
    for i in range(depth):
        values = torch.where(data[2] > i, data[3+i] + gamma * values, values)

    if groups:
        sizes = [len(g) for g in groups]
        max_size = max(max(sizes), 1)
        indices = np.full((len(groups), max_size), len(expressions), dtype=np.int64)
        for i, g in enumerate(groups):
            indices[i, :len(g)] = g
        counts = torch.tensor(sizes, device=gamma.device, dtype=torch.long)
        gathered = values[torch.tensor(indices, device=gamma.device)]
        valid = torch.arange(max_size, device=gamma.device)[None, :] < counts[:, None]
        means = gathered.sum(dim=1) / counts.clamp_min(1)
        maxima = gathered.masked_fill(~valid, -torch.inf).max(dim=1).values
        maxima = torch.where(counts > 0, maxima, torch.zeros_like(maxima))
    else:
        means = maxima = gamma.new_empty(0)

    def indices(items):
        return torch.tensor(items, device=gamma.device, dtype=torch.long)

    if destinations:
        pos, source = zip(*destinations)
        out = out.index_copy(0, indices(pos), values[indices(source)])
    if reductions:
        pos, source, use_max = zip(*reductions)
        both = torch.cat((means, maxima))
        source = [i + (len(groups) if m else 0) for i, m in zip(source, use_max)]
        out = out.index_copy(0, indices(pos), both[indices(source)])
    if derived:
        pos, source, use_max, reward = zip(*derived)
        both = torch.cat((values, maxima))
        source = [i + (len(expressions)+1 if m else 0) for i, m in zip(source, use_max)]
        out = out.index_copy(0, indices(pos),
                             (both[indices(source)] - gamma.new_tensor(reward)) / gamma)
    if enc_type:
        if enc_f_type == 0:
            transformed = out.sign() * (torch.sqrt(out.abs() + 1) - 1) + .001 * out
        else:
            transformed = out.sign() * torch.log1p(out.abs())
        out = torch.where(torch.tensor(encoded.flatten(), device=gamma.device), transformed, out)
    tail_positions = torch.arange(batch, device=gamma.device) * width + width - 4
    out = out.index_copy(0, tail_positions, gamma ** indices(list(map(int, depths))))
    return out.view(batch, width)
