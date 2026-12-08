from types import SimpleNamespace

import numpy as np
import pytest
import torch

from thinker.cenv import cModelWrapper
from thinker.planning_tree import PlanningTreeContext, TorchNode
from test_dynamic_cenv import FakeVectorEnv, FakeModel, TerminalFakeModel, _flags


@pytest.mark.parametrize("reset_mode", [0, 1])
@pytest.mark.parametrize("carry", [False, True])
@pytest.mark.parametrize("terminal", [False, True])
def test_torch_tree_matches_native(reset_mode, carry, terminal):
    wrappers, models = [], []
    for backend in ("cython", "torch"):
        flags = _flags(cap=7, max_depth=4, tree_carry=carry)
        flags.reset_mode = reset_mode
        flags.planning_backend = backend
        model = (TerminalFakeModel if terminal else FakeModel)(5)
        wrappers.append(cModelWrapper(FakeVectorEnv(env_n=3), 3, flags, model))
        models.append(model)
    try:
        states = [w.reset(m) for w, m in zip(wrappers, models)]
        rng = np.random.RandomState(12)
        for _ in range(70):
            np.testing.assert_allclose(states[0][0]["tree_reps"], states[1][0]["tree_reps"], atol=3e-5, rtol=2e-5)
            legal = states[0][-1]["legal_control_mask"].numpy()
            controls = np.array([rng.choice(np.flatnonzero(row)) if row.any() else 0 for row in legal])
            primary = rng.randint(0, 5, size=3)
            states = [w.step((primary, controls), m) for w, m in zip(wrappers, models)]
            for key, value in states[0][-1].items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value, states[1][-1][key], atol=3e-5, rtol=2e-5)
    finally:
        for w in wrappers:
            w.close()


def test_tree_gamma_gradient_matches_finite_difference_and_revalues():
    gamma = torch.tensor(.91, dtype=torch.float64, requires_grad=True)
    ctx = PlanningTreeContext(gamma)
    root = TorchNode(ctx, None, 0, 0, 2)
    root.expand(0, 2, False, [])
    a = TorchNode(ctx, root, 0, 0, 2)
    TorchNode(ctx, root, 1, 0, 2)
    root.visit()
    a.expand(1, 3, False, [])
    b = TorchNode(ctx, a, 0, 0, 2)
    TorchNode(ctx, a, 1, 0, 2)
    a.visit()
    b.expand(4, 5, False, [])
    b.visit()
    def objective():
        return root.statistics(True).square().sum()
    analytic = torch.autograd.grad(objective(), gamma)[0]
    eps = 1e-5
    ctx.set_gamma(gamma.detach() + eps)
    plus = objective()
    ctx.set_gamma(gamma.detach() - eps)
    minus = objective()
    torch.testing.assert_close(analytic, (plus-minus)/(2*eps), rtol=1e-7, atol=1e-6)
    assert analytic.abs() > 0


def test_functional_adam_matches_live_without_mutation():
    import copy
    from thinker.planning_meta import functional_adam
    p = torch.nn.Parameter(torch.tensor([1., -2., .3], dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=.003, eps=1e-8)
    p.grad = torch.tensor([.1, -.3, .2], dtype=p.dtype)
    opt.step()
    before, state = p.detach().clone(), copy.deepcopy(opt.state_dict())
    phi = torch.tensor(.7, dtype=p.dtype, requires_grad=True)
    g = phi * torch.tensor([.6, -.1, .3], dtype=p.dtype)
    fast = functional_adam({"p": p.detach().clone()}, {"p": g}, opt, {id(p): "p"})["p"]
    assert torch.equal(before, p)
    assert torch.equal(state["state"][0]["exp_avg"], opt.state[p]["exp_avg"])
    p.grad = g.detach()
    opt.step()
    torch.testing.assert_close(fast, p, rtol=1e-12, atol=1e-12)
    assert torch.isfinite(torch.autograd.grad(fast.sum(), phi)[0])


def test_vtrace_keeps_only_meta_discount_path():
    from thinker.core.vtrace import compute_v_trace
    gamma = torch.tensor(.8, dtype=torch.float64, requires_grad=True)
    values = torch.tensor([[.2], [.4]], dtype=gamma.dtype, requires_grad=True)
    def target(discount, differentiable):
        return compute_v_trace(torch.zeros_like(values), discount.expand_as(values),
            torch.ones_like(values), values, values[-1], -1,
            differentiable_discount=differentiable).vs.sum()
    value = target(gamma, True)
    derivative = torch.autograd.grad(value, (gamma, values), allow_unused=True)
    assert derivative[1] is None
    eps = 1e-5
    numerical = (target(gamma.detach()+eps, False)-target(gamma.detach()-eps, False))/(2*eps)
    torch.testing.assert_close(derivative[0], numerical, rtol=1e-8, atol=1e-8)
    assert not target(gamma, False).requires_grad


def test_raw_value_clipping_has_gamma_derivative():
    gamma = torch.tensor(.8, dtype=torch.float64, requires_grad=True)
    context = PlanningTreeContext(gamma, reward_clip=1.)
    root = TorchNode(context, None, 0, 0, 2)
    root.expand(0., 5., False, [], raw_value=100.)
    value = root.statistics(True)[4]  # A=2: action, reward, terminal, value
    torch.testing.assert_close(value, 1/(1-gamma))
    torch.testing.assert_close(torch.autograd.grad(value, gamma)[0], 1/(1-gamma).square())


def test_paired_score_gradient_matches_exact_enumeration():
    from thinker.planning_meta import paired_bc_surrogate
    phi = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    p = phi.sigmoid()
    costs = (3*phi, 1+phi.square())
    expected = torch.autograd.grad((1-p)*costs[0]+p*costs[1], phi, retain_graph=True)[0]
    estimate = 0.
    for a in (0, 1):
        for b in (0, 1):
            results = [SimpleNamespace(
                meta_nll=torch.stack((phi*0, costs[x])).view(1, 2),
                score_mask=torch.tensor([[False, True]]),
                # A burn-in choice must get credit for its scored suffix.
                meta_search_log_probs=((0, (p if x else 1-p).log().view(1)),),
            ) for x in (a, b)]
            objective, _, _ = paired_bc_surrogate(results)
            gradient = torch.autograd.grad(objective, phi, retain_graph=True)[0]
            estimate += ((p if a else 1-p)*(p if b else 1-p)).detach()*gradient
    torch.testing.assert_close(estimate, expected, rtol=1e-12, atol=1e-12)



def _simultaneous_paired_gradients(fast, gamma, cost, raw, rollout):
    from thinker.planning_meta import paired_bc_surrogate
    results = [rollout(fast, gamma, cost) for _ in range(2)]
    objective, pathwise, _ = paired_bc_surrogate(results)
    gradient = torch.autograd.grad(objective, raw, retain_graph=True)[0]
    path = torch.autograd.grad(pathwise, raw)[0]
    return gradient, path, pathwise.detach()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_sequential_outer_matches_simultaneous(seed, device):
    from thinker.planning_meta import functional_adam, sequential_paired_bc_gradients
    dtype = torch.float64
    raw = torch.tensor([.7, -.9], device=device, dtype=dtype, requires_grad=True)
    parameter = torch.nn.Parameter(torch.tensor([.2, -.5, .8], device=device, dtype=dtype))
    optimizer = torch.optim.Adam([parameter], lr=.01)
    parameter.grad = torch.tensor([.1, -.2, .3], device=device, dtype=dtype)
    optimizer.step()
    before = parameter.detach().clone()
    def inner():
        g = torch.sin(parameter * raw[0]) + raw[1].square() * parameter
        fast = functional_adam({"p": parameter}, {"p": g}, optimizer, {id(parameter): "p"})
        fast["unused"] = raw.square()
        fast["fixed"] = raw.detach()
        return fast, raw[0].sigmoid(), raw[1].exp()
    mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]], device=device, dtype=torch.bool)
    def rollout(fast, gamma, cost):
        state = fast["p"].sum().expand(2)
        nlls, choices, execution = [], [], []
        for cursor in range(4):
            # Both generators are exercised on GPU, too.
            offset = torch.rand((), dtype=dtype).to(device)
            p = (state + gamma - cost + offset).sigmoid()
            chosen = torch.bernoulli(p)
            execution.append(chosen.detach().long())
            choices.append((cursor, torch.where(chosen.bool(), p, 1-p).log()))
            state = torch.tanh(state + chosen * gamma + fast["p"][cursor % 3])
            nlls.append((state-cost).square()+.1)
        return SimpleNamespace(meta_nll=torch.stack(nlls, 1), score_mask=mask,
                               meta_search_log_probs=choices, meta_execution_trace=torch.stack(execution))
    torch.manual_seed(seed)
    expected = _simultaneous_paired_gradients(*inner(), raw, rollout)
    expected_rng = torch.get_rng_state()
    expected_cuda_rng = torch.cuda.get_rng_state(device) if device == "cuda" else None
    torch.manual_seed(seed)
    actual = sequential_paired_bc_gradients(*inner(), raw, rollout)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    if device == "cuda":
        assert torch.equal(torch.cuda.get_rng_state(device), expected_cuda_rng)
    torch.testing.assert_close(parameter, before, rtol=0, atol=0)
    assert raw.grad is None


@pytest.mark.parametrize("fail", [False, True])
def test_sequential_outer_scopes_cudnn_replay_settings(fail):
    from thinker.planning_meta import sequential_paired_bc_gradients
    raw = torch.tensor([.2, -.4], requires_grad=True)
    calls = 0
    def rollout(fast, gamma, cost):
        nonlocal calls
        calls += 1
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.enabled
        assert torch.backends.cudnn.allow_tf32
        if fail and calls == 3:
            raise RuntimeError("injected replay failure")
        return SimpleNamespace(meta_nll=(fast["p"]+gamma+cost).square().view(1, 1),
                               score_mask=torch.ones(1, 1, dtype=torch.bool),
                               meta_search_log_probs=())
    # Defaults in a new Ray worker differ from settings in the train driver.
    # The scoped fix must also work when benchmarking was enabled upstream.
    with torch.backends.cudnn.flags(enabled=True, benchmark=True,
                                    deterministic=False, allow_tf32=True):
        if fail:
            with pytest.raises(RuntimeError, match="injected replay failure"):
                sequential_paired_bc_gradients({"p": raw.sum()}, raw[0].sigmoid(),
                                                raw[1].exp(), raw, rollout)
        else:
            result = sequential_paired_bc_gradients({"p": raw.sum()}, raw[0].sigmoid(),
                                                    raw[1].exp(), raw, rollout)
            assert all(torch.isfinite(v).all() for v in result)
            assert calls == 4
        assert not torch.backends.cudnn.deterministic
        assert torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.enabled
        assert torch.backends.cudnn.allow_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay regression")
def test_sequential_outer_convolution_matches_simultaneous():
    from thinker.planning_meta import sequential_paired_bc_gradients
    torch.manual_seed(701)
    # Exercise the convolution path absent from the scalar RNG regression.
    images = torch.randn(4, 16, 16, 16, device="cuda")
    weight = torch.randn(8, 16, 3, 3, device="cuda") * .01
    raw = torch.tensor([.2, -.4], device="cuda", requires_grad=True)
    def inner():
        return {"conv": weight * raw[0].sigmoid()}, raw[0].sigmoid(), raw[1].exp()
    def rollout(fast, gamma, cost):
        state = images
        costs, logps, trace = [], [], []
        for cursor in range(3):
            features = torch.nn.functional.conv2d(state, fast["conv"], padding=1)
            logits = features.mean((2, 3)) * gamma - cost
            choice = torch.distributions.Categorical(logits=logits).sample()
            logp = logits.log_softmax(-1).gather(1, choice[:, None]).squeeze(1)
            logps.append((cursor, logp))
            trace.append(choice)
            costs.append(features.square().mean((1, 2, 3)) + logp.square())
            state = state + choice[:, None, None, None] * .01
        return SimpleNamespace(meta_nll=torch.stack(costs, 1),
                               score_mask=torch.ones(4, 3, dtype=torch.bool, device="cuda"),
                               meta_search_log_probs=logps, meta_execution_trace=torch.stack(trace))
    with torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                    deterministic=True, allow_tf32=True):
        torch.manual_seed(101)
        expected = _simultaneous_paired_gradients(*inner(), raw, rollout)
    with torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                    deterministic=False, allow_tf32=True):
        torch.manual_seed(101)
        actual = sequential_paired_bc_gradients(*inner(), raw, rollout)
        assert not torch.backends.cudnn.deterministic
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed, reference, rtol=2e-5, atol=2e-6)


def test_sequential_outer_rejects_changed_replay():
    from thinker.planning_meta import sequential_paired_bc_gradients
    raw = torch.tensor([.2, -.4], requires_grad=True)
    calls = 0
    def rollout(fast, gamma, cost):
        nonlocal calls
        calls += 1
        return SimpleNamespace(meta_nll=(fast["p"] + calls).view(1, 1),
                               score_mask=torch.ones(1, 1, dtype=torch.bool),
                               meta_search_log_probs=())
    with pytest.raises(RuntimeError, match="stochastic trajectory"):
        sequential_paired_bc_gradients({"p": raw.sum()}, raw[0].sigmoid(), raw[1].exp(), raw, rollout)


def test_sequential_outer_rejects_changed_actions_with_equal_costs():
    from thinker.planning_meta import sequential_paired_bc_gradients
    raw = torch.tensor([.2, -.4], requires_grad=True)
    calls = 0
    def rollout(fast, gamma, cost):
        nonlocal calls
        calls += 1
        return SimpleNamespace(meta_nll=fast["p"].view(1, 1),
                               score_mask=torch.ones(1, 1, dtype=torch.bool),
                               meta_search_log_probs=(),
                               meta_execution_trace=torch.tensor([[calls]]))
    with pytest.raises(RuntimeError, match="stochastic trajectory"):
        sequential_paired_bc_gradients({"p": raw.sum()}, raw[0].sigmoid(), raw[1].exp(), raw, rollout)


def test_higher_order_gru_matches_standard_cell():
    from thinker.core.rnn import MaskedGRU
    torch.manual_seed(72)
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        reference = MaskedGRU(5, 7).to(device).double()
        meta = MaskedGRU(5, 7, higher_order=True).to(device).double()
        meta.load_state_dict(reference.state_dict())
        x = torch.randn(3, 2, 5, device=device, dtype=torch.float64, requires_grad=True)
        actual = meta(x)[0]
        torch.testing.assert_close(actual, reference(x)[0], rtol=1e-12, atol=1e-12)
        first = torch.autograd.grad(actual.square().sum(), x, create_graph=True)[0]
        assert torch.isfinite(torch.autograd.grad(first.sum(), x)[0]).all()


def test_revalue_preserves_emitted_reset_token():
    flags = _flags(cap=7, max_depth=4)
    flags.planning_backend = "torch"
    model = FakeModel(5)
    wrapper = cModelWrapper(FakeVectorEnv(env_n=1), 1, flags, model)
    try:
        wrapper.reset(model)
        wrapper.step((np.array([1]), np.array([0])), model)
        emitted = wrapper.step((np.array([2]), np.array([1])), model)[0]["tree_reps"]
        wrapper.set_planning_gamma(flags.discounting)
        torch.testing.assert_close(emitted, wrapper.planning_current_state(), rtol=0, atol=0)
        from thinker.main import Env
        flags.planning_meta_enabled = True
        local_model = SimpleNamespace(flags=SimpleNamespace())
        env = SimpleNamespace(flags=flags, model_net=local_model, env=SimpleNamespace(env=wrapper))
        updated = Env.apply_planning_parameters(env, .8, .002, 4)
        assert not torch.equal(emitted, updated)
        assert flags.discounting == .8 and flags.think_cost == .002
        assert env.planning_parameter_version == 4
    finally:
        wrapper.close()


def test_recorder_binds_learned_values_but_preserves_other_identity(tmp_path):
    from tests.test_visual_behav_recorder import _checkpoint_bundle
    from thinker.planning_meta import PlanningMetaParameters
    import visual_behav as recorder
    import copy
    root, config = _checkpoint_bundle(tmp_path)
    bundle = recorder.resolve_checkpoint_bundle(root, stable_polls=1, stable_interval_seconds=0)
    config.update(planning_meta_enabled=True, discounting=.99, think_cost=.0001)
    parameters = PlanningMetaParameters(.98, .0002)
    gamma, cost = (float(v.detach()) for v in parameters.values())
    actor = dict(real_step=5000000, flags=dict(config, discounting=gamma, think_cost=cost),
        actor_net_state_dict=dict(planning_gamma=torch.tensor(gamma), planning_cost=torch.tensor(cost),
                                 planning_version=torch.tensor(3)),
        planning_meta_state=dict(schema=1, gamma=gamma, think_cost=cost, updates=3,
                                 parameters=parameters.state_dict()))
    model = dict(real_step=5000000, flags=dict(config), model_net_state_dict=dict(weight=torch.ones(1)),
                 planning_parameters=dict(gamma=.99, think_cost=.0001, version=2))
    result = recorder._validate_loaded_checkpoint_payloads(actor, model, bundle,
        config_xpid=config['xpid'], config_mapping=config)
    assert result['actor_real_step'] == 5000000
    bad = copy.deepcopy(model)
    bad['flags']['max_depth'] += 1
    with pytest.raises(recorder.VisualBehaviorError, match='flags differ'):
        recorder._validate_loaded_checkpoint_payloads(actor, bad, bundle,
            config_xpid=config['xpid'], config_mapping=config)


def test_configuration_and_meta_schedule_fail_closed():
    from thinker import util
    from thinker.planning_meta import configure_meta, PlanningMetaLearner
    import copy
    from pathlib import Path
    config = str(Path(__file__).resolve().parents[1]/'config/planning_meta.yaml')
    flags = util.create_setting(args=['--config', config], save_flags=False)
    assert flags.planning_backend == 'torch' and flags.batch_length == 8
    assert flags.actor_batch_size == flags.icopro_batch_size == 16
    assert flags.max_depth == flags.rec_t == flags.max_search_steps == 15
    from gymnasium import spaces
    from thinker.model_net import ModelNet
    model = ModelNet(spaces.Box(0, 255, (12, 84, 84), dtype=np.uint8),
                     spaces.Discrete(6), flags, frame_stack_n=4)
    assert any(isinstance(m, torch.nn.GroupNorm) for m in model.sr_net.RNN.modules())
    for key, value in [('float16', True), ('voc_gru_connected', False),
                       ('icopro_holdout_sessions', '4'), ('planning_meta_samples', 1),
                       ('autotune', True), ('noise_enable', True),
                       ('batch_length', 0), ('batch_length', -1),
                       ('batch_length', 6.5), ('batch_length', True)]:
        bad = copy.copy(flags)
        setattr(bad, key, value)
        with pytest.raises(ValueError):
            configure_meta(bad)
    meta = PlanningMetaLearner.__new__(PlanningMetaLearner)
    meta.learner = SimpleNamespace(flags=flags, real_step=flags.planning_meta_warmup_steps-1)
    meta.actor_updates = 31
    assert not meta.due()
    meta.learner.real_step += 1
    assert meta.due()
    meta.actor_updates += 1
    assert not meta.due()


@pytest.mark.parametrize("scored_length", [6, 8])
def test_real_learner_meta_step(tmp_path, monkeypatch, scored_length):
    from tests.test_dynamic_voc_learner import _exact_projection_learner_flags, _rollout, _NullWriter
    from tests.test_dynamic_imitation_actor import _FrozenFakeModel
    from thinker.learn_actor import SActorLearner
    from thinker.dynamic_imitation import DynamicImitationRunner
    from thinker.planning_meta import configure_meta
    from gymnasium import spaces
    from collections import namedtuple
    import thinker.planning_meta as meta_module

    flags = _exact_projection_learner_flags(tmp_path, "meta-integration")
    flags.planning_meta_enabled = True
    flags.planning_meta_every = 1
    flags.planning_meta_warmup_steps = 0
    flags.planning_meta_batch_size = 1
    flags.voc_gru_connected = True
    flags.voc_critic_parameterization = "common_contrast_v1"
    flags.voc_gru_gradient_scale = 10.
    flags.batch_length = scored_length
    flags.icopro_burn_in_steps = 16
    flags.icopro_data_path = "synthetic-test-only"
    flags.icopro_holdout_sessions = ""
    flags.icopro_train_sessions = "1,2,3,4"
    configure_meta(flags)
    (tmp_path/flags.xpid).mkdir()
    actor, rollout, core = _rollout(flags)
    import copy
    resume_actor = copy.deepcopy(actor)
    monkeypatch.setattr("thinker.learn_actor.FileWriter", lambda **kw: _NullWriter())
    monkeypatch.setattr(SActorLearner, "_init_imitation_components", lambda self: None)
    learner = SActorLearner(None, {}, flags, actor, torch.device("cpu"))
    model = _FrozenFakeModel(5)
    model.flags = flags
    actor.online_real_state_space = model.observation_space
    learner.bc_model_net = model
    learner.bc_runner = DynamicImitationRunner(actor, model, flags, device="cpu")
    edges = flags.icopro_burn_in_steps + scored_length
    batch = dict(obs_seq=np.zeros((1, edges + 1, 4, 8, 8), np.uint8),
                 actions_seq=np.zeros((1, edges), np.int64),
                 initial_prev_action=np.zeros(1, np.int64),
                 score_mask=np.array([False]*16+[True]*scored_length))
    learner.bc_loader = SimpleNamespace(rng=np.random.default_rng(10),
                                       get_sequence_batch=lambda **kw: batch)
    def real_bc():
        learner._planning_inner_batch = batch
        learner._planning_inner_rng = (torch.get_rng_state(), None)
        return learner.bc_runner.rollout(batch, tree_carry=True, training=True)
    learner._maybe_compute_imitation = real_bc
    fast_snapshots = []
    functional_step = meta_module.functional_adam
    def capture_fast(*args, **kwargs):
        fast = functional_step(*args, **kwargs)
        fast_snapshots.append({k: v.detach().clone() for k, v in fast.items()})
        return fast
    monkeypatch.setattr(meta_module, "functional_adam", capture_fast)
    MetaOut = namedtuple("MetaOut", rollout._fields+("planning_version",))
    rollout = MetaOut(*rollout, torch.zeros_like(rollout.done, dtype=torch.long))
    initial_metric_fields = set(learner.planning_meta.metrics)
    before = learner.planning_meta.parameters.raw.detach().clone()

    # Reference the old ordering using the same real batch, frozen Adam
    # history and outer RNG. Then compare the deferred preparation against it.
    meta = learner.planning_meta
    actual_prepare = meta.prepare
    ordinary_compute = learner.compute_losses
    reference = {}
    def reference_before_backward(*args, **kwargs):
        result = ordinary_compute(*args, **kwargs)
        rng = copy.deepcopy(meta.rng.bit_generator.state)
        metrics = dict(meta.metrics)
        # Reference the previous simultaneous outer graphs as well as the
        # previous placement before the real backward.
        with monkeypatch.context() as patch:
            patch.setattr(meta_module, "sequential_paired_bc_gradients", _simultaneous_paired_gradients)
            actual_prepare((rollout, core), learner._planning_inner_batch,
                           learner._planning_inner_rng)
        reference['pending'] = meta.pending.clone()
        reference['metrics'] = dict(meta.metrics)
        meta.rng.bit_generator.state = rng
        meta.metrics = metrics
        meta.pending = None
        return result

    def prepare_after_backward(*args, **kwargs):
        parameters = list(actor.parameters())
        gradients = [None if p.grad is None else p.grad.clone() for p in parameters]
        assert any(g is not None and g.abs().sum() > 0 for g in gradients)
        weights = [p.detach().clone() for p in parameters]
        staged = [None if g is None else g.clone()
                  for g in learner._voc_gru_adapter.pending]
        actual_prepare(*args, **kwargs)
        torch.testing.assert_close(meta.pending, reference['pending'], rtol=1e-6, atol=1e-8)
        for key in ('meta_nll', 'gamma_gradient', 'lambda_gradient',
                    'pathwise_gradient_norm', 'score_gradient_norm'):
            assert meta.metrics[key] == pytest.approx(reference['metrics'][key], rel=1e-6, abs=1e-8)
        for p, weight, gradient in zip(parameters, weights, gradients):
            torch.testing.assert_close(p, weight, rtol=0, atol=0)
            if gradient is None:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, gradient, rtol=0, atol=0)
        for old, new in zip(staged, learner._voc_gru_adapter.pending):
            if old is None:
                assert new is None
            else:
                torch.testing.assert_close(new, old, rtol=0, atol=0)

    with monkeypatch.context() as patch:
        patch.setattr(learner, 'compute_losses', reference_before_backward)
        patch.setattr(meta, 'prepare', prepare_after_backward)
        learner.consume_data((rollout, core))
    assert learner.planning_meta.updates == 1
    assert set(learner.planning_meta.metrics) == initial_metric_fields
    assert int(actor.planning_version) == 1
    assert torch.isfinite(learner.planning_meta.parameters.raw).all()
    assert not torch.equal(before, learner.planning_meta.parameters.raw)
    assert model.anchor.grad is None
    raw = learner.planning_meta.parameters.raw
    assert all(p is not raw for opt in (learner.optimizer, learner.voc_optimizer)
               for group in opt.param_groups for p in group['params'])
    assert learner.planning_meta.metrics["gamma_gradient"] != 0
    assert learner.planning_meta.metrics["lambda_gradient"] != 0
    for name, p in actor.named_parameters():
        if not name.startswith("voc_gate_head."):
            torch.testing.assert_close(p, fast_snapshots[-1][name], rtol=2e-5, atol=2e-7, msg=name)

    # An unsupported VOC batch must retain the initial CSV schema as well.
    actual_losses = SActorLearner.compute_losses
    def no_voc_losses(self, *args, **kwargs):
        losses, aux = actual_losses(self, *args, **kwargs)
        losses.pop("_voc_total_loss", None)
        return losses, aux
    with monkeypatch.context() as patch:
        patch.setattr(SActorLearner, "compute_losses", no_voc_losses)
        learner.planning_meta.prepare((rollout, core), batch, (torch.get_rng_state(), None))
    assert learner.planning_meta.pending is None
    assert learner.planning_meta.metrics["skipped_no_voc_support"] == 1
    assert set(learner.planning_meta.metrics) == initial_metric_fields

    learner.save_checkpoint()
    resume_flags = copy.deepcopy(flags)
    resume_flags.ckp = True
    resumed_learner = SActorLearner(None, {}, resume_flags, resume_actor, torch.device("cpu"))
    assert resumed_learner.planning_meta.updates == 1
    torch.testing.assert_close(resumed_learner.planning_meta.parameters.raw,
                               learner.planning_meta.parameters.raw, rtol=0, atol=0)

    # Persist and restore all meta state, then take the same next update.
    import copy
    state = copy.deepcopy(learner.planning_meta.state_dict())
    checkpoint = dict(planning_meta_state=state, actor_net_state_dict=actor.state_dict())
    restored_flags = copy.deepcopy(flags)
    restored_flags.discounting, restored_flags.think_cost = .99, .0001
    meta_module.restore_checkpoint_planning(restored_flags, checkpoint)
    assert restored_flags.discounting == flags.discounting
    replica_actor = SimpleNamespace(planning_gamma=actor.planning_gamma.clone(),
        planning_cost=actor.planning_cost.clone(), planning_version=actor.planning_version.clone())
    replica = SimpleNamespace(flags=restored_flags, actor_net=replica_actor, device=torch.device("cpu"))
    restored = meta_module.PlanningMetaLearner(replica, state)
    assert restored.rng.integers(2**30) == learner.planning_meta.rng.integers(2**30)
    for control in (learner.planning_meta, restored):
        control.pending = torch.tensor([.12, -.2])
        control.commit(True, True)
    torch.testing.assert_close(restored.parameters.raw, learner.planning_meta.parameters.raw, rtol=0, atol=0)
    corrupted = copy.deepcopy(checkpoint)
    corrupted["actor_net_state_dict"]["planning_gamma"] = torch.tensor(.8)
    with pytest.raises(ValueError, match="actor buffers"):
        meta_module.restore_checkpoint_planning(restored_flags, corrupted)

    # A failure after ordinary backward must not commit actor/Q/EMA/meta
    # updates or advance their Adam histories and learning-rate schedulers.
    def snapshot():
        return copy.deepcopy(dict(
            actor=actor.state_dict(),
            actor_optimizer=learner.optimizer.state_dict(),
            voc_optimizer=learner.voc_optimizer.state_dict(),
            actor_scheduler=learner.scheduler.state_dict(),
            voc_scheduler=learner.voc_scheduler.state_dict(),
            ema_weight=learner.voc_ema_gate_weight,
            ema_bias=learner.voc_ema_gate_bias,
            ema_count=learner.voc_ema_gate_update_count,
            meta=meta.state_dict(),
        ))
    def equal_state(actual, expected):
        if torch.is_tensor(expected):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                equal_state(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            assert len(actual) == len(expected)
            for a, e in zip(actual, expected):
                equal_state(a, e)
        else:
            assert actual == expected
    before_failure = snapshot()
    def fail_prepare(*args, **kwargs):
        assert any(p.grad is not None for p in actor.parameters())
        raise RuntimeError('injected meta failure')
    with monkeypatch.context() as patch:
        patch.setattr(meta, 'prepare', fail_prepare)
        with pytest.raises(RuntimeError, match='injected meta failure'):
            learner.consume_data((rollout, core))
    equal_state(snapshot(), before_failure)
