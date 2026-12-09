"""Scalar preparation uses the exact frozen bundle, not a presumed milestone."""
import hashlib
from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research_script'))
from analyses import replay_themes
from analyses.validation_allocation import _metadata
from common.research_inputs import capture_planning_settings


def test_search_q_revision_tracks_visited_branch_and_ignores_float32_roundoff():
    before = np.array([[5.3, 0.], [5.3, 2.], [5.3, 3.]], dtype=np.float32)
    after = before.copy()
    after[:, 0] = np.nextafter(after[:, 0], np.float32(6))
    after[:, 1] = [2, 3, 4]
    ones = np.ones_like(before)
    old_visits = ones.copy()
    old_visits[0, 1] = 0
    args = (old_visits, ones, np.ones(3, bool), np.array([0, 1, 2]), np.array([1, 0, 0]))
    changes, supported = replay_themes.searched_q_updates(before, after, *args)
    np.testing.assert_equal(changes, [0, 1, 1])
    np.testing.assert_equal(supported, [False, True, True])
    after[1, 0] += .01
    with pytest.raises(ValueError, match='Off-path'):
        replay_themes.searched_q_updates(before, after, *args)


def test_recorded_planning_settings_override_initial_config():
    row = dict(planning_meta=dict(gamma=.97, think_cost=.002, version=4), effective_think_cost=.002)
    prepared = dict(metadata=dict(episodes=[dict(metadata=row)]), config=dict(discounting=.99, think_cost=.0001))
    assert _metadata(prepared)[2] == {'discounting': .97, 'think_cost': .002}
    assert capture_planning_settings([dict(metadata={})]) == {}
    with pytest.raises(ValueError, match='Missing planning_meta'):
        capture_planning_settings([dict(metadata={})], required=True)
    other = dict(row, planning_meta=dict(row['planning_meta'], gamma=.96))
    with pytest.raises(ValueError, match='Inconsistent'):
        capture_planning_settings([dict(metadata=row), dict(metadata=other)])


def bundle(folder):
    folder.mkdir(parents=True)
    checkpoint = {'logical_xpid': 'test-run'}
    for role, name in [('actor', 'ckp_actor.tar'), ('model', 'ckp_model.tar'),
                       ('config', 'config_c.yaml')]:
        data = role.encode()
        (folder / name).write_bytes(data)
        checkpoint[role] = {'name': name, 'sha256': hashlib.sha256(data).hexdigest()}
    return {'semantic': {'checkpoint': checkpoint}}


@pytest.mark.parametrize('suffix', ['', 'milestones/10000000', 'milestones/5000000'])
def test_exact_frozen_bundle_at_rolling_or_milestone_path(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(replay_themes, 'REPO', tmp_path)
    folder = tmp_path / 'logs/visualization/campaigns/capture/checkpoints/test-run' / suffix
    plan = bundle(folder)
    assert replay_themes.find_checkpoint(plan) == (
        folder, folder/'ckp_actor.tar', folder/'config_c.yaml')


@pytest.mark.parametrize('role', ['actor', 'model', 'config'])
def test_mismatched_component_is_rejected(tmp_path, monkeypatch, role):
    monkeypatch.setattr(replay_themes, 'REPO', tmp_path)
    folder = tmp_path / 'logs/visualization/campaigns/capture/checkpoints/test-run'
    plan = bundle(folder)
    (folder / plan['semantic']['checkpoint'][role]['name']).write_bytes(b'changed')
    with pytest.raises(FileNotFoundError, match='No checkpoint matching'):
        replay_themes.find_checkpoint(plan)


def test_live_training_checkpoint_is_not_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_themes, 'REPO', tmp_path)
    plan = bundle(tmp_path / 'logs/thinker/test-run')
    with pytest.raises(FileNotFoundError, match='No checkpoint matching'):
        replay_themes.find_checkpoint(plan)


def test_wrong_frozen_copy_does_not_hide_exact_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_themes, 'REPO', tmp_path)
    base = tmp_path / 'logs/visualization/campaigns'
    wrong = base / 'a/checkpoints/test-run/milestones/10000000'
    right = base / 'b/checkpoints/test-run'
    bundle(wrong)
    (wrong/'ckp_model.tar').write_bytes(b'wrong model')
    plan = bundle(right)
    assert replay_themes.find_checkpoint(plan)[0] == right
