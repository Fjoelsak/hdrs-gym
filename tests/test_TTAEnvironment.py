import numpy as np
import pytest
from unittest.mock import MagicMock, PropertyMock

from HDRSEnv.manufacturing_env import TTAEnvironment
from HDRSEnv.job import Job
from HDRSEnv.machine import Machine


@pytest.fixture
def minimal_env(tmp_path):
    config = {
        'arrival_rate': 0.1,      # Poisson arrival rate
        'max_jobs': 100,
        'quality_mu': 0,          # mean quality score
        'quality_std': 1,         # std dev of quality score
        'disassembly_mu': 10,     # mean disassembly time
        'disassembly_std': 5,     # std dev disassembly time
        'insp_slope': 10,         # logistic slope for inspection time
        'insp_inflection': 0.2,   # logistic inflection point
        'insp_time_min': 10,      # minimum inspection time
        'insp_time_max': 40,      # maximum inspection time
        'alpha': 0.5,
        'action_window': 10,
        'failure_prob': 0.0005,
        'repair_time_mu': 50.0,
        'repair_time_sig': 2.0,
        'TIME_STEP': 1.0,
        'MAX_TIME': 3600,
        'plant_config_file': 'tests/dummy_plant.json'
    }

    env = TTAEnvironment(config)
    env.reset()
    return env


def test_get_observation_structure_and_values(minimal_env, monkeypatch):
    env = minimal_env
    n_products = env._n_products  # 3 in dummy_plant.json

    # --- Dummy Jobs with required attributes ---
    # product_id must be an integer so one-hot encoding works.
    job1 = MagicMock(id=1, product_id=0, arrival_time=0.0, recycle_prob=np.array([0.8, 0.6, 0.4, 0.2]))
    job2 = MagicMock(id=2, product_id=1, arrival_time=0.0, recycle_prob=np.array([0.0, 0.0, 0.0, 0.0]))
    job3 = MagicMock(id=3, product_id=2, arrival_time=0.0, recycle_prob=np.array([1.0, 1.0, 1.0, 1.0]))

    # Patch JobManager queues and stage-time computation
    env.job_manager.get_queue = MagicMock(side_effect=lambda stage: {
        "S1": [job1, job2],
        "S2": [job3],
    }.get(stage, []))
    env.job_manager.get_stage_time = MagicMock(return_value=20.0)
    env.job_manager.get_stage_time_estimate = MagicMock(return_value=20.0)

    # Patch MachineManager methods
    mock_machine_S1 = MagicMock(spec=Machine)
    mock_machine_S1.remaining_time = 5.5
    mock_machine_S1.last_product_type = None
    mock_machine_S1.is_available.return_value = True
    mock_machine_S1.is_busy = True
    mock_machine_S1.is_failed = False
    mock_machine_S1.age_since_repair = 0.0

    mock_machine_S2 = MagicMock(spec=Machine)
    mock_machine_S2.remaining_time = 0.0
    mock_machine_S2.last_product_type = 1  # product type 1 was last on S2
    mock_machine_S2.is_available.return_value = False
    mock_machine_S2.is_busy = False
    mock_machine_S2.is_failed = False
    mock_machine_S2.age_since_repair = 0.0

    monkeypatch.setattr(type(env.machine_manager), "number_of_stages", PropertyMock(return_value=2))
    monkeypatch.setattr(type(env.machine_manager), "max_machines_per_stage", PropertyMock(return_value=1))
    env.machine_manager.get_machines_by_stage = MagicMock(side_effect=lambda stage: {
        "S1": [mock_machine_S1],
        "S2": [mock_machine_S2],
    }[stage])
    # _agent_stage_ids was computed at init from the real plant (4 stages);
    # override here to match the 2-stage mock.
    env._agent_stage_ids = [1, 2]
    env._auto_stage_ids = []

    # --- Observation aufrufen ---
    obs = env._get_observation()

    # --- Keys prüfen ---
    assert isinstance(obs, dict)
    assert "queue" in obs
    assert "machine_rem_time" in obs
    assert "machine_last_product" in obs  # default feature
    assert "global" in obs

    # --- Shapes prüfen ---
    # Default features: product_id (n_products one-hot) + recycle_prob + est_proc_time
    #                   + remaining_pipeline_time
    expected_n_feats = env._n_queue_feats
    assert obs["queue"].shape == (2, env.action_window, expected_n_feats)
    assert obs["machine_rem_time"].shape == (2, env.machine_manager.max_machines_per_stage)
    assert obs["machine_last_product"].shape == (2, env.machine_manager.max_machines_per_stage, n_products)
    assert obs["global"].shape == (4,)

    # --- Queue feature values for filled slots ---
    # Default features in order: product_id (one-hot, n_products cols), recycle_prob,
    # est_proc_time, remaining_pipeline_time.
    # job1 has product_id=0 → one-hot [1, 0, 0] in first n_products columns.
    np.testing.assert_array_almost_equal(obs["queue"][0, 0, :n_products], [1.0, 0.0, 0.0])
    # recycle_prob index = n_products
    expected_rp_job1 = float(np.mean([0.8, 0.6, 0.4, 0.2]))
    assert obs["queue"][0, 0, n_products] == pytest.approx(expected_rp_job1, abs=1e-5)

    # job3 (S2, slot 0): product_id=2 → one-hot [0, 0, 1]; recycle_prob=1.0
    np.testing.assert_array_almost_equal(obs["queue"][1, 0, :n_products], [0.0, 0.0, 1.0])
    assert obs["queue"][1, 0, n_products] == pytest.approx(1.0)

    # --- Empty slots are zero-padded ---
    assert np.all(obs["queue"][0, 2:] == 0.0)
    assert np.all(obs["queue"][1, 1:] == 0.0)

    # --- Maschinenzustände: normalised by MAX_TIME ---
    assert obs["machine_rem_time"][0, 0] == pytest.approx(5.5 / env.max_time)
    assert obs["machine_rem_time"][1, 0] == pytest.approx(0.0)

    # --- machine_last_product: S1 no history → all zeros; S2 last product = 1 ---
    np.testing.assert_array_almost_equal(obs["machine_last_product"][0, 0], [0.0, 0.0, 0.0])
    np.testing.assert_array_almost_equal(obs["machine_last_product"][1, 0], [0.0, 1.0, 0.0])

    # --- Global: time=0, no finished jobs, no failures ---
    assert obs["global"][0] == pytest.approx(0.0)  # time / MAX_TIME
    assert obs["global"][3] == pytest.approx(0.0)  # no failed machines

def test_get_action_lookup(minimal_env):
    env = minimal_env
    lookup = env.get_action_lookup()
    # Number of actions = stages * action_window + 1 NOOP (no machine dimension)
    expected_len = env.machine_manager.number_of_stages * env.action_window + 1
    assert len(lookup) == expected_len
    assert lookup[-1] == ("NOOP", -1)
    # Check that each entry is a tuple of length 2
    for entry in lookup:
        assert isinstance(entry, tuple)
        assert len(entry) == 2

def test_get_available_actions(minimal_env):
    env = minimal_env
    available = env.get_available_actions()
    # At least NOOP should be present
    assert ("NOOP", -1) in available
    # Check that all actions are tuples of length 2
    for act in available:
        assert isinstance(act, tuple)
        assert len(act) == 2
    # Check that available stage actions have at least one available machine
    for stage, job_idx in available:
        if stage != "NOOP":
            machines = env.machine_manager.get_machines_by_stage(stage)
            assert any(m.is_available() for m in machines)

def test_get_action_mask(minimal_env):
    env = minimal_env
    mask = env.get_action_mask()
    # Mask should be boolean array of length action_space.n
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == np.bool_
    assert len(mask) == env.action_space.n
    # At least the NOOP should be True
    assert mask[-1]
    # Check that all True entries correspond to available actions
    lookup = env.get_action_lookup()
    available = env.get_available_actions()
    for i, val in enumerate(mask):
        if val:
            assert lookup[i] in available


@pytest.fixture
def base_config():
    """Minimal config dict, reusable for obs_features ablation tests."""
    return {
        'arrival_rate': 0.1,
        'max_jobs': 100,
        'quality_mu': 0,
        'quality_std': 1,
        'disassembly_mu': 10,
        'disassembly_std': 5,
        'insp_slope': 10,
        'insp_inflection': 0.2,
        'insp_time_min': 10,
        'insp_time_max': 40,
        'alpha': 0.5,
        'action_window': 10,
        'failure_prob': 0.0,
        'repair_time_mu': 50.0,
        'repair_time_sig': 2.0,
        'TIME_STEP': 1.0,
        'MAX_TIME': 3600,
        'plant_config_file': 'tests/dummy_plant.json',
    }


def test_obs_features_no_global(base_config):
    """Omitting 'global' from obs_features removes the key from the observation."""
    base_config['obs_features'] = ['recycle_prob', 'wait_time', 'est_proc_time']
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert 'global' not in obs
    assert 'queue' in obs
    assert 'machine_rem_time' in obs
    # queue shape: (Q, action_window, 3) — three queue features
    Q = env.machine_manager.number_of_stages
    assert obs['queue'].shape == (Q, env.action_window, 3)


def test_obs_features_product_id_only(base_config):
    """Baseline ablation: only product_id in queue, no global context.
    product_id is one-hot encoded, so it contributes n_products=3 features."""
    base_config['obs_features'] = ['product_id']
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert 'global' not in obs
    Q = env.machine_manager.number_of_stages
    n_products = len(env.job_manager.product_ids)
    # queue shape: (Q, action_window, n_products) — one-hot product_id
    assert obs['queue'].shape == (Q, env.action_window, n_products)


def test_obs_features_no_wait_time(base_config):
    """Ablation: recycle_prob + est_proc_time + global (wait_time removed)."""
    base_config['obs_features'] = ['recycle_prob', 'est_proc_time', 'global']
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert 'global' in obs
    Q = env.machine_manager.number_of_stages
    # queue shape: (Q, action_window, 2) — two queue features
    assert obs['queue'].shape == (Q, env.action_window, 2)


def test_obs_features_full_matches_default(base_config):
    """Explicitly passing the default feature list yields the same obs as omitting obs_features."""
    from HDRSEnv.manufacturing_env import _DEFAULT_OBS_FEATURES
    env_default = TTAEnvironment(base_config)
    base_config['obs_features'] = list(_DEFAULT_OBS_FEATURES)
    env_explicit = TTAEnvironment(base_config)

    obs_default, _ = env_default.reset(seed=42)
    obs_explicit, _ = env_explicit.reset(seed=42)

    assert obs_default.keys() == obs_explicit.keys()
    assert obs_default['queue'].shape == obs_explicit['queue'].shape
    assert 'global' in obs_default
    assert 'machine_last_product' in obs_default


def test_scheduling_stages_restricts_action_space(base_config):
    """scheduling_stages=[3,4] halves the action space to S3/S4 only."""
    base_config['scheduling_stages'] = [3, 4]
    env = TTAEnvironment(base_config)
    env.reset()
    # dummy_plant: S3=1 machine, S4=1 machine → 2 * action_window actions + NOOP
    expected = 2 * base_config['action_window'] + 1
    assert env.action_space.n == expected
    assert env._agent_stage_ids == [3, 4]
    assert env._auto_stage_ids == [1, 2]


def test_scheduling_stages_observation_shape(base_config):
    """queue and machine_rem_time shapes reflect only agent-controlled stages."""
    base_config['scheduling_stages'] = [3, 4]
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert obs['queue'].shape[0] == 2          # only S3 and S4
    assert obs['machine_rem_time'].shape[0] == 2


def test_auto_stages_get_fifo_assigned(base_config):
    """Jobs in auto-assigned stages (S1/S2) are picked up without agent action."""
    base_config['scheduling_stages'] = [3, 4]
    base_config['arrival_rate'] = 2.0   # many arrivals so queues fill fast
    base_config['MAX_TIME'] = 500
    env = TTAEnvironment(base_config, seed=0)
    env.reset()
    # Run several steps with NOOP; S1/S2 should still process jobs
    total_busy = 0
    for _ in range(100):
        noop = env.action_space.n - 1
        _, _, terminated, truncated, _ = env.step(noop)
        for sid in [1, 2]:
            for m in env.machine_manager.get_machines_by_stage(f"S{sid}"):
                if m.is_busy:
                    total_busy += 1
        if terminated or truncated:
            break
    assert total_busy > 0, "S1/S2 machines should be busy via FIFO auto-assignment"


def test_setup_coef_cross_type_gives_negative_reward(base_config):
    """setup_coef > 0 yields a negative step reward when a cross-type assignment happens.

    Penalty = -setup_coef * (actual_setup - same_type_setup) / MAX_TIME.
    With setup_coef=30 and a 58.5 min delta at S3/S4, MAX_TIME=500:
    penalty ≈ -3.51 per cross-type changeover.
    """
    base_config['scheduling_stages'] = [3, 4]
    base_config['setup_coef'] = 30.0
    base_config['alpha'] = 0.0        # disable completion reward to isolate setup signal
    base_config['beta'] = 0.0
    base_config['arrival_rate'] = 2.0
    base_config['MAX_TIME'] = 500
    env = TTAEnvironment(base_config, seed=7)
    obs, info = env.reset(seed=7)

    # Force a known cross-type situation: set last_product_type on S3 machine
    s3_machine = env.machine_manager.get_machines_by_stage("S3")[0]

    rewards = []
    for _ in range(300):
        mask = info["action_mask"]
        # pick first valid action
        action = int(np.argmax(mask))
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break

    # At least one step should have a negative setup penalty
    assert any(r < 0 for r in rewards), "Expected at least one negative reward from cross-type setup penalty"


def test_aging_reward_only_for_assignments(base_config):
    """wait_coef pays a reward for assignments only; NOOP earns nothing."""
    base_config['scheduling_stages'] = [3, 4]
    base_config['alpha'] = 0.0
    base_config['shaping_coef'] = 0.0
    base_config['wait_coef'] = 1.0
    base_config['arrival_rate'] = 2.0
    env = TTAEnvironment(base_config, seed=3)
    obs, info = env.reset(seed=3)
    noop = env.max_actions

    noop_rewards, assign_rewards = [], []
    for _ in range(300):
        mask = info["action_mask"]
        assign = [a for a in range(noop) if mask[a]]
        if assign:
            obs, reward, terminated, truncated, info = env.step(assign[0])
            assign_rewards.append(reward)
        else:
            obs, reward, terminated, truncated, info = env.step(noop)
            noop_rewards.append(reward)
        if terminated or truncated:
            break

    assert noop_rewards and all(r == 0.0 for r in noop_rewards)
    assert assign_rewards and all(0.0 <= r <= 1.0 for r in assign_rewards)
    assert any(r > 0.0 for r in assign_rewards)


def test_shaping_telescopes_over_observed_states(base_config):
    """With only the shaping term on, the discounted return equals
    gamma^N * Phi(s_N) - Phi(s_0), whatever the policy does."""
    base_config['scheduling_stages'] = [3, 4]
    base_config['alpha'] = 0.0
    base_config['shaping_coef'] = 1.0
    base_config['gamma_pbrs'] = 0.99
    base_config['arrival_rate'] = 2.0
    env = TTAEnvironment(base_config, seed=5)
    obs, info = env.reset(seed=5)
    phi_0 = env._compute_phi()
    noop = env.max_actions

    discounted, disc, rewards = 0.0, 1.0, []
    for _ in range(300):
        mask = info["action_mask"]
        assign = [a for a in range(noop) if mask[a]]
        obs, reward, terminated, truncated, info = env.step(assign[-1] if assign else noop)
        rewards.append(reward)
        discounted += disc * reward
        disc *= env.gamma_pbrs
        if terminated or truncated:
            break

    assert discounted == pytest.approx(disc * env._compute_phi() - phi_0, abs=1e-9)
    assert any(r != 0.0 for r in rewards)


def _make_job(env, job_id, product_id, recycle, recycle_est):
    """Build a normal-quality job that is ready to enter stage 1."""
    jm = env.job_manager
    job = Job(job_id, product_id, 0.0, env.time, jm.product_configs[product_id],
              jm.quality_mu, jm.quality_std)
    job.recycle_prob = np.array(recycle, dtype=float)
    job.new_part_prob = 1 - job.recycle_prob
    job.recycle_prob_est = np.array(recycle_est, dtype=float)
    job.stage_index = 0
    jm.draw_operation_randomness(job)
    return job


def test_machine_choice_ignores_processing_noise(base_config, tmp_path):
    """The job goes to the machine with the smaller setup, whatever the noise.

    S1 has two machines: one last ran another type (cross-type setup), the
    other the job's own type. With a large processing-time CV, comparing
    sampled times would often pick the cross-type machine.
    """
    import json
    with open('tests/dummy_plant.json') as f:
        plant = json.load(f)
    plant['machines_per_stage'] = [2, 1, 1, 1]
    plant_file = tmp_path / 'plant_two_machines.json'
    plant_file.write_text(json.dumps(plant))

    base_config.update({
        'plant_config_file': str(plant_file), 'scheduling_stages': [1],
        'proc_time_cv': 2.0, 'arrival_rate': 1e-6,
    })
    for seed in range(20):
        env = TTAEnvironment(base_config, seed=seed)
        env.reset(seed=seed)
        cross, same = env.machine_manager.get_machines_by_stage('S1')
        cross.last_product_type, same.last_product_type = 1, 0
        job = _make_job(env, 0, 0, [1, 0, 1, 0, 1], [1, 0, 1, 0, 1])
        env.job_manager.enqueue_job('S1', job)
        env.step(0)
        assert same.current_job is job, f"seed {seed}: job went to the cross-type machine"


def test_setup_adjusted_rank_uses_inspected_condition(base_config):
    """Under inspection error, the reward ranking uses what the agent observes."""
    base_config['inspection_error'] = 0.3
    env = TTAEnvironment(base_config, seed=0)
    env.reset(seed=0)
    jm = env.job_manager
    # True condition: all components reused; inspected: none reused.
    job = _make_job(env, 0, 0, [1, 1, 1, 1, 1], [0, 0, 0, 0, 0])
    machines = env.machine_manager.get_machines_by_stage('S1')

    expected = (jm._setup_time_matrix[0, 0, 0]
                + jm._base_stage_time(job, 0, use_estimate=True)[0]
                + jm.get_remaining_pipeline_time(job, from_stage_k=1))
    true_value = jm._base_stage_time(job, 0)[0]
    assert true_value != jm._base_stage_time(job, 0, use_estimate=True)[0]
    assert env._effective_remaining_time(job, 0, machines) == pytest.approx(expected)
    assert env._sequence_effective_time([job], 0, 0, machines, 3) == pytest.approx(expected)




def test_obs_product_id_is_one_hot(base_config):
    """product_id in queue obs must be one-hot, not a scalar."""
    base_config['obs_features'] = ['product_id']
    env = TTAEnvironment(base_config)
    env.reset()
    n_products = len(env.job_manager.product_ids)
    # Inject a known job into a stage queue to inspect encoding
    from HDRSEnv.job import Job
    stage_label = f"S{env._agent_stage_ids[0]}"
    # Clear queue and insert a synthetic job with product_id=1
    env.job_manager.get_queue(stage_label).clear()
    dummy = MagicMock()
    dummy.product_id = 1
    dummy.recycle_prob = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    dummy.arrival_time = env.time
    env.job_manager.get_queue(stage_label).append(dummy)
    obs = env._get_observation()
    slot = obs['queue'][0, 0]  # first stage, first slot
    assert slot.shape == (n_products,)
    assert slot[1] == pytest.approx(1.0)  # product_id=1 → index 1 is 1
    assert slot[0] == pytest.approx(0.0)
    assert slot[2] == pytest.approx(0.0)


def test_obs_queue_composition_shape_and_values(base_config):
    """queue_composition has shape (n_agent_stages, n_products) with valid fractions."""
    base_config['obs_features'] = ['product_id', 'queue_composition']
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert 'queue_composition' in obs
    n_sched = len(env._agent_stage_ids)
    n_products = len(env.job_manager.product_ids)
    assert obs['queue_composition'].shape == (n_sched, n_products)
    # Each row must sum to 1.0 (if queue non-empty) or 0.0 (empty)
    for row in obs['queue_composition']:
        total = row.sum()
        assert total == pytest.approx(0.0) or total == pytest.approx(1.0, abs=1e-5)


def test_obs_queue_composition_not_in_default_obs(base_config):
    """queue_composition must NOT appear in the default observation (removed from default features)."""
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert 'queue_composition' not in obs


def test_obs_machine_last_product_in_default_obs(base_config):
    """machine_last_product must appear in the default observation."""
    env = TTAEnvironment(base_config)
    obs, _ = env.reset()
    assert 'machine_last_product' in obs
    Q = len(env._agent_stage_ids)
    n_products = len(env.job_manager.product_ids)
    assert obs['machine_last_product'].shape == (Q, env.machine_manager.max_machines_per_stage, n_products)
    # At episode start no job has completed: all values must be 0.0
    assert np.all(obs['machine_last_product'] == 0.0)


def test_observation_busy_machine_shows_remaining_time(minimal_env, monkeypatch):
    # A busy machine must show its remaining_time normalised by MAX_TIME, not 0
    env = minimal_env

    mock_machine = MagicMock(spec=Machine)
    mock_machine.remaining_time = 7.3
    mock_machine.last_product_type = None
    mock_machine.is_available.return_value = False   # machine is busy
    mock_machine.is_busy = True
    mock_machine.is_failed = False
    mock_machine.age_since_repair = 0.0

    monkeypatch.setattr(type(env.machine_manager), "number_of_stages", PropertyMock(return_value=1))
    monkeypatch.setattr(type(env.machine_manager), "max_machines_per_stage", PropertyMock(return_value=1))
    env.job_manager.get_queue = MagicMock(return_value=[])
    env.machine_manager.get_machines_by_stage = MagicMock(return_value=[mock_machine])

    obs = env._get_observation()

    assert obs["machine_rem_time"][0, 0] == pytest.approx(7.3 / env.max_time), (
        "Busy machine must show remaining_time normalised by MAX_TIME in observation"
    )
