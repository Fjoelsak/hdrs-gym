import pytest

# Dummy Job class for testing
class Job:
    def __init__(self, job_id, stage_remaining, product_id=0):
        self.id = job_id
        self.stage_remaining = stage_remaining
        self.product_id = product_id


from HDRSEnv.machine import Machine

# Helper to create a Machine with consistent defaults for tests
def make_machine(seed=42):
    # failure_prob, repair_time_mu, repair_time_sig are chosen small/default for tests
    return Machine("S1-M0", failure_prob=0.01, repair_time_mu=1.0, repair_time_sig=0.1, seed=seed)


def test_initial_state():
    m = make_machine()
    assert m.label == "S1-M0"
    assert m.current_job is None
    assert m.remaining_time == 0
    assert m.start_time is None
    assert m.busy_periods == []
    assert m.idle_periods == []
    assert m.last_state_change == 0
    assert m.is_busy is False
    assert m.last_product_type is None  # no job completed yet
    # failure related attributes exist
    assert hasattr(m, "is_failed")
    assert hasattr(m, "next_failure_time")


def test_assign_job_when_idle():
    m = make_machine()
    job = Job(1, 10)
    m.assign_job(job, current_time=5)

    assert m.current_job == job
    assert m.remaining_time == 10
    assert m.start_time == 5
    assert m.last_state_change == 5
    assert m.is_busy is True
    # Idle period from 0 to 5 since machine started idle
    assert m.idle_periods == [(0, 5)]


def test_assign_job_when_busy_appends_idle_period():
    m = make_machine()
    job1 = Job(1, 10)
    m.assign_job(job1, current_time=0)
    # Now assign another job (simulate preemption by calling assign while busy)
    job2 = Job(2, 5)
    # When already busy, assign_job should NOT add an idle period
    m.assign_job(job2, current_time=3)
    assert m.idle_periods == [(0, 0)]  # first assignment at t=0 added (0,0)
    assert m.current_job == job2
    assert m.remaining_time == 5
    assert m.start_time == 3
    assert m.last_state_change == 3
    assert m.is_busy is True


def test_update_job_not_finished():
    m = make_machine()
    job = Job(1, 10)
    m.assign_job(job, current_time=0)
    result = m.update(current_time=2, time_step=1)
    assert result is None
    # remaining_time decreased by time_step (10 - 1)
    assert m.remaining_time == 9
    assert m.is_busy is True


def test_update_job_finishes():
    m = make_machine()
    job = Job(1, 2)
    m.assign_job(job, current_time=0)
    result = m.update(current_time=2, time_step=3)  # finish job since remaining_time <= 0
    assert result == job
    assert m.current_job is None
    assert m.remaining_time == 0
    assert m.is_busy is False
    # Busy periods logged correctly
    assert m.busy_periods == [(0, 2, 1)]
    assert m.last_state_change == 2


def test_update_no_job():
    m = make_machine()
    # update without job assigned returns None and no changes
    result = m.update(current_time=1, time_step=1)
    assert result is None
    assert m.busy_periods == []
    assert m.is_busy is False


def test_force_idle_when_busy():
    m = make_machine()
    job = Job(1, 5)
    m.assign_job(job, current_time=0)
    m.force_idle(current_time=3)
    # Current job cleared and busy period logged
    assert m.current_job is None
    assert m.remaining_time == 0
    assert m.start_time is None
    assert m.is_busy is False
    assert m.last_state_change == 3
    assert m.busy_periods == [(0, 3, 1)]


def test_force_idle_when_not_busy():
    m = make_machine()
    # force_idle when machine idle should do nothing
    m.force_idle(current_time=5)
    assert m.busy_periods == []
    assert m.current_job is None
    assert m.is_busy is False


def test_maybe_fail_does_not_decrement_repair_time():
    # maybe_fail() must NOT touch repair_time_remaining — only update() does
    m = make_machine()
    m.is_failed = True
    m.failure_start_time = 0.0
    m.repair_time_remaining = 10.0

    m.maybe_fail(current_time=1, time_step=1)

    assert m.repair_time_remaining == 10.0, (
        "maybe_fail() must not decrement repair_time_remaining (double-decrement bug)"
    )
    assert m.is_failed is True


def test_repair_time_decrement_is_single():
    # Each step: maybe_fail() + update() are both called.
    # repair_time_remaining must decrease by exactly one time_step, not two.
    m = make_machine()
    m.is_failed = True
    m.failure_start_time = 0.0
    m.repair_time_remaining = 10.0
    time_step = 1.0

    m.maybe_fail(current_time=1, time_step=time_step)
    m.update(current_time=1, time_step=time_step)

    assert m.repair_time_remaining == 9.0, (
        "repair_time_remaining should decrease by exactly one time_step per step"
    )


def test_repair_completion_schedules_next_failure():
    # After repair finishes in update(), schedule_next_failure() must be called
    m = make_machine()
    m.is_failed = True
    m.failure_start_time = 0.0
    m.repair_time_remaining = 1.0  # will finish after one step

    m.update(current_time=1, time_step=2.0)  # repair_time_remaining goes to -1 → done

    assert m.is_failed is False
    assert len(m.failure_periods) == 1
    assert m.next_failure_time > 1.0, (
        "schedule_next_failure() must be called after repair so next failure is planned"
    )


def test_last_product_type_set_after_job_completes():
    # last_product_type must be set to the finished job's product_id
    m = make_machine()
    job = Job(1, 2, product_id=2)
    m.assign_job(job, current_time=0)
    m.update(current_time=2, time_step=3)  # job finishes

    assert m.last_product_type == 2


def test_last_product_type_not_set_on_assign():
    # assign_job() alone must not change last_product_type
    m = make_machine()
    assert m.last_product_type is None
    job = Job(1, 10, product_id=1)
    m.assign_job(job, current_time=0)
    assert m.last_product_type is None  # only set when job completes


def test_last_product_type_updates_to_latest_job():
    # After two consecutive jobs, last_product_type reflects the second one
    m = make_machine()
    job1 = Job(1, 2, product_id=0)
    m.assign_job(job1, current_time=0)
    m.update(current_time=2, time_step=3)
    assert m.last_product_type == 0

    job2 = Job(2, 2, product_id=1)
    m.assign_job(job2, current_time=3)
    m.update(current_time=5, time_step=3)
    assert m.last_product_type == 1
