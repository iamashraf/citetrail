"""Admission control: a bounded FIFO queue in front of N model slots, with shedding."""

import threading
import time

import pytest

from citetrail import cancel
from citetrail.admission import Admission, Busy, Overloaded, Ticket

FAR = 10**9  # a deadline nobody reaches


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def adm():
    made = []

    def make(**kw):
        a = Admission(**kw)
        made.append(a)
        return a

    yield make
    for a in made:
        a.close()


def held(gate, started=None):
    def job():
        if started:
            started.release()
        gate.wait(10)
        return "ok"

    return job


def test_unit_a_job_runs_and_its_result_is_on_the_ticket(adm):
    t = adm().submit(lambda: 7, FAR)
    assert t.done.wait(5) and t.state == "done" and t.result == 7


def test_unit_a_job_error_is_kept_not_raised(adm):
    def boom():
        raise ValueError("x")

    t = adm().submit(boom, FAR)
    assert t.done.wait(5) and t.state == "failed" and isinstance(t.error, ValueError)


def test_unit_jobs_run_in_arrival_order_on_one_slot(adm):
    a, gate, order = adm(slots=1), threading.Event(), []
    started = threading.Semaphore(0)
    first = a.submit(held(gate, started), FAR)
    started.acquire(timeout=5)
    rest = [a.submit(lambda i=i: order.append(i), FAR) for i in range(5)]
    gate.set()
    assert all(t.done.wait(5) for t in [first, *rest]) and order == [0, 1, 2, 3, 4]


def test_unit_at_most_n_jobs_run_at_once(adm):
    a = adm(slots=2, queue_max=20)
    live, peak, lock = [0], [0], threading.Lock()

    def job():
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.02)
        with lock:
            live[0] -= 1

    tickets = [a.submit(job, FAR) for _ in range(12)]
    assert all(t.done.wait(10) for t in tickets) and peak[0] == 2


def test_boundary_a_full_queue_is_busy_and_is_not_a_shed(adm):
    a, gate = adm(slots=1, queue_max=2), threading.Event()
    started = threading.Semaphore(0)
    a.submit(held(gate, started), FAR)
    started.acquire(timeout=5)
    a.submit(lambda: 1, FAR)
    a.submit(lambda: 1, FAR)
    assert a.load()["queue_depth"] == 2
    with pytest.raises(Busy) as err:
        a.submit(lambda: 1, FAR)
    assert 1 <= err.value.retry_after_s <= 300 and a.load()["shed_total"] == 0
    gate.set()


def test_unit_prediction_sheds_when_wait_plus_minimum_exceeds_the_time_left(adm):
    clock = Clock()
    a = adm(slots=1, queue_max=50, min_service_s=1.0, service_s=2.0, clock=clock)
    gate, started = threading.Event(), threading.Semaphore(0)
    a.submit(held(gate, started), clock.now + 100)
    started.acquire(timeout=5)  # the slot is busy: a new job waits one service time (2 s)
    a.submit(lambda: 1, clock.now + 3.5)  # 2 s wait + 1 s minimum <= 3.5 s: admitted
    with pytest.raises(Overloaded):  # now 2 jobs are ahead: 4 s wait + 1 s > 4.9 s
        a.submit(lambda: 1, clock.now + 4.9)
    a.submit(lambda: 1, clock.now + 5.1)  # 4 s + 1 s <= 5.1 s: admitted
    gate.set()


def test_boundary_an_idle_server_never_sheds_for_a_short_deadline(adm):
    a = adm(slots=1, min_service_s=5.0)  # nothing is queued, so a short deadline is not load
    t = a.submit(lambda: 1, time.monotonic() + 0.05)
    assert t.done.wait(5) and t.state == "done" and a.load()["shed_total"] == 0


def test_unit_retry_after_is_a_whole_number_of_seconds_capped_at_300(adm):
    a = adm(slots=1, queue_max=0, service_s=1000.0)
    gate, started = threading.Event(), threading.Semaphore(0)
    a.submit(held(gate, started), FAR)
    started.acquire(timeout=5)
    with pytest.raises(Busy) as err:
        a.submit(lambda: 1, FAR)
    assert err.value.retry_after_s == 300 and isinstance(err.value.retry_after_s, int)
    gate.set()


def test_unit_a_cancelled_queued_job_is_dropped_and_never_runs(adm):
    a, gate, ran = adm(slots=1), threading.Event(), []
    started = threading.Semaphore(0)
    a.submit(held(gate, started), FAR)
    started.acquire(timeout=5)
    queued = a.submit(lambda: ran.append(1), FAR)
    assert a.load()["queue_depth"] == 1
    queued.cancel()
    assert queued.state == "cancelled" and queued.done.is_set() and a.load()["queue_depth"] == 0
    gate.set()
    follow = a.submit(lambda: 2, FAR)
    assert follow.done.wait(5) and ran == []


def test_unit_late_says_when_a_place_in_line_cannot_finish_by_a_callers_own_deadline(adm):
    clock = Clock()
    a = adm(slots=1, queue_max=50, min_service_s=1.0, service_s=1.0, clock=clock)
    gate, started = threading.Event(), threading.Semaphore(0)
    a.submit(held(gate, started), clock.now + 100)
    started.acquire(timeout=5)
    ticket = a.submit(lambda: 1, clock.now + 100)
    assert not a.late(ticket, clock.now + 3.0, leader=True)  # 1 s wait + 1 s minimum fits
    assert a.late(ticket, clock.now + 1.5, leader=False)  # a follower with less time does not
    a._ewma = 2.5  # the model is slower than the guess: 2.5 s wait + 1 s
    assert a.late(ticket, clock.now + 3.0, leader=True)
    assert ticket.state == "queued" and a.load()["queue_depth"] == 1  # a check changes nothing
    gate.set()


def test_unit_late_for_a_running_job_applies_to_followers_only(adm):
    clock = Clock()
    a = adm(slots=1, min_service_s=1.0, service_s=2.0, clock=clock)
    gate, started = threading.Event(), threading.Semaphore(0)
    running = a.submit(held(gate, started), clock.now + 100)
    started.acquire(timeout=5)
    clock.now += 0.5  # about 1.5 s of an average run is left
    assert a.late(running, clock.now + 1.0, leader=False)
    assert not a.late(running, clock.now + 2.0, leader=False)
    assert not a.late(running, clock.now + 0.1, leader=True)  # its own caller keeps waiting
    clock.now += 5  # slower than average: it ends any moment
    assert not a.late(running, clock.now + 0.1, leader=False)
    gate.set()


def test_unit_shed_total_counts_only_what_a_caller_reports(adm):
    a = adm(slots=1, min_service_s=1.0, service_s=0.001, clock=Clock())
    assert a.load()["shed_total"] == 0
    a.count_shed()
    assert a.load()["shed_total"] == 1


def test_unit_a_job_whose_time_is_left_below_the_minimum_at_dequeue_expires(adm):
    clock = Clock()
    a = adm(slots=1, min_service_s=1.0, service_s=0.001, clock=clock)
    gate, started, ran = threading.Event(), threading.Semaphore(0), []
    a.submit(held(gate, started), clock.now + 100)
    started.acquire(timeout=5)
    late = a.submit(lambda: ran.append(1), clock.now + 5)
    clock.now += 4.5  # 0.5 s left, under the minimum service time
    gate.set()
    assert late.done.wait(5) and late.state == "expired" and ran == []


def test_unit_aborting_a_running_job_calls_its_callback_and_frees_the_slot(adm):
    a = adm(slots=1)
    entered, stopped = threading.Event(), threading.Event()

    def job():
        scope = cancel.current()
        scope.on_abort(stopped.set)
        entered.set()
        stopped.wait(10)
        scope.check()
        return "late"

    t = a.submit(job, FAR)
    assert entered.wait(5)
    t.cancel()
    assert t.done.wait(5) and t.state == "cancelled"
    assert a.submit(lambda: 3, FAR).done.wait(5)  # the slot came back


def test_unit_the_slot_is_held_until_an_unabortable_job_returns(adm):
    a, gate = adm(slots=1), threading.Event()
    started = threading.Semaphore(0)
    running = a.submit(held(gate, started), FAR)
    started.acquire(timeout=5)
    running.cancel()  # this job ignores the abort, so it keeps the slot
    nxt = a.submit(lambda: 1, FAR)
    assert not nxt.done.wait(0.2)
    gate.set()
    assert nxt.done.wait(5)


def test_unit_load_percentiles_come_from_completed_runs_only(adm):
    a = adm(slots=1)
    assert a.load()["p50_ms"] is None and a.load()["p95_ms"] is None

    def slow_then_aborted():
        cancel.current().learn = False
        time.sleep(0.05)

    for job in (lambda: time.sleep(0.02), slow_then_aborted):
        assert a.submit(job, FAR).done.wait(5)
    load = a.load()
    assert load["p50_ms"] is not None and load["p50_ms"] < 45 and load["queue_max"] == 32


def test_unit_the_ewma_learns_from_completed_runs(adm):
    a = adm(slots=1, service_s=5.0)
    for _ in range(8):
        assert a.submit(lambda: time.sleep(0.01), FAR).done.wait(5)
    assert a.predicted_service_s() < 2.0


def test_unit_a_job_that_dies_with_a_base_exception_still_frees_its_slot(adm):
    class Boom(BaseException):
        pass

    def die():
        raise Boom

    a = adm(slots=1)
    t = a.submit(die, FAR)
    assert t.done.wait(5) and t.state == "failed" and isinstance(t.error, Boom)
    assert a.submit(lambda: 4, FAR).done.wait(5)  # the one slot came back
    assert a.load()["queue_depth"] == 0


def test_unit_a_run_that_never_reached_the_model_is_not_a_sample(adm):
    a = adm(slots=1, service_s=2.0)

    def never():
        cancel.current().reached = False

    assert a.submit(never, FAR).done.wait(5)
    assert a.load()["p50_ms"] is None and a.predicted_service_s() == 2.0


def test_unit_a_run_cut_short_by_its_deadline_counts_as_at_least_the_average(adm):
    a = adm(slots=1, service_s=2.0)

    def cut():
        cancel.current().lower_bound = True  # 0.01 s here, but the true time is longer

    assert a.submit(cut, FAR).done.wait(5)
    assert a.load()["p50_ms"] == 2000 and a.predicted_service_s() == 2.0


def test_unit_the_job_sees_the_latest_deadline_of_its_waiters(adm):
    a, seen = adm(slots=1), []
    t = a.submit(lambda: seen.append(cancel.current().deadline_at), 5.0)
    assert t.done.wait(5) and seen == [5.0]


def test_unit_a_job_in_the_queue_that_no_worker_took_yet_still_counts_as_ahead(adm):
    a = adm(slots=1, service_s=2.0)
    with a._cond:  # force the window: one queued job, nothing running, the worker not yet awake
        a._queue.clear()
        assert a._wait_s() == 0.0  # an idle server never makes a caller wait
        a._queue.append(Ticket.settled("queued"))
        assert a._wait_s() == 2.0  # the free slot is spoken for: the next caller waits a run
        a._queue.clear()


def test_unit_with_no_queue_a_second_submit_in_the_window_is_busy_and_depth_stays_0(adm):
    a = adm(slots=1, queue_max=0, service_s=2.0)
    with a._cond:  # the lock is re-entrant: the worker cannot take the first job in between
        a.submit(lambda: 1, FAR)
        with pytest.raises(Busy):
            a.submit(lambda: 2, FAR)
        assert a.load()["queue_depth"] == 0  # a job about to start is not a queue


def test_unit_submit_after_close_is_closed_not_a_shed(adm):
    from citetrail.admission import Closed

    a = adm(slots=1)
    a.close()
    with pytest.raises(Closed):
        a.submit(lambda: 1, FAR)
    assert a.load()["shed_total"] == 0


def test_unit_close_aborts_a_running_job(adm):
    a = adm(slots=1)
    entered, stopped = threading.Event(), threading.Event()

    def job():
        cancel.current().on_abort(stopped.set)
        entered.set()
        stopped.wait(10)
        cancel.current().check()

    t = a.submit(job, FAR)
    assert entered.wait(5)
    a.close()
    assert t.done.wait(5) and t.state == "cancelled"


def test_unit_close_stops_the_workers_and_drops_queued_jobs(adm):
    a, gate = adm(slots=1), threading.Event()
    started = threading.Semaphore(0)
    a.submit(held(gate, started), FAR)
    started.acquire(timeout=5)
    queued = a.submit(lambda: 1, FAR)
    a.close()
    gate.set()
    assert queued.done.wait(5) and queued.state == "cancelled"
