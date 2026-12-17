"""Local analytic checks; provenance: fixtures/PROVENANCE.md."""
import math
import pytest
from mygpt_support.testing import learner_attr


class TestWarmup:
    @pytest.mark.parametrize('B,T,A,P,expected', [(2, 4, 3, 1, 24), (32, 1024, 2, 8, 524288)])
    def test_global_tokens(self, B, T, A, P, expected):
        f = learner_attr('mygpt.warmups.m15_tokens_per_step', 'tokens_per_step', 'M15')
        assert f(B, T, A, P) == expected, 'Count all ranks and accumulation steps.'


class TestPlanRun:
    def plan(self, **changes):
        args = dict(token_budget=36000, total_batch_size=1000, B=5, T=20,
                    world_size=2, tokens_per_sec=10.0, hourly_usd=2.0, overhead_fraction=.25)
        args.update(changes)
        return learner_attr('mygpt.train.run_plan', 'plan_run', 'M15')(**args)

    def test_hand_example(self):
        got = self.plan()
        assert got == dict(grad_accum=5, max_steps=36, trained_tokens=36000,
                           training_hours=1., planned_hours=1.25, compute_usd=2.5)
        assert all(type(got[k]) is int for k in ('grad_accum', 'max_steps', 'trained_tokens'))
        assert all(type(got[k]) is float for k in ('training_hours', 'planned_hours', 'compute_usd'))

    def test_partial_step_is_not_counted(self):
        got = self.plan(token_budget=36999)
        assert (got['max_steps'], got['trained_tokens']) == (36, 36000), 'Budget counts whole steps.'

    def test_same_global_rate_not_multiplied_by_gpu_count(self):
        a, b = self.plan(world_size=1), self.plan(world_size=2)
        assert a['training_hours'] == b['training_hours'], 'Throughput is already GLOBAL.'
        assert a['grad_accum'] == 2*b['grad_accum']

    def test_recipe_arithmetic(self):
        got = self.plan(token_budget=10_000_000_000, total_batch_size=524288,
                        B=32, T=1024, world_size=8, tokens_per_sec=1_000_000.,
                        hourly_usd=18., overhead_fraction=0.)
        assert got['grad_accum'] == 2
        assert got['max_steps'] == 19073
        assert got['trained_tokens'] == 9_999_745_024
        assert math.isclose(got['compute_usd'], 49.99872512, abs_tol=1e-8)

    @pytest.mark.parametrize('field', ['token_budget', 'total_batch_size', 'B', 'T', 'world_size'])
    @pytest.mark.parametrize('value', [1.0, '2', None], ids=['float', 'string', 'None'])
    def test_integer_fields_reject_non_python_ints(self, field, value):
        with pytest.raises(ValueError, match=field):
            self.plan(**{field: value})

    @pytest.mark.parametrize('field', ['B', 'T'])
    def test_bool_is_not_an_integer_dimension(self, field):
        with pytest.raises(ValueError, match=field):
            self.plan(**{field: True})

    def test_zero_overhead_and_free_compute_are_allowed(self):
        got = self.plan(hourly_usd=0., overhead_fraction=0.)
        assert got['training_hours'] == got['planned_hours'] == 1.
        assert got['compute_usd'] == 0., 'Zero price is valid; negative/nonfinite prices are not.'

    @pytest.mark.parametrize('field,value', [('B',0),('T',-1),('world_size',True),
        ('token_budget',999),('total_batch_size',1001),('tokens_per_sec',0.),
        ('tokens_per_sec',float('nan')),('hourly_usd',-1.),('hourly_usd',float('inf')),
        ('overhead_fraction',-.1),('overhead_fraction',float('nan')),
        ('tokens_per_sec',float('inf')),('overhead_fraction',float('inf'))])
    def test_invalid_input(self, field, value):
        with pytest.raises(ValueError, match=field):
            self.plan(**{field:value})
