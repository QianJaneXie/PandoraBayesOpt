"""Regression checks for expected-cost and inverse-cost LogEIPC."""

import importlib
import unittest
from unittest.mock import patch

import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.utils.testing import MockModel, MockPosterior
from torch.distributions import LogNormal

from pandora_bayesopt.acquisition.log_ei_puc import LogExpectedImprovementWithCost


class TestLogEIPCCostConvention(unittest.TestCase):
    def setUp(self):
        self.mean = torch.tensor([[[0.4, 0.7]], [[0.4, 0.7]]], dtype=torch.double)
        self.variance = torch.tensor([[[0.6, 0.16]], [[0.6, 0.81]]], dtype=torch.double)
        self.X = torch.zeros(2, 1, 1, dtype=torch.double)
        self.model = MockModel(MockPosterior(mean=self.mean, variance=self.variance))
        self.objective_model = MockModel(MockPosterior(
            mean=self.mean[..., :1], variance=self.variance[..., :1]
        ))

    def log_ei(self, maximize=True):
        return LogExpectedImprovement(
            self.objective_model, best_f=0.2, maximize=maximize
        )(self.X)

    def acquisition(self, **kwargs):
        return LogExpectedImprovementWithCost(
            self.model, best_f=0.2, unknown_cost=True, **kwargs
        )

    def test_default_uses_expected_cost(self):
        costs = LogNormal(self.mean[..., 1], self.variance[..., 1].sqrt())
        for maximize in (True, False):
            with self.subTest(maximize=maximize):
                actual = self.acquisition(maximize=maximize)(self.X)
                expected = self.log_ei(maximize) - costs.mean.squeeze(-1).log()
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    actual, self.acquisition(maximize=maximize, inverse_cost=False)(self.X)
                )
        # Equal objective and log-cost means: exp favors less uncertain costs.
        self.assertGreater(actual[0].item(), actual[1].item())

    def test_explicit_inv_retains_inverse_cost_behavior(self):
        inverse_costs = LogNormal(-self.mean[..., 1], self.variance[..., 1].sqrt())
        actual = self.acquisition(inverse_cost=True)(self.X)
        expected = self.log_ei() + inverse_costs.mean.squeeze(-1).log()
        torch.testing.assert_close(actual, expected)
        self.assertLess(actual[0].item(), actual[1].item())

    def test_cost_exponent_preserves_moment_semantics(self):
        for alpha in (0.0, 0.5, 1.0):
            for inverse_cost in (False, True):
                with self.subTest(alpha=alpha, inverse_cost=inverse_cost):
                    if alpha == 0:
                        adjustment = torch.zeros(2, dtype=torch.double)
                    else:
                        sign = -1 if inverse_cost else 1
                        powered_costs = LogNormal(
                            sign * alpha * self.mean[..., 1],
                            alpha * self.variance[..., 1].sqrt(),
                        )
                        adjustment = sign * powered_costs.mean.squeeze(-1).log()
                    actual = self.acquisition(
                        inverse_cost=inverse_cost, cost_exponent=alpha
                    )(self.X)
                    torch.testing.assert_close(actual, self.log_ei() - adjustment)

    def test_known_cost_is_independent_of_unknown_cost_convention(self):
        costs = torch.tensor([[2.0], [5.0]], dtype=torch.double)
        for kwargs in ({}, {"inverse_cost": False}, {"inverse_cost": True}):
            actual = LogExpectedImprovementWithCost(
                self.objective_model, best_f=0.2,
                cost=lambda X: costs, cost_exponent=0.5, **kwargs
            )(self.X)
            torch.testing.assert_close(actual, self.log_ei() - 0.5 * costs.squeeze(-1).log())

    def test_gradients_match_finite_differences(self):
        for inverse_cost in (False, True):
            def evaluate(X):
                mean = torch.stack((X[..., 0], 0.7 + 0.2 * X[..., 0]), dim=-1)
                variance = torch.stack((0.6 + X[..., 0] ** 2,
                                        0.2 + 0.3 * X[..., 0] ** 2), dim=-1)
                model = MockModel(MockPosterior(mean=mean, variance=variance))
                return LogExpectedImprovementWithCost(
                    model, best_f=0.2, unknown_cost=True, inverse_cost=inverse_cost
                )(X)
            X = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(evaluate, (X,)))

    def test_optimizer_forwards_explicit_inverse_cost(self):
        module = importlib.import_module("pandora_bayesopt.bayesianoptimizer")
        for inverse_cost in (False, True):
            optimizer = module.BayesianOptimizer(
                dim=2, maximize=True,
                initial_points=torch.tensor([[0.1, 0.2], [0.7, 0.8]], dtype=torch.double),
                objective_cost=lambda X: (X.sum(-1, keepdim=True),
                                          1 + X.sum(-1, keepdim=True)),
            )
            # Stop at acquisition construction; fitting and candidate selection
            # are outside this test of the public optimizer's option forwarding.
            with patch.object(module, "fit_gp_model", return_value=self.model), \
                 patch.object(module, "LogExpectedImprovementWithCost",
                              side_effect=StopIteration) as constructor:
                with self.assertRaises(StopIteration):
                    optimizer.iterate(constructor, inverse_cost=inverse_cost)
                self.assertIs(constructor.call_args.kwargs["inverse_cost"], inverse_cost)


if __name__ == "__main__":
    unittest.main()
