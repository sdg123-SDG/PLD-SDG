import math
from pathlib import Path
from types import SimpleNamespace

import torch

from pld.calql_restore_6d import calql_regularizer, pretrain_target
from train_pld import parse_args


def test_presets_differ_only_in_td_backup_count_and_output():
    root = Path(__file__).resolve().parents[1]
    td1, td10 = [
        parse_args(["--config", str(root / "configs" / f"v7c_td{n}.json")])[0]
        for n in (1, 10)
    ]
    assert (td1.calql_backup_n_actions, td10.calql_backup_n_actions) == (1, 10)
    assert td1.calql_n_actions == td10.calql_n_actions == 10
    assert td1.calql_target_entropy == -3 and td1.target_entropy is None
    assert td1.calql_steps == 20_000 and td1.batch_size == 256
    assert set(td1.calql_save_steps.split(",")) == {"1000", "3000", "5000", "10000", "15000", "20000"}
    assert {key for key, value in td1.to_dict().items() if value != td10.to_dict()[key]} == {
        "calql_backup_n_actions", "out_dir",
    }


def test_td_backup_takes_min_before_max_and_masks_terminal_states():
    batch = {
        "reward": torch.tensor([0.1, 1.0]),
        "done": torch.tensor([0.0, 1.0]),
        "next_state": torch.zeros(2, 1),
        "a_base_next": torch.zeros(2, 1),
    }
    first = torch.tensor([8.0, 2.0, 4.0] + [0.0] * 7)
    second = torch.tensor([1.0, 7.0, 4.0] + [0.0] * 7)
    for k, expected in ((1, 1.0), (10, 4.0)):
        cfg = SimpleNamespace(calql_n_actions=3, calql_backup_n_actions=k, reward_bias=0.0, discount=0.99)

        def residual(features, state, base, net):
            assert features.shape[0] == 2 * k
            return torch.arange(k).repeat(2), None, None

        def critic(features, state, actions):
            return torch.stack((first[actions], second[actions]))

        agent = SimpleNamespace(cfg=cfg, pre_actor=object(), residual=residual, target_critic=critic)
        torch.testing.assert_close(
            pretrain_target(agent, torch.zeros(2, 1), batch),
            torch.tensor([0.1 + 0.99 * expected, 1.0]),
        )


def test_log_mean_exp_normalizes_by_all_candidates_at_nonunit_temperature():
    candidates = torch.full((2, 3, 10), 2.0)
    data = torch.ones(2, 3)
    returns = torch.zeros(3)
    weights = torch.zeros(3, 10)
    args = (candidates, candidates, candidates, data, returns, weights, weights, weights)
    torch.testing.assert_close(calql_regularizer(*args, temp=0.7, log_mean=True), torch.ones(2))
    torch.testing.assert_close(
        calql_regularizer(*args, temp=0.7),
        torch.full((2,), 1 + 0.7 * math.log(30)),
    )
