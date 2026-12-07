from types import SimpleNamespace

import pytest
from torchdata.stateful_dataloader import StatefulDataLoader

from verl.trainer.ppo.v1.trainer_base import PPOTrainer


@pytest.mark.parametrize("num_workers", [0, 2])
def test_last_step_stops_the_mid_epoch_loader_workers(num_workers):
    loader = StatefulDataLoader(list(range(16)), batch_size=2, num_workers=num_workers)
    trainer = SimpleNamespace(train_dataloader=loader, train_dataloader_it=iter(loader))
    next(trainer.train_dataloader_it)  # mid-epoch, as at the last training step
    workers = list(getattr(trainer.train_dataloader_it, "_workers", []))
    assert len(workers) == num_workers and all(w.is_alive() for w in workers)

    PPOTrainer._shutdown_train_loader_workers(trainer)

    assert not any(w.is_alive() for w in workers)
