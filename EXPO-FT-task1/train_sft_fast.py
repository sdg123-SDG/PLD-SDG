"""Opt-in SFT launcher for the fixed two-camera LIBERO-90 Task 1 dataset."""
import dataclasses
from pathlib import Path
import sys

import flax.nnx as nnx
import jax
import optax
import numpy as np
import jax.numpy as jnp

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "expo-ft/expo_ft/agents/vla/openpi"))
from openpi.models import model
from openpi.training import config as configs
from scripts import train

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")
original_preprocess = model.preprocess_observation
original_init_train_state = train.init_train_state


def fast_preprocess(rng, observation, *, train=False, **kwargs):
    if not train:
        return original_preprocess(rng, observation, train=train, **kwargs)
    return original_preprocess(rng, observation, train=True, image_keys=CAMERAS, **kwargs)


def checked_init_train_state(config, *args, **kwargs):
    state, sharding = original_init_train_state(config, *args, **kwargs)
    vision_filter = train.nnx_utils.PathRegex(r"PaliGemma/img/.*")
    vision = state.params.filter(vision_filter)
    trainable_vision = state.params.filter(nnx.All(vision_filter, config.trainable_filter))
    frozen_count = sum(x.size for x in jax.tree.leaves(vision))
    trainable_count = sum(x.size for x in jax.tree.leaves(trainable_vision))
    if not frozen_count or trainable_count:
        raise RuntimeError("SigLIP freeze check failed")
    print(f"SigLIP frozen: {frozen_count:,} parameters, {trainable_count} trainable", flush=True)
    return state, sharding


def validated_loader(original_loader, config, *args, **kwargs):
    loader = original_loader(config, *args, **kwargs)
    class CheckedLoader:
        def data_config(self):
            return loader.data_config()

        def __iter__(self):
            for obs, actions in loader:
                if bool(jax.device_get(obs.image_masks["right_wrist_0_rgb"].any())):
                    raise ValueError("Task 1 optimization requires the third camera to be masked")
                yield obs, actions
    return CheckedLoader()


MICRO_BATCH = 8


def train_step_accumulated(config, rng, state, batch):
    if config.batch_size < MICRO_BATCH or config.batch_size % MICRO_BATCH:
        raise ValueError("Global batch must be a positive multiple of the microbatch")
    accumulation_steps = config.batch_size // MICRO_BATCH
    if config.ema_decay is not None:
        raise ValueError("This launcher requires the Task 1 LoRA configuration without EMA")

    params = state.params.filter(config.trainable_filter)
    diff_state = nnx.DiffState(0, config.trainable_filter)
    train_rng = jax.random.fold_in(rng, state.step)

    def loss_fn(network, key, obs, actions):
        return jnp.mean(network.compute_loss(key, obs, actions, train=True))

    loss_and_grad = nnx.value_and_grad(loss_fn, argnums=diff_state)
    microbatches = jax.tree.map(
        lambda x: x.reshape(accumulation_steps, MICRO_BATCH, *x.shape[1:]), batch
    )

    def accumulate(carry, sample):
        gradient_sum, loss_sum = carry
        index, (obs, actions) = sample
        network = nnx.merge(state.model_def, state.params)
        network.train()
        key = jax.random.fold_in(train_rng, index)
        loss, grads = loss_and_grad(network, key, obs, actions)
        gradient_sum = jax.tree.map(lambda a, b: a + b.astype(jnp.float32), gradient_sum, grads)
        return (gradient_sum, loss_sum + loss.astype(jnp.float32)), None

    initial = jax.tree.map(lambda x: jnp.zeros(x.shape, jnp.float32), params)
    (gradient_sum, loss_sum), _ = jax.lax.scan(
        accumulate, (initial, jnp.float32(0)), (jnp.arange(accumulation_steps), microbatches)
    )
    grads = jax.tree.map(lambda g: g / accumulation_steps, gradient_sum)
    updates, opt_state = state.tx.update(grads, state.opt_state, params)
    network = nnx.merge(state.model_def, state.params)
    nnx.update(network, optax.apply_updates(params, updates))
    new_state = dataclasses.replace(
        state, step=state.step + 1, params=nnx.state(network), opt_state=opt_state
    )
    kernels = nnx.state(
        network,
        nnx.All(
            nnx.Param,
            nnx.Not(train.nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    return new_state, {
        "loss": loss_sum / accumulation_steps,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernels),
    }


if __name__ == "__main__":
    config = configs.cli()
    if config.name != "expo_pi05_libero90_task1_lora":
        raise ValueError("This launcher requires the audited LIBERO-90 Task 1 config")
    original_loader = train._data_loader.create_data_loader
    train._data_loader.create_data_loader = lambda *a, **kw: validated_loader(original_loader, *a, **kw)
    model.preprocess_observation = fast_preprocess
    train.init_train_state = checked_init_train_state
    train.train_step = train_step_accumulated
    print(f"Task 1: two camera inputs, {MICRO_BATCH} x {config.batch_size // MICRO_BATCH} accumulation, SigLIP frozen, model remat disabled", flush=True)
    train.main(config)

