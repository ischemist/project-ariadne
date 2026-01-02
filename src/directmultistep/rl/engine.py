from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.generation.generator import Generator
from directmultistep.rl.loss import calculate_grpo_loss
from directmultistep.rl.reward import StockCheckReward
from directmultistep.training.config import TrainConfig
from directmultistep.training.engine import TrainingStateTracker
from directmultistep.training.logging import CSVLogger

type Tensor = torch.Tensor


@dataclass
class RLBatch:
    """container for all tensors needed for a single rl optimization step."""

    prompt_ids: list[Tensor]
    generated_ids: list[Tensor]
    rewards: Tensor


def train_grpo(
    config: TrainConfig,
    accelerator: Accelerator,
    policy_model: nn.Module,
    reference_model: nn.Module,
    generator: Generator,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    prompt_loader: DataLoader[SynthesisSpec],
    reward_fn: StockCheckReward,
    tokenizer: SExpressionTokenizer,
    logger: CSVLogger,
    training_state: TrainingStateTracker,
) -> None:
    """main training engine for group relative policy optimization."""
    assert config.grpo is not None
    grpo_config = config.grpo

    policy_model.train()
    reference_model.eval()  # reference model is frozen and only used for inference

    progress_bar = tqdm(
        range(training_state.global_step, grpo_config.total_steps),
        initial=training_state.global_step,
        total=grpo_config.total_steps,
        disable=not accelerator.is_local_main_process,
        desc="grpo training",
        dynamic_ncols=True,
    )

    prompt_iterator = iter(prompt_loader)
    pad_id = tokenizer.vocab[tokenizer.pad_token] if tokenizer.vocab else 0

    while training_state.global_step < grpo_config.total_steps:
        try:
            # this is now a list of SynthesisSpec objects
            prompt_specs: list[SynthesisSpec] = next(prompt_iterator)
        except StopIteration:
            prompt_iterator = iter(prompt_loader)
            prompt_specs = next(prompt_iterator)

        # ---------------------------------------------------------------------
        # 1. SAMPLING PHASE
        # ---------------------------------------------------------------------
        unwrapped_policy = accelerator.unwrap_model(policy_model)
        generator.model = unwrapped_policy

        prompt_tensors = [
            torch.tensor(tokenizer.encode(spec.to_generation_prompt(), add_special_tokens=False))
            for spec in prompt_specs
        ]
        prompt_ids_BL = torch.nn.utils.rnn.pad_sequence(
            [t.flip(0) for t in prompt_tensors],
            batch_first=True,
            padding_value=pad_id,
        ).flip(1)

        # WARNING: Beam search reduces variance (std -> 0), which kills GRPO/PPO gradients.
        # If your reward variance is 0, you must switch to sampling.
        raw_sequences_BsL, _ = generator.generate(
            input_ids_BL=prompt_ids_BL.to(accelerator.device),
            beam_size=grpo_config.group_size,
            max_new_tokens=grpo_config.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_id,
            use_tqdm=config.grpo.show_pbar,
        )

        flat_generations_str: list[str] = []
        flat_generations_ids: list[Tensor] = []
        for per_prompt_beams in raw_sequences_BsL:
            for beam_tensor_L in per_prompt_beams:
                flat_generations_ids.append(beam_tensor_L.detach().cpu())
                flat_generations_str.append(tokenizer.decode(beam_tensor_L.tolist()))

        del raw_sequences_BsL
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # 2. REWARD PHASE
        # ---------------------------------------------------------------------
        rewards_NG = reward_fn(flat_generations_str)

        # Calculate raw reward stats for variance monitoring before any shaping/standardization
        with torch.no_grad():
            raw_reward_mean = rewards_NG.mean().item()
            raw_reward_std = rewards_NG.std().item()
            raw_reward_var = rewards_NG.var().item()
            raw_reward_unique = len(torch.unique(rewards_NG))

        if grpo_config.reward_clipping is not None:
            rewards_NG = torch.clamp(rewards_NG, min=-grpo_config.reward_clipping, max=grpo_config.reward_clipping)

        # ---------------------------------------------------------------------
        # 3. PREPARE TENSORS & MASKS
        # ---------------------------------------------------------------------
        padded_trajectories_NL = torch.nn.utils.rnn.pad_sequence(
            flat_generations_ids, batch_first=True, padding_value=pad_id
        ).to(accelerator.device)

        prompt_lengths = torch.tensor([len(p) for p in prompt_tensors], device=accelerator.device)
        prompt_lengths_broadcast = prompt_lengths.repeat_interleave(grpo_config.group_size)
        seq_len = padded_trajectories_NL.shape[1] - 1

        labels = padded_trajectories_NL[:, 1:]

        # Mask: True where token is generated (not prompt, not padding)
        action_mask = torch.arange(seq_len, device=accelerator.device)[None, :] >= prompt_lengths_broadcast[:, None]
        action_mask &= labels != pad_id

        # Calculate advantages once per batch
        rewards_reshaped_BG = rewards_NG.view(-1, grpo_config.group_size)
        mean_rewards_B1 = rewards_reshaped_BG.mean(dim=-1, keepdim=True)
        std_rewards_B1 = rewards_reshaped_BG.std(dim=-1, keepdim=True)
        # Avoid division by zero with small epsilon
        advantages_BG = (rewards_reshaped_BG - mean_rewards_B1) / torch.clamp(std_rewards_B1, min=1e-4)
        advantages_BG = torch.clamp(advantages_BG, min=-10.0, max=10.0)
        advantages_flat_NG = advantages_BG.flatten()

        # ---------------------------------------------------------------------
        # 4. PRE-COMPUTATION (OLD & REFERENCE PROBS)
        # ---------------------------------------------------------------------
        # We compute these once. 'Old' is the policy state that generated the data.
        # 'Ref' is the frozen SFT model.
        with torch.no_grad():
            # Old Policy (detached)
            old_logits, _, _ = policy_model(padded_trajectories_NL[:, :-1])
            old_log_probs = F.log_softmax(old_logits, dim=-1)
            old_log_probs = torch.gather(old_log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)

            # Reference Model (frozen)
            ref_logits, _, _ = reference_model(padded_trajectories_NL[:, :-1])
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
            ref_log_probs = torch.gather(ref_log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)

        # Clean up huge logits to save VRAM
        del old_logits, ref_logits

        # ---------------------------------------------------------------------
        # 5. OPTIMIZATION INNER LOOP (PPO UPDATES)
        # ---------------------------------------------------------------------
        for _ in range(grpo_config.inner_loop_n_iter):
            with accelerator.accumulate(policy_model):
                # Forward pass current policy (with gradients)
                policy_logits, _, _ = policy_model(padded_trajectories_NL[:, :-1])
                policy_log_probs = F.log_softmax(policy_logits, dim=-1)
                policy_log_probs = torch.gather(policy_log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)

                # Calculate GRPO loss with the NEW signature
                loss, stats = calculate_grpo_loss(
                    log_probs_policy=policy_log_probs,
                    log_probs_reference=ref_log_probs,
                    log_probs_old=old_log_probs,  # Baseline for PPO ratio
                    advantages=advantages_flat_NG,
                    action_mask=action_mask,
                    ppo_clip_eps=grpo_config.ppo_clip_eps,
                    kl_coeff=grpo_config.kl_coeff,
                    ratio_clipping=grpo_config.ratio_clipping,
                )

                accelerator.backward(loss)

                # Inject raw variance stats into logging dict
                stats["reward/variance"] = torch.tensor(raw_reward_var)
                stats["reward/unique_values"] = torch.tensor(raw_reward_unique)

                # Clean up logits immediately
                del policy_logits, policy_log_probs

                if accelerator.sync_gradients:
                    if config.optimizer.grad_clip > 0:
                        accelerator.clip_grad_norm_(policy_model.parameters(), config.optimizer.grad_clip)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    training_state.global_step += 1
                    progress_bar.update(1)

                    if training_state.global_step % grpo_config.log_every_n_steps == 0:
                        log_payload = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in stats.items()}
                        log_payload["step"] = training_state.global_step
                        log_payload["lr"] = scheduler.get_last_lr()[0]

                        # Add raw reward stats
                        log_payload["reward/mean"] = raw_reward_mean
                        log_payload["reward/std"] = raw_reward_std

                        accelerator.log(log_payload, step=training_state.global_step)
                        if accelerator.is_main_process:
                            logger.log(log_payload)

                        progress_bar.set_postfix(
                            {
                                "rew": f"{raw_reward_mean:.2f}",
                                "kl": f"{stats['kl/mean_kl_per_token'].item():.3f}",
                                "var": f"{raw_reward_var:.3f}",
                            }
                        )

                    if training_state.global_step % grpo_config.save_every_n_steps == 0:
                        accelerator.print(f"step {training_state.global_step}: saving checkpoint...")
                        accelerator.save_state(str(config.checkpoint_dir / f"step_{training_state.global_step}"))

                    if training_state.global_step % 10 == 0:
                        torch.cuda.empty_cache()

            # Break early if max steps reached inside inner loop
            if training_state.global_step >= grpo_config.total_steps:
                break

        # Cleanup batch specific tensors
        flat_generations_ids.clear()
        flat_generations_str.clear()
        del rewards_NG, prompt_tensors, prompt_ids_BL, padded_trajectories_NL, old_log_probs, ref_log_probs

    accelerator.print("max_steps reached. grpo training complete.")
