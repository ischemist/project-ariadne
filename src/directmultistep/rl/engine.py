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
from directmultistep.rl.buffer import RLExperience, RolloutBuffer, rl_collate_fn
from directmultistep.rl.loss import calculate_grpo_loss
from directmultistep.rl.reward import StockCheckReward
from directmultistep.training.config import TrainConfig
from directmultistep.training.engine import TrainingStateTracker
from directmultistep.training.logging import CSVLogger

type Tensor = torch.Tensor


@torch.no_grad()
def collect_rollouts(
    config: TrainConfig,
    accelerator: Accelerator,
    policy_model: nn.Module,
    reference_model: nn.Module,
    generator: Generator,
    prompt_specs: list[SynthesisSpec],
    tokenizer: SExpressionTokenizer,
    reward_fn: StockCheckReward,
    buffer: RolloutBuffer,
) -> dict[str, float]:
    """
    performs the generation, reward calculation, and 'old' probability computation.
    populates the buffer. returns stats.
    """
    assert config.grpo is not None
    grpo_config = config.grpo
    assert tokenizer.vocab is not None
    pad_id = tokenizer.vocab[tokenizer.pad_token]
    device = accelerator.device

    # --- 1. PREPARE PROMPTS ---
    prompt_tensors = [
        torch.tensor(tokenizer.encode(spec.to_generation_prompt(), add_special_tokens=False)) for spec in prompt_specs
    ]
    # pad prompts for batch generation: shape (B, L_prompt)
    prompt_ids_BL = (
        torch.nn.utils.rnn.pad_sequence(
            [t.flip(0) for t in prompt_tensors],
            batch_first=True,
            padding_value=pad_id,
        )
        .flip(1)
        .to(device)
    )

    B = len(prompt_specs)
    s = grpo_config.group_size  # number of samples per prompt

    # --- 2. GENERATE (SAMPLING / BEAM) ---
    # raw_sequences is list of list of tensors (batch -> beams -> len)
    # switch to sampling if you want variance! beam search has std=0 often.
    unwrapped_policy = accelerator.unwrap_model(policy_model)
    generator.model = unwrapped_policy
    raw_sequences_BsL, _ = generator.generate(
        input_ids_BL=prompt_ids_BL,
        beam_size=s,
        max_new_tokens=grpo_config.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
        use_tqdm=False,  # keeping it quiet during rollouts
    )

    # Flatten the batch for reward processing
    # N = B * s
    flat_generations_ids = [seq for prompt_seqs in raw_sequences_BsL for seq in prompt_seqs]
    flat_generations_str = [tokenizer.decode(seq.tolist()) for seq in flat_generations_ids]

    # --- 3. REWARDS & ADVANTAGES ---
    rewards_N = reward_fn(flat_generations_str)  # shape (N,)

    # Calculate advantages by grouping
    rewards_reshaped_Bs = rewards_N.view(B, s)
    mean_rewards_B1 = rewards_reshaped_Bs.mean(dim=-1, keepdim=True)
    std_rewards_B1 = rewards_reshaped_Bs.std(dim=-1, keepdim=True)

    # Advantage normalization
    advantages_Bs = (rewards_reshaped_Bs - mean_rewards_B1) / torch.clamp(std_rewards_B1, min=1e-4)
    advantages_Bs = torch.clamp(advantages_Bs, min=-10.0, max=10.0)
    advantages_N = advantages_Bs.view(-1)

    # --- 4. COMPUTE OLD & REF LOG PROBS ---
    # we need to run a forward pass on the generated sequences to get token-level probs
    # pad generated sequences for batch processing
    padded_trajectories_NL = torch.nn.utils.rnn.pad_sequence(
        flat_generations_ids, batch_first=True, padding_value=pad_id
    ).to(device)

    prompt_lengths_L = torch.tensor([len(p) for p in prompt_tensors], device=device)
    prompt_lengths_broadcast_N = prompt_lengths_L.repeat_interleave(s)
    seq_len = padded_trajectories_NL.shape[1] - 1  # predicting next token

    labels_NL = padded_trajectories_NL[:, 1:]

    # Mask: True where token is generated (not prompt, not padding)
    action_mask_NL = torch.arange(seq_len, device=device)[None, :] >= (prompt_lengths_broadcast_N[:, None] - 1)
    action_mask_NL &= labels_NL != pad_id

    # forward passes (chunked if N is huge to avoid OOM)
    # simple implementation assumes N fits in vram. if not, loop chunks.
    with torch.no_grad():
        # Old Policy
        old_logits_NLV, _, _ = policy_model(padded_trajectories_NL[:, :-1])
        old_log_probs_NL = F.log_softmax(old_logits_NLV, dim=-1)
        old_log_probs_NL = torch.gather(old_log_probs_NL, 2, labels_NL.unsqueeze(-1)).squeeze(-1)

        # Reference Model
        ref_logits_NLV, _, _ = reference_model(padded_trajectories_NL[:, :-1])
        ref_log_probs_NL = F.log_softmax(ref_logits_NLV, dim=-1)
        ref_log_probs_NL = torch.gather(ref_log_probs_NL, 2, labels_NL.unsqueeze(-1)).squeeze(-1)

    # --- 5. POPULATE BUFFER ---
    experiences = [
        RLExperience(
            sequence_ids_L=padded_trajectories_NL[i].cpu(),
            action_mask_L=action_mask_NL[i].cpu(),
            advantage=advantages_N[i].item(),
            old_log_probs_L=old_log_probs_NL[i].cpu(),
            ref_log_probs_L=ref_log_probs_NL[i].cpu(),
        )
        for i in range(len(flat_generations_ids))
    ]
    buffer.items.extend(experiences)

    return {
        "reward/mean": rewards_N.mean().item(),
        "reward/std": rewards_N.std().item(),
        "reward/var": rewards_N.var().item(),
        "count": len(flat_generations_ids),
    }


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
    assert config.grpo is not None
    grpo_config = config.grpo
    buffer = RolloutBuffer()

    policy_model.train()
    reference_model.eval()

    prompt_iterator = iter(prompt_loader)
    assert tokenizer.vocab is not None
    pad_id = tokenizer.vocab[tokenizer.pad_token]

    # Calculate Total Updates
    # We update every (rollout_batch_size * group_size) experiences?
    # No, we collect N prompts, then update K epochs on that buffer.

    progress_bar = tqdm(
        range(training_state.global_step, grpo_config.total_steps),
        initial=training_state.global_step,
        total=grpo_config.total_steps,
        disable=not accelerator.is_local_main_process,
        desc="grpo training",
    )

    while training_state.global_step < grpo_config.total_steps:
        # --- PHASE 1: COLLECT ROLLOUTS ---
        buffer.clear()
        collected_prompts = 0
        reward_stats = []

        # Accumulate enough prompts to fill the rollout buffer
        while collected_prompts < grpo_config.rollout_batch_size:
            try:
                specs = next(prompt_iterator)
            except StopIteration:
                prompt_iterator = iter(prompt_loader)
                specs = next(prompt_iterator)

            # This step adds to buffer
            rollout_metrics = collect_rollouts(
                config, accelerator, policy_model, reference_model, generator, specs, tokenizer, reward_fn, buffer
            )
            reward_stats.append(rollout_metrics)
            collected_prompts += len(specs)

        # Log rollout stats
        total_rewards = sum(s["reward/mean"] * s["count"] for s in reward_stats)
        total_count = sum(s["count"] for s in reward_stats)
        avg_rew = total_rewards / total_count if total_count > 0 else 0.0

        # --- PHASE 2: OPTIMIZATION (INNER LOOP) ---
        # Create a dataloader from the buffer
        train_loader = DataLoader(
            buffer,
            batch_size=grpo_config.train_batch_size,  # mini-batch size for SGD
            shuffle=True,
            collate_fn=lambda x: rl_collate_fn(x, pad_id),
            drop_last=False,
        )

        # prepare loader with accelerator to handle device placement automatically
        train_loader = accelerator.prepare(train_loader)

        for _ in range(grpo_config.inner_epochs):
            for batch in train_loader:
                # Unpack batch (already on device via accelerator)
                input_ids_NL = batch["input_ids_NL"]
                action_mask_NL = batch["action_mask_NL"]
                old_log_probs_NL = batch["old_log_probs_NL"]
                ref_log_probs_NL = batch["ref_log_probs_NL"]
                advantages_N = batch["advantages_N"]

                logits_NLV, _, _ = policy_model(input_ids_NL[:, :-1])
                new_log_probs_NL = F.log_softmax(logits_NLV, dim=-1)

                # Gather log probs of the taken actions
                labels_NL = input_ids_NL[:, 1:]
                new_log_probs_taken_NL = torch.gather(new_log_probs_NL, 2, labels_NL.unsqueeze(-1)).squeeze(-1)

                loss, train_metrics = calculate_grpo_loss(
                    log_probs_policy=new_log_probs_taken_NL,
                    log_probs_reference=ref_log_probs_NL,
                    log_probs_old=old_log_probs_NL,
                    advantages=advantages_N,
                    action_mask=action_mask_NL,
                    ppo_clip_eps=grpo_config.ppo_clip_eps,
                    kl_coeff=grpo_config.kl_coeff,
                    ratio_clipping=grpo_config.ratio_clipping,
                )

                accelerator.backward(loss)

                if config.optimizer.grad_clip > 0:
                    accelerator.clip_grad_norm_(policy_model.parameters(), config.optimizer.grad_clip)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                training_state.global_step += 1

                if training_state.global_step % grpo_config.save_every_n_steps == 0 and accelerator.is_main_process:
                    accelerator.print(f"step {training_state.global_step}: saving checkpoint...")
                    accelerator.save_state(str(config.checkpoint_dir / f"step_{training_state.global_step}"))

                # logging inside the inner loop is fine, or aggregate it
                if training_state.global_step % grpo_config.log_every_n_steps == 0:
                    log_payload = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in train_metrics.items()}
                    log_payload["step"] = training_state.global_step
                    log_payload["lr"] = scheduler.get_last_lr()[0]
                    log_payload["reward/mean"] = avg_rew
                    accelerator.log(log_payload, step=training_state.global_step)
                    if accelerator.is_main_process:
                        logger.log(log_payload)

                    progress_bar.set_postfix({"rew": f"{avg_rew:.2f}", "loss": f"{loss.item():.2f}"})
                    progress_bar.update(1)

                if training_state.global_step >= grpo_config.total_steps:
                    break

            if training_state.global_step >= grpo_config.total_steps:
                break

    accelerator.print("training complete.")
