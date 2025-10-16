"""
Usage:
    uv run scripts/dev/tests/create-golden-tensors.py
"""

from pathlib import Path

import torch
import torch.nn as nn

from directmultistep.model import create_model
from directmultistep.model.components.attention import MultiHeadAttentionLayer
from directmultistep.model.components.decoder import Decoder
from directmultistep.model.components.moe import SparseMoE
from directmultistep.model.components.rope import RotaryEmbedding
from directmultistep.model.config import ModelConfig

base_dir = Path(__name__).resolve().parent
output_dir = base_dir / "tests" / "testing_data" / "golden-tensors"
output_dir.mkdir(parents=True, exist_ok=True)


def generate_golden_rope_tensors() -> None:
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=64, base=10000)
    B, H, T = 2, 8, 16
    q_BHTK = torch.randn(B, H, T, 64)
    k_BHMK = torch.randn(B, H, T, 64)

    q_rot, k_rot = rope(q_BHTK, k_BHMK)

    torch.save(
        {
            "q_input": q_BHTK,
            "k_input": k_BHMK,
            "q_rotated": q_rot,
            "k_rotated": k_rot,
        },
        output_dir / "rope_golden.pt",
    )
    print("  -> saved rope tensors to tests/testing_data/rope_golden.pt")


def generate_golden_attention_tensors() -> None:
    MODEL_DIM_D = 32
    N_HEADS_H = 4
    # --- case 1: standard mha ---
    torch.manual_seed(1337)

    module_std = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=0.0, attn_bias=True, use_rope=False
    )
    module_std.eval()

    input_tensor = torch.randn(2, 4, MODEL_DIM_D)

    with torch.no_grad():
        output_tensor = module_std(input_tensor, input_tensor, input_tensor)

    std_path = output_dir / "attention_golden.pt"
    torch.save({"input": input_tensor, "output": output_tensor}, std_path)
    print(f"  -> saved standard mha tensors to {std_path}")

    # --- case 2: mha with rope ---
    torch.manual_seed(42)  # DIFFERENT seed for a different test case

    module_rope = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=0.0, attn_bias=True, use_rope=True
    )
    module_rope.eval()

    input_tensor_rope = torch.randn(2, 4, MODEL_DIM_D)

    with torch.no_grad():
        output_tensor_rope = module_rope(input_tensor_rope, input_tensor_rope, input_tensor_rope)

    rope_path = output_dir / "attention_rope_golden.pt"
    torch.save({"input": input_tensor_rope, "output": output_tensor_rope}, rope_path)
    print(f"  -> saved mha+rope tensors to {rope_path}")


def generate_golden_moe_tensors() -> None:
    print("generating golden tensors for SparseMoE...")

    # ensure complete determinism
    torch.manual_seed(42)
    input_tensor = torch.randn(4, 64, 32)

    # create model and input
    torch.manual_seed(42)
    model = SparseMoE(
        hid_dim=32,
        n_experts=8,
        top_k=2,
        ff_mult=4,
        ff_activation=nn.GELU(),
        dropout=0.0,
        capacity_factor=1.25,
    )

    # 2. Act: run the forward pass
    model.eval()
    with torch.no_grad():
        output_tensor = model(input_tensor)

    # 3. Save: store the artifacts
    input_path = output_dir / "moe_input.pt"
    output_path = output_dir / "moe_output_golden.pt"

    torch.save(input_tensor, input_path)
    torch.save(output_tensor, output_path)

    print(f"  -> saved input to {input_path}")
    print(f"  -> saved golden output to {output_path}")


def generate_golden_decoder_tensors() -> None:
    """
    instantiates models with a fixed seed and saves their output on a
    fixed input tensor. this establishes a regression baseline.
    """
    # 0. setup
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    for abs_pos, suffix in [(True, "_abs_pos"), (False, "")]:
        # get the exact same configs and inputs the tests will use
        vanilla_config = {
            "vocab_dim": 32,
            "hid_dim": 16,
            "n_layers": 2,
            "n_heads": 2,
            "ff_mult": 4,
            "ff_activation": "gelu",
            "dropout": 0.0,
            "attn_bias": False,
            "context_window": 2048,
            "use_abs_pos": abs_pos,
        }
        moe_config = vanilla_config.copy()
        moe_config.update(
            {
                "n_experts": 4,
                "top_k": 2,
            }
        )
        # arrange
        B, L = 2, 7
        torch.manual_seed(42)
        input_ids_BL = torch.randint(0, 32, (B, L), dtype=torch.long)

        # create a padding mask where the last two tokens of the first sample are masked
        padding_mask_BL = torch.ones_like(input_ids_BL, dtype=torch.bool)
        padding_mask_BL[0, -2:] = 0

        # --- 1. generate vanilla decoder tensor ---
        torch.manual_seed(42)
        vanilla_model = Decoder(**vanilla_config)  # type: ignore
        vanilla_model.eval()  # use eval mode for consistency
        with torch.no_grad():
            logits_BLV, _, _ = vanilla_model(input_ids_BL, padding_mask_BL)

        torch.save(logits_BLV, output_path / f"decoder_logits{suffix}.pt")
        print(f"  -> saved vanilla decoder logits to {output_path / f'decoder_logits{suffix}.pt'}")

        # --- 2. generate moe decoder tensor ---
        # re-seed to ensure model initialization is identical to test run
        torch.manual_seed(42)
        print("generating moe decoder tensor...")
        moe_model = Decoder(**moe_config)  # type: ignore
        moe_model.eval()
        with torch.no_grad():
            moe_logits_BLV, _, _ = moe_model(input_ids_BL, padding_mask_BL)

        torch.save(moe_logits_BLV, output_path / f"moe_decoder_logits{suffix}.pt")
        print(f"  -> saved moe decoder logits to {output_path / 'moe_decoder_logits.pt'}")


def generate_golden_dms_tensors() -> None:
    torch.manual_seed(42)

    config = ModelConfig(
        vocab_dim=512,
        hid_dim=64,
        n_layers=3,
        n_heads=4,
        ff_mult=2,
        ff_activation="gelu",
        dropout=0.5,
    )

    model = create_model(config)
    model.eval()
    batch_size = 2
    seq_len = 32

    torch.manual_seed(42)
    input_tensor = torch.randint(0, config.vocab_dim, (batch_size, seq_len), dtype=torch.long)

    with torch.no_grad():
        output_tensor, _, _ = model(input_tensor)

    state_dict = model.state_dict()
    prefix = "dms_v2"
    torch.save(input_tensor, output_dir / f"{prefix}_input.pt")
    torch.save(output_tensor, output_dir / f"{prefix}_output.pt")
    torch.save(state_dict, output_dir / f"{prefix}_weights.pt")
    print("  -> saved DMS golden tensors")


if __name__ == "__main__":
    # generate_golden_rope_tensors()
    # generate_golden_attention_tensors()
    # generate_golden_moe_tensors()
    # generate_golden_decoder_tensors()
    generate_golden_dms_tensors()
    print("...done.")
