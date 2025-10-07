"""
Usage:
    uv run scripts/dev/tests/data-for-rope-tests.py
"""

from pathlib import Path

import torch

from directmultistep.model.components.attention import MultiHeadAttentionLayer
from directmultistep.model.components.rope import RotaryEmbedding

base_dir = Path(__name__).resolve().parent
output_dir = base_dir / "tests" / "testing_data"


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

    print("...done.")


if __name__ == "__main__":
    generate_golden_rope_tensors()
    generate_golden_attention_tensors()
