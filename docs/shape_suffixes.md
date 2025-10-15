Shape suffixes convention inspired by Noam Shazeer.

**Core dimensions**
B: batch size
S: source/input sequence length (input_max_length)
T: target/output sequence length (output_max_length)
L: generic length (regardless of encoder/decoder context)
D: model dimension (d_model or embedding_dim)
V: vocabulary size

**Attention dimensions**
H: number of attention heads
K: size of each attention key or value (d_kv)
M: memory length (length of sequence being attended to)
G: number of KV groups (for grouped-query attention)

**Architecture-specific dimensions**
F: feed-forward hidden size
E: number of experts (for MoE)
k: top-k experts selected per token
P: position dimension (for positional encodings like RoPE)
W: window size (for sliding window attention)
U: total number of unrolled tokens (B * T).

**Generation-related dimensions**
s: beam size (number of beams)
C: total number of candidates per batch item (s * s)
J: joint candidate pool size (J = C + s, or s*s + s)
N: total number of sequences in a flattened batch (N = B * s)
L_prompt: length of the initial prompt/context
L_gen: length of the generated sequence part
L_full: full sequence length (L_prompt + L_gen)
