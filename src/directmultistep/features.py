"""
feature extraction utilities for analyzing internal model representations.

this module provides tools for extracting embeddings from specific layers and
token positions in the directmultistep model. useful for probing experiments
and analyzing emergent properties.
"""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence

from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.model.components.decoder import Decoder

type Tensor = torch.Tensor


class TargetTokenSpan:
    """indices for the `(target SMILES)` prompt segment."""

    def __init__(
        self,
        *,
        open_paren_idx: int,
        target_keyword_idx: int,
        token_start: int,
        token_end: int,
        close_paren_idx: int,
    ) -> None:
        self.open_paren_idx = open_paren_idx
        self.target_keyword_idx = target_keyword_idx
        self.token_start = token_start
        self.token_end = token_end
        self.close_paren_idx = close_paren_idx

    def shifted(self, offset: int) -> TargetTokenSpan:
        """shift all indices by a left-padding offset."""
        return TargetTokenSpan(
            open_paren_idx=self.open_paren_idx + offset,
            target_keyword_idx=self.target_keyword_idx + offset,
            token_start=self.token_start + offset,
            token_end=self.token_end + offset,
            close_paren_idx=self.close_paren_idx + offset,
        )


def locate_target_tokens(
    prompt: str,
    tokenizer: SExpressionTokenizer,
) -> TargetTokenSpan:
    """
    locate the start and end indices of the target SMILES tokens in a prompt.

    for a prompt like "<sos> (target CCO)", this returns the token positions
    corresponding to the SMILES string only (not including <sos>, parentheses, or 'target').

    args:
        prompt: the full prompt string, e.g., "<sos> (target CCO)"
        tokenizer: tokenizer instance for encoding

    returns:
        TargetTokenSpan with the indices for the surrounding prompt structure and
        the SMILES token range.

    example:
        prompt = "<sos> (target CCO)"
        # tokens: ['<sos>', '(', 'target', 'C', 'C', 'O', ')']
        # indices:    0      1      2       3    4    5    6
        returns token_start=3, token_end=5  # SMILES tokens are at positions 3-5
    """
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    token_strings = [tokenizer.decode([t]) for t in tokens]

    # find the opening parenthesis and 'target' keyword
    try:
        paren_idx = token_strings.index("(")
        target_idx = token_strings.index("target", paren_idx)
    except ValueError as e:
        raise ValueError(f"malformed prompt: expected '(target ...)' structure in '{prompt}'") from e

    # SMILES starts after 'target' keyword
    start_idx = target_idx + 1

    # find the closing parenthesis to determine where SMILES ends
    try:
        close_paren_idx = token_strings.index(")", start_idx)
    except ValueError as e:
        raise ValueError(f"malformed prompt: missing closing ')' after target in '{prompt}'") from e

    # SMILES ends just before the closing parenthesis
    end_idx = close_paren_idx - 1

    if start_idx > end_idx:
        raise ValueError(f"empty SMILES in prompt: '{prompt}'")

    return TargetTokenSpan(
        open_paren_idx=paren_idx,
        target_keyword_idx=target_idx,
        token_start=start_idx,
        token_end=end_idx,
        close_paren_idx=close_paren_idx,
    )


def apply_pooling(
    hidden_states_BLD: Tensor,
    span: TargetTokenSpan,
    pooling: str,
    sos_idx: int = 0,
) -> Tensor:
    """
    apply pooling strategy to extract a fixed-size representation.

    args:
        hidden_states_BLD: hidden states tensor, shape (batch, seq_len, hidden_dim)
        token_start: start index of target tokens (inclusive)
        token_end: end index of target tokens (inclusive)
        pooling: pooling strategy - "last", "mean", "first", "sos", "target_prompt"
        sos_idx: index of the <sos> token (default 0)

    returns:
        tensor of shape (batch, hidden_dim)
    """
    if pooling == "last":
        # last token of target SMILES
        return hidden_states_BLD[:, span.token_end, :]
    elif pooling == "close_paren":
        # the closing parenthesis token after the smiles
        return hidden_states_BLD[:, span.close_paren_idx, :]
    elif pooling == "first":
        # first token of target SMILES
        return hidden_states_BLD[:, span.token_start, :]
    elif pooling == "mean":
        # average over all target SMILES tokens
        return hidden_states_BLD[:, span.token_start : span.token_end + 1, :].mean(dim=1)
    elif pooling == "sos":
        # the <sos> token (global sequence representation)
        return hidden_states_BLD[:, sos_idx, :]
    elif pooling == "target_prompt":
        # average over entire "(target SMILES)" including parentheses and keyword
        return hidden_states_BLD[:, span.open_paren_idx : span.close_paren_idx + 1, :].mean(dim=1)
    else:
        raise ValueError(f"unknown pooling strategy: {pooling}")


@torch.inference_mode()
def extract_embeddings_batch(
    smiles_list: list[str],
    model: Decoder,
    tokenizer: SExpressionTokenizer,
    layer_index: int = -1,
    pooling: str = "last",
    device: str = "cpu",
    pad_token_id: int | None = None,
) -> Tensor:
    """
    extract embeddings for a batch of SMILES strings.

    this function:
    1. creates prompts for each SMILES: "<sos> (target SMILES)"
    2. tokenizes and pads the batch
    3. runs a forward pass with the specified layer extraction
    4. applies the specified pooling strategy to get fixed-size embeddings

    args:
        smiles_list: list of SMILES strings to extract embeddings for
        model: the decoder model (in eval mode)
        tokenizer: tokenizer instance with vocab loaded
        layer_index: which layer to extract from (-1 for final, 0..n-1 for specific layer)
        pooling: pooling strategy - "last", "mean", "first", "sos", "target_prompt"
        device: device to run inference on
        pad_token_id: padding token ID (if None, inferred from tokenizer)

    returns:
        tensor of shape (batch_size, hidden_dim) containing extracted embeddings
    """
    if pad_token_id is None:
        assert tokenizer.vocab is not None, "tokenizer must have vocab set"
        pad_token_id = tokenizer.vocab[tokenizer.pad_token]

    batch_size = len(smiles_list)
    prompts = [f"{tokenizer.sos_token} (target {smiles})" for smiles in smiles_list]

    # tokenize all prompts
    encoded_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]

    # locate target token positions for each prompt (before padding)
    token_ranges = [locate_target_tokens(prompt, tokenizer) for prompt in prompts]

    # convert to tensors
    prompt_tensors = [torch.tensor(ids, dtype=torch.long, device=device) for ids in encoded_ids]

    # left-pad sequences (consistent with generation code)
    prompt_lengths = torch.tensor([len(t) for t in prompt_tensors], dtype=torch.long, device=device)
    padded_input_ids_BL = pad_sequence(
        [t.flip(0) for t in prompt_tensors],
        batch_first=True,
        padding_value=pad_token_id,
    ).flip(1)

    # create attention mask
    attention_mask_BL = padded_input_ids_BL != pad_token_id

    # adjust token positions to account for left padding
    max_len = padded_input_ids_BL.shape[1]
    padding_amounts = max_len - prompt_lengths
    adjusted_ranges = [span.shifted(pad.item()) for span, pad in zip(token_ranges, padding_amounts, strict=False)]

    # run forward pass with layer state extraction
    # note: model is in bfloat16, so we need to handle CPU vs GPU differently
    if device == "cpu":
        # on CPU, autocast to bfloat16
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, _, _, hidden_states_BLD = model.forward(
                input_ids_BL=padded_input_ids_BL,
                padding_mask_BL=attention_mask_BL,
                return_layer_states=layer_index,
            )
    else:
        # on CUDA, use bfloat16 autocast
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
            _, _, _, hidden_states_BLD = model.forward(
                input_ids_BL=padded_input_ids_BL,
                padding_mask_BL=attention_mask_BL,
                return_layer_states=layer_index,
            )

    if hidden_states_BLD is None:
        raise RuntimeError(f"model did not return hidden states for layer_index={layer_index}")

    # extract embeddings for each sample based on pooling strategy
    embeddings_list = []
    for i in range(batch_size):
        span = adjusted_ranges[i]
        sos_idx = padding_amounts[i].item()  # <sos> is at the start after padding
        embedding = apply_pooling(
            hidden_states_BLD[i : i + 1],
            span=span,
            pooling=pooling,
            sos_idx=sos_idx,
        )
        embeddings_list.append(embedding)

    # stack into single tensor
    embeddings_BD = torch.cat(embeddings_list, dim=0)
    return embeddings_BD
