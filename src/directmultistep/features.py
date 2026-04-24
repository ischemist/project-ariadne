"""
feature extraction utilities for analyzing internal model representations.

this module provides tools for extracting embeddings from specific layers and
token positions in the directmultistep model. useful for probing experiments
and analyzing emergent properties.
"""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence

from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_spec
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.model.components.decoder import Decoder

type Tensor = torch.Tensor


class QueryTokenSpan:
    """indices for the canonical `(query (mol ...))` prompt segment."""

    def __init__(
        self,
        *,
        query_open_paren_idx: int,
        query_keyword_idx: int,
        mol_open_paren_idx: int,
        mol_keyword_idx: int,
        token_start: int,
        token_end: int,
        mol_close_paren_idx: int,
        query_close_paren_idx: int,
    ) -> None:
        self.query_open_paren_idx = query_open_paren_idx
        self.query_keyword_idx = query_keyword_idx
        self.mol_open_paren_idx = mol_open_paren_idx
        self.mol_keyword_idx = mol_keyword_idx
        self.token_start = token_start
        self.token_end = token_end
        self.mol_close_paren_idx = mol_close_paren_idx
        self.query_close_paren_idx = query_close_paren_idx

    def shifted(self, offset: int) -> QueryTokenSpan:
        """shift all indices by a left-padding offset."""
        return QueryTokenSpan(
            query_open_paren_idx=self.query_open_paren_idx + offset,
            query_keyword_idx=self.query_keyword_idx + offset,
            mol_open_paren_idx=self.mol_open_paren_idx + offset,
            mol_keyword_idx=self.mol_keyword_idx + offset,
            token_start=self.token_start + offset,
            token_end=self.token_end + offset,
            mol_close_paren_idx=self.mol_close_paren_idx + offset,
            query_close_paren_idx=self.query_close_paren_idx + offset,
        )


def locate_query_tokens(
    prompt: str,
    tokenizer: SExpressionTokenizer,
) -> QueryTokenSpan:
    """
    locate the start and end indices of the query molecule tokens in a prompt.

    for a prompt like "<sos> (task (spec (query (mol CCO))))", this returns
    the token positions corresponding to the molecule only.

    args:
        prompt: the full prompt string, e.g., "<sos> (task (spec (query (mol CCO))))"
        tokenizer: tokenizer instance for encoding

    returns:
        QueryTokenSpan with the indices for the surrounding prompt structure and
        the SMILES token range.

    example:
        prompt = "<sos> (task (spec (query (mol CCO))))"
        # tokens: ['<sos>', '(', 'task', '(', 'spec', '(', 'query', '(', 'mol', 'C', 'C', 'O', ')', ')', ')', ')']
        returns token_start=9, token_end=11
    """
    token_strings = tokenizer.tokenize(prompt)

    query_open_paren_idx: int | None = None
    for idx in range(len(token_strings) - 3):
        if token_strings[idx : idx + 4] == ["(", "query", "(", "mol"]:
            query_open_paren_idx = idx
            break

    if query_open_paren_idx is None:
        raise ValueError(f"malformed prompt: expected '(query (mol ...))' structure in '{prompt}'")

    query_keyword_idx = query_open_paren_idx + 1
    mol_open_paren_idx = query_open_paren_idx + 2
    mol_keyword_idx = query_open_paren_idx + 3
    start_idx = mol_keyword_idx + 1

    spec = parse_synthesis_spec(prompt)
    query_tokens = tokenizer.tokenize(spec.query)
    if not query_tokens:
        raise ValueError(f"empty query molecule in prompt: '{prompt}'")

    end_idx = start_idx + len(query_tokens) - 1
    if token_strings[start_idx : end_idx + 1] != query_tokens:
        raise ValueError(f"malformed prompt: query tokens do not match parsed molecule in '{prompt}'")

    mol_close_paren_idx = end_idx + 1
    if mol_close_paren_idx >= len(token_strings) or token_strings[mol_close_paren_idx] != ")":
        raise ValueError(f"malformed prompt: missing closing ')' after query mol in '{prompt}'")

    query_close_paren_idx = mol_close_paren_idx + 1
    if query_close_paren_idx >= len(token_strings) or token_strings[query_close_paren_idx] != ")":
        raise ValueError(f"malformed prompt: missing closing ')' after query in '{prompt}'")

    return QueryTokenSpan(
        query_open_paren_idx=query_open_paren_idx,
        query_keyword_idx=query_keyword_idx,
        mol_open_paren_idx=mol_open_paren_idx,
        mol_keyword_idx=mol_keyword_idx,
        token_start=start_idx,
        token_end=end_idx,
        mol_close_paren_idx=mol_close_paren_idx,
        query_close_paren_idx=query_close_paren_idx,
    )


def apply_pooling(
    hidden_states_BLD: Tensor,
    span: QueryTokenSpan,
    pooling: str,
    sos_idx: int = 0,
) -> Tensor:
    """
    apply pooling strategy to extract a fixed-size representation.

    args:
        hidden_states_BLD: hidden states tensor, shape (batch, seq_len, hidden_dim)
        token_start: start index of query molecule tokens (inclusive)
        token_end: end index of query molecule tokens (inclusive)
        pooling: pooling strategy - "last", "mean", "first", "sos", "query_prompt"
        sos_idx: index of the <sos> token (default 0)

    returns:
        tensor of shape (batch, hidden_dim)
    """
    if pooling == "last":
        # last token of query molecule
        return hidden_states_BLD[:, span.token_end, :]
    elif pooling == "close_paren":
        # the closing parenthesis token after the molecule
        return hidden_states_BLD[:, span.mol_close_paren_idx, :]
    elif pooling == "first":
        # first token of query molecule
        return hidden_states_BLD[:, span.token_start, :]
    elif pooling == "mean":
        # average over all query molecule tokens
        return hidden_states_BLD[:, span.token_start : span.token_end + 1, :].mean(dim=1)
    elif pooling == "sos":
        # the <sos> token (global sequence representation)
        return hidden_states_BLD[:, sos_idx, :]
    elif pooling == "query_prompt":
        # average over the whole `(query (mol ...))` field
        return hidden_states_BLD[:, span.query_open_paren_idx : span.query_close_paren_idx + 1, :].mean(dim=1)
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
    1. creates prompts for each SMILES: "<sos> (task (spec (query (mol SMILES))))"
    2. tokenizes and pads the batch
    3. runs a forward pass with the specified layer extraction
    4. applies the specified pooling strategy to get fixed-size embeddings

    args:
        smiles_list: list of SMILES strings to extract embeddings for
        model: the decoder model (in eval mode)
        tokenizer: tokenizer instance with vocab loaded
        layer_index: which layer to extract from (-1 for final, 0..n-1 for specific layer)
        pooling: pooling strategy - "last", "mean", "first", "sos", "query_prompt"
        device: device to run inference on
        pad_token_id: padding token ID (if None, inferred from tokenizer)

    returns:
        tensor of shape (batch_size, hidden_dim) containing extracted embeddings
    """
    if pad_token_id is None:
        assert tokenizer.vocab is not None, "tokenizer must have vocab set"
        pad_token_id = tokenizer.vocab[tokenizer.pad_token]

    batch_size = len(smiles_list)
    prompts = [SynthesisSpec.from_str(query=smiles).to_training_prefix() for smiles in smiles_list]

    # tokenize all prompts
    encoded_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]

    # locate query token positions for each prompt (before padding)
    token_ranges = [locate_query_tokens(prompt, tokenizer) for prompt in prompts]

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
