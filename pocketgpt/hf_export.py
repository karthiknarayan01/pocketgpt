"""Turning our model and tokenizer into a standard Hugging Face GPT-2, so other tools can load them.

BabyLM's evaluation pipeline, and its leaderboard, load models with
transformers' AutoModelForCausalLM and AutoTokenizer. Our model is built
from the same parts as GPT-2, so it can be written out as a GPT2LMHeadModel:

    ours                                   GPT-2
    token_embedding (V, C)                 transformer.wte
    position_encoding.table (T, C)         transformer.wpe
    block.attention_norm                   transformer.h[i].ln_1
    block.attention.query/key/value        transformer.h[i].attn.c_attn   (all three in one matrix)
    block.attention.output                 transformer.h[i].attn.c_proj
    block.feed_forward_norm                transformer.h[i].ln_2
    block.feed_forward.expand              transformer.h[i].mlp.c_fc
    block.feed_forward.contract            transformer.h[i].mlp.c_proj
    final_norm                             transformer.ln_f
    unembedding (V, C)                     lm_head

Three differences to deal with:

1. GPT-2 stores its linear layers as "Conv1D", which keeps the weight as
   (C_in, C_out), the transpose of nn.Linear's (C_out, C_in).
2. GPT-2's attention layers have biases and ours don't. Biases of zero
   give the same result.
3. GPT-2 puts q, k and v in one (C, 3C) matrix. Ours are three (C, C)
   matrices, so they're stacked side by side.

The exported class is WindowedGPT2LMHeadModel, a GPT2LMHeadModel that can
also score inputs longer than its window. See pocketgpt/hf_window_model.py.
Its file goes into the folder, so loading needs trust_remote_code=True.
BabyLM's pipeline always passes that.

This only works for the GPT-2 shape: learned positions, pre-norm,
residuals, and a GELU feed-forward layer. That's what every real training
run here uses. CoBPE can't be written as GPT-2 at all: its positions are a
base plus modifiers, and no Hugging Face model reads those.

The tokenizer goes the same way. A BPE vocabulary is a list of merges, and
Hugging Face's `tokenizers` library applies merges by the same rule ours
does: earliest learned first. Two details:

- Hugging Face's byte-level BPE works on characters, not bytes. It maps
  each byte to one printable character first ("\\n" becomes "Ċ", " "
  becomes "Ġ"). Our token ids stay the same. Only the names change.
- Our model scores a sentence after a newline, like BLiMP in #11. The
  pipeline expects a start token instead. So the exported tokenizer adds
  the newline token at the front of everything it encodes, as its BOS.
"""

from __future__ import annotations

import json

import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import GPT2Config, PreTrainedTokenizerFast

from pocketgpt.bpe import BYTE_TOKENS, CHUNK_PATTERN, BPETokenizer
from pocketgpt.hf_window_model import WindowedGPT2LMHeadModel
from pocketgpt.positions import LearnedPositionEmbedding
from pocketgpt.tokenizer import ByteTokenizer
from pocketgpt.transformer import TransformerLanguageModel

BOS_TEXT = "\n"


# save_pretrained copies pocketgpt/hf_window_model.py into the folder, and
# config.json points AutoModelForCausalLM at the class in it.
WindowedGPT2LMHeadModel.register_for_auto_class("AutoModelForCausalLM")


def to_gpt2(model: TransformerLanguageModel) -> WindowedGPT2LMHeadModel:
    """A GPT-2 that computes exactly what `model` does."""
    check_gpt2_shape(model)
    blocks = model.blocks
    attention = blocks[0].attention
    embedding_dim = model.token_embedding.embedding_dim
    config = GPT2Config(
        vocab_size=model.vocab_size,
        n_positions=model.context_length,
        n_embd=embedding_dim,
        n_layer=len(blocks),
        n_head=attention.num_heads,
        n_inner=blocks[0].feed_forward.expand.out_features,
        activation_function="gelu",  # exact GELU, like F.gelu. GPT-2's own is "gelu_new", a tanh approximation.
        layer_norm_epsilon=blocks[0].attention_norm.eps,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        tie_word_embeddings=model.tie_embeddings,
        bos_token_id=byte_token_id(BOS_TEXT),
        eos_token_id=byte_token_id(BOS_TEXT),
    )
    gpt2 = WindowedGPT2LMHeadModel(config)
    state = {
        "transformer.wte.weight": model.token_embedding.weight,
        "transformer.wpe.weight": model.position_encoding.table.weight,
        "transformer.ln_f.weight": model.final_norm.gain,
        "transformer.ln_f.bias": model.final_norm.bias,
        "lm_head.weight": model.unembedding.weight,
    }
    for i, block in enumerate(blocks):
        prefix = f"transformer.h.{i}."
        attention, feed_forward = block.attention, block.feed_forward
        qkv = torch.cat([attention.query.weight, attention.key.weight, attention.value.weight], dim=0)
        state.update(
            {
                prefix + "ln_1.weight": block.attention_norm.gain,
                prefix + "ln_1.bias": block.attention_norm.bias,
                prefix + "attn.c_attn.weight": qkv.T,  # Conv1D keeps (C_in, C_out)
                prefix + "attn.c_attn.bias": torch.zeros(3 * embedding_dim),
                prefix + "attn.c_proj.weight": attention.output.weight.T,
                prefix + "attn.c_proj.bias": torch.zeros(embedding_dim),
                prefix + "ln_2.weight": block.feed_forward_norm.gain,
                prefix + "ln_2.bias": block.feed_forward_norm.bias,
                prefix + "mlp.c_fc.weight": feed_forward.expand.weight.T,
                prefix + "mlp.c_fc.bias": feed_forward.expand.bias,
                prefix + "mlp.c_proj.weight": feed_forward.contract.weight.T,
                prefix + "mlp.c_proj.bias": feed_forward.contract.bias,
            }
        )
    state = {name: tensor.detach().float().cpu().contiguous() for name, tensor in state.items()}
    # strict=False only because GPT-2 also has non-weight buffers (its
    # causal mask). Every weight must be filled, which is checked here.
    missing, unexpected = gpt2.load_state_dict(state, strict=False)
    weights = {name for name, _ in gpt2.named_parameters()}
    left_out = [name for name in missing if name in weights and not (name == "lm_head.weight" and model.tie_embeddings)]
    if left_out or unexpected:
        raise RuntimeError(f"weights left out: {left_out}, weights with no place: {unexpected}")
    return gpt2.eval()


def check_gpt2_shape(model) -> None:
    """Refuse anything GPT-2 can't express, with the reason."""
    if not isinstance(model, TransformerLanguageModel):
        raise ValueError("only the plain transformer can be written as GPT-2; a CoBPE model reads base + modifier rows")
    if not isinstance(model.position_encoding, LearnedPositionEmbedding):
        raise ValueError("GPT-2 needs learned positions")
    for block in model.blocks:
        if block.norm != "pre" or not block.residual:
            raise ValueError("GPT-2 needs pre-norm blocks with residuals")
        if block.feed_forward is None or block.feed_forward.activation != "gelu":
            raise ValueError("GPT-2 needs a GELU feed-forward layer in every block")


def to_hf_tokenizer(tokenizer: ByteTokenizer | BPETokenizer) -> PreTrainedTokenizerFast:
    """A Hugging Face fast tokenizer that gives the same ids as ours, with the newline token added at the front."""
    byte_to_char = bytes_to_unicode()  # {byte: printable character}

    def name(token: bytes) -> str:
        return "".join(byte_to_char[b] for b in token)

    if isinstance(tokenizer, BPETokenizer):
        token_bytes, merges = tokenizer.token_bytes, tokenizer.merges
    elif isinstance(tokenizer, ByteTokenizer):
        token_bytes, merges = [bytes([b]) for b in range(BYTE_TOKENS)], []
    else:
        raise ValueError(f"can't export a {type(tokenizer).__name__}; only bytes and BPE have a Hugging Face form")
    vocab = {name(token): i for i, token in enumerate(token_bytes)}
    merge_names = [(name(token_bytes[a]), name(token_bytes[b])) for a, b in merges]

    hf = Tokenizer(models.BPE(vocab=vocab, merges=merge_names, fuse_unk=False, byte_fallback=False))
    hf.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(CHUNK_PATTERN.pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    hf.decoder = decoders.ByteLevel()
    bos = name(BOS_TEXT.encode("utf-8"))
    bos_id = byte_token_id(BOS_TEXT)
    hf.post_processor = processors.Sequence(
        [
            processors.ByteLevel(trim_offsets=False),  # keeps the character offsets the pipeline uses
            processors.TemplateProcessing(single=f"{bos} $A", special_tokens=[(bos, bos_id)]),
        ]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=hf, bos_token=bos, eos_token=bos, pad_token=bos, model_max_length=None
    )


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's map from each of the 256 bytes to one printable character.

    Printable bytes keep their own character ("a" stays "a"). The rest
    (spaces, control bytes, bytes above 127 that aren't printable Latin-1)
    are moved up to characters from 256 onwards, in order. So " " (32)
    becomes "Ġ" (288) and "\n" (10) becomes "Ċ" (266). Hugging Face's
    ByteLevel pre-tokenizer uses exactly this map.
    """
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    mapping = {b: chr(b) for b in printable}
    moved = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + moved)
            moved += 1
    return mapping


def byte_token_id(text: str) -> int:
    """The id of a one-byte text. Bytes keep their own value as their id in both tokenizers."""
    encoded = text.encode("utf-8")
    if len(encoded) != 1:
        raise ValueError(f"{text!r} is not one byte")
    return encoded[0]


def describe(gpt2: WindowedGPT2LMHeadModel) -> str:
    """One line about the exported model, for printing."""
    config = gpt2.config
    return json.dumps(
        {
            "layers": config.n_layer,
            "heads": config.n_head,
            "C": config.n_embd,
            "vocab": config.vocab_size,
            "window": config.n_positions,
            "tied": config.tie_word_embeddings,
        }
    )
