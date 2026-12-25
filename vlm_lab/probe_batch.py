"""Run question and reference probes together without changing the frozen study."""
import torch
from torch.nn.utils.rnn import pad_sequence


def pack_prompts(question, neutral, both, pad):
    ids, qspan = question
    ref, rspan = neutral
    repeats = 2 if both else 1
    tokens = pad_sequence([ids, ref] * repeats, batch_first=True, padding_value=pad)
    return tokens, (qspan, rspan) * repeats


@torch.inference_mode()
def probe_batch(runner, visual, question, neutral, both=True):
    """Return forward (and optionally reverse) question and neutral distributions.

    Rows differ only in their time order or text suffix. All padding follows
    the final real token. The causal attention kernel cannot read those future
    positions from real queries. Pad tokens never enter the question reduction.
    """
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    if visual.ndim != 2 or visual.shape[0] != 512:
        raise ValueError("Expected 8 frames with 64 cells each")
    lm = runner.net.model.text_model
    pad = runner.tok.pad_token_id
    tokens, spans = pack_prompts(question, neutral, both, 0 if pad is None else pad)
    B,L = tokens.shape
    cols = torch.where(tokens[0] == runner.image_id)[0]
    if len(cols) != len(visual) or not torch.equal(tokens == runner.image_id,
                                                   (tokens[0] == runner.image_id).expand_as(tokens)):
        raise ValueError("Image columns do not agree")
    x = lm.embed_tokens(tokens)
    x[:2,cols] = visual
    if both:
        x[2:,cols] = visual.view(8,64,-1).flip(0).reshape_as(visual)
    positions = torch.arange(L, device=x.device)[None]
    rope = lm.rotary_emb(x, positions)
    for layer in lm.layers[:5]:
        x = layer(x, attention_mask=None, position_ids=positions, position_embeddings=rope)
    block = lm.layers[5]
    h = block.input_layernorm(x)
    attn = block.self_attn

    def heads(a):
        return a.reshape(B,L,-1,attn.head_dim).transpose(1,2)

    q,k = apply_rotary_pos_emb(heads(attn.q_proj(h)), heads(attn.k_proj(h)), *rope)
    k = repeat_kv(k[:,:,cols], attn.num_key_value_groups)
    # Use the original reduction shape per row. Neither padding nor prompt
    # template words participate in the mean over heads and query positions.
    result = []
    for j, region in enumerate(spans):
        scores = (q[j:j+1,:,region] @ k[j:j+1].transpose(-1,-2))*attn.scaling
        result.append(scores.float().softmax(-1).mean((0,1,2)))
    values = torch.stack(result).cpu().numpy()
    return tuple(values[:2]), tuple(values[2:]) if both else None
