"""Fixed eight-frame visual encoder and language decoder replay for SmolVLM2."""
import torch


class Graph:
    """Single-stream replay with owned input buffers. Every output is copied out."""
    def __init__(self,fn,*examples):
        self.inputs=[x.clone() for x in examples]
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph,stream=stream):
            self.out=fn(*self.inputs)

    def __call__(self,*args):
        for dest,src in zip(self.inputs,args,strict=True):
            if src.shape!=dest.shape or src.device!=dest.device or src.dtype!=dest.dtype:
                raise ValueError("Incompatible graph input")
            dest.copy_(src)
        self.graph.replay()
        return self.out.clone()


def vision(net,pixels):
    # Pixel inputs are normalized uint8 RGB, so even a solid black frame
    # cannot be an all-zero padding image. The 512x512 patch mask is all true.
    model=net.model
    enc=model.vision_model
    boxes=pixels.reshape(8,3,512,512).contiguous()
    x=enc.embeddings.patch_embedding(boxes).flatten(2).transpose(1,2)
    ids=torch.arange(1024,device=x.device)[None].expand(8,-1)
    x=x+enc.embeddings.position_embedding(ids)
    mask=x.new_zeros((8,1,1024,1024))
    h=enc.encoder(inputs_embeds=x,attention_mask=mask,return_dict=True)[0]
    return model.connector(enc.post_layernorm(h)).reshape(512,-1)


def language(net,x,depth):
    lm=net.model.text_model
    pos=torch.arange(x.shape[1],device=x.device)[None]
    rope=lm.rotary_emb(x,pos)
    for layer in lm.layers[:depth]:
        x=layer(x,attention_mask=None,position_ids=pos,position_embeddings=rope)
    return x


def probe_logits(net,x,cols,span):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
    lm=net.model.text_model
    pos=torch.arange(x.shape[1],device=x.device)[None]
    attn=lm.layers[5].self_attn
    h=lm.layers[5].input_layernorm(x)
    def heads(y):
        return y.reshape(1,x.shape[1],-1,attn.head_dim).transpose(1,2)
    q,k=apply_rotary_pos_emb(heads(attn.q_proj(h)),heads(attn.k_proj(h)),*lm.rotary_emb(x,pos))
    k=repeat_kv(k[:,:,cols],attn.num_key_value_groups)
    a=(q[:,:,span]@k.transpose(-1,-2))*attn.scaling
    return a.float().softmax(-1).mean((0,1,2))
