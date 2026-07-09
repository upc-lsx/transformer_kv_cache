from model2_kv_cache.transformer_module import *

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def clear_all_kv_cache(self):
        for dec_layer in self.decoder.layers:
            dec_layer.self_attn.clear_cache()
            dec_layer.src_attn.clear_cache()

    def forward(self, src, tgt, src_mask, tgt_mask, step=None, use_kv_cache=False):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask, step, use_kv_cache)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask, step, use_kv_cache):
        if step is not None:
            # 推理阶段：手动注入当前 step 对应的位置编码
            x = self.tgt_embed[0](tgt)  # 1. 词嵌入 (Embeddings)
            pe = self.tgt_embed[1].pe[:, step:step+1]  # 2. 获取当前步的位置编码
            x = x + Variable(pe, requires_grad=False)   # 3. 相加
            x = self.tgt_embed[1].dropout(x)            # 4. Dropout
        else:
            # 训练阶段：保持原有逻辑，使用完整序列的位置编码
            x = self.tgt_embed(tgt)
        return self.decoder(x, memory, src_mask, tgt_mask, use_kv_cache)

def make_model(src_vocab, tgt_vocab, n=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    c = copy.deepcopy
    attn = MultiHeadAttention(h=h, d_model=d_model)
    ff = PointerwiseFeedforward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = Transformer(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), n),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), n),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab)
    )

    for p in model.parameters():#初始化模型参数
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return model
