import torch
import math
import copy
import torch.nn as nn
from torch.nn.functional import log_softmax, softmax, relu
from torch.autograd import Variable

def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

######################词嵌入：将离散文本转为连续向量表示##############
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        """
        Args:
            d_model (int): 模型嵌入维度512
            vocab (int): 词表大小
        """
        super(Embeddings, self).__init__()
        # lut => lookup table
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)# (batch_size, seq_len) --> (batch_size, seq_len, d_model)
    
######################位置编码：在序列数据中加入位置信息##############
class PositionalEncoding(nn.Module):
    def __init__(self, d_model = 512, dropout=0.1, max_len = 5000):
        super(PositionalEncoding, self).__init__()
        """
        Args:
            d_model: 序列矩阵的embedding的维度
            max_seq_length: 位置编码矩阵的最大序列长度
        """        
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model) # 初始化位置编码矩阵 (max_seq_length, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float() # (max_seq_length, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # (d_model/2)

        pe[:, 0::2] = torch.sin(position * div_term)# 偶数位置使用正弦函数
        pe[:, 1::2] = torch.cos(position * div_term)# 奇数位置使用余弦函数
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe) #注册为缓冲区，不作为训练参数

    def forward(self, x):
        x = x + Variable(self.pe[:, :x.size(1)], requires_grad=False)
        return self.dropout(x)

######################Attention注意力机制：交叉注意力、掩码多头自注意力、多头自注意力##############
def attention(query, key, value, mask=None, dropout=None):
    """
        输入形状：
            query: (batch_size, h, seq_length, d_k)，交叉注意力时seq_length与k、v的可能不同
            key, value: 同query
        输出形状： (batch_size, h, seq_length, d_k)
    """
    d_k = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_atten = scores.softmax(dim=-1)
    if dropout is not None:
        p_atten = dropout(p_atten)
    return torch.matmul(p_atten, value), p_atten

class MultiHeadAttention(nn.Module):
    def __init__(self, h=8, d_model=512, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % h == 0, "d_model必须能被h整除"
        self.d_k = d_model // h# 每个头的维度 d_k=512//8=64
        self.h = h# 注意力头数 8
        self.linears = clones(nn.Linear(d_model, d_model), 4)# 定义线性变换层，无需偏置：查询变换、键变换、值变换、输出变换
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None, past_key_value=None, use_kv_cache=False, mode=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        if use_kv_cache:

            if mode ==1:#自注意力
                query, key, value = [
                    lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                    for lin, x in zip(self.linears, (query, key, value))
                ]#(batch_size, seq_len, d_model) --> (batch_size, seq_len, h, d_k) --> (batch_size, h, seq_len, d_k)
                # 如果启用 KV Cache，则对 key 和 value 进行缓存
                if past_key_value[0] is not None:
                    key = torch.cat([past_key_value[0], key], dim=2)
                    value = torch.cat([past_key_value[1], value], dim=2)
                present_key_value = (key, value)

            if mode ==2:#交叉注意力
                query = self.linears[0](query).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                if past_key_value[0] is None:
                    key = self.linears[1](key).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                    value = self.linears[2](value).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                    present_key_value = (key, value)
                else:
                    present_key_value = past_key_value
                    key = past_key_value[0]
                    value = past_key_value[1]

        else:
            query, key, value = [
                lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                for lin, x in zip(self.linears, (query, key, value))
            ]

        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = (x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k))#(batch_size, h, seq_len, d_k) --> (batch_size, seq_len, h, d_k) --> (batch_size, seq_len, d_model)

        del query
        del key
        del value

        out = self.linears[-1](x)
        if use_kv_cache:
            return out, present_key_value
        else:
            return out

#######################前馈神经网络#################
# $$\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2$$
class PointerwiseFeedforward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super(PointerwiseFeedforward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(relu(self.w_1(x))))

#######################层归一化与残差连接#################
class LayerNorm(nn.Module):
    def __init__(self, features=512, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps#平滑项

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)#均值，(batch_size, seq_len, 1)
        std = x.std(dim=-1, keepdim=True)#标准差，(batch_size, seq_len, 1)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

class SublayerConnection(nn.Module):
    def __init__(self, size=512, dropout=0.1):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer, use_kv_cache=False):
        if not use_kv_cache:
            return x + self.dropout(sublayer(self.norm(x)))    #与原文不太一样，原文中使用: LayerNorm(x + SubLayer(x)) 
        else:
            x1=sublayer(self.norm(x))
            return x + self.dropout(x1[0]), x1[1]
    
#######################编码器#################
class EncoderLayer(nn.Module):
    """
    每个EncoderLayer包括两个子层: 多头自注意力层和前馈神经网络层。每个子层都使用残差连接和层归一化。
    """
    def __init__(self, size, self_attn, feed_forward, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))#(batch_size, seq_len, d_model)
        return self.sublayer[1](x, self.feed_forward)#(batch_size, seq_len, d_model)

class Encoder(nn.Module):
    """
    编码器由多个编码器层堆叠而成。
    """
    def __init__(self, layer, n=6):
        super(Encoder, self).__init__()
        self.layers = clones(layer, n)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, x_mask):
        for layer in self.layers:
            x = layer(x, x_mask)
        return self.norm(x)#(batch_size, seq_len, d_model)

#######################解码器#################
class DecoderLayer(nn.Module):
    """
    每个DecoderLayer包括三个子层: 自注意力层、编码器-解码器注意力层和前馈神经网络层。每个子层都使用残差连接和层归一化。
    """
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask, past_key_value=None, use_kv_cache=False):
        m = memory
        if not use_kv_cache:
            x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
            x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
            return self.sublayer[2](x, self.feed_forward)
        else:
            x, past_key_value0 = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask, past_key_value[0], use_kv_cache, mode=1), use_kv_cache)
            x, past_key_value1 = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask, past_key_value[1], use_kv_cache, mode=2), use_kv_cache)  
            present_key_value = (past_key_value0, past_key_value1)  
            return self.sublayer[2](x, self.feed_forward), present_key_value
    
class Decoder(nn.Module):
    def __init__(self, layer, n=6):
        super(Decoder, self).__init__()
        self.layers = clones(layer, n)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask, past_key_value, use_kv_cache):
        if not use_kv_cache:
            for layer in self.layers:
                x = layer(x, memory, src_mask, tgt_mask)
            return self.norm(x)
        else:
            present_key_value = ()
            for idx, layer in enumerate(self.layers):
                x, past_key_value_layer = layer(x, memory, src_mask, tgt_mask, past_key_value[idx], use_kv_cache)
                present_key_value +=(past_key_value_layer,)
            return self.norm(x), present_key_value
        
#######################生成器#################
class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return log_softmax(self.proj(x), dim=-1)#(batch_size, seq_len, vocab)

