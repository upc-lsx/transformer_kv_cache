import sentencepiece as spm 
sp = spm.SentencePieceProcessor()
text = "美国总统特朗普今日抵达夏威夷。"

# 加载中文模型（确保 chn.model 位于当前工作目录）
sp.Load("/home/priip06_1/lsx/transformer_pytorch/data/dataset/chn.model")

# 编码为子词片段（字符串），如 ['_美国', '总统', ...]
print(sp.EncodeAsPieces(text))

# 编码为 id（整数序列）
print(sp.EncodeAsIds(text))

# 示例：给定一串 id，解码回文本
#a = [12907, 277, 7419, 7318, 18584, 28724]
a = [2,12907, 277, 7419, 7318,0,0,0,3]
print(sp.DecodeIds(a))
b = [2,12907, 277, 7419, 7318,0,0,0,3]
c=[]
c.extend([sp.DecodeIds(a)])
c.extend([sp.DecodeIds(b)])
print(c)
import sacrebleu
bleu =sacrebleu.corpus_bleu(c, [['显而易见特朗普与此广播','显而易见特朗普与此广播']], tokenize='zh')
print( bleu.score )
#print([sp.DecodeIds(_s) for _s in a])