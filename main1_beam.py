import argparse
import torch
from model1.transformer_model import make_model
from torch.utils.data import DataLoader
import logging
import sacrebleu
import os
import time

from utils.train_utils import NoamOpt, MultiGPULossCompute, LabelSmoothing
from utils.data_loader import MTDataset, tokenizer_load
from utils.utils import create_exp_folder
from utils.beam_search import batched_beam_search

def get_args():
    parser = argparse.ArgumentParser(description="Script to launch transformer",formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--gpu_id", default='0', type=str, help="指定使用的GPU设备ID")
    parser.add_argument("--devices_id", default=[0, 1, 2], type=int, nargs="+", help="指定设备ID的列表")

    # 数据路径配置
    parser.add_argument("--data_dir", default='/home/priip06_1/lsx/transformer_pytorch/data/dataset', type=str, help="数据根目录")
    parser.add_argument("--train_data_path", default='/home/priip06_1/lsx/transformer_pytorch/data/dataset/train.json', type=str, help="训练数据路径")
    parser.add_argument("--dev_data_path", default='/home/priip06_1/lsx/transformer_pytorch/data/dataset/dev.json', type=str, help="验证数据路径")
    parser.add_argument("--tokenizer_dir", default='/home/priip06_1/lsx/transformer_pytorch/data/dataset', type=str, help="分词器目录")
   
    # 模型路径配置
    parser.add_argument("--model_dir", default='/home/priip06_1/lsx/transformer_pytorch/run/train', type=str, help="模型权重保存路径")
    parser.add_argument("--model_path", default='/home/priip06_1/lsx/transformer_pytorch/run/train/exp1/weights/best_bleu_0.31.pth', type=str, help="预训练模型权重路径")
    
    # 模型超参数配置
    parser.add_argument("--d_model", default=512, type=int, help="模型每个token表示的向量维度")
    parser.add_argument("--n_heads", default=8, type=int, help="多头注意力机制中的头数")
    parser.add_argument("--n_layers", default=6, type=int, help="Transformer编码器/解码器层数")
    parser.add_argument("--d_k", default=64, type=int, help="自注意力机制中每个头的键向量维度")
    parser.add_argument("--d_v", default=64, type=int, help="自注意力机制中每个头的值向量维度")
    parser.add_argument("--d_ff", default=2048, type=int, help="前馈网络隐藏层的大小")
    parser.add_argument("--dropout", default=0.1, type=float, help="训练中随机丢弃神经元的比例")

    # 词汇表和标记配置
    parser.add_argument("--src_vocab_size", default=32000, type=int, help="源语言词汇表大小")
    parser.add_argument("--tgt_vocab_size", default=32000, type=int, help="目标语言词汇表大小")
    parser.add_argument("--padding_idx", default=0, type=int, help="填充token的索引")
    parser.add_argument("--bos_idx", default=2, type=int, help="句子开始符号的索引")
    parser.add_argument("--eos_idx", default=3, type=int, help="句子结束符号的索引")

    # 训练配置
    parser.add_argument("--batch_size", default=64, type=int, help="训练时的批次大小")
    parser.add_argument("--epoch_num", default=30, type=int, help="训练的总轮次")
    parser.add_argument("--lr", default=3e-4, type=float, help="学习率")
    parser.add_argument('--factor', type=float, default=1.)
    parser.add_argument('--warmup', type=int, default=10)
    
    # 解码和生成设置
    parser.add_argument("--max_len", default=60, type=int, help="解码时生成的最大句子长度")
    parser.add_argument("--beam_size", default=3, type=int, help="计算BLEU评分时Beam Search的大小")
    return parser.parse_args()

def run_epoch(data_iter, model, loss_compute):
    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    for i, batch in enumerate(data_iter):
        out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        loss = loss_compute(out, batch.tgt_y, batch.ntokens)
        total_loss += loss
        total_tokens += batch.ntokens
        tokens += batch.ntokens
        if i % 50 == 1:
            elapsed = time.time() - start
            logging.info('Epoch step: %d Loss %f Tokens per Sec: %f' % (i, loss / batch.ntokens, tokens / elapsed))
            start = time.time()
            tokens = 0
    return total_loss / total_tokens

def train(train_data, dev_data, model, model_par, criterion, optimizer, weights_folder, args):
    """训练并保存模型"""
    best_bleu_score = -float('inf')  # 初始最佳BLEU分数为负无穷
    for epoch in range(1, args.epoch_num + 1):
        logging.info(f"第{epoch}轮模型训练与验证")

        model_par.train()
        print("模型训练中...")
        train_loss = run_epoch(train_data, model_par, MultiGPULossCompute(model.generator, criterion, args.devices_id, optimizer))

        model_par.eval()
        print("模型验证中...")
        #dev_loss = run_epoch(dev_data, model_par, MultiGPULossCompute(model.generator, criterion, args.devices_id, None))#仅计算损失，没有反向传播更新梯度

        # 计算模型在验证集上的BLEU分数
        bleu_score = evaluate(dev_data, model, args)
        logging.info(f"Epoch: {epoch}, train_loss: {train_loss:.3f}, Bleu Score: {bleu_score:.2f}")#val_loss: {dev_loss:.3f}, 

        if bleu_score > best_bleu_score:#保存最好的模型
            if best_bleu_score != -float('inf'):#去除旧的最好模型
                old_model_path = f"{weights_folder}/best_bleu_{best_bleu_score:.2f}.pth"
                if os.path.exists(old_model_path):
                    os.remove(old_model_path)
            model_path_best = f"{weights_folder}/best_bleu_{bleu_score:.2f}.pth"
            torch.save(model.state_dict(), model_path_best)
            best_bleu_score = bleu_score

        if epoch == args.epoch_num:# 保存当前模型
            print("模型训练结束！")
            model_path_last = f"{weights_folder}/last_bleu_{bleu_score:.2f}.pth"
            torch.save(model.state_dict(), model_path_last)

def evaluate(data, model, args):
    sp_ch = tokenizer_load(args.tokenizer_dir,'ch')
    tgt = []  # 当前批次的真实句子
    res = []  # 模型的翻译结果
    with torch.no_grad():
        for batch in data:
            cn_sent = batch.tgt_text
            src = batch.src
            src_mask = (src != args.padding_idx).unsqueeze(-2)
            decode_result = batched_beam_search(model, src, src_mask, args.max_len, args.bos_idx, args.eos_idx, args.beam_size)
            res.extend(sp_ch.DecodeIds(decode_result))
            #print(res)
            tgt.extend(cn_sent)
    tgt = [tgt]  # 真实目标句子
    bleu = sacrebleu.corpus_bleu(res, tgt, tokenize='zh')  # 计算BLEU分数
    return float(bleu.score)



def run():
    args = get_args()

    exp_folder, weights_folder = create_exp_folder(args.model_dir)
    logging.basicConfig(filename=os.path.join(exp_folder, "run.log"), format='%(asctime)s-%(name)s-%(levelname)s-%(message)s', level=logging.INFO)

    if args.gpu_id != '' and torch.cuda.is_available():
        args.device = torch.device(f"cuda:{args.gpu_id}")
        logging.info(f"训练设备: 显卡{args.device}")
    else:
        args.device = torch.device('cpu')
        logging.info("训练设备: CPU")

    #使用MTDataset类分别加载训练数据个开发数据
    train_dataset = MTDataset(args.train_data_path, args.tokenizer_dir, args.device, None, args.padding_idx, args.bos_idx, args.eos_idx)
    dev_dataset = MTDataset(args.dev_data_path, args.tokenizer_dir, args.device, None, args.padding_idx, args.bos_idx, args.eos_idx)

    # 创建数据加载器
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=args.batch_size, collate_fn=train_dataset.collate_fn)## shuffle=True 打乱数据顺序
    dev_dataloader = DataLoader(dev_dataset, shuffle=False, batch_size=args.batch_size, collate_fn=dev_dataset.collate_fn)

    # 初始化模型
    model = make_model(args.src_vocab_size, args.tgt_vocab_size, args.n_layers, args.d_model, args.d_ff, args.n_heads, args.dropout)
    model.cuda()
    model_par = torch.nn.DataParallel(model, device_ids=args.devices_id)# 数据并行模式

    # 训练阶段，选择损失函数和优化器
    criterion = LabelSmoothing(size=args.tgt_vocab_size, padding_idx=args.padding_idx, smoothing=0.1)
    criterion.cuda()
    optimizer = NoamOpt(model.src_embed[0].d_model, 1, len(train_dataloader)*args.warmup,
                        torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))

    train(train_dataloader, dev_dataloader, model, model_par, criterion, optimizer, weights_folder, args)

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    run()