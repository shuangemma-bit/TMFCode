#脚本的目的是为bERT预训练model准备数据，包含原始数据，自定义数据集，批量处理，构建加载器
from cProfile import label

from tqdm import tqdm
import torch
from torch.utils.data import Dataset,DataLoader #数据集和数据加载器
from transformers import BertTokenizer
from transformers.utils.type_validators import truncation_validator

from config import Config
import time

conf = Config()

#1.加载并处理原始数据
def load_raw_data(file_path):
    """
    函数功能：从指定文本文件中加载数据，处理成“文本内容-标签索引”的元组列表，供后续数据集封装使用。
    :param file_path: 原始数据文件路径，文件内容（每行数据）格式为：'文本|标签'
    :return: list，元素为元组形式，格式为：
    [('文本标题', 标签索引), ('文本标题', 标签索引), ...]
    例如：
    [('体验2D峰倚天屠龙记十大创新概览', 8),
     ('六月触发考研“多米诺”--统考专业课指导', 3), ...]
    """
    #1.1记录处理后的数据
    result = []
    #1.2打开处理的文本
    with open (file_path,'r',encoding='utf-8') as f:
        for line in tqdm(f, desc=f'加载原始数据文件：{file_path}'):
            line = line.strip()
            #如果处理后为空，说明是空行，就跳过，继续处理后面的
            if not line:
                continue

            text, label = line.split('\t')
            label = int(label)
            result.append((text,label))

    return result

#2.自定义数据集类
#自定义的数据集类，封装‘文本标签’数据，使pyTorch的dataLoader能批量加载
#作用：将原始数据（load_raw_data）的输出结果转换为Dataloader可识别的格式
class TextDataset(Dataset):
    #2.1初始化数据集，接收原始数据列表
    def __init__(self,data_list):
        self.data_list = data_list

    #2.2定义函数，获取数据集的样本总数
    def __len__(self):
        return len(self.data_list)

    #2.3指定索引的样本数据
    def __getitem__(self, idx):
        #1.根据索引去列表中获取对应的样本数据
        text,label = self.data_list[idx]
        return text,label

#3.定义数据处理函数collate_fn
#因为dataloader从dataset中取出一批原始数据，会调用collate_fn对数据进行统一处理（例如分词，填充，转张量
#作用：解决长度不一致问题，生成模型可之间输入的张量
def collate_fn(batch):
    """
    函数功能：对 DataLoader 的一个批次（batch）原始数据进行预处理，包括分词、填充和转换为张量。
    :param batch: 格式为 [(标题1, 分类索引), (标题2, 分类索引), (text3, label3), ...]
    :return: 包含 3 个 PyTorch 张量的字典：
        input_ids：分词后 token 的 ID，形状为 (batch_size, max_length)。
        attention_mask：注意力掩码，用于标记有效 token 和填充 token，形状与 input_ids 一致。
        labels：批次标签，形状为 (batch_size,)。
    """
    #1.将文本和标签组成元组，并解压为2个元组
    texts, labels = zip(*batch)

    #2.调用分词器的batch_ecode_plus对文本进行编码
    text_tokens = conf.tokenizer.batch_encode_plus(
        texts,
        add_special_tokens = True,      #添加特殊字符（cls，sep）
        padding = 'max_length',         #填充策略：最长文本
        max_length = conf.pad_size,     #文本目标长度
        truncation = True,              #是否截断超出长度的文本
        return_attention_mask =True     #返回注意力掩码（区别有效token和填充token）
    )

    #3.提取分词后每个token的ID列表
    input_ids = text_tokens['input_ids']

    #4.提取每个token的注意力掩码
    attention_mask = text_tokens['attention_mask']

    #将列表转换为pyTorch张量，因为模型计算需要张量形式
    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)

    return input_ids, attention_mask,labels

#4.构建数据加载器
def build_dataloader():
    """
    函数功能：构建训练集、验证集和测试集的数据加载器，供模型训练和评估使用。
    :return: 包含 3 个 DataLoader 的元组，顺序为：
        (train_dataloader, dev_dataloader, test_dataloader)
    """
    #1.调用load_raw_data()加载原始数据
    train_data_list = load_raw_data(conf.train_datapath)
    dev_data_list = load_raw_data(conf.dev_datapath)
    test_data_list = load_raw_data(conf.test_datapath)

    #2.将原始数据封装自定义的数据集对象
    train_dataset = TextDataset(train_data_list)
    dev_dataset = TextDataset(dev_data_list)
    test_dataset = TextDataset(test_data_list)

    #3.构建加载器对象，指定批次大小，是否打乱数据，批量处理函数
    train_dataloader = DataLoader(train_dataset,batch_size=conf.batch_size,shuffle=True,collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_dataset,batch_size=conf.batch_size,shuffle=False,collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset,batch_size=conf.batch_size,shuffle=False,collate_fn=collate_fn)

    #返回结果
    return train_dataloader, dev_dataloader,test_dataloader

#测试
if __name__ == '__main__':
    #加载原始验证集的数据
    data_list = load_raw_data(conf.dev_datapath)
    print(f'第1条数据：{data_list[0]}')
    print(f'第2条数据：{data_list[1]}')
    print('-'*30)
    print(f'前10条数据：{data_list[:10]}')

    #测试2
    dataset = TextDataset(data_list)
    print(f'数据集大小:{len(dataset)}')
    print(f'第1条数据：{dataset[0]}')
    print(f'第2条数据：{dataset[1]}')

    #测试3
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    #批次数量=（总样本+批次大小-1）/批次大小
    print(len(train_dataloader))    #（180000+64-1）/64=2813
    print(len(dev_dataloader))
    print(len(test_dataloader))

    #测试4，collate_fn（），看下处理之后数据格式
    for i, batch in enumerate(train_dataloader):
        input_ids,attention_mask,labels = batch
        print(f'input_ids:{input_ids.tolist()},{input_ids.shape}')
        print(f'attention_mask:{attention_mask.tolist()},{attention_mask.shape}')
        print(f'labels:{labels.tolist()},{labels.shape}')
        break       #只打印1批次的数据，方便测试
