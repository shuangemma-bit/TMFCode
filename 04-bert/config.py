from transformers import BertModel, BertTokenizer, BertConfig
import torch
import datetime

current_date = datetime.datetime.now().date().strftime('%Y%m%d')
print(current_date)

class Config():

    def __init__(self):
        #model name
        self.model_name = "bert"

        #项目根目录
        self.root_path = "/Users/shuang/PycharmProjects/TMFCode/"

        #源文件的路径，训练集，测试集
        self.train_datapath = self.root_path + '01-data/train.txt'
        self.test_datapath = self.root_path + '01-data/test.txt'
        #配置验证集路径
        self.dev_datapath = self.root_path + '01-data/dev.txt'
        # 4. 类别文件路径
        self.class_path = self.root_path + '01-data/class.txt'
        # 5. 读取所有文本分类类别
        self.class_list = [line.strip() for line in open(self.class_path, encoding='utf-8')]

        #三。模型保存路径
        self.model_save_path = self.root_path + '04-bert/save_models/bert_classifier_model.pt'

        #四。设备配置，自动选择设备。GPU可用用GPU，否则就是CPU
        self.device = 'mps'

        #五。bert模型相关配置
        # 1. 预训练 BERT 模型存储路径
        self.bert_path = self.root_path + '04-bert/bert-base-chinese'

        # 2. 加载预训练 BERT 模型
        self.bert_model = BertModel.from_pretrained(self.bert_path)

        # 3. 加载 BERT 分词器
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)

        # 4. 加载 BERT 模型配置
        self.bert_config = BertConfig.from_pretrained(self.bert_path)

        #六。训练参数配置
        #1.分类类别数量
        self.num_classes = len(self.class_list)

        # 2. 训练轮数
        self.num_epochs = 2

        # 3. 批处理大小
        self.batch_size = 8

        # 4. 文本序列固定长度
        self.pad_size = 128

        # 5. 学习率
        self.learning_rate = 5e-5

        #七。量化模型配置--量化模型存储路径
        #量化模型通常减少模型大小和计算器，优先使用CPU设备
        self.bert_model_quantization_model_path = self.root_path + '04-bert/save_models/bert_classifier_quantization_model.pt'

if __name__=='__main__':
    conf = Config()

    print(f'conf.device:{conf.device}')
    print(f'类别列表:{conf.class_list}')
    print(f'分词器对象:{conf.tokenizer}')

    #测试分词器的token转id功能。将你，好，转对应的id
    input_size = conf.tokenizer.convert_tokens_to_ids(['你','好'])
    print(f'input_size: {input_size}')

