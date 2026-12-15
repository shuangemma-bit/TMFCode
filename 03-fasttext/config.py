"""
主要是文件路径，方便统一管理
原始数据路径5个，
处理后的数据路径6个，
模型保存路径1个
类别字典1个
"""
import os

class Config():

    def __init__(self):
        # 1.项目根目录
        self.root_path = "/Users/shuang/PycharmProjects/TMFCode/"

        # 2.源文件的路径，训练集，测试集
        self.train_datapath = self.root_path + '01-data/train.txt'
        self.test_datapath = self.root_path + '01-data/test.txt'
        # 3.配置验证集路径
        self.dev_datapath = self.root_path + '01-data/dev.txt'
        # 4. 类别文件路径
        self.class_doc_path = self.root_path + '01-data/class.txt'

        #step2.保存处理后的文件路径
        # 1.处理后的训练集
        self.process_train_datapath_char = self.root_path + '03-fasttext/final_data/train_process_char.txt'
        # 2.处理后的测试集
        self.process_test_datapath_char = self.root_path + '03-fasttext/final_data/test_process_char.txt'
        # 3.处理后的验证集
        self.process_dev_datapath_char = self.root_path + '03-fasttext/final_data/dev_process_char.txt'

        #词级别
        self.process_train_datapath_word = self.root_path + '03-fasttext/final_data/train_process_word.txt'
        self.process_test_datapath_word = self.root_path + '03-fasttext/final_data/test_process_word.txt'
        self.process_dev_datapath_word = self.root_path + '03-fasttext/final_data/dev_process_word.txt'

        # step3.模型保存文件路径
        self.rf_model_save_path =self.root_path + '03-fasttext/save_models'

        # step4.处理完的数据
        self.final_data = self.root_path + '03-fasttext/final_data'

        #step5.类别字典格式改为{0：‘finance’，}
        self.id2class_dict = {i: line.strip() for i,line in enumerate(open(self.class_doc_path, encoding='utf-8'))}

if __name__ =='__main__':
    conf = Config()

    print(f'原始训练集路径：{conf.train_datapath}')

    #打印id和类别的映射关系
    print(conf.id2class_dict)