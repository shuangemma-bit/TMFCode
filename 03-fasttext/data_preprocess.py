import jieba
from config import Config

#加载配置文件
conf = Config()

def process_data(datapath,process_datapath,is_char= True):
    """
    按照fasttext模型需要的格式处理
    :param datapath: 原始数据路径
    :param process_datapath: 处理后的数据路径
    :param is_char: True按字符级别切分，False词级别切割
    :return: 
    """

    #1.打开原始文件和处理后的文件路径
    with open(datapath,'r',encoding='utf-8') as f, open(process_datapath,'w',encoding='utf-8') as fw:
        #1.循环读取每一行
        for line in f.readlines():
            #2.去除首尾空格
            line = line.strip()
            #3.如果为空，空行，跳过，继续后面处理
            if not line:
                continue
            #4.分割文本和标签
            text,label = line.split('\t')
            #5.把标签转成int类型
            label = int(label)
            #6.将标签整数映射为类别字符
            label_str = conf.id2class_dict[label]

            #7.根据is_char参数决定哪种切词方式,true字符
            if is_char:
                text_split = " ".join(list(text))
            else:
                text_split = " ".join(list(jieba.cut(text)))

            #8.构建fasttext要求的格式
            ft_line = "__label__" + label_str + " " + text_split + '\n'

            #9.写入文件
            fw.write(ft_line)


#测试代码
if __name__ == '__main__':
    # 训练集
    process_data(conf.train_datapath, conf.process_train_datapath_char, is_char=True)  # 按字符级别处理
    process_data(conf.train_datapath, conf.process_train_datapath_word, is_char=False)  # 按词级别处理

    # 测试集
    process_data(conf.test_datapath, conf.process_test_datapath_char, is_char=True)  # 按字符级别处理
    process_data(conf.test_datapath, conf.process_test_datapath_word, is_char=False)  # 按词级别处理

    # 验证集
    process_data(conf.dev_datapath, conf.process_dev_datapath_char, is_char=True)  # 按字符级别处理
    process_data(conf.dev_datapath, conf.process_dev_datapath_word, is_char=False)  # 按词级别处理
