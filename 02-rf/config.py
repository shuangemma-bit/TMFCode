"""
文件统一管理
"""

class Config():

    def __init__(self):
        #1.配置训练集路径,相对路径
        self.train_datapath = '../01-data/train.txt'
        #测试集
        self.test_datapath ='../01-data/test.txt'
        #验证集
        self.dev_datapath = '../01-data/dev.txt'
        #类别定义
        self.class_datapath = '../01-data/class.txt'
        #停用词
        self.stop_words_datapath = '../01-data/stop_words.txt'

        #2.处理后的训练集保存路径
        self.process_train_path = './data/process_train_data.csv'
        self.process_test_path = './data/process_test_data.csv'
        self.process_dev_path = './data/process_dev_data.csv'

        #3.模型保存的路径
        self.rf_model_save_path = './save_model/rf_model.pkl'
        self.tfidf_model_save_path = './save_model/tfidf_model.pkl'

        #4.模型预测结果的保存路径
        self.model_predict_result = './result/predict_result.txt'

#测试功能
if __name__=='__main__':
    conf = Config()

    print(conf.train_datapath)
    print(conf.test_datapath)
    print(conf.dev_datapath)
    print(conf.class_datapath)
    print(conf.stop_words_datapath)

    print(conf.process_train_path)
    print(conf.process_test_path)
    print(conf.process_dev_path)


