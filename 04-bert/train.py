#该模型用于bert模型的训练和评估

import torch
import torch.nn as nn
from scipy.constants import precision
from torch.optim import AdamW   #适用于transformer类模型的优化器。防止梯度消失
from tqdm import tqdm
from sklearn.metrics import f1_score,accuracy_score
from config import Config
from dataloader_utils import build_dataloader   #构建数据加载器
from bert_classifier_model import BertClassifier    #自定义的bert+全连接层分类模型
from model2dev_utils import model2dev

#1.加载配置文件和核心工具类
conf = Config()

#2.定义模型训练函数：封装完成的训练流程，例：数据加载-模型训练-验证-保存
def model2train():
    #2.1准备训练集，验证集，测试集，数据加载
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()

    #2.2初始化并配置模型。to（）将模型移动到指定cpu/GPU
    model = BertClassifier().to(conf.device)

    #2.3定义损失函数--多分类交叉熵损失函数
    loss_fn = nn.CrossEntropyLoss()

    #2.4定义优化器--adamw
    optimizer = AdamW(model.parameters(),lr=conf.learning_rate)

    #2.5初始化最优f1分数，用于筛选性能最好的模型，初始化0，后续更新
    best_f1 =0.0

    #2.6具体的分轮分批训练过程
    #2.6.1外循环表示训练的轮数
    for epoch in range(conf.num_epochs):
        #2.6.2设置模型为训练模式
        model.train()

        #2.6.3定义遍历，记录本轮的总损失，训练集的预测标签和真实标签
        total_loss, train_preds, train_labels =0.0, [],[]

        #2.6.4内循环表示本轮训练的每个批次batch，逐批次更新模型
        for i, batch in enumerate(tqdm(train_dataloader, desc="训练集训练中")):
            #1.提取批次数据并移动到指定设备
            input_ids, attention_mask,labels = batch
            input_ids = input_ids.to(conf.device)   #tokenID(模型输入)
            attention_mask = attention_mask.to(conf.device)
            labels = labels.to(conf.device)

            #2.前向传播，输入tokenid和注意力掩码张量获得分类分数
            logtis = model(input_ids,attention_mask)

            #3.计算损失
            loss = loss_fn(logtis,labels)

            #4.累计损失
            total_loss +=loss.item()        #item()将张量变成python的数值

            #5.获得当前批次的预测标签. argmax找到最大值对应索引，dim按照每行查找
            y_pred_list = torch.argmax(logtis,dim=1)

            #6.累计预测标签和真实标签
            #需要转回cpu，避免Gpu内存占用，在转换为列表，遍于后续计算
            train_preds.extend(y_pred_list.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

            #7.反向传播，优化参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #2.6.5每10个批次或轮次末尾；计算并打印训练集指标（目的：监控训练效果）
            #10的倍数，或者当前轮次的最后1批
            if (i+1)%10 ==0 or i ==len(train_dataloader)-1 :
                #1.训练集指标：准确率，f1
                acc = accuracy_score(train_labels,train_preds)
                f1 = f1_score(train_labels,train_preds,average='macro')

                #2.计算当前的平均损失:总损失/累计批次数量
                batch_count = i% 10 +1
                avg_loss = total_loss/ batch_count

                #3.打印训练集日志
                print(f'\n轮次{epoch+1},批次：{i+1},损失：{avg_loss:.4f},acc准确率:{acc:.4f},f1:{f1:.4f}')

                #4.重置损失函数
                total_loss,train_preds,train_labels = 0.0,[],[]

            #2.6.6 每100个批次或者轮次末尾：在验证集评估模型并保存最优模型
                if(i+1)%100 ==0 or  i== len(train_dataloader)-1:
                    #1.调用验证函数
                    report,f1,acc,precision,recall = model2dev(model,dev_dataloader,conf.device)

                    #2.打印测试集日志，展示详细评估结果，判断模型泛化能力
                    print(f'验证集评估报告：\n{report}')
                    print(f'验证集f1:{f1:.4f},验证集准确率：{acc:.4f}, 验证集精准率：{precision:.4f},验证集召回率：{recall:.4f}')

                    #3.重置模型为训练模式，因为调用函数变成了验证模式了
                    model.train()

                    #4.保存模型，保存条件:当前f1值>最优f1值
                    if f1> best_f1:
                        #更新历史最佳f1
                        best_f1 = f1

                        #保存模型
                        torch.save(model.state_dict(),conf.model_save_path)
                        print(f'模型保存成功，当前的f1值：{f1:.4f}')



#测试
if __name__ == '__main__':
    model2train()






